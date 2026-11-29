"""
CMAF Workbench backend (step 2).

仅托管根目录 cmaf_workbench.html（不修改其任何一行），并提供真实 TCGA-BRCA
数据接口。后端不依赖前端是否已经接上 fetch，接口可独立用 /docs 调试验证。

启动：
    python -m pip install -r requirements.txt
    python server.py
或：
    uvicorn server:app --host 127.0.0.1 --port 8000

真实 CMAF 权重接入（可选，放到以下位置即可自动启用）：
    artifacts/cmaf/model.pt        # torch state_dict，CMAF (model_porpoise.py)
    artifacts/cmaf/preprocess.json # scaler / 分箱边界 / 风险映射
preprocess.json 结构示例：
{
  "omic_input_dim": 5380,
  "omic_columns": ["HIF3A_rnaseq", "..."],
  "omic_mean": [...], "omic_scale": [...],
  "path_input_dim": 1024, "fusion": "bilinear", "n_classes": 4,
  "bin_times_months": [23.8, 42.3, 72.0, 120.0],
  "risk_min": -3.2, "risk_max": -0.8
}
文件不存在时自动回退到基于真实 BRCA 生存数据的 Cox 风险模型。
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    from lifelines import CoxPHFitter

    HAS_LIFELINES = True
except Exception:  # pragma: no cover - 仅在未安装 lifelines 时触发
    CoxPHFitter = None  # type: ignore
    HAS_LIFELINES = False


# =============================================================================
# 路径与常量
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent


def _resolve_repo_dir() -> Path:
    for candidate in (BASE_DIR / "CMAF-main", BASE_DIR):
        if (candidate / "datasets_csv_mutsig").is_dir():
            return candidate
    return BASE_DIR


REPO_DIR = _resolve_repo_dir()
DATA_ZIP = REPO_DIR / "datasets_csv_mutsig" / "tcga_brca_all_clean.zip"
PT_DIR = REPO_DIR / "data" / "tcga_brca_20x_features" / "pt_files"
SPLIT_FILE = REPO_DIR / "splits" / "5foldcv" / "tcga_brca" / "splits_0.csv"
HTML_FILE = BASE_DIR / "cmaf_workbench.html"
if not HTML_FILE.exists():
    HTML_FILE = REPO_DIR / "cmaf_workbench.html"

LOCAL_DB = BASE_DIR / "local_records.json"
UPLOAD_DIR = BASE_DIR / "uploads"
ARTIFACT_DIR = BASE_DIR / "artifacts" / "cmaf"
CHECKPOINT_FILE = ARTIFACT_DIR / "model.pt"
PREPROCESS_FILE = ARTIFACT_DIR / "preprocess.json"

META_COLS = ["Unnamed: 0", "case_id", "slide_id", "survival_months", "stage", "censorship"]
EXPR_COLS = ["ESR1_rnaseq", "PGR_rnaseq", "ERBB2_rnaseq"]
MUT_COLS = ["TP53_mut", "PIK3CA_mut"]
BRCA_DIMS = {"rnaseq": 2854, "mut": 70, "methy": 2290, "cnv": 166}
BRCA_TOTAL_OMIC_DIM = sum(BRCA_DIMS.values())
TIMES5 = [6, 12, 24, 36, 60]
KM_MONTHS = [0, 6, 12, 18, 24, 30, 36, 48, 60]

SURNAMES = list("王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程")
GIVEN_NAMES = list(
    "伟芳娜秀英敏静丽强磊军洋勇艳杰娟涛明超秀兰霞平刚桂英建华文博子涵雨欣思远嘉怡欣然志强晓东雅婷梓萱一鸣晨曦若雪宇航"
)

_LOCK = threading.Lock()


# =============================================================================
# 小工具
# =============================================================================
def _num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except Exception:
        return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _t_ordinal(stage: Any) -> int:
    match = re.search(r"T\s*([1-4])", str(stage), flags=re.IGNORECASE)
    return int(match.group(1)) if match else 2


def _parse_stage(text: str) -> str:
    match = re.search(r"T\s*([1-4][a-dA-D]?)", str(text))
    return f"T{match.group(1).upper()}" if match else "T2"


def _risk_level(percentile: float) -> str:
    if percentile < 25:
        return "低风险"
    if percentile < 50:
        return "中低风险"
    if percentile < 75:
        return "中高风险"
    return "高风险"


def _plan_risk_label(score: float) -> str:
    if score < 30:
        return "低风险"
    if score < 50:
        return "中低风险"
    if score < 65:
        return "中风险"
    return "中高风险"


def kaplan_meier(durations: np.ndarray, events: np.ndarray, times: List[float]) -> List[Tuple[float, float]]:
    """返回每个时间点的 (生存率, Greenwood 方差)。events=1 表示观察到事件。"""
    data = [(float(d), int(e)) for d, e in zip(durations, events)]
    data.sort(key=lambda item: item[0])
    n = len(data)
    at_risk = n
    survival = 1.0
    variance = 0.0
    timeline: List[Tuple[float, float, float]] = [(0.0, 1.0, 0.0)]

    index = 0
    while index < n:
        current_time = data[index][0]
        cursor = index
        deaths = 0
        while cursor < n and data[cursor][0] == current_time:
            if data[cursor][1] == 1:
                deaths += 1
            cursor += 1
        if deaths > 0 and at_risk > 0:
            survival *= (at_risk - deaths) / at_risk
            if at_risk - deaths > 0:
                variance += deaths / (at_risk * (at_risk - deaths))
            timeline.append((current_time, survival, variance))
        at_risk -= cursor - index
        index = cursor

    results: List[Tuple[float, float]] = []
    for query_time in times:
        selected = timeline[0]
        for row in timeline:
            if row[0] <= query_time:
                selected = row
            else:
                break
        results.append((selected[1], selected[2]))
    return results


def read_pt_shape(path: Path, use_torch: bool = False) -> Tuple[Optional[Tuple[int, ...]], Optional[str]]:
    """读取 .pt 特征包形状。无需 torch 时按 torch zip 的 data/0 存储大小推断。"""
    if use_torch:
        try:
            import torch

            tensor = torch.load(str(path), map_location="cpu", weights_only=True)
            return tuple(tensor.shape), str(tensor.dtype).replace("torch.", "")
        except Exception:
            pass
    try:
        with zipfile.ZipFile(path) as archive:
            storages = [name for name in archive.namelist() if name.endswith("data/0")]
            if not storages:
                return None, None
            byte_size = archive.getinfo(storages[0]).file_size
            if byte_size % 4 != 0:
                return None, None
            element_count = byte_size // 4
            if element_count % 1024 == 0:
                return (element_count // 1024, 1024), "float32(assumed)"
            return (element_count,), "float32(assumed)"
    except Exception:
        return None, None


# =============================================================================
# 匿名化/演示身份（TCGA 已去标识，不伪造真实身份）
# =============================================================================
class Pseudonymizer:
    def __init__(self) -> None:
        self.used: set[str] = set()
        self.mapping: Dict[str, str] = {}

    def get(self, case_id: str) -> str:
        if case_id in self.mapping:
            return self.mapping[case_id]
        digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()
        base = int(digest[:10], 16)
        name = ""
        for offset in range(4000):
            value = base + offset * 7919
            candidate = SURNAMES[value % len(SURNAMES)] + GIVEN_NAMES[(value // len(SURNAMES)) % len(GIVEN_NAMES)]
            if candidate not in self.used:
                name = candidate
                break
        if not name:
            name = "演示患者"
        self.used.add(name)
        self.mapping[case_id] = name
        return name


def fake_id_card(case_id: str, age: int) -> str:
    digest = hashlib.sha256(("id:" + case_id).encode("utf-8")).hexdigest()
    year = 2026 - max(18, age)
    month = 1 + int(digest[0:2], 16) % 12
    day = 1 + int(digest[2:4], 16) % 28
    seq = f"{int(digest[4:8], 16) % 1000:03d}"
    body = f"310104{year:04d}{month:02d}{day:02d}{seq}"
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check = "10X98765432"[sum(int(body[i]) * weights[i] for i in range(17)) % 11]
    return body + check


def fake_phone(case_id: str) -> str:
    digest = hashlib.sha256(("tel:" + case_id).encode("utf-8")).hexdigest()
    prefixes = ["138", "139", "150", "158", "186", "188", "135", "136"]
    prefix = prefixes[int(digest[0:2], 16) % len(prefixes)]
    part1 = f"{int(digest[2:6], 16) % 10000:04d}"
    part2 = f"{int(digest[6:10], 16) % 10000:04d}"
    return prefix + part1 + part2


# =============================================================================
# 队列：真实 CSV + .pt
# =============================================================================
class Cohort:
    def __init__(self) -> None:
        self.slide_df: pd.DataFrame = pd.DataFrame()
        self.case_df: pd.DataFrame = pd.DataFrame()
        self.case_by_id: Dict[str, pd.Series] = {}
        self.case_index: Dict[str, int] = {}
        self.slides_by_case: Dict[str, List[str]] = {}
        self.omic_cols: List[str] = []
        self.marker_stats: Dict[str, Tuple[float, float]] = {}
        self.feat: pd.DataFrame = pd.DataFrame()
        self.cph: Optional[Any] = None
        self.c_index: Optional[float] = None
        self.hr: Dict[str, float] = {}
        self.case_ph: np.ndarray = np.array([])
        self.case_pct: np.ndarray = np.array([])
        self.case_group: np.ndarray = np.array([])
        self.group_data: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._km_cache: Dict[Tuple[int, Tuple[float, ...]], List[Tuple[float, float]]] = {}
        self._pt_cache: Dict[str, Dict[str, Any]] = {}
        self.names = Pseudonymizer()
        self.default_ids: List[str] = []
        self.engine_mode = "heuristic"
        self.cmaf_ready = False
        self.cmaf_model: Optional[Any] = None
        self.cmaf_preprocess: Dict[str, Any] = {}

        self._load()
        self._fit()
        self._prepare_cmaf()
        self.default_ids = self._pick_default_ids()

    # ---------- 载入 ----------
    def _load(self) -> None:
        if not DATA_ZIP.exists():
            raise RuntimeError(f"未找到 BRCA 数据包：{DATA_ZIP}")

        with zipfile.ZipFile(DATA_ZIP) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise RuntimeError("tcga_brca_all_clean.zip 内没有 CSV")
            frame = pd.read_csv(io.BytesIO(archive.read(csv_names[0])), low_memory=False)

        frame.columns = [str(column).strip() for column in frame.columns]
        for required in ("case_id", "slide_id", "survival_months", "stage", "censorship"):
            if required not in frame.columns:
                raise RuntimeError(f"BRCA CSV 缺少必要字段：{required}")

        frame["case_id"] = frame["case_id"].astype(str).str.strip()
        frame["slide_id"] = frame["slide_id"].astype(str).str.strip()
        frame["survival_months"] = pd.to_numeric(frame["survival_months"], errors="coerce").fillna(0.0)
        frame["censorship"] = pd.to_numeric(frame["censorship"], errors="coerce").fillna(1).astype(int)

        self.slide_df = frame
        self.case_df = frame.drop_duplicates("case_id").reset_index(drop=True)
        self.omic_cols = [column for column in frame.columns if column not in META_COLS]

        for column in EXPR_COLS:
            series = pd.to_numeric(self.case_df.get(column), errors="coerce")
            mean = float(series.mean()) if column in self.case_df else 0.0
            std = float(series.std(ddof=0)) if column in self.case_df else 1.0
            if not math.isfinite(std) or std <= 1e-8:
                std = 1.0
            self.marker_stats[column] = (mean, std)

        self.case_by_id = {
            str(case_id): row
            for case_id, row in self.case_df.set_index("case_id").iterrows()
        }
        self.case_index = {case_id: index for index, case_id in enumerate(self.case_df["case_id"].tolist())}
        self.slides_by_case = {
            str(case_id): [str(item) for item in group["slide_id"].tolist()]
            for case_id, group in self.slide_df.groupby("case_id")
        }

    # ---------- 拟合 ----------
    def _zscore(self, values: pd.Series, column: str) -> pd.Series:
        mean, std = self.marker_stats.get(column, (0.0, 1.0))
        return (pd.to_numeric(values, errors="coerce").fillna(mean) - mean) / std

    def _fit(self) -> None:
        case_df = self.case_df
        feature = pd.DataFrame(index=case_df.index)
        feature["T"] = case_df["stage"].map(_t_ordinal).astype(float)
        for column in EXPR_COLS:
            feature[column] = self._zscore(case_df[column], column)
        for column in MUT_COLS:
            if column in case_df:
                feature[column] = pd.to_numeric(case_df[column], errors="coerce").fillna(0).clip(0, 1)
            else:
                feature[column] = 0.0

        self.feat = feature
        durations = np.clip(case_df["survival_months"].to_numpy(dtype=float), 0.01, None)
        events = (1 - case_df["censorship"].to_numpy(dtype=int)).astype(int)

        hazards: Optional[np.ndarray] = None
        if HAS_LIFELINES and len(feature) >= 20:
            try:
                model_frame = feature.copy()
                model_frame["_duration"] = durations
                model_frame["_event"] = events
                cph = CoxPHFitter(penalizer=0.1)
                cph.fit(model_frame, duration_col="_duration", event_col="_event")
                self.cph = cph
                self.c_index = float(cph.concordance_index_)
                self.hr = {name: float(np.exp(value)) for name, value in cph.params_.items()}
                hazards = cph.predict_partial_hazard(feature).to_numpy(dtype=float)
            except Exception as exc:  # pragma: no cover
                print(f"[Cohort] Cox 拟合失败，改用先验权重：{exc}")

        if hazards is None:
            hazards = np.array([self._fallback_lp(row) for _, row in feature.iterrows()], dtype=float)
        hazards = np.nan_to_num(hazards, nan=1.0, posinf=1e6, neginf=1e-6)
        self.case_ph = hazards

        order = np.argsort(np.argsort(hazards, kind="mergesort"), kind="mergesort")
        self.case_pct = (order + 0.5) / len(hazards) * 100.0
        self.case_group = np.clip((self.case_pct // 25).astype(int), 0, 3)

        for group in range(4):
            mask = self.case_group == group
            if mask.sum() == 0:
                mask = np.ones_like(self.case_group, dtype=bool)
            self.group_data[group] = (durations[mask], events[mask])

        self.engine_mode = "cox" if self.cph is not None else "heuristic"

    def _fallback_lp(self, row: pd.Series) -> float:
        """未安装 lifelines 时的先验风险函数（仅用于演示，明确非拟合结果）。"""
        return float(
            0.45 * (float(row.get("T", 2.0)) - 2.0)
            + 0.10 * float(row.get("ERBB2_rnaseq", 0.0))
            - 0.08 * float(row.get("ESR1_rnaseq", 0.0))
            - 0.05 * float(row.get("PGR_rnaseq", 0.0))
            + 0.35 * float(row.get("TP53_mut", 0.0))
            + 0.10 * float(row.get("PIK3CA_mut", 0.0))
        )

    def _hazard(self, t_stage: int, zs: Optional[Dict[str, float]], muts: Optional[Dict[str, float]]) -> float:
        zs = zs or {}
        muts = muts or {}
        if self.cph is not None:
            row = {column: 0.0 for column in self.feat.columns}
            row["T"] = float(t_stage)
            for column in EXPR_COLS:
                row[column] = float(zs.get(column, 0.0))
            for column in MUT_COLS:
                row[column] = float(muts.get(column, 0.0))
            frame = pd.DataFrame([row], columns=list(self.feat.columns))
            return float(self.cph.predict_partial_hazard(frame).iloc[0])
        return math.exp(
            _clamp(
                0.45 * (t_stage - 2.0)
                + 0.10 * float(zs.get("ERBB2_rnaseq", 0.0))
                - 0.08 * float(zs.get("ESR1_rnaseq", 0.0))
                - 0.05 * float(zs.get("PGR_rnaseq", 0.0))
                + 0.35 * float(muts.get("TP53_mut", 0.0))
                + 0.10 * float(muts.get("PIK3CA_mut", 0.0)),
                -5.0,
                5.0,
            )
        )

    def _percentile_of(self, hazard: float) -> float:
        if len(self.case_ph) == 0:
            return 50.0
        count = int(np.searchsorted(np.sort(self.case_ph), hazard, side="right"))
        return _clamp(count / len(self.case_ph) * 100.0, 0.0, 100.0)

    # ---------- CMAF 权重入口 ----------
    def _prepare_cmaf(self) -> None:
        """若 artifacts/cmaf 下有权重与预处理文件，则切换到 CMAF 推理。"""
        if not (CHECKPOINT_FILE.exists() and PREPROCESS_FILE.exists()):
            return
        try:
            import torch  # noqa: F401
            import sys

            if str(REPO_DIR) not in sys.path:
                sys.path.insert(0, str(REPO_DIR))
            from models.model_porpoise import CMAF  # type: ignore

            payload = json.loads(PREPROCESS_FILE.read_text(encoding="utf-8"))
            model = CMAF(
                omic_input_dim=int(payload.get("omic_input_dim", BRCA_TOTAL_OMIC_DIM)),
                path_input_dim=int(payload.get("path_input_dim", 1024)),
                fusion=payload.get("fusion", "bilinear"),
                n_classes=int(payload.get("n_classes", 4)),
                dropinput=float(payload.get("dropinput", 0.0)),
                use_mlp=bool(payload.get("use_mlp", False)),
            )
            try:
                state = torch.load(str(CHECKPOINT_FILE), map_location="cpu", weights_only=True)
            except Exception:
                state = torch.load(str(CHECKPOINT_FILE), map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            state = {str(key).replace("module.", "", 1): value for key, value in state.items()}
            model.load_state_dict(state, strict=True)
            model.eval()
            self.cmaf_model = model
            self.cmaf_preprocess = payload
            self.cmaf_ready = True
            self.engine_mode = "cmaf"
            print("[Cohort] 已加载 CMAF 权重，推理引擎切换为 cmaf")
        except Exception as exc:  # pragma: no cover
            print(f"[Cohort] CMAF 权重加载失败，继续使用统计模型：{exc}")
            self.cmaf_ready = False

    def _cmaf_survival(self, case_id: str, times: List[float]) -> Tuple[float, List[float]]:
        if not self.cmaf_ready or self.cmaf_model is None:
            raise RuntimeError("CMAF 未就绪")
        import torch

        cached = self._pt_cache.get(case_id, {}).get("cmaf")
        if cached is not None:
            percent, curve_x, curve_y = cached
            return percent, [float(np.interp(t, curve_x, curve_y)) for t in times]

        row = self.case_by_id[case_id]
        columns = self.cmaf_preprocess.get("omic_columns") or self.omic_cols
        mean = np.asarray(self.cmaf_preprocess.get("omic_mean"), dtype=np.float32)
        scale = np.asarray(self.cmaf_preprocess.get("omic_scale"), dtype=np.float32)
        if mean.size != len(columns) or scale.size != len(columns):
            raise RuntimeError("preprocess.json 的 omic_mean/omic_scale 维度与 omic_columns 不一致")

        raw = pd.to_numeric(row[columns], errors="coerce").to_numpy(dtype=np.float32)
        raw = np.nan_to_num(raw, nan=0.0)
        omic = (raw - mean) / np.where(np.abs(scale) < 1e-8, 1.0, scale)

        _, pt_path = self.pt_path(case_id)
        if pt_path is None or not pt_path.exists():
            raise RuntimeError("缺少病理特征 .pt 文件")
        path_feature = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        if path_feature.ndim != 2:
            raise RuntimeError(f".pt 特征维度异常：{tuple(path_feature.shape)}")

        with torch.no_grad():
            output = self.cmaf_model(
                alpha=1.0,
                x_path=path_feature.float(),
                x_omic=torch.from_numpy(omic).view(1, 1, -1),
            )
        logits = output[0] if isinstance(output, tuple) else output
        hazards = torch.sigmoid(logits).view(-1).cpu().numpy()
        survival = np.cumprod(1.0 - hazards)
        raw_risk = float(-survival.sum())

        risk_min = float(self.cmaf_preprocess.get("risk_min", -3.0))
        risk_max = float(self.cmaf_preprocess.get("risk_max", -0.5))
        percent = _clamp((raw_risk - risk_min) / max(risk_max - risk_min, 1e-6) * 100.0, 0.0, 100.0)

        bin_times = self.cmaf_preprocess.get("bin_times_months") or [6, 12, 24, 60]
        curve_x = np.asarray([0.0] + [float(value) for value in bin_times], dtype=float)
        curve_y = np.asarray([1.0] + [float(value) for value in survival], dtype=float)
        order = np.argsort(curve_x)
        curve_x, curve_y = curve_x[order], curve_y[order]
        self._pt_cache.setdefault(case_id, {})["cmaf"] = (percent, curve_x, curve_y)
        return percent, [float(np.interp(t, curve_x, curve_y)) for t in times]

    # ---------- 基础工具 ----------
    def _km(self, group: int, times: List[float]) -> List[Tuple[float, float]]:
        key = (int(group), tuple(float(item) for item in times))
        if key not in self._km_cache:
            durations, events = self.group_data[int(group)]
            self._km_cache[key] = kaplan_meier(durations, events, times)
        return self._km_cache[key]

    def _confidence(self, group: int) -> float:
        survival_at_60, variance = self._km(group, [60])[0]
        standard_error = math.sqrt(max(variance, 0.0)) * max(survival_at_60, 0.0)
        width = 2.0 * 1.96 * standard_error
        return round(_clamp(100.0 - width * 100.0, 55.0, 95.0), 1)

    def pt_path(self, case_id: str) -> Tuple[Optional[str], Optional[Path]]:
        if case_id in self._pt_cache and "path" in self._pt_cache[case_id]:
            cached = self._pt_cache[case_id]
            return cached.get("slide"), cached.get("path")
        slide_id: Optional[str] = None
        pt_path: Optional[Path] = None
        for candidate in self.slides_by_case.get(case_id, []):
            stem = candidate[:-4] if candidate.lower().endswith(".svs") else candidate
            path = PT_DIR / f"{stem}.pt"
            if path.exists():
                slide_id, pt_path = candidate, path
                break
        if pt_path is None and self.slides_by_case.get(case_id):
            slide_id = self.slides_by_case[case_id][0]
        self._pt_cache.setdefault(case_id, {})["slide"] = slide_id
        self._pt_cache.setdefault(case_id, {})["path"] = pt_path
        return slide_id, pt_path

    def pt_shape(self, case_id: str, use_torch: bool = False) -> Tuple[Optional[Tuple[int, ...]], Optional[str], Optional[Path]]:
        _, path = self.pt_path(case_id)
        if path is None or not path.exists():
            return None, None, None
        cache_key = f"shape_torch_{use_torch}"
        cached = self._pt_cache.setdefault(case_id, {}).get(cache_key)
        if cached is None:
            cached = read_pt_shape(path, use_torch=use_torch)
            self._pt_cache[case_id][cache_key] = cached
        return cached[0], cached[1], path

    def _pick_default_ids(self) -> List[str]:
        values: List[str] = []
        try:
            frame = pd.read_csv(SPLIT_FILE)
            if "val" in frame.columns:
                values = [
                    str(item).strip()
                    for item in frame["val"].dropna().tolist()
                    if str(item).strip()
                ]
        except Exception:
            values = []

        chosen: List[str] = []
        for case_id in values:
            if case_id in self.case_index and case_id not in chosen:
                chosen.append(case_id)
            if len(chosen) >= 30:
                break
        if len(chosen) < 30:
            for case_id in self.case_df["case_id"].tolist():
                if case_id not in chosen:
                    chosen.append(case_id)
                if len(chosen) >= 30:
                    break
        return chosen[:30]

    # ---------- 组学/分型 ----------
    def case_markers(self, case_id: str) -> Dict[str, Any]:
        row = self.case_by_id[case_id]
        markers: Dict[str, Any] = {"zs": {}, "muts": {}}
        for column in EXPR_COLS:
            series = pd.Series([row[column]])
            markers["zs"][column] = float(self._zscore(series, column).iloc[0]) if column in row else 0.0
        for column in MUT_COLS:
            markers["muts"][column] = int(_num(row.get(column, 0), 0))
        markers["ERBB2_cnv"] = _num(row.get("ERBB2_cnv", 0), 0)
        markers["ERBB2_methy"] = _num(row.get("ERBB2_methy", 0), 0)
        return markers

    @staticmethod
    def subtype_from_markers(zs: Dict[str, float], muts: Dict[str, float], her2_cnv: float = 0.0) -> Tuple[str, bool, bool, bool]:
        er_positive = float(zs.get("ESR1_rnaseq", 0.0)) > 0.0
        pr_positive = float(zs.get("PGR_rnaseq", 0.0)) > 0.0
        her2_positive = float(zs.get("ERBB2_rnaseq", 0.0)) > 1.0 or float(her2_cnv) >= 2.0
        tp53 = int(muts.get("TP53_mut", 0)) == 1
        if her2_positive:
            subtype = "HER2 富集型"
        elif er_positive or pr_positive:
            subtype = "Luminal B 型" if (tp53 or float(zs.get("ERBB2_rnaseq", 0.0)) > 0.5) else "Luminal A 型"
        else:
            subtype = "三阴性/基底样型"
        return subtype, er_positive, pr_positive, her2_positive

    def _driver(self, t_stage: int, zs: Optional[Dict[str, float]], muts: Optional[Dict[str, float]], stage: str) -> str:
        if zs is None:
            return "临床分期（无组学数据）"
        full = max(self._hazard(t_stage, zs, muts), 1e-9)
        stage_only = max(self._hazard(t_stage, {column: 0.0 for column in EXPR_COLS}, {column: 0.0 for column in MUT_COLS}), 1e-9)
        omic_only = max(self._hazard(2, zs, muts), 1e-9)
        stage_effect = abs(math.log(full) - math.log(stage_only))
        omic_effect = abs(math.log(full) - math.log(omic_only))
        if stage_effect >= omic_effect * 1.15:
            return f"临床分期（{stage}）"
        if omic_effect >= stage_effect * 1.15:
            return "多组学分子特征"
        return "分期与分子特征共同驱动"

    # ---------- 组装前端结构 ----------
    def compose(
        self,
        *,
        risk_percentile: float,
        group: int,
        stage: str,
        zs: Optional[Dict[str, float]],
        muts: Optional[Dict[str, int]],
        subtype: str,
        has_omics: bool,
        survival5: Optional[List[float]] = None,
        survival9: Optional[List[float]] = None,
        duration: Optional[float] = None,
        censored: Optional[int] = None,
    ) -> Dict[str, Any]:
        group = int(_clamp(group, 0, 3))
        if survival5 is None:
            survival5 = [item[0] for item in self._km(group, TIMES5)]
        if survival9 is None:
            survival9 = [item[0] for item in self._km(group, KM_MONTHS)]

        risk_score = round(float(risk_percentile), 1)
        level = _risk_level(risk_score)
        driver = self._driver(_t_ordinal(stage), zs, muts, stage)
        confidence = self._confidence(group)
        delta = round(risk_score - 50.0, 1)

        def _level_of(percent: float) -> str:
            return "high" if percent >= 66 else ("mid" if percent >= 33 else "low")

        z_text = ""
        er_text = pr_text = her2_text = "未检测"
        if has_omics and zs is not None:
            z_text = (
                f"ESR1 表达 z={zs.get('ESR1_rnaseq', 0.0):+.2f}，"
                f"PGR z={zs.get('PGR_rnaseq', 0.0):+.2f}，"
                f"ERBB2 z={zs.get('ERBB2_rnaseq', 0.0):+.2f}"
            )
            er_text = f"{'阳性' if zs.get('ESR1_rnaseq', 0.0) > 0 else '阴性'}（ESR1 z={zs.get('ESR1_rnaseq', 0.0):+.2f}）"
            pr_text = f"{'阳性' if zs.get('PGR_rnaseq', 0.0) > 0 else '阴性'}（PGR z={zs.get('PGR_rnaseq', 0.0):+.2f}）"
            her2_text = f"{'阳性' if zs.get('ERBB2_rnaseq', 0.0) > 1.0 else '阴性'}（ERBB2 z={zs.get('ERBB2_rnaseq', 0.0):+.2f}）"

        five_year = survival5[-1]
        group_size = int(np.sum(self.case_group == group))
        stage_detail = (
            f"TCGA-BRCA 提供的是 T 分期（{stage}），未提供 N/M，无法还原完整 AJCC 分期。"
            f"当前风险组 5 年 KM 生存率约 {five_year * 100:.1f}%（组内 n={group_size}）。"
        )
        subtype_detail = (
            f"{z_text}；按表达代理判定为 {subtype}（非 IHC/FISH 检测）。"
            if has_omics
            else "未上传多组学特征，暂无法给出 ER/PR/HER2 表达代理分型。"
        )
        if has_omics and muts is not None:
            tp53 = int(muts.get("TP53_mut", 0))
            pik3ca = int(muts.get("PIK3CA_mut", 0))
            tp53_hr = self.hr.get("TP53_mut")
            pik3ca_hr = self.hr.get("PIK3CA_mut")
            hr_text = ""
            if tp53_hr is not None and pik3ca_hr is not None:
                hr_text = f"队列 Cox 风险比：TP53 突变 HR≈{tp53_hr:.2f}，PIK3CA 突变 HR≈{pik3ca_hr:.2f}。"
            mutation_detail = (
                f"TP53={'突变' if tp53 else '野生型'}，PIK3CA={'突变' if pik3ca else '野生型'}。{hr_text}"
            )
        else:
            mutation_detail = "未上传多组学特征，无法评估 TP53/PIK3CA 突变状态。"

        findings = [
            {
                "tag": "临床分期",
                "title": f"{stage} 期（T 分期）",
                "detail": stage_detail,
                "level": _level_of(risk_score),
            },
            {
                "tag": "多组学信号",
                "title": subtype,
                "detail": subtype_detail,
                "level": _level_of(risk_score) if has_omics else "low",
            },
            {
                "tag": "基因突变",
                "title": "TP53 / PIK3CA 状态",
                "detail": mutation_detail,
                "level": "high" if (has_omics and muts and muts.get("TP53_mut", 0)) else "mid",
            },
        ]

        current_result = {
            "riskScore": risk_score,
            "riskLevel": level,
            "confidence": f"{confidence:.1f}%",
            "primaryDriver": driver,
            "stageLabels": ["6个月", "1年", "2年", "3年", "5年"],
            "recurrenceRisk": [round((1.0 - value) * 100.0, 1) for value in survival5],
            "progressionRisk": [round((1.0 - value) * 0.85 * 100.0, 1) for value in survival5],
            "findings": findings,
        }
        prognosis = {
            "surv1y": f"{survival5[1] * 100:.1f}%",
            "surv3y": f"{survival5[3] * 100:.1f}%",
            "surv5y": f"{survival5[4] * 100:.1f}%",
            "riskDelta": f"较队列中位风险 {delta:+.1f} 分",
            "kmMonths": list(KM_MONTHS),
            "kmCurrent": [round(value * 100.0, 1) for value in survival9],
            "kmOptimized": [round((value ** 0.8) * 100.0, 1) for value in survival9],
        }

        if duration is None:
            trajectory = "TCGA-BRCA 未提供多次随访时间点，纵向趋势以本次基线为准。"
        else:
            state = "删失" if censored else "观察到事件"
            trajectory = (
                f"该病例为 TCGA-BRCA 单时间点记录：随访 {duration:.1f} 个月，{state}。"
                "原始数据未提供多次复查，纵向趋势以本次基线为准。"
            )

        markers = [
            {"name": "CMAF 综合风险评分", "baseline": f"{risk_score:.1f} 分", "prev": "—", "current": f"{risk_score:.1f} 分", "trend": "基线"},
            {
                "name": "ESR1 表达（z）",
                "baseline": f"{zs.get('ESR1_rnaseq', 0.0):+.2f}" if has_omics and zs else "未检测",
                "prev": "—",
                "current": f"{zs.get('ESR1_rnaseq', 0.0):+.2f}" if has_omics and zs else "未检测",
                "trend": "表达代理",
            },
            {
                "name": "PGR 表达（z）",
                "baseline": f"{zs.get('PGR_rnaseq', 0.0):+.2f}" if has_omics and zs else "未检测",
                "prev": "—",
                "current": f"{zs.get('PGR_rnaseq', 0.0):+.2f}" if has_omics and zs else "未检测",
                "trend": "表达代理",
            },
            {
                "name": "ERBB2 表达（z）",
                "baseline": f"{zs.get('ERBB2_rnaseq', 0.0):+.2f}" if has_omics and zs else "未检测",
                "prev": "—",
                "current": f"{zs.get('ERBB2_rnaseq', 0.0):+.2f}" if has_omics and zs else "未检测",
                "trend": "表达代理",
            },
            {
                "name": "TP53 突变",
                "baseline": ("突变" if muts and muts.get("TP53_mut") else "野生型") if has_omics else "未检测",
                "prev": "—",
                "current": ("突变" if muts and muts.get("TP53_mut") else "野生型") if has_omics else "未检测",
                "trend": "真实组学",
            },
        ]

        longitudinal = {
            "labels": ["本次基线"],
            "riskTrend": [risk_score],
            "ceaTrend": [],
            "summary": (
                f"{trajectory} 当前风险百分位 {risk_score:.1f}%，主要驱动：{driver}。"
                f"分型：{subtype}；报告字段：ER {er_text}，PR {pr_text}，HER2 {her2_text}。"
            ),
            "markers": markers,
        }

        return {
            "currentResult": current_result,
            "prognosis": prognosis,
            "longitudinal": longitudinal,
            "riskPercentile": risk_score,
            "group": group,
            "subtype": subtype,
            "driver": driver,
        }

    # ---------- 治疗方案（规则生成，明确演示） ----------
    @staticmethod
    def build_plans(subtype: str, stage: str, risk_percentile: float) -> List[Dict[str, Any]]:
        t_stage = _t_ordinal(stage)
        her2 = "HER2" in subtype
        tnbc = "三阴性" in subtype
        luminal = "Luminal" in subtype

        if her2:
            a_name = "方案 A：TCbHP 双靶联合化疗（演示）"
            a_exp = "以曲妥珠单抗 + 帕妥珠单抗联合紫杉/卡铂争取更高病理缓解概率；真实获益需前瞻性研究验证。"
            a_ind = "HER2 表达代理阳性、T 分期较高或综合风险偏高的患者。"
            a_adv = "骨髓抑制、腹泻及心脏毒性风险；需定期监测 LVEF。"
        elif tnbc:
            a_name = "方案 A：含铂化疗联合免疫检查点抑制剂（演示）"
            a_exp = "以铂类为基础联合免疫治疗提高缓解概率；获益幅度需结合 PD-L1 状态与临床研究判断。"
            a_ind = "三阴性/基底样表达代理、风险分层偏高的患者。"
            a_adv = "免疫相关不良反应、骨髓抑制与消化道毒性；需监测甲状腺功能与肝肾功能。"
        elif "未分型" in subtype:
            a_name = "方案 A：多学科评估后制定个体化方案（演示）"
            a_exp = "在补齐 ER/PR/HER2 与多组学检测后，由多学科团队制定个体化治疗路径。"
            a_ind = "尚未完成分子分型或组学数据缺失的新建档案。"
            a_adv = "在分型缺失时进行经验性治疗可能带来过度或不足治疗风险。"
        else:
            a_name = "方案 A：内分泌治疗联合 CDK4/6 抑制剂（演示）"
            a_exp = "以内分泌治疗为基础联合 CDK4/6 抑制剂延缓进展；绝经状态与脏器功能需个体化评估。"
            a_ind = "Luminal 型表达代理、激素受体阳性且无内脏危象的患者。"
            a_adv = "中性粒细胞减少、疲乏、肝功能异常及静脉血栓风险。"
        b_name = "方案 B：减毒联合/单药方案（演示）"
        b_exp = "在保留部分疗效的前提下降低化疗或联合用药强度，优先保证耐受性。"
        b_ind = "高龄、合并症较多或对强化治疗耐受性有限的患者。"
        b_adv = "理论疗效可能低于强化方案，需更密切的影像与标志物复查。"
        c_name = "方案 C：局部治疗或密切随访（演示）"
        c_exp = "以手术/局部治疗或定期复查为主，避免系统性强化治疗带来的毒副反应。"
        c_ind = "病灶局限、进展缓慢或暂不愿接受系统强化治疗的患者。"
        c_adv = "若为高风险克隆，延迟系统治疗可能增加进展概率。"

        base_benefit = int(round(90.0 - 0.25 * risk_percentile + (5 if (her2 or luminal) else 0)))
        benefit_a = int(_clamp(base_benefit, 48, 95))
        risk_a = int(_clamp(22.0 + 0.35 * risk_percentile, 8, 72))
        benefit_b = int(_clamp(benefit_a - 7, 42, 90))
        risk_b = int(_clamp(risk_a - 5, 6, 70))
        benefit_c = int(_clamp(benefit_a - 16, 35, 85))
        risk_c = int(_clamp(risk_a + 6, 10, 78))

        recurrence = int(_clamp(10 + 0.50 * risk_percentile + 4 * t_stage, 5, 68))
        toxicity = int(_clamp(15 + 0.25 * risk_percentile + 3 * t_stage, 5, 68))
        resistance = int(_clamp(18 + 0.22 * risk_percentile, 5, 68))
        burden = int(_clamp(14 + 0.20 * risk_percentile, 5, 68))

        def metrics(values: List[int]) -> List[int]:
            return [int(_clamp(value, 5, 68)) for value in values]

        evidence = "演示方案（非临床建议）：依据 TCGA-BRCA T 分期与表达代理规则生成，未经临床验证。"
        return [
            {
                "id": "plan_a",
                "name": a_name,
                "badge": "规则推荐（演示）",
                "benefitScore": benefit_a,
                "riskScore": risk_a,
                "riskLabel": _plan_risk_label(risk_a),
                "expectedBenefit": a_exp,
                "indication": a_ind,
                "adverseRisk": a_adv,
                "evidence": evidence,
                "metrics": metrics([recurrence, toxicity, resistance, burden]),
            },
            {
                "id": "plan_b",
                "name": b_name,
                "badge": "减毒备选（演示）",
                "benefitScore": benefit_b,
                "riskScore": risk_b,
                "riskLabel": _plan_risk_label(risk_b),
                "expectedBenefit": b_exp,
                "indication": b_ind,
                "adverseRisk": b_adv,
                "evidence": evidence,
                "metrics": metrics([recurrence + 8, toxicity - 8, resistance + 5, burden - 4]),
            },
            {
                "id": "plan_c",
                "name": c_name,
                "badge": "保守/局部（演示）",
                "benefitScore": benefit_c,
                "riskScore": risk_c,
                "riskLabel": _plan_risk_label(risk_c),
                "expectedBenefit": c_exp,
                "indication": c_ind,
                "adverseRisk": c_adv,
                "evidence": evidence,
                "metrics": metrics([recurrence + 14, toxicity - 12, resistance + 10, burden - 8]),
            },
        ]

    # ---------- 单病例记录 ----------
    def analyze_case(self, case_id: str) -> Dict[str, Any]:
        if case_id not in self.case_index:
            raise KeyError(case_id)
        index = self.case_index[case_id]
        row = self.case_by_id[case_id]
        stage = str(row.get("stage", "T2"))
        markers = self.case_markers(case_id)
        zs = markers["zs"]
        muts = markers["muts"]
        subtype, _, _, _ = self.subtype_from_markers(
            zs,
            muts,
            her2_cnv=markers.get("ERBB2_cnv", 0),
        )

        if self.cmaf_ready:
            try:
                percent, survival5 = self._cmaf_survival(case_id, TIMES5)
                _, survival9 = self._cmaf_survival(case_id, KM_MONTHS)
                group = int(_clamp(percent // 25, 0, 3))
                return self.compose(
                    risk_percentile=percent,
                    group=group,
                    stage=stage,
                    zs=zs,
                    muts=muts,
                    subtype=subtype,
                    has_omics=True,
                    survival5=survival5,
                    survival9=survival9,
                    duration=float(row.get("survival_months", 0.0)),
                    censored=int(row.get("censorship", 1)),
                )
            except Exception as exc:  # pragma: no cover
                print(f"[Cohort] CMAF 推理失败，回退统计模型：{exc}")

        percent = float(self.case_pct[index])
        group = int(self.case_group[index])
        return self.compose(
            risk_percentile=percent,
            group=group,
            stage=stage,
            zs=zs,
            muts=muts,
            subtype=subtype,
            has_omics=True,
            duration=float(row.get("survival_months", 0.0)),
            censored=int(row.get("censorship", 1)),
        )

    def analyze_stage(self, stage: str) -> Dict[str, Any]:
        t_stage = _t_ordinal(stage)
        hazard = self._hazard(t_stage, {column: 0.0 for column in EXPR_COLS}, {column: 0.0 for column in MUT_COLS})
        percent = self._percentile_of(hazard)
        group = int(_clamp(percent // 25, 0, 3))
        return self.compose(
            risk_percentile=percent,
            group=group,
            stage=stage,
            zs=None,
            muts=None,
            subtype="未分型（无组学数据）",
            has_omics=False,
        )

    def _uploads(self, case_id: str, row: pd.Series) -> Dict[str, Any]:
        slide_id, pt_path = self.pt_path(case_id)
        token = hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:10].upper()
        if pt_path is not None and pt_path.exists():
            shape, dtype, _ = self.pt_shape(case_id)
            size_kb = pt_path.stat().st_size / 1024.0
            pathology = {
                "name": f"WSI_{token}.svs",
                "size": f"{size_kb:.1f} KB",
                "status": "已载入",
                "note": (
                    f"TCGA-BRCA 数字化切片特征包；张量 {shape}，dtype={dtype}，文件 {size_kb:.1f} KB。"
                    "仓库内为模拟 8×1024 特征，非真实 WSI 像素。"
                ),
            }
        else:
            pathology = {
                "name": "未找到特征文件",
                "size": "—",
                "status": "缺失",
                "note": "该病例在 data/tcga_brca_20x_features/pt_files/ 下没有匹配的 .pt 特征。",
            }

        missing = int(row[self.omic_cols].isna().sum()) if self.omic_cols else 0
        omics = {
            "name": f"RNAseq_Mut_Methy_CNV_{token}.tsv",
            "size": f"{len(self.omic_cols):,} 维",
            "status": "已载入",
            "note": (
                f"RNAseq {BRCA_DIMS['rnaseq']} / Mut {BRCA_DIMS['mut']} / "
                f"Methy {BRCA_DIMS['methy']} / CNV {BRCA_DIMS['cnv']}，共 {len(self.omic_cols):,} 维；"
                f"缺失值 {missing} 个。来源：datasets_csv_mutsig/tcga_brca_all_clean.zip。"
            ),
        }
        duration = _num(row.get("survival_months", 0))
        censored = int(_num(row.get("censorship", 1)))
        clinical = {
            "name": f"EMR_{token}.json",
            "size": "—",
            "status": "已载入",
            "note": (
                f"T 分期 {row.get('stage', '未知')}；随访 {duration:.1f} 个月；"
                f"{'删失' if censored else '观察到事件'}。TCGA 未提供 N/M、治疗与既往史。"
            ),
        }
        return {"pathology": pathology, "omics": omics, "clinical": clinical}

    def build_record(self, case_id: str) -> Dict[str, Any]:
        row = self.case_by_id[case_id]
        analysis = self.analyze_case(case_id)
        age = 35 + int(hashlib.sha256(("age:" + case_id).encode("utf-8")).hexdigest()[0:4], 16) % 46
        name = self.names.get(case_id)
        subtype = analysis["subtype"]
        stage = str(row.get("stage", "T2"))
        markers = self.case_markers(case_id)
        zs = markers["zs"]
        er_positive = zs.get("ESR1_rnaseq", 0.0) > 0
        pr_positive = zs.get("PGR_rnaseq", 0.0) > 0
        her2_positive = zs.get("ERBB2_rnaseq", 0.0) > 1.0 or markers.get("ERBB2_cnv", 0) >= 2
        hormone_text = (
            f"ER {'阳性' if er_positive else '阴性'}（ESR1 z={zs.get('ESR1_rnaseq', 0.0):+.2f}）/ "
            f"PR {'阳性' if pr_positive else '阴性'}（PGR z={zs.get('PGR_rnaseq', 0.0):+.2f}）/ "
            f"HER2 {'阳性' if her2_positive else '阴性'}（ERBB2 z={zs.get('ERBB2_rnaseq', 0.0):+.2f}）"
        )
        plans = self.build_plans(subtype, stage, analysis["riskPercentile"])
        plan_a = plans[0]["name"].split("：", 1)[-1]

        return {
            "uid": case_id,
            "name": name,
            "gender": "女",
            "age": age,
            "idCard": fake_id_card(case_id, age),
            "phone": fake_phone(case_id),
            "visitType": "初诊患者",
            "doctor": "陈明远",
            "shortDiag": f"浸润性乳腺癌 {stage} 期（{subtype}）",
            "diagnosis": f"浸润性乳腺癌 {stage} 期（AJCC N/M 未提供），{hormone_text}（表达代理，非 IHC/FISH）。",
            "medicalHistory": (
                "初诊建档。TCGA 公开数据未提供既往史、手术及用药记录；"
                "姓名、年龄、联系方式为演示补全，不代表真实患者身份。"
            ),
            "lastSyncTime": _now_str(),
            "completedSteps": [],
            "uploads": self._uploads(case_id, row),
            "currentResult": analysis["currentResult"],
            "history": [],
            "longitudinal": analysis["longitudinal"],
            "prognosis": analysis["prognosis"],
            "plans": plans,
            "selectedPlanId": "plan_a",
            "decision": {"customAdjustment": "", "doctorNote": "", "signed": False, "signedTime": ""},
            "followup": {
                "needFollowup": None,
                "actualPlan": plan_a,
                "response": "",
                "recordNote": "",
                "nextDate": "",
                "checkItems": [],
                "reminder": "",
                "saved": False,
            },
        }

    def build_all_records(self) -> Dict[str, Dict[str, Any]]:
        records: Dict[str, Dict[str, Any]] = {}
        for case_id in sorted(self.case_index.keys()):
            try:
                records[case_id] = self.build_record(case_id)
            except Exception as exc:  # pragma: no cover
                print(f"[Cohort] 跳过病例 {case_id}：{exc}")
        return records


# =============================================================================
# 本地持久化（建档 / 随访 / 分析快照）
# =============================================================================
def _load_db() -> Dict[str, Any]:
    if LOCAL_DB.exists():
        try:
            payload = json.loads(LOCAL_DB.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("patients"), dict):
                return payload
        except Exception:
            pass
    return {"patients": {}}


def _save_db(db: Dict[str, Any]) -> None:
    temp = LOCAL_DB.with_suffix(".tmp")
    temp.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, LOCAL_DB)


DB: Dict[str, Any] = _load_db()
COHORT = Cohort()
BASE_RECORDS = COHORT.build_all_records()


def get_record(uid: str) -> Dict[str, Any]:
    saved = DB.get("patients", {}).get(uid)
    if saved:
        return copy.deepcopy(saved)
    base = BASE_RECORDS.get(uid)
    if not base:
        raise HTTPException(status_code=404, detail=f"未找到患者：{uid}")
    return copy.deepcopy(base)


def upsert_record(record: Dict[str, Any]) -> None:
    with _LOCK:
        DB.setdefault("patients", {})[str(record["uid"])] = record
        _save_db(DB)


def _all_uids() -> List[str]:
    uids = list(BASE_RECORDS.keys())
    uids.extend([uid for uid in DB.get("patients", {}) if uid not in BASE_RECORDS])
    return uids


def _search_record(record: Dict[str, Any], keyword: str) -> bool:
    haystack = " ".join(
        [
            str(record.get("uid", "")),
            str(record.get("name", "")),
            str(record.get("gender", "")),
            str(record.get("age", "")),
            str(record.get("idCard", "")),
            str(record.get("phone", "")),
            str(record.get("shortDiag", "")),
            str(record.get("diagnosis", "")),
            str(record.get("medicalHistory", "")),
            str(record.get("visitType", "")),
            str(record.get("uploads", {}).get("clinical", {}).get("note", "")),
        ]
    ).lower()
    return keyword in haystack


# =============================================================================
# FastAPI
# =============================================================================
app = FastAPI(title="CMAF Workbench Backend", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


class AnalyzeIn(BaseModel):
    uid: str


class QcIn(BaseModel):
    uid: str


class CreatePatientIn(BaseModel):
    name: str
    gender: str = "女"
    age: int = 50
    idCard: str = ""
    phone: str = ""
    diagnosis: str
    medicalHistory: str = ""
    stage: Optional[str] = None


class FollowupIn(BaseModel):
    decision: Optional[Dict[str, Any]] = None
    followup: Optional[Dict[str, Any]] = None
    selectedPlanId: Optional[str] = None


@app.get("/")
def index() -> FileResponse:
    if not HTML_FILE.exists():
        raise HTTPException(status_code=404, detail="cmaf_workbench.html 不存在")
    return FileResponse(str(HTML_FILE), media_type="text/html")


@app.get("/cmaf_workbench.html")
def index_alias() -> FileResponse:
    return index()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "engine": COHORT.engine_mode,
        "cohortSize": len(BASE_RECORDS),
        "defaultSize": len(COHORT.default_ids),
        "html": str(HTML_FILE),
    }


@app.get("/api/engine")
def engine_info() -> Dict[str, Any]:
    return {
        "engine": COHORT.engine_mode,
        "cohortSize": len(BASE_RECORDS),
        "coxAvailable": COHORT.cph is not None,
        "cIndex": COHORT.c_index,
        "cmafArtifacts": {
            "checkpoint": str(CHECKPOINT_FILE),
            "preprocess": str(PREPROCESS_FILE),
            "checkpointExists": CHECKPOINT_FILE.exists(),
            "preprocessExists": PREPROCESS_FILE.exists(),
        },
        "note": (
            "当前无训练权重时使用真实 BRCA 生存数据的 Cox 模型；"
            "把 model.pt 与 preprocess.json 放入 artifacts/cmaf/ 后重启即自动切换为 CMAF。"
        ),
    }


@app.get("/api/patients")
def list_patients(
    q: str = Query("", description="姓名/证件/电话/诊断/分期/T 编号检索"),
    limit: Optional[int] = Query(None, ge=1, le=533),
) -> Dict[str, Any]:
    keyword = q.strip().lower()
    if keyword:
        matched = [uid for uid in _all_uids() if _search_record(get_record(uid), keyword)]
        if limit:
            matched = matched[:limit]
        records = [get_record(uid) for uid in matched]
        return {
            "count": len(records),
            "total": len(_all_uids()),
            "default": False,
            "query": q,
            "patients": records,
        }

    uids = [uid for uid in COHORT.default_ids if uid in BASE_RECORDS or uid in DB.get("patients", {})]
    if limit:
        uids = uids[:limit]
    records = [get_record(uid) for uid in uids]
    return {
        "count": len(records),
        "total": len(_all_uids()),
        "default": True,
        "query": "",
        "patients": records,
    }


@app.get("/api/patients/{uid}")
def get_patient(uid: str) -> Dict[str, Any]:
    return get_record(uid)


@app.post("/api/analyze")
def analyze(payload: AnalyzeIn) -> Dict[str, Any]:
    record = get_record(payload.uid)
    if payload.uid in COHORT.case_index:
        analysis = COHORT.analyze_case(payload.uid)
    else:
        stage = _parse_stage(f"{record.get('shortDiag', '')} {record.get('diagnosis', '')}")
        analysis = COHORT.analyze_stage(stage)

    record["currentResult"] = analysis["currentResult"]
    record["prognosis"] = analysis["prognosis"]
    record["longitudinal"] = analysis["longitudinal"]
    record["lastSyncTime"] = _now_str()
    if payload.uid in DB.get("patients", {}):
        upsert_record(record)

    return {
        "uid": payload.uid,
        "engine": COHORT.engine_mode,
        "currentResult": analysis["currentResult"],
        "prognosis": analysis["prognosis"],
        "longitudinal": analysis["longitudinal"],
    }


@app.post("/api/qc")
def quality_check(payload: QcIn) -> Dict[str, Any]:
    record = get_record(payload.uid)
    case_id = payload.uid
    items: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}

    shape, dtype, pt_path = COHORT.pt_shape(case_id, use_torch=True) if case_id in COHORT.case_index else (None, None, None)
    if shape is not None:
        passed = len(shape) == 2 and shape[-1] == 1024
        items.append(
            {
                "title": "病理图像处理",
                "desc": "全切片 WSI 色彩归一化、组织区域分割与伪影剔除",
                "progress": 100 if passed else 45,
                "status": "通过" if passed else "维度异常",
                "detail": f"特征张量 {shape}，dtype={dtype}",
            }
        )
        details["pathology"] = {"shape": shape, "dtype": dtype, "path": str(pt_path)}
    else:
        items.append(
            {
                "title": "病理图像处理",
                "desc": "全切片 WSI 色彩归一化、组织区域分割与伪影剔除",
                "progress": 0,
                "status": "未找到 .pt",
                "detail": "该患者没有匹配的病理特征文件",
            }
        )
        details["pathology"] = {"shape": None}

    if case_id in COHORT.case_index:
        row = COHORT.case_by_id[case_id]
        missing = int(row[COHORT.omic_cols].isna().sum())
        present = len(COHORT.omic_cols) - missing
        progress = int(round(present / max(len(COHORT.omic_cols), 1) * 100))
        passed = len(COHORT.omic_cols) == BRCA_TOTAL_OMIC_DIM and missing == 0
        items.append(
            {
                "title": "多组学数据清洗",
                "desc": "基因表达标准化、变异质控过滤与批次效应校正",
                "progress": 100 if passed else progress,
                "status": "通过" if passed else "维度/缺失异常",
                "detail": f"组学 {len(COHORT.omic_cols):,} 维（期望 {BRCA_TOTAL_OMIC_DIM:,}），缺失 {missing}",
            }
        )
        details["omics"] = {
            "columns": len(COHORT.omic_cols),
            "expected": BRCA_TOTAL_OMIC_DIM,
            "missing": missing,
            "modalities": BRCA_DIMS,
        }
    else:
        items.append(
            {
                "title": "多组学数据清洗",
                "desc": "基因表达标准化、变异质控过滤与批次效应校正",
                "progress": 0,
                "status": "无 TCGA 组学",
                "detail": "新建演示档案未关联 TCGA 组学行",
            }
        )
        details["omics"] = {"columns": 0, "expected": BRCA_TOTAL_OMIC_DIM, "missing": 0}

    if case_id in COHORT.case_index:
        slide_id, matched_path = COHORT.pt_path(case_id)
        matched = matched_path is not None and matched_path.exists()
        items.append(
            {
                "title": "跨模态身份匹配",
                "desc": "病理、多组学与电子病历时间轴及样本一致性核验",
                "progress": 100 if matched else 0,
                "status": "通过" if matched else "未匹配",
                "detail": f"slide_id ↔ .pt：{'已匹配' if matched else '缺失'}",
            }
        )
        details["identity"] = {"slideFound": slide_id is not None, "ptMatched": matched}
        row = COHORT.case_by_id[case_id]
        fields = {
            "stage": row.get("stage"),
            "survival_months": float(row.get("survival_months", 0.0)),
            "censorship": int(row.get("censorship", 1)),
        }
        complete = bool(fields["stage"]) and fields["survival_months"] >= 0
        items.append(
            {
                "title": "字段完整性检查",
                "desc": "核心临床分期、标志物与随访基线缺失值检测",
                "progress": 100 if complete else 50,
                "status": "通过" if complete else "字段缺失",
                "detail": f"stage={fields['stage']}，随访 {fields['survival_months']:.1f} 个月，删失={fields['censorship']}",
            }
        )
        details["clinical"] = fields
    else:
        items.append(
            {
                "title": "跨模态身份匹配",
                "desc": "病理、多组学与电子病历时间轴及样本一致性核验",
                "progress": 0,
                "status": "无 TCGA 关联",
                "detail": "新建档案没有 TCGA slide_id",
            }
        )
        items.append(
            {
                "title": "字段完整性检查",
                "desc": "核心临床分期、标志物与随访基线缺失值检测",
                "progress": 50,
                "status": "部分缺失",
                "detail": "新建档案仅包含用户录入字段",
            }
        )
        details["identity"] = {"slideFound": False, "ptMatched": False}
        details["clinical"] = {"stage": _parse_stage(record.get("diagnosis", "")), "survival_months": None}

    return {
        "uid": payload.uid,
        "passed": all(item["status"] == "通过" for item in items),
        "items": items,
        "details": details,
    }


@app.post("/api/upload")
async def upload_file(
    uid: str = Form(...),
    modality: str = Form(...),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    modality = modality.strip().lower()
    if modality not in {"pathology", "omics", "clinical"}:
        raise HTTPException(status_code=400, detail="modality 必须是 pathology/omics/clinical")

    filename = Path(file.filename or "upload.bin").name
    target_dir = UPLOAD_DIR / re.sub(r"[^A-Za-z0-9_.-]", "_", uid)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename

    size_limit = 512 * 1024 * 1024
    total = 0
    too_large = False
    try:
        with target.open("wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > size_limit:
                    too_large = True
                    break
                handle.write(chunk)
    finally:
        await file.close()
    if too_large:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail="文件超过 512 MB 限制")

    validation: Dict[str, Any] = {"sizeBytes": total, "filename": filename}
    suffix = target.suffix.lower()
    if modality == "pathology" and suffix == ".pt":
        shape, dtype = read_pt_shape(target, use_torch=True)
        validation.update({"shape": shape, "dtype": dtype, "expected": [8, 1024]})
        validation["passed"] = bool(shape) and len(shape) == 2 and shape[-1] == 1024
        note = f"病理特征 {shape}，dtype={dtype}。" + ("" if validation["passed"] else " 期望 [N, 1024]。")
    elif modality == "omics" and suffix in {".csv", ".tsv"}:
        text = target.read_text(encoding="utf-8", errors="ignore").splitlines()
        header = text[0] if text else ""
        delimiter = "\t" if suffix == ".tsv" or header.count("\t") > header.count(",") else ","
        columns = [item.strip() for item in header.split(delimiter)] if header else []
        marker_hits = [name for name in ("ESR1", "PGR", "ERBB2", "TP53", "PIK3CA") if any(name in column for column in columns)]
        validation.update({"columns": len(columns), "markers": marker_hits})
        validation["passed"] = len(columns) >= BRCA_TOTAL_OMIC_DIM
        note = f"组学表 {len(columns):,} 列；命中 marker {marker_hits}。"
    elif modality == "clinical" and suffix == ".json":
        try:
            payload = json.loads(target.read_text(encoding="utf-8", errors="ignore"))
            keys = list(payload.keys()) if isinstance(payload, dict) else []
            validation.update({"keys": keys[:50], "passed": True})
            note = f"临床 JSON 解析成功，{len(keys)} 个顶层字段。"
        except Exception as exc:
            validation.update({"passed": False, "error": str(exc)})
            note = f"临床 JSON 解析失败：{exc}"
    else:
        validation["passed"] = True
        note = "文件已保存；该格式仅做接收，不做结构解析。"

    record = get_record(uid)
    record.setdefault("uploads", {})
    record["uploads"][modality] = {
        "name": filename,
        "size": f"{total / 1024:.1f} KB" if total < 1024 * 1024 else f"{total / (1024 * 1024):.2f} MB",
        "status": "已上传" if validation.get("passed") else "校验异常",
        "note": note,
    }
    upsert_record(record)

    return {
        "uid": uid,
        "modality": modality,
        "savedPath": str(target),
        "validation": validation,
        "upload": record["uploads"][modality],
    }


@app.post("/api/patients")
def create_patient(payload: CreatePatientIn) -> Dict[str, Any]:
    stage = payload.stage or _parse_stage(payload.diagnosis)
    analysis = COHORT.analyze_stage(stage)
    plans = COHORT.build_plans("未分型（无组学数据）", stage, analysis["riskPercentile"])
    plan_a = plans[0]["name"].split("：", 1)[-1]
    uid = "local_" + uuid.uuid4().hex[:10]
    record: Dict[str, Any] = {
        "uid": uid,
        "name": payload.name.strip() or "新建患者",
        "gender": payload.gender,
        "age": int(payload.age),
        "idCard": payload.idCard,
        "phone": payload.phone,
        "visitType": "初诊患者",
        "doctor": "陈明远",
        "shortDiag": payload.diagnosis[:22],
        "diagnosis": payload.diagnosis,
        "medicalHistory": payload.medicalHistory.strip() or "初诊建档，暂无既往治疗记录。",
        "lastSyncTime": _now_str(),
        "completedSteps": [1],
        "uploads": {
            "pathology": {"name": "未上传", "size": "—", "status": "未载入", "note": "新建档案尚未上传病理特征。"},
            "omics": {"name": "未上传", "size": "—", "status": "未载入", "note": "新建档案尚未上传多组学数据。"},
            "clinical": {"name": "未上传", "size": "—", "status": "未载入", "note": "新建档案未关联 TCGA 临床行。"},
        },
        "currentResult": analysis["currentResult"],
        "history": [],
        "longitudinal": analysis["longitudinal"],
        "prognosis": analysis["prognosis"],
        "plans": plans,
        "selectedPlanId": "plan_a",
        "decision": {"customAdjustment": "", "doctorNote": "", "signed": False, "signedTime": ""},
        "followup": {
            "needFollowup": None,
            "actualPlan": plan_a,
            "response": "",
            "recordNote": "",
            "nextDate": "",
            "checkItems": [],
            "reminder": "",
            "saved": False,
        },
    }
    upsert_record(record)
    return record


@app.post("/api/patients/{uid}/followup")
def save_followup(uid: str, payload: FollowupIn) -> Dict[str, Any]:
    record = get_record(uid)

    if payload.selectedPlanId:
        record["selectedPlanId"] = payload.selectedPlanId
    if payload.decision:
        record.setdefault("decision", {}).update(payload.decision)
    if payload.followup:
        record.setdefault("followup", {}).update(payload.followup)

    followup = record.get("followup", {})
    if followup.get("saved"):
        today = _today_str()
        entry = {
            "date": today,
            "stage": (
                f"本次诊疗归档（复诊：{followup.get('nextDate', '')}）"
                if followup.get("needFollowup")
                else "本次诊疗归档（无需复诊）"
            ),
            "riskScore": record.get("currentResult", {}).get("riskScore", 0),
            "regimen": followup.get("actualPlan", ""),
            "outcome": followup.get("response", ""),
            "pathology": record.get("uploads", {}).get("pathology", {}).get("note", ""),
            "omics": record.get("uploads", {}).get("omics", {}).get("note", ""),
            "clinical": followup.get("recordNote", ""),
        }
        history = record.setdefault("history", [])
        if history and history[0].get("date") == today:
            history[0] = entry
        else:
            history.insert(0, entry)
        completed = set(record.get("completedSteps", []))
        completed.update([8, 9])
        record["completedSteps"] = sorted(completed)

    record["lastSyncTime"] = _now_str()
    upsert_record(record)
    return record


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
