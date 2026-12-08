from argparse import Namespace
from collections import OrderedDict
import inspect
import os
import pickle
from lifelines.utils import concordance_index
import numpy as np
from sksurv.metrics import concordance_index_censored
from models.model_porpoise import CMAF
from torch.nn import MSELoss, CrossEntropyLoss
import torch

from datasets.dataset_generic import save_splits
from models.model_genomic import SNN
from models.model_set_mil import MIL_Sum_FC_surv, MIL_Attention_FC_surv, MIL_Cluster_FC_surv
from models.model_coattn import MCAT_Surv
from models.model_porpoise import PorpoiseMMF, PorpoiseAMIL, TMIL  # , PorpoiseMMF_Fast
from utils.utils import *
from utils.loss_func import NLLSurvLoss, FocalLoss

from utils.coattn_train_utils import *
from utils.cluster_train_utils import *


class EarlyStopping:
    """Early stops the training if monitored metric doesn't improve after a given patience."""

    def __init__(self, warmup=5, patience=5, stop_epoch=20, verbose=False, mode='min'):
        """
        Args:
            patience (int): How long to wait after last time validation metric improved.
            stop_epoch (int): Earliest epoch possible for stopping
            verbose (bool): If True, prints a message for each improvement.
            mode (str): 'min' for loss (lower is better), 'max' for c-index (higher is better).
        """
        self.warmup = warmup
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_metric_best = np.inf if mode == 'min' else -np.inf

    def __call__(self, epoch, val_metric, model, ckpt_name='checkpoint.pt'):

        score = -val_metric if self.mode == 'min' else val_metric

        if epoch < self.warmup:
            pass
        elif self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_metric, model, ckpt_name)
        elif score <= self.best_score:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience and epoch >= self.stop_epoch:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_metric, model, ckpt_name)
            self.counter = 0

    def save_checkpoint(self, val_metric, model, ckpt_name):
        '''Saves model when validation metric improves.'''
        if self.verbose:
            print(f'Validation metric improved ({self.val_metric_best:.6f} --> {val_metric:.6f}).  Saving model ...')
        torch.save(model.state_dict(), ckpt_name)
        self.val_metric_best = val_metric


class Monitor_CIndex:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 20
            stop_epoch (int): Earliest epoch possible for stopping
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
        """
        self.best_score = None

    def __call__(self, val_cindex, model, ckpt_name: str = 'checkpoint.pt'):

        score = val_cindex

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model, ckpt_name)
        elif score > self.best_score:
            self.best_score = score
            self.save_checkpoint(model, ckpt_name)
        else:
            pass

    def save_checkpoint(self, model, ckpt_name):
        '''Saves model when validation loss decrease.'''
        torch.save(model.state_dict(), ckpt_name)


def train(datasets: tuple, cur: int, args: Namespace):
    """   
        train for a single fold
    """
    print('\nTraining Fold {}!'.format(cur))
    writer_dir = os.path.join(args.results_dir, str(cur))
    if not os.path.isdir(writer_dir):
        os.mkdir(writer_dir)

    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)

    else:
        writer = None

    print('\nInit train/val/test splits...', end=' ')
    train_split, val_split = datasets
    if hasattr(train_split, 'set_runtime_options'):
        train_split.set_runtime_options(
            is_train=True,
            max_patches=getattr(args, 'max_patches', 0),
            cache_wsi=getattr(args, 'cache_wsi', False),
        )
    if hasattr(val_split, 'set_runtime_options'):
        val_split.set_runtime_options(
            is_train=False,
            max_patches=0,
            cache_wsi=getattr(args, 'cache_wsi', False),
        )
    save_splits(datasets, ['train', 'val'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))

    print('\nInit loss function...', end=' ')
    if args.task_type != 'survival':
        raise NotImplementedError(
            "task_type='{}' is not supported: no model in this repository exposes "
            "a stage-classification head; use 'survival'.".format(args.task_type))
    cls_loss = None
    if args.bag_loss == 'ce_surv':
        loss_fn = CrossEntropySurvLoss(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_surv':
        loss_fn = NLLSurvLoss(alpha=args.alpha_surv)
    else:
        raise NotImplementedError
    # modal_loss = torch.nn.NLLLoss()
    if args.alignment:
        modal_loss = torch.nn.CrossEntropyLoss()
    else:
        modal_loss = None

    if args.reg_type == 'omic':
        reg_fn = l1_reg_omic
    elif args.reg_type == 'pathomic':
        reg_fn = l1_reg_modules
    else:
        reg_fn = None

    print('Done!')

    print('\nInit Model...', end=' ')
    args.fusion = None if args.fusion == 'None' else args.fusion

    if args.model_type == 'porpoise_mmf':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'fusion': args.fusion, 'n_classes': args.n_classes,
                      'gate_path': args.gate_path, 'gate_omic': args.gate_omic, 'scale_dim1': args.scale_dim1,
                      'scale_dim2': args.scale_dim2,
                      'skip': args.skip, 'dropinput': args.dropinput, 'path_input_dim': args.path_input_dim,
                      'use_mlp': args.use_mlp,
                      }
        model = PorpoiseMMF(**model_dict)
    elif args.model_type == 'porpoise_amil':
        model_dict = {'n_classes': args.n_classes}
        model = PorpoiseAMIL(**model_dict)
    elif args.model_type == 'tmil':
        model_dict = {'n_classes': args.n_classes}
        model = TMIL(**model_dict)
    elif args.model_type == 'snn':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'model_size_omic': args.model_size_omic,
                      'n_classes': args.n_classes, 'stage_num': train_split.stage_num}
        model = SNN(**model_dict)
    elif args.model_type == 'deepset':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'fusion': args.fusion, 'n_classes': args.n_classes}
        model = MIL_Sum_FC_surv(**model_dict)
    elif args.model_type == 'amil':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'fusion': args.fusion, 'n_classes': args.n_classes}
        model = MIL_Attention_FC_surv(**model_dict)
    elif args.model_type == 'mi_fcn':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'fusion': args.fusion, 'num_clusters': 10,
                      'n_classes': args.n_classes}
        model = MIL_Cluster_FC_surv(**model_dict)
    elif args.model_type == 'mcat':
        model_dict = {'fusion': args.fusion, 'omic_sizes': args.omic_sizes, 'n_classes': args.n_classes}
        model = MCAT_Surv(**model_dict)

    elif args.model_type == 'cmaf':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'fusion': args.fusion, 'n_classes': args.n_classes,
                      'gate_path': args.gate_path, 'gate_omic': args.gate_omic, 'scale_dim1': args.scale_dim1,
                      'scale_dim2': args.scale_dim2,
                      'skip': args.skip, 'dropinput': args.dropinput, 'path_input_dim': args.path_input_dim,
                      'use_mlp': args.use_mlp}
        if 'omic_dropout' in inspect.signature(CMAF.__init__).parameters:
            model_dict['omic_dropout'] = getattr(args, 'omic_dropout', 0.25)
        model = CMAF(**model_dict)

    else:
        raise NotImplementedError

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if hasattr(model, "relocate"):
        model.relocate()
    else:
        model = model.to(device)
    print('Done!')
    print_network(model)

    print('\nInit optimizer ...', end=' ')
    optimizer = get_optim(model, args)
    print('Done!')

    scheduler_type = getattr(args, 'scheduler', 'step')
    warmup_epochs = max(0, int(getattr(args, 'warmup_epochs', 0)))
    if scheduler_type == 'cosine':
        def _lr_lambda(ep):
            if warmup_epochs > 0 and ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            denom = max(args.max_epochs - warmup_epochs, 1)
            progress = min(max(ep - warmup_epochs, 0) / float(denom), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))
        schedular = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    else:
        schedular = torch.optim.lr_scheduler.StepLR(optimizer, step_size=6, gamma=0.5, last_epoch=-1)

    use_amp = bool(getattr(args, 'amp', False)) and device.type == 'cuda'
    grad_clip = float(getattr(args, 'grad_clip', 0.0))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if device.type == 'cuda' else None

    print('\nInit Loaders...', end=' ')
    num_workers = getattr(args, 'num_workers', -1)
    num_workers = None if num_workers is None or num_workers < 0 else num_workers
    train_loader = get_split_loader(train_split, training=True, testing=args.testing,
                                    weighted=args.weighted_sample, mode=args.mode, batch_size=args.batch_size,
                                    num_workers=num_workers)
    val_loader = get_split_loader(val_split, testing=args.testing, mode=args.mode, batch_size=args.batch_size,
                                  num_workers=num_workers)
    print('Done!')

    print('\nSetup EarlyStopping...', end=' ')
    early_stop_metric = getattr(args, 'early_stop_metric', 'loss')
    if args.early_stopping:
        es_mode = 'max' if early_stop_metric == 'cindex' else 'min'
        early_stopping = EarlyStopping(
            warmup=0,
            patience=int(getattr(args, 'patience', 5)),
            stop_epoch=int(getattr(args, 'stop_epoch', 20)),
            verbose=True,
            mode=es_mode,
        )
    else:
        early_stopping = None

    print('\nSetup Validation C-Index Monitor...', end=' ')
    monitor_cindex = Monitor_CIndex()
    print('Done!')

    last_ckpt = os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))
    best_ckpt = os.path.join(args.results_dir, "s_{}_best.pt".format(cur))

    for epoch in range(args.max_epochs):
        if args.task_type != 'survival':
            raise NotImplementedError("task_type='{}' is not supported.".format(args.task_type))
        if args.mode == 'coattn':
            train_loop_survival_coattn(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn, reg_fn, args.lambda_reg, args.gc)
            stop = validate_survival_coattn(cur, epoch, model, val_loader, args.n_classes, early_stopping, monitor_cindex, writer, loss_fn, reg_fn, args.lambda_reg, args.results_dir)
        elif args.mode == 'cluster':
            train_loop_survival_cluster(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn, reg_fn, args.lambda_reg, args.gc)
            stop = validate_survival_cluster(cur, epoch, model, val_loader, args.n_classes, early_stopping, monitor_cindex, writer, loss_fn, reg_fn, args.lambda_reg, args.results_dir)
        else:
            align_schedule = getattr(args, 'align_schedule', 'decay')
            lambda_adv = getattr(args, 'lambda_adv', 0.1)
            train_loop_survival(epoch, model, train_loader, optimizer, args.n_classes, args.mode, args.task_type, writer, loss_fn, reg_fn, args.lambda_reg, args.gc, cls_loss=cls_loss, modal_loss=modal_loss, max_epochs=args.max_epochs, align_schedule=align_schedule, lambda_adv=lambda_adv, use_amp=use_amp, scaler=scaler, grad_clip=grad_clip)
            stop = validate_survival(cur, epoch, model, val_loader, args.n_classes, args.mode, args.task_type, early_stopping, monitor_cindex, writer, loss_fn, reg_fn, args.lambda_reg, args.results_dir, cls_loss=cls_loss, modal_loss=modal_loss, max_epochs=args.max_epochs, use_amp=use_amp, early_stop_metric=early_stop_metric)
        if stop:
            print('Early stopping at epoch {}'.format(epoch))
            break
        schedular.step()

    torch.save(model.state_dict(), last_ckpt)
    load_ckpt = best_ckpt if os.path.isfile(best_ckpt) else last_ckpt
    model.load_state_dict(torch.load(load_ckpt, map_location=device, weights_only=True))

    if args.mode == 'coattn':
        results_val_dict, val_cindex = summary_survival_coattn(model, val_loader, args.n_classes)
        stage_acc = 0.0
    elif args.mode == 'cluster':
        results_val_dict, val_cindex = summary_survival_cluster(model, val_loader, args.n_classes, VAE=None)
        stage_acc = 0.0
    else:
        results_val_dict, val_cindex, stage_acc = summary_survival(model, val_loader, args.n_classes, args.mode, args.task_type)

    print('Val c-Index: {:.4f}'.format(val_cindex))
    if writer is not None:
        writer.close()
    return results_val_dict, val_cindex, stage_acc


def _forward_survival_model(model, mode, alpha, data_WSI, data_omic, device):
    """Run forward pass for CMAF or baseline survival models with a unified return format."""
    if mode == 'pathomic' and isinstance(model, CMAF):
        h, modality_pred, modality_label = model(alpha, x_path=data_WSI, x_omic=data_omic)
        modality_label = modality_label.to(device)
        return h, modality_pred, modality_label
    try:
        out = model(alpha, x_path=data_WSI, x_omic=data_omic)
    except TypeError:
        out = model(x_path=data_WSI, x_omic=data_omic)
    return out, None, None


def train_loop_survival(epoch, model, loader, optimizer, n_classes, mode, task_type, writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., gc=16, cls_loss=None, modal_loss=None, max_epochs=30, align_schedule='decay', lambda_adv=0.1, use_amp=False, scaler=None, grad_clip=0.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    train_loss_surv, train_loss = 0., 0.
    max_mem = 0
    print('\n')
    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    total_steps = max(max_epochs * len(loader), 1)
    amp_enabled = bool(use_amp and device.type == 'cuda')

    def _optimizer_step(accum_count):
        if reg_fn is not None and lambda_reg > 0:
            reg_loss = reg_fn(model) * (lambda_reg * (float(accum_count) / float(gc)))
            if scaler is not None and amp_enabled:
                scaler.scale(reg_loss).backward()
            else:
                reg_loss.backward()
        if scaler is not None and amp_enabled:
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    accum_count = 0
    for batch_idx, (data_WSI, data_omic, y_disc, event_time, censor, stage) in enumerate(loader):
        p = float(batch_idx + epoch * len(loader)) / total_steps
        alpha = 2. / (1. + np.exp(-10 * p)) - 1
        data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
        T = float(lambda_adv) if align_schedule == 'constant' else (1.0 / (batch_idx + 1))

        y_disc = y_disc.to(device)
        event_time = event_time.to(device)
        censor = censor.to(device)
        stage = stage.to(device)

        with torch.amp.autocast('cuda', enabled=amp_enabled):
            h, modality_pred, modality_label = _forward_survival_model(model, mode, alpha, data_WSI, data_omic, device)

        # Compute survival/adversarial losses in float32 to avoid fp16 log underflow on clamp(min=1e-7)
        if not isinstance(h, tuple):
            h_f32 = h.float()
            loss_surv = loss_fn(h=h_f32, y=y_disc, t=event_time, c=censor)
            if modality_pred is not None and modal_loss is not None:
                loss_modality = modal_loss(modality_pred.float(), modality_label)
            else:
                loss_modality = 0.0
            loss = loss_surv + T * loss_modality
            loss_value = loss.item()
            hazards = torch.sigmoid(h_f32)
            survival = torch.cumprod(1 - hazards, dim=1)
        elif isinstance(model, (MIL_Sum_FC_surv, MIL_Attention_FC_surv, MIL_Cluster_FC_surv)):
            hazards, survival, _, _, _ = h
            loss_surv = loss_fn(hazards=hazards.float(), S=survival.float(), y=y_disc, t=event_time, c=censor)
            loss = loss_surv
            loss_value = loss.item()
        else:
            h_path, h_omic, h_mm, _, _ = h
            loss = 0.5 * loss_fn(h=h_mm.float(), y=y_disc, t=event_time, c=censor)
            loss += 0.25 * loss_fn(h=h_path.float(), y=y_disc, t=event_time, c=censor)
            loss += 0.25 * loss_fn(h=h_omic.float(), y=y_disc, t=event_time, c=censor)
            loss_surv = loss
            loss_value = loss.item()
            hazards = torch.sigmoid(h_mm.float())
            survival = torch.cumprod(1 - hazards, dim=1)

        if reg_fn is None or lambda_reg <= 0:
            loss_reg_value = 0.0
        else:
            with torch.no_grad():
                loss_reg_val = reg_fn(model) * lambda_reg
                loss_reg_value = loss_reg_val.item() if torch.is_tensor(loss_reg_val) else float(loss_reg_val)

        risk = -torch.sum(survival, dim=1).detach().cpu().numpy()
        risk = np.asarray(risk).reshape(-1)
        risk_scalar = float(risk[0])

        all_risk_scores.append(risk)
        all_censorships.append(censor.detach().cpu().numpy().reshape(-1))
        all_event_times.append(event_time.detach().cpu().numpy().reshape(-1))
        train_loss_surv += loss_surv.item()
        train_loss += loss_value + loss_reg_value

        if y_disc.shape[0] == 1 and (batch_idx + 1) % 100 == 0:
            print('batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}, bag_size: {}'.format(
                batch_idx, loss_value + loss_reg_value, y_disc.detach().cpu().item(),
                float(event_time.detach().cpu().item()), risk_scalar, data_WSI.size(0)))
        elif y_disc.shape[0] != 1 and (batch_idx + 1) % 5 == 0:
            print('batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}, bag_size: {}'.format(
                batch_idx, loss_value + loss_reg_value, y_disc.detach().cpu()[0],
                float(event_time.detach().cpu()[0]), risk_scalar, data_WSI.size(0)))

        # backward pass (L1 regularization is applied once per gc accumulation step, mathematically equivalent)
        loss = loss / gc
        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        accum_count += 1

        if device.type == 'cuda' and max_mem < torch.cuda.memory_allocated():
            max_mem = torch.cuda.memory_allocated()

        if (batch_idx + 1) % gc == 0:
            _optimizer_step(accum_count)
            accum_count = 0

    if accum_count > 0:
        _optimizer_step(accum_count)

    # calculate loss and error for epoch
    train_loss_surv /= max(len(loader), 1)
    train_loss /= max(len(loader), 1)

    all_risk_scores = np.concatenate(all_risk_scores)
    all_censorships = np.concatenate(all_censorships)
    all_event_times = np.concatenate(all_event_times)

    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    print('Epoch: {}, train_loss_surv: {:.4f}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(epoch, train_loss_surv, train_loss, c_index))

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/c_index', c_index, epoch)
    print('max memory: {}'.format(max_mem))


def validate_survival(cur, epoch, model, loader, n_classes, mode, task_type, early_stopping=None, monitor_cindex=None, writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., results_dir=None, cls_loss=None, modal_loss=None, max_epochs=30, use_amp=False, early_stop_metric='loss'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    val_loss_surv, val_loss = 0., 0.
    all_risk_scores = []
    all_censorships = []
    all_event_times = []

    total_steps = max(max_epochs * len(loader), 1)
    amp_enabled = bool(use_amp and device.type == 'cuda')
    with torch.no_grad():
        for batch_idx, (data_WSI, data_omic, y_disc, event_time, censor, stage) in enumerate(loader):
            p = float(batch_idx + epoch * len(loader)) / total_steps
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
            y_disc = y_disc.to(device)
            event_time = event_time.to(device)
            censor = censor.to(device)
            stage = stage.to(device)

            with torch.amp.autocast('cuda', enabled=amp_enabled):
                h, modality_pred, modality_label = _forward_survival_model(model, mode, alpha, data_WSI, data_omic, device)

            if not isinstance(h, tuple):
                h_f32 = h.float()
                loss_surv = loss_fn(h=h_f32, y=y_disc, t=event_time, c=censor)
                loss_surv_value = loss_surv.item()
                if modality_pred is not None and modal_loss is not None:
                    loss_modal_value = modal_loss(modality_pred.float(), modality_label).item()
                else:
                    loss_modal_value = 0.0
                hazards = torch.sigmoid(h_f32)
                survival = torch.cumprod(1 - hazards, dim=1)
            elif isinstance(model, (MIL_Sum_FC_surv, MIL_Attention_FC_surv, MIL_Cluster_FC_surv)):
                hazards, survival, _, _, _ = h
                loss_surv_value = loss_fn(hazards=hazards.float(), S=survival.float(), y=y_disc, t=event_time, c=censor).item()
                loss_modal_value = 0.0
            else:
                h_path, h_omic, h_mm, _, _ = h
                loss_surv = 0.5 * loss_fn(h=h_mm.float(), y=y_disc, t=event_time, c=censor)
                loss_surv += 0.25 * loss_fn(h=h_path.float(), y=y_disc, t=event_time, c=censor)
                loss_surv += 0.25 * loss_fn(h=h_omic.float(), y=y_disc, t=event_time, c=censor)
                loss_surv_value = loss_surv.item()
                loss_modal_value = 0.0
                hazards = torch.sigmoid(h_mm.float())
                survival = torch.cumprod(1 - hazards, dim=1)

            if reg_fn is None:
                loss_reg_value = 0.0
            else:
                loss_reg = reg_fn(model) * lambda_reg
                loss_reg_value = loss_reg.item() if torch.is_tensor(loss_reg) else float(loss_reg)

            risk = -torch.sum(survival, dim=1).detach().cpu().numpy()

            all_risk_scores.append(np.asarray(risk).reshape(-1))
            all_censorships.append(censor.detach().cpu().numpy().reshape(-1))
            all_event_times.append(event_time.detach().cpu().numpy().reshape(-1))

            val_loss_surv += loss_surv_value
            val_loss += loss_surv_value + loss_modal_value + loss_reg_value

    val_loss_surv /= max(len(loader), 1)
    val_loss /= max(len(loader), 1)

    all_risk_scores = np.concatenate(all_risk_scores)
    all_censorships = np.concatenate(all_censorships)
    all_event_times = np.concatenate(all_event_times)

    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    print('Epoch: {}, val_loss_surv: {:.4f}, val_loss: {:.4f}, val_c_index: {:.4f}'.format(epoch, val_loss_surv, val_loss, c_index))

    if writer:
        writer.add_scalar('val/loss_surv', val_loss_surv, epoch)
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/c-index', c_index, epoch)

    if monitor_cindex is not None:
        assert results_dir
        monitor_cindex(c_index, model, ckpt_name=os.path.join(results_dir, "s_{}_best.pt".format(cur)))

    if early_stopping:
        assert results_dir
        es_val = c_index if early_stop_metric == 'cindex' else val_loss_surv
        es_ckpt = os.path.join(results_dir, "s_{}_es_checkpoint.pt".format(cur))
        early_stopping(epoch, es_val, model, ckpt_name=es_ckpt)

        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False


def summary_survival(model, loader, n_classes, mode, task_type):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    stage_acc = 0.
    all_risk_scores = []
    all_censorships = []
    all_event_times = []

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    with torch.no_grad():
        for batch_idx, (data_WSI, data_omic, y_disc, event_time, censor, stage) in enumerate(loader):
            data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
            slide_id = slide_ids.iloc[batch_idx]

            h, _, _ = _forward_survival_model(model, mode, 0.0, data_WSI, data_omic, device)

            if isinstance(h, tuple):
                if isinstance(model, (MIL_Sum_FC_surv, MIL_Attention_FC_surv, MIL_Cluster_FC_surv)):
                    survival = h[1]
                    risk = -torch.sum(survival, dim=1).detach().cpu().numpy()
                else:
                    h = h[2]
                    hazards = torch.sigmoid(h)
                    survival = torch.cumprod(1 - hazards, dim=1)
                    risk = -torch.sum(survival, dim=1).detach().cpu().numpy()
            elif h.shape[1] > 1:
                hazards = torch.sigmoid(h)
                survival = torch.cumprod(1 - hazards, dim=1)
                risk = -torch.sum(survival, dim=1).detach().cpu().numpy()
            else:
                risk = h.detach().cpu().numpy().squeeze()

            risk = np.asarray(risk).reshape(-1)
            event_time = event_time.item()
            censor = censor.item()
            all_risk_scores.append(risk)
            all_censorships.append(censor)
            all_event_times.append(event_time)
            patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'risk': float(risk[0]), 'disc_label': y_disc.item(), 'survival': event_time, 'censorship': censor}})

    all_risk_scores = np.concatenate(all_risk_scores)
    all_censorships = np.asarray(all_censorships)
    all_event_times = np.asarray(all_event_times)

    c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    return patient_results, c_index, stage_acc
