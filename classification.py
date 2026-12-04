import torch

from models.model_genomic import SNN
from utils.utils import *
from utils.loss_func import NLLSurvLoss, FocalLoss
from models.TransMIL import TransMIL
from models.model_porpoise import MLP_Block, SNN_Block, GRL, BilinearFusion
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report, confusion_matrix
import random
import argparse
import pandas as pd


class CMAF_cls(nn.Module):
    def __init__(self,
                 omic_input_dim,
                 path_input_dim=1024,
                 fusion='bilinear',
                 dropout=0.25,
                 n_classes=4,
                 scale_dim1=8,
                 scale_dim2=8,
                 gate_path=1,
                 gate_omic=1,
                 skip=True,
                 dropinput=0.10,
                 use_mlp=False,
                 size_arg="small",
                 stage_num=2,
                 omic_dropout=0.25
                 ):
        super(CMAF_cls, self).__init__()
        self.fusion = fusion
        self.size_dict_path = {"small": [path_input_dim, 512, 384], "big": [1024, 512, 384]}
        self.size_dict_omic = {'small': [512, 384]}
        self.n_classes = n_classes

        ### Deep Sets Architecture Construction
        size = self.size_dict_path[size_arg]
        # fc = []
        if dropinput:
            self.fc = nn.Sequential(
                *[nn.Dropout(dropinput), nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout),
                  nn.Linear(size[1], size[2]), nn.ReLU(), nn.Dropout(dropout)])
        else:
            self.fc = nn.Sequential(
                *[nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout), nn.Linear(size[1], size[2]), nn.ReLU(),
                  nn.Dropout(dropout)])
        attention_net = TransMIL()
        # fc.append(attention_net)
        self.attention_net = attention_net

        ### Constructing Genomic SNN
        if self.fusion is not None:
            if use_mlp:
                Block = MLP_Block
            else:
                Block = SNN_Block

            hidden = self.size_dict_omic['small']
            fc_omic = [Block(dim1=omic_input_dim, dim2=hidden[0], dropout=omic_dropout)]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(Block(dim1=hidden[i], dim2=hidden[i + 1], dropout=omic_dropout))
            self.fc_omic = nn.Sequential(*fc_omic)

            if self.fusion == 'concat':
                self.mm = nn.Sequential(
                    *[nn.Linear(384 * 2, size[2]), nn.ReLU(), nn.Linear(size[2], size[2]), nn.ReLU()])
            elif self.fusion == 'bilinear':
                self.mm = BilinearFusion(dim1=384, dim2=384, scale_dim1=scale_dim1, gate1=gate_path,
                                         scale_dim2=scale_dim2, gate2=gate_omic, skip=skip, mmhid=size[2])
            else:
                self.mm = None

        self.GRL_layer = GRL()

        # self.discriminator = nn.Linear(384, 2)
        self.discriminator = nn.Sequential(*[nn.Linear(384, 128), nn.ReLU(), nn.Linear(128, 2)])
        self.stage_cls = nn.Linear(size[2], stage_num)
        # self.classifier_mm = nn.Linear(size[2], n_classes)

    def relocate(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fc = self.fc.to(device)
        if torch.cuda.device_count() > 1:
            device_ids = list(range(torch.cuda.device_count()))
            self.attention_net = nn.DataParallel(self.attention_net, device_ids=device_ids).to('cuda:0')
        else:
            self.attention_net = self.attention_net.to(device)

        if self.fusion is not None:
            self.fc_omic = self.fc_omic.to(device)
            self.mm = self.mm.to(device)

        self.GRL_layer = self.GRL_layer.to(device)
        self.discriminator = self.discriminator.to(device)
        self.stage_cls = self.stage_cls.to(device)

    def forward(self, x_path, x_omic, alpha=1.0):
        attn_ret = False
        h_omic = self.fc_omic(x_omic)

        h_path = self.fc(x_path)

        # multi modal discriminator
        self.GRL_layer.set_lambda(alpha)
        if random.randint(0, 1) == 1:
            modality_label = torch.tensor([0, 1], device=x_omic.device)
            reverse_feature = self.GRL_layer(torch.concat([h_path.mean(0).unsqueeze(0), h_omic]))
        else:
            modality_label = torch.tensor([1, 0], device=x_omic.device)
            reverse_feature = self.GRL_layer(torch.concat([h_omic, h_path.mean(0).unsqueeze(0)]))

        modality_pred = self.discriminator(reverse_feature)

        if attn_ret:
            return self.attention_net(h_path, h_omic)
        h_path = self.attention_net(h_path, h_omic)

        if self.fusion == 'bilinear':
            h_mm = self.mm(h_path, h_omic)
        elif self.fusion == 'concat':
            h_mm = self.mm(torch.cat([h_path, h_omic], axis=1))

        res = self.stage_cls(h_mm)

        return res, modality_pred, modality_label


class Generic_WSI_Grade_Dataset(torch.utils.data.Dataset):
    def __init__(self,
                 csv_path='dataset_csv/ccrcc_clean.csv', mode='omic', apply_sig=False,
                 shuffle=False, seed=7, print_info=True, n_bins=4,
                 patient_strat=False, label_col=None, eps=1e-6):
        r"""
        Generic_WSI_Survival_Dataset

        Args:
            csv_file (string): Path to the csv file with annotations.
            shuffle (boolean): Whether to shuffle
            seed (int): random seed for shuffling the data
            print_info (boolean): Whether to print a summary of the dataset
            label_dict (dict): Dictionary with key, value pairs for converting str labels to int
            ignore (list): List containing class labels to ignore
        """
        self.custom_test_ids = None
        self.seed = seed
        self.print_info = print_info
        self.patient_strat = patient_strat
        self.train_ids, self.val_ids, self.test_ids = (None, None, None)
        self.data_dir = None
        slide_data = pd.read_csv(csv_path, low_memory=False)
        if 'stage' not in slide_data.columns:
            raise ValueError("Classification dataset requires a 'stage' column, got: {}".format(list(slide_data.columns[:10])))
        slide_data = slide_data.loc[slide_data['stage'].notna()].reset_index(drop=True)
        if len(slide_data) == 0:
            raise ValueError("No rows left after dropping samples without a stage label in {}".format(csv_path))

        if shuffle:
            np.random.seed(seed)
            np.random.shuffle(slide_data)

        # slide_data = slide_data.drop(['Unnamed: 0'], axis=1)
        if 'case_id' not in slide_data:
            slide_data.index = slide_data.index.str[:12]
            slide_data['case_id'] = slide_data.index
            slide_data = slide_data.reset_index(drop=True)

        if not label_col:
            label_col = 'survival_months'
        else:
            assert label_col in slide_data.columns
        self.label_col = label_col

        # if "IDC" in slide_data['oncotree_code']: # must be BRCA (and if so, use only IDCs)
        #    slide_data = slide_data[slide_data['oncotree_code'] == 'IDC']


        patients_df = slide_data.drop_duplicates(['case_id']).copy()
        uncensored_df = patients_df[patients_df['censorship'] < 1]

        disc_labels, q_bins = pd.qcut(uncensored_df[label_col], q=n_bins, retbins=True, labels=False)
        q_bins[-1] = slide_data[label_col].max() + eps
        q_bins[0] = slide_data[label_col].min() - eps

        disc_labels, q_bins = pd.cut(patients_df[label_col], bins=q_bins, retbins=True, labels=False, right=False,
                                     include_lowest=True)
        patients_df.insert(2, 'label', disc_labels.values.astype(int))

        patient_dict = {}
        slide_data = slide_data.set_index('case_id')
        for patient in patients_df['case_id']:
            slide_ids = slide_data.loc[patient, 'slide_id']
            if isinstance(slide_ids, str):
                slide_ids = np.array(slide_ids).reshape(-1)
            else:
                slide_ids = slide_ids.values
            patient_dict.update({patient: slide_ids})

        self.patient_dict = patient_dict

        slide_data = patients_df
        slide_data.reset_index(drop=True, inplace=True)
        slide_data = slide_data.assign(slide_id=slide_data['case_id'])

        label_dict = {}
        key_count = 0
        for i in range(len(q_bins) - 1):
            for c in [0, 1]:
                # print('{} : {}'.format((i, c), key_count))
                label_dict.update({(i, c): key_count})
                key_count += 1

        self.label_dict = label_dict
        for i in slide_data.index:
            key = slide_data.loc[i, 'label']
            slide_data.at[i, 'disc_label'] = key
            censorship = slide_data.loc[i, 'censorship']
            key = (key, int(censorship))
            slide_data.at[i, 'label'] = label_dict[key]

        self.stage_list = sorted(slide_data['stage'].astype(str).unique().tolist())
        self.num_stage = len(self.stage_list)
        self.stage_dict = {name: idx for idx, name in enumerate(self.stage_list)}
        slide_data['stage'] = slide_data['stage'].astype(str)
        slide_data['stage_idx'] = slide_data['stage'].map(self.stage_dict).astype(int)

        self.bins = q_bins
        self.num_classes = len(self.label_dict)
        patients_df = slide_data.drop_duplicates(['case_id'])
        self.patient_data = {'case_id': patients_df['case_id'].values, 'label': patients_df['label'].values}

        metadata = ['disc_label', 'case_id', 'Unnamed: 0', 'label', 'slide_id', 'survival_months', 'stage',
                    'stage_idx', 'censorship']
        self.metadata = [c for c in metadata if c in slide_data.columns]
        other_cols = [c for c in slide_data.columns if c not in self.metadata]
        slide_data = slide_data[self.metadata + other_cols]
        self.slide_data = slide_data
        self.mode = mode
        self.cls_ids_prep()

        ### Signatures
        self.apply_sig = apply_sig
        if self.apply_sig:
            # self.signatures = pd.read_csv('./datasets_csv/signatures.csv')#修改了，因为signature在这个目录
            self.signatures = pd.read_csv('/data/run01/scz5319/xly/PORPOISE-master/datasets_csv')

        else:
            self.signatures = None


    def cls_ids_prep(self):
        r"""

        """
        self.patient_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.patient_cls_ids[i] = np.where(self.patient_data['label'] == i)[0]

        self.slide_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]

    def patient_data_prep(self):
        r"""

        """
        patients = np.unique(np.array(self.slide_data['case_id']))  # get unique patients
        patient_labels = []

        for p in patients:
            locations = self.slide_data[self.slide_data['case_id'] == p].index.tolist()
            assert len(locations) > 0
            label = self.slide_data['label'][locations[0]]  # get patient label
            patient_labels.append(label)

        self.patient_data = {'case_id': patients, 'label': np.array(patient_labels)}

    @staticmethod
    def df_prep(data, n_bins, ignore, label_col):
        r"""

        """

        mask = data[label_col].isin(ignore)
        data = data[~mask]
        data.reset_index(drop=True, inplace=True)
        disc_labels, bins = pd.cut(data[label_col], bins=n_bins)
        return data, bins

    def __len__(self):
        if self.patient_strat:
            return len(self.patient_data['case_id'])
        else:
            return len(self.slide_data)

    def get_split_from_df(self, data: pd.DataFrame, split_key: str = 'train'):
        split = data
        if len(split) > 0:
            split = Generic_Split(split, metadata=self.metadata, mode=self.mode, signatures=self.signatures,
                                  data_dir=self.data_dir, label_col=self.label_col, patient_dict=self.patient_dict,
                                  num_classes=self.num_classes, stage_dict=self.stage_dict)
        else:
            split = None

        return split

    def return_splits(self, val_ratio=0.2):
        rng = np.random.RandomState(self.seed)
        train_idx, val_idx = [], []
        for stage in self.stage_list:
            idx = self.slide_data.index[self.slide_data['stage'] == stage].to_numpy()
            rng.shuffle(idx)
            n_val = int(round(len(idx) * val_ratio))
            if len(idx) > 1:
                n_val = max(1, min(n_val, len(idx) - 1))
            else:
                n_val = 0
            val_idx.extend(idx[:n_val])
            train_idx.extend(idx[n_val:])
        train_data = self.slide_data.loc[sorted(train_idx)]
        test_data = self.slide_data.loc[sorted(val_idx)]
        train_split = self.get_split_from_df(data=train_data, split_key='train')
        val_split = self.get_split_from_df(data=test_data, split_key='val')

        ### --> Normalizing Data
        print("****** Normalizing Data ******")
        scalers = train_split.get_scaler()
        train_split.apply_scaler(scalers=scalers)
        val_split.apply_scaler(scalers=scalers)
        # test_split.apply_scaler(scalers=scalers)
        ### <--
        return train_split, val_split  # , test_split

    def return_kfold_splits(self, n_splits=5):
        y_stage = self.slide_data['stage_idx'].to_numpy()
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        folds = []
        for train_idx, val_idx in skf.split(np.zeros(len(y_stage)), y_stage):
            train_data = self.slide_data.iloc[sorted(train_idx)].copy()
            val_data = self.slide_data.iloc[sorted(val_idx)].copy()
            train_split = self.get_split_from_df(data=train_data, split_key='train')
            val_split = self.get_split_from_df(data=val_data, split_key='val')
            scalers = train_split.get_scaler()
            train_split.apply_scaler(scalers=scalers)
            val_split.apply_scaler(scalers=scalers)
            folds.append((train_split, val_split))
        return folds
    
    def get_list(self, ids):
        return self.slide_data['slide_id'][ids]

    def getlabel(self, ids):
        return self.slide_data['stage_idx'][ids]

    def __getitem__(self, idx):
        return None


class Generic_MIL_Grade_Dataset(Generic_WSI_Grade_Dataset):
    def __init__(self, data_dir, mode: str = 'omic', **kwargs):
        super(Generic_MIL_Grade_Dataset, self).__init__(**kwargs)
        self.data_dir = data_dir
        self.mode = mode
        self.use_h5 = False
        self.cache_wsi = False
        self._wsi_cache = {}

    def set_cache_wsi(self, enabled=True):
        self.cache_wsi = bool(enabled)
        if not self.cache_wsi:
            self._wsi_cache = {}

    def _load_wsi_bag(self, wsi_path):
        if self.cache_wsi:
            bag = self._wsi_cache.get(wsi_path)
            if bag is not None:
                return bag
            bag = torch.load(wsi_path, map_location='cpu', weights_only=True)
            self._wsi_cache[wsi_path] = bag
            return bag
        return torch.load(wsi_path, map_location='cpu', weights_only=True)

    def load_from_h5(self, toggle):
        self.use_h5 = toggle

    def __getitem__(self, idx):

        case_id = self.slide_data['case_id'][idx]
        label = torch.Tensor([self.slide_data['disc_label'][idx]])
        event_time = torch.Tensor([self.slide_data[self.label_col][idx]])
        stage = torch.Tensor([self.stage_dict[self.slide_data['stage'][idx]]])
        c = torch.Tensor([self.slide_data['censorship'][idx]])
        slide_ids = self.patient_dict[case_id]

        if type(self.data_dir) == dict:
            source = self.slide_data['oncotree_code'][idx]
            data_dir = self.data_dir[source]
        else:
            data_dir = self.data_dir

        if not self.use_h5:
            if self.data_dir:
                if self.mode == 'pathomic':
                    om = False
                    path_features = []
                    if om:
                        if len(slide_ids) == 1:
                            slide_id = slide_ids[0]
                            wsi_path = os.path.join(data_dir, 'pt_files', '{}.pt'.format(slide_id.removesuffix('.svs')))
                            wsi_bag = torch.load(wsi_path, map_location='cpu', weights_only=True)
                            path_features = wsi_bag
                        else:
                            for slide_id in slide_ids[:2]:
                                wsi_path = os.path.join(data_dir, 'pt_files', '{}.pt'.format(slide_id.removesuffix('.svs')))
                                wsi_bag = torch.load(wsi_path, map_location='cpu', weights_only=True)
                                path_features.append(wsi_bag)
                            path_features = torch.cat(path_features, dim=0)
                    else:
                        for slide_id in slide_ids:
                            wsi_path = os.path.join(data_dir, 'pt_files', '{}.pt'.format(slide_id.removesuffix('.svs')))
                            wsi_bag = self._load_wsi_bag(wsi_path)
                            path_features.append(wsi_bag)
                        path_features = torch.cat(path_features, dim=0)
                    genomic_features = torch.from_numpy(self.genomic_features.iloc[idx].to_numpy(dtype=np.float32))

                    return (path_features, genomic_features.unsqueeze(dim=0), label, event_time, c, stage)

                else:
                    raise NotImplementedError('Mode [%s] not implemented.' % self.mode)
            else:
                return slide_ids, label, event_time, c

class Generic_Split(Generic_MIL_Grade_Dataset):
    def __init__(self, slide_data, metadata, mode,
        signatures=None, data_dir=None, label_col=None, patient_dict=None, num_classes=2, stage_dict=None):
        self.use_h5 = False
        self.cache_wsi = False
        self._wsi_cache = {}
        self.slide_data = slide_data
        self.metadata = metadata
        self.mode = mode
        self.data_dir = data_dir
        self.num_classes = num_classes
        self.label_col = label_col
        self.patient_dict = patient_dict
        self.stage_dict = stage_dict
        self.stage_num = len(stage_dict)
        # Index balanced class IDs by stage_idx (not survival label) for true grade-balanced sampling
        self.slide_cls_ids = [[] for _ in range(self.stage_num)]
        for i in range(self.stage_num):
            self.slide_cls_ids[i] = np.where(self.slide_data['stage_idx'].to_numpy() == i)[0]

        ### --> Initializing genomic features in Generic Split
        self.genomic_features = self.slide_data.drop(self.metadata, axis=1)
        #print("1\self.genomic_features",self.genomic_features)
        self.signatures = signatures
        omic_suffixes = ('_rnaseq', '_mut', '_methy', '_cnv')
        ordered_cols = [c for suf in omic_suffixes for c in self.genomic_features.columns if str(c).endswith(suf)]
        if len(ordered_cols) != self.genomic_features.shape[1]:
            raise ValueError('Genomic feature columns must end with {}; got {} columns, matched {}'.format(
                omic_suffixes, self.genomic_features.shape[1], len(ordered_cols)))
        self.genomic_features = self.genomic_features[ordered_cols]
        self.genomic_dim = np.cumsum([sum(str(c).endswith(suf) for c in ordered_cols) for suf in omic_suffixes]).tolist()
        self.slide_data.reset_index(inplace=True)
        print(slide_data.shape)

    def __len__(self):
        return len(self.slide_data)

    def get_scaler(self):
        print(self.genomic_features.shape)
        scaler_rnaseq = StandardScaler().fit(self.genomic_features.iloc[:, :self.genomic_dim[0]])
        scaler_mut = StandardScaler().fit(self.genomic_features.iloc[:, self.genomic_dim[0]:self.genomic_dim[1]])
        scaler_methy = StandardScaler().fit(self.genomic_features.iloc[:, self.genomic_dim[1]:self.genomic_dim[2]])
        scaler_cnv = StandardScaler().fit(self.genomic_features.iloc[:, self.genomic_dim[2]:self.genomic_dim[3]])

        return {'rnaseq': scaler_rnaseq, 'mut': scaler_mut, 'methy': scaler_methy, 'cnv': scaler_cnv}

    def apply_scaler(self, scalers: dict = None):
        scaler_rna = scalers['rnaseq'].transform(self.genomic_features.iloc[:, :self.genomic_dim[0]])
        scaler_mut = scalers['mut'].transform(self.genomic_features.iloc[:, self.genomic_dim[0]:self.genomic_dim[1]])
        scaler_methy = scalers['methy'].transform(self.genomic_features.iloc[:, self.genomic_dim[1]:self.genomic_dim[2]])
        scaler_cnv = scalers['cnv'].transform(self.genomic_features.iloc[:, self.genomic_dim[2]:self.genomic_dim[3]])
        transformed_omic = np.hstack([scaler_rna, scaler_mut, scaler_methy, scaler_cnv])
        transformed = pd.DataFrame(transformed_omic)
        transformed.columns = self.genomic_features.columns
        self.genomic_features = transformed



def build_parser():
    parser = argparse.ArgumentParser(description='Configurations for Stage/Grade Classification on TCGA Data.')
    ### Checkpoint + Misc. Pathing Parameters
    parser.add_argument('--data_root_dir', type=str, default='./data',
                        help='Data directory to WSI features (extracted via CLAM)')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Optional override directory for multi-omic CSV/ZIP files')
    parser.add_argument('--num_workers', type=int, default=-1,
                        help='DataLoader num_workers (-1: auto, 0 on Windows, 4 on CUDA Linux/macOS)')
    parser.add_argument('--seed', type=int, default=1, help='Random seed for reproducible experiment (default: 1)')
    parser.add_argument('--k', type=int, default=5, help='Number of folds (default: 5)')
    parser.add_argument('--k_start', type=int, default=-1, help='Start fold (Default: -1, fold 0)')
    parser.add_argument('--k_end', type=int, default=-1, help='End fold (Default: -1, fold k)')
    parser.add_argument('--results_dir', type=str, default='./results_cls', help='Results directory (Default: ./results_cls)')
    parser.add_argument('--which_splits', type=str, default='5foldcv',
                        help='Which splits folder to use in ./splits/ (Default: ./splits/5foldcv)')
    parser.add_argument('--split_dir', type=str, default='tcga_brca',
                        help='Which cancer type within ./splits/<which_splits> to use for training (Default: tcga_brca)')
    parser.add_argument('--log_data', action=argparse.BooleanOptionalAction, default=True, help='Log data using tensorboard')
    parser.add_argument('--overwrite', action='store_true', default=False,
                        help='Whether or not to overwrite experiments (if already ran)')
    parser.add_argument('--task_type', type=str, default='survival', choices=['multi_task', 'survival'],
                        help='Multi task or survival')
    parser.add_argument('--alignment', action=argparse.BooleanOptionalAction, default=True,
                        help='Using adversarial training to align feature (use --no-alignment to disable)')

    ### Model Parameters.
    parser.add_argument('--model_type', type=str, default='cmaf', help='Type of model (Default: cmaf)')
    parser.add_argument('--mode', type=str, choices=['omic', 'path', 'pathomic', 'pathomic_fast', 'cluster', 'coattn'],
                        default='pathomic', help='Specifies which modalities to use / collate function in dataloader.')
    parser.add_argument('--fusion', type=str, choices=['None', 'concat', 'bilinear'], default='concat',
                        help='Type of fusion. (Default: concat).')
    parser.add_argument('--apply_sig', action='store_true', default=False,
                        help='Use genomic features as signature embeddings.')
    parser.add_argument('--apply_sigfeats', action='store_true', default=False,
                        help='Use genomic features as tabular features.')
    parser.add_argument('--drop_out', action=argparse.BooleanOptionalAction, default=True, help='Enable dropout (p=0.25)')
    parser.add_argument('--model_size_wsi', type=str, default='big', help='Network size of AMIL model')
    parser.add_argument('--model_size_omic', type=str, default='big', help='Network size of SNN model')

    parser.add_argument('--n_classes', type=int, default=4)

    ### PORPOISE
    parser.add_argument('--apply_mutsig', action='store_true', default=False)
    parser.add_argument('--gate_path', action='store_true', default=False)
    parser.add_argument('--gate_omic', action='store_true', default=False)
    parser.add_argument('--scale_dim1', type=int, default=8)
    parser.add_argument('--scale_dim2', type=int, default=8)
    parser.add_argument('--skip', action='store_true', default=False)
    parser.add_argument('--dropinput', type=float, default=0.0)
    parser.add_argument('--path_input_dim', type=int, default=1024)
    parser.add_argument('--use_mlp', action='store_true', default=False)

    ### Optimizer Parameters + Classification Loss Function
    parser.add_argument('--opt', type=str, choices=['adam', 'adamw', 'sgd'], default='adam')
    parser.add_argument('--scheduler', type=str, choices=['step', 'cosine'], default='step')
    parser.add_argument('--warmup_epochs', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=1, help='Batch Size (Default: 1, due to varying bag sizes)')
    parser.add_argument('--gc', type=int, default=32, help='Gradient Accumulation Step.')
    parser.add_argument('--max_epochs', type=int, default=20, help='Maximum number of epochs to train (default: 20)')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate (default: 2e-4)')
    parser.add_argument('--bag_loss', type=str, choices=['svm', 'ce', 'ce_surv', 'nll_surv'], default='nll_surv',
                        help='slide-level classification loss function (default: nll_surv)')
    parser.add_argument('--label_frac', type=float, default=1.0, help='fraction of training labels (default: 1.0)')
    parser.add_argument('--reg', type=float, default=1e-5, help='L2-regularization weight decay (default: 1e-5)')
    parser.add_argument('--alpha_surv', type=float, default=0.0, help='How much to weigh uncensored patients')
    parser.add_argument('--reg_type', type=str, choices=['None', 'omic', 'pathomic'], default='None',
                        help='Which network submodules to apply L1-Regularization (default: None)')
    parser.add_argument('--lambda_reg', type=float, default=1e-4, help='L1-Regularization Strength (Default 1e-4)')
    parser.add_argument('--omic_dropout', type=float, default=0.25, help='Dropout rate in genomic SNN blocks')
    parser.add_argument('--label_smoothing', type=float, default=0.0, help='Label smoothing for CrossEntropyLoss')
    parser.add_argument('--class_weight', action='store_true', default=False, help='Use inverse-frequency class weights in CE loss')
    parser.add_argument('--use_5fold', action='store_true', default=False, help='Run stratified K-fold CV instead of single 80/20 split')
    parser.add_argument('--select_metric', type=str, choices=['acc', 'macro_f1'], default='acc', help='Metric used to save best.pt')
    parser.add_argument('--grad_clip', type=float, default=0.0, help='Max gradient norm (0 disables)')
    parser.add_argument('--amp', action='store_true', default=False, help='Enable CUDA AMP')
    parser.add_argument('--cache_wsi', action='store_true', default=False, help='Cache loaded WSI .pt files in RAM')
    parser.add_argument('--weighted_sample', action=argparse.BooleanOptionalAction, default=True, help='Enable stage-balanced weighted sampling')
    parser.add_argument('--early_stopping', action='store_true', default=False, help='Enable early stopping')

    ### CLAM-Specific Parameters
    parser.add_argument('--bag_weight', type=float, default=0.7,
                        help='clam: weight coefficient for bag-level loss (default: 0.7)')
    parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')
    return parser


def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def validate_classification_epoch(model, loader, device, loss_fn, cls_loss, use_amp=False):
    model.eval()
    val_loss_stage = 0.
    y_true, y_pred = [], []
    amp_enabled = bool(use_amp and device.type == 'cuda')
    with torch.no_grad():
        for data_WSI, data_omic, label, event, c, stage in loader:
            data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
            stage = stage.to(device)
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                predict, modality_pred, modality_label = model(x_path=data_WSI, x_omic=data_omic)
            predict_f32 = predict.float()
            loss_stage = loss_fn(predict_f32, stage)
            val_loss_stage += loss_stage.item()
            y_true.extend(stage.detach().cpu().numpy().tolist())
            y_pred.extend(predict_f32.argmax(dim=1).detach().cpu().numpy().tolist())
    val_loss_stage /= max(len(loader), 1)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    val_acc = float(np.mean(y_true_arr == y_pred_arr)) if len(y_true_arr) else 0.0
    val_bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr)) if len(y_true_arr) else 0.0
    val_macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)) if len(y_true_arr) else 0.0
    return val_loss_stage, val_acc, val_bal_acc, val_macro_f1, y_true_arr, y_pred_arr


def _build_scheduler(optimizer, args):
    if args.scheduler == 'cosine':
        warmup = max(0, int(args.warmup_epochs))
        def _lr_lambda(ep):
            if warmup > 0 and ep < warmup:
                return float(ep + 1) / float(warmup)
            denom = max(args.max_epochs - warmup, 1)
            progress = min(max(ep - warmup, 0) / float(denom), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5, last_epoch=-1)


def train_one_split(train_split, val_split, args, device, fold_id=None, stage_list=None):
    seed_torch(args.seed + (0 if fold_id is None else int(fold_id)))
    if hasattr(train_split, 'set_cache_wsi'):
        train_split.set_cache_wsi(args.cache_wsi)
    if hasattr(val_split, 'set_cache_wsi'):
        val_split.set_cache_wsi(args.cache_wsi)

    args.omic_input_dim = train_split.genomic_features.shape[1]
    model_dict = {
        'omic_input_dim': args.omic_input_dim, 'fusion': args.fusion, 'n_classes': train_split.stage_num,
        'gate_path': args.gate_path, 'gate_omic': args.gate_omic, 'scale_dim1': args.scale_dim1,
        'scale_dim2': args.scale_dim2, 'skip': args.skip, 'dropinput': args.dropinput,
        'path_input_dim': args.path_input_dim, 'use_mlp': args.use_mlp, 'stage_num': train_split.stage_num,
        'omic_dropout': args.omic_dropout,
    }
    model = CMAF_cls(**model_dict)

    class_weights = None
    if args.class_weight:
        counts = np.array([max(len(train_split.slide_cls_ids[i]), 1) for i in range(train_split.stage_num)], dtype=np.float32)
        inv = counts.sum() / (train_split.stage_num * counts)
        class_weights = torch.tensor(inv, dtype=torch.float32, device=device)

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    cls_loss = torch.nn.CrossEntropyLoss()

    if args.reg_type == 'omic':
        reg_fn = l1_reg_omic
    elif args.reg_type == 'pathomic':
        reg_fn = l1_reg_modules
    else:
        reg_fn = None

    if hasattr(model, "relocate"):
        model.relocate()
    else:
        model = model.to(device)

    optimizer = get_optim(model, args)
    schedular = _build_scheduler(optimizer, args)
    use_amp = bool(args.amp and device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if device.type == 'cuda' else None

    num_workers = None if args.num_workers < 0 else args.num_workers
    train_loader = get_split_loader(train_split, training=True, testing=args.testing,
                                    weighted=args.weighted_sample, mode=args.mode, batch_size=args.batch_size,
                                    num_workers=num_workers)
    val_loader = get_split_loader(val_split, testing=args.testing, mode=args.mode, batch_size=args.batch_size,
                                  num_workers=num_workers)

    prefix = '' if fold_id is None else 'fold_{}_'.format(fold_id)
    best_ckpt = os.path.join(args.results_dir, '{}best.pt'.format(prefix))
    best_score = -1.0
    best_val_loss = float('inf')
    patience = 6
    patience_counter = 0
    history = []

    def _opt_step(accum_count):
        if reg_fn is not None and args.lambda_reg > 0:
            reg_loss = reg_fn(model) * (args.lambda_reg * (float(accum_count) / float(args.gc)))
            if scaler is not None and use_amp:
                scaler.scale(reg_loss).backward()
            else:
                reg_loss.backward()
        if scaler is not None and use_amp:
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    total_steps = max(args.max_epochs * len(train_loader), 1)
    for epoch in range(args.max_epochs):
        model.train()
        train_loss_stage = 0.
        train_loss = 0.
        pos = 0
        total = 0
        accum_count = 0

        for batch_id, (data_WSI, data_omic, label, event, c, stage) in enumerate(train_loader):
            p = float(batch_id + epoch * len(train_loader)) / total_steps
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            T = 1.0 / (batch_id + 1)
            data_WSI, data_omic = data_WSI.to(device), data_omic.to(device)
            stage = stage.to(device)
            with torch.amp.autocast('cuda', enabled=use_amp):
                predict, modality_pred, modality_label = model(x_path=data_WSI, x_omic=data_omic, alpha=alpha)
            modality_label = modality_label.to(device)
            predict_f32 = predict.float()
            pos += predict_f32.argmax(dim=1).eq(stage).sum().item()
            total += stage.shape[0]
            loss_stage = loss_fn(predict_f32, stage)
            loss_modality = cls_loss(modality_pred.float(), modality_label) if args.alignment else 0.0
            loss = loss_stage + T * loss_modality
            loss_value = loss.item()

            if reg_fn is None or args.lambda_reg <= 0:
                loss_reg_value = 0.0
            else:
                with torch.no_grad():
                    loss_reg_val = reg_fn(model) * args.lambda_reg
                    loss_reg_value = loss_reg_val.item() if torch.is_tensor(loss_reg_val) else float(loss_reg_val)
            train_loss_stage += loss_stage.item()
            train_loss += loss_value + loss_reg_value

            loss = loss / args.gc
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_count += 1

            if (batch_id + 1) % args.gc == 0:
                _opt_step(accum_count)
                accum_count = 0

        if accum_count > 0:
            _opt_step(accum_count)

        train_loss_stage /= max(len(train_loader), 1)
        train_loss /= max(len(train_loader), 1)
        stage_acc = pos / max(total, 1)
        schedular.step()

        val_loss_stage, val_acc, val_bal_acc, val_macro_f1, _, _ = validate_classification_epoch(
            model, val_loader, device, loss_fn, cls_loss, use_amp=use_amp)
        lr = optimizer.param_groups[0]['lr']
        history.append({
            'epoch': epoch, 'lr': lr, 'train_loss': train_loss, 'train_acc': stage_acc,
            'val_loss': val_loss_stage, 'val_acc': val_acc, 'val_bal_acc': val_bal_acc,
            'val_macro_f1': val_macro_f1,
        })
        tag = '' if fold_id is None else '[Fold {}] '.format(fold_id)
        print('{}Epoch: {}, lr: {:.6g}, tr_loss: {:.4f}, tr_acc: {:.4f}, val_loss: {:.4f}, val_acc: {:.4f}, val_bal_acc: {:.4f}, val_macro_f1: {:.4f}'.format(
            tag, epoch, lr, train_loss, stage_acc, val_loss_stage, val_acc, val_bal_acc, val_macro_f1))

        score = val_macro_f1 if args.select_metric == 'macro_f1' else val_acc
        improved = (score > best_score) or (score == best_score and val_loss_stage < best_val_loss)
        if improved:
            best_score = score
            best_val_loss = val_loss_stage
            patience_counter = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience_counter += 1

        if args.early_stopping and patience_counter >= patience and epoch + 1 >= 10:
            print('{}Early stopping at epoch {}'.format(tag, epoch))
            break

    pd.DataFrame(history).to_csv(os.path.join(args.results_dir, '{}val_metrics.csv'.format(prefix)), index=False)
    if os.path.isfile(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    val_loss_stage, val_acc, val_bal_acc, val_macro_f1, y_true_arr, y_pred_arr = validate_classification_epoch(
        model, val_loader, device, loss_fn, cls_loss, use_amp=use_amp)
    all_slide_ids = val_loader.dataset.slide_data['slide_id'].tolist()
    if hasattr(val_loader.sampler, 'indices'):
        slide_ids = [all_slide_ids[int(idx)] for idx in val_loader.sampler.indices]
    else:
        slide_ids = all_slide_ids
    slide_ids = slide_ids[:len(y_true_arr)]
    inv_stage = {idx: name for idx, name in enumerate(stage_list)} if stage_list else {}
    oof_rows = []
    for i, sid in enumerate(slide_ids):
        oof_rows.append({
            'fold': 0 if fold_id is None else fold_id,
            'patient_id': sid,
            'true_idx': int(y_true_arr[i]),
            'pred_idx': int(y_pred_arr[i]),
            'true_stage': inv_stage.get(int(y_true_arr[i]), str(y_true_arr[i])),
            'pred_stage': inv_stage.get(int(y_pred_arr[i]), str(y_pred_arr[i])),
        })
    per_class_recall = {}
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(train_split.stage_num)))
    for i in range(train_split.stage_num):
        name = inv_stage.get(i, str(i))
        denom = int(cm[i].sum())
        per_class_recall[name] = float(cm[i, i] / denom) if denom > 0 else 0.0
    fold_summary = {
        'fold': 0 if fold_id is None else fold_id,
        'val_loss': float(val_loss_stage),
        'val_acc': float(val_acc),
        'val_bal_acc': float(val_bal_acc),
        'val_macro_f1': float(val_macro_f1),
    }
    for name, rec in per_class_recall.items():
        fold_summary['recall_' + name] = rec
    return fold_summary, oof_rows, y_true_arr, y_pred_arr


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.task = '_'.join(args.split_dir.split('_')[:2]) + '_survival'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_torch(args.seed)
    user_dataset_path = args.dataset_path
    args = get_custom_exp_code(args)
    if user_dataset_path:
        args.dataset_path = user_dataset_path

    if 'survival' not in args.task:
        raise NotImplementedError
    study = '_'.join(args.task.split('_')[:2])
    if study == 'tcga_luad' or study == 'tcga_lusc':
        combined_study = 'tcga_lung'
    else:
        combined_study = study

    study_dir = '%s_20x_features' % combined_study
    csv_path = os.path.join(args.dataset_path, '%s_all_clean.zip' % study)
    print('csvpath', csv_path)
    if not os.path.isfile(csv_path):
        hint = " (hint: pass --apply_mutsig or --dataset_path)" if not args.apply_mutsig and os.path.isdir('./datasets_csv_mutsig') else ""
        raise FileNotFoundError("Dataset CSV not found: {}{}".format(csv_path, hint))

    dataset = Generic_MIL_Grade_Dataset(csv_path=csv_path,
                                        mode=args.mode,
                                        apply_sig=args.apply_sig,
                                        data_dir=os.path.join(args.data_root_dir, study_dir),
                                        shuffle=False,
                                        seed=args.seed,
                                        print_info=True,
                                        patient_strat=False,
                                        n_bins=4,
                                        label_col='survival_months')
    print('Stage mapping:', dataset.stage_dict)

    os.makedirs(args.results_dir, exist_ok=True)
    if args.use_5fold:
        folds = dataset.return_kfold_splits(n_splits=args.k)
        summaries, all_oof, all_true, all_pred = [], [], [], []
        for f_idx, (tr_split, va_split) in enumerate(folds):
            print('\n================ Fold {} / {} ================'.format(f_idx + 1, args.k))
            fs, oof, yt, yp = train_one_split(tr_split, va_split, args, device, fold_id=f_idx, stage_list=dataset.stage_list)
            summaries.append(fs)
            all_oof.extend(oof)
            all_true.extend(yt.tolist())
            all_pred.extend(yp.tolist())
        sum_df = pd.DataFrame(summaries)
        sum_df.to_csv(os.path.join(args.results_dir, 'summary_5fold.csv'), index=False)
        pd.DataFrame(all_oof).to_csv(os.path.join(args.results_dir, 'oof_predictions.csv'), index=False)
        print('\n================ 5-Fold Stratified CV Summary ================')
        print(sum_df.to_string(index=False))
        print('Mean val_acc: {:.4f} +/- {:.4f}'.format(sum_df['val_acc'].mean(), sum_df['val_acc'].std(ddof=0)))
        print('Mean val_bal_acc: {:.4f} +/- {:.4f}'.format(sum_df['val_bal_acc'].mean(), sum_df['val_bal_acc'].std(ddof=0)))
        print('Mean val_macro_f1: {:.4f} +/- {:.4f}'.format(sum_df['val_macro_f1'].mean(), sum_df['val_macro_f1'].std(ddof=0)))
        label_ids = list(range(len(dataset.stage_list)))
        print('\nOverall Out-of-Fold Classification Report:')
        print(classification_report(all_true, all_pred, labels=label_ids, target_names=dataset.stage_list, digits=4, zero_division=0))
        print('Overall OOF Confusion Matrix (rows=true, cols=pred):')
        print(pd.DataFrame(confusion_matrix(all_true, all_pred, labels=label_ids), index=dataset.stage_list, columns=dataset.stage_list))
    else:
        label_ids = list(range(len(dataset.stage_list)))
        tr_split, va_split = dataset.return_splits()
        fs, oof, yt, yp = train_one_split(tr_split, va_split, args, device, fold_id=None, stage_list=dataset.stage_list)
        pd.DataFrame(oof).to_csv(os.path.join(args.results_dir, 'result{}.csv'.format(args.max_epochs)), index=False)
        print('\nClassification Report:')
        print(classification_report(yt, yp, labels=label_ids, target_names=dataset.stage_list, digits=4, zero_division=0))


if __name__ == '__main__':
    main()
    

