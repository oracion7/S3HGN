import multiprocessing
import os
from os.path import join

import torch

from models import S3HGN, S3HGN_None, S3HGN_Aug, SGL, HMLET, LightGCN, BPR
from parse import parse_args

args = parse_args()

dataset = args.dataset
model_name = args.model

aug_type = args.aug_type
ssl_ratio = args.ssl_ratio

MODELS = {
    # The proposed model (Sec. 3) and its ablations (Sec. 4.3)
    "S3HGN": S3HGN.S3HGN,                # simplified SSL: twice dropout on the final representations
    "S3HGN_None": S3HGN_None.S3HGN_None,  # ablation: without the self-supervised auxiliary task
    "S3HGN_Aug": S3HGN_Aug.S3HGN_Aug,    # ablation: ND / ED / RW graph augmentation (--aug_type 0/1/2)
    # Baselines (Sec. 4.1.3)
    "BPR": BPR.BPR,
    "LightGCN": LightGCN.LightGCN,
    "SGL": SGL.SGL,                      # SGL-ND / SGL-ED / SGL-RW via --aug_type 0/1/2
    "HMLET": HMLET.HMLET,
}

# Model & Train Param
EPOCHS = args.epochs
SEED = args.seed
pretrain = True if args.pretrain else False
load_epoch = args.load_epoch
topks = eval(args.topks)
a_n_fold = args.a_n_fold
tensorboard = True if args.tensorboard else False

bpr_batch_size = args.bpr_batch
test_u_batch_size = args.testbatch
lr = args.lr
lambda2 = args.lambda2
drop_rate = args.drop_rate
addRatio = args.addRatio

config = {}
config['model'] = args.model
config['embedding_dim'] = args.embedding_dim
config['activation_function'] = args.non_linear_acti
config['dropout'] = args.dropout
config['keep_prob'] = args.keep_prob
config['a_split'] = args.a_split
config['gating_mlp_dims'] = [128, 2]
config['dataset'] = args.dataset

# LightGCN
config['lightGCN_n_layers'] = args.layer
config['A_split'] = False
config['pretrain'] = args.pretrain

# Simplified self-supervised learning (Sec. 3.3)
config['gamma'] = args.gamma          # temperature of InfoNCE (Eq. 19-20)
config['lambda1'] = args.lambda1      # weight of the self-supervised loss (Eq. 24)
config['ssl_ratio'] = args.ssl_ratio  # augmentation probability (S3HGN_Aug / SGL only)
config['aug_type'] = args.aug_type    # 0: ND, 1: ED, 2: RW (S3HGN_Aug / SGL only)

config['drop_rate'] = args.drop_rate  # dropout rate of the simplified augmentation (Eq. 17-18)
config['addRatio'] = args.addRatio

print('=' * 30)
print('Model:', model_name)
print('Model config:', config)
print('Dataset:', dataset)
print("EPOCHS:", EPOCHS)
print("Pretrain:", pretrain)
print("BPR batch size:", bpr_batch_size)
print("Test batch size:", test_u_batch_size)
print("Test topks:", topks)
print("N fold:", a_n_fold)
print("Tensorboard:", tensorboard)
print('=' * 30)

# Gumbel-Softmax Param (the temperature tau of the STGS in Eq. 13)
tau_start = args.tau_start
tau_min = args.tau_min
tau_decay = args.tau_decay
tau_decay_epoch = args.tau_decay_epoch
config['division_noise'] = args.division_noise
train_hard = False
test_hard = True

# PATH
ROOT_PATH = "./"
DATA_PATH = join(ROOT_PATH, 'data', args.dataset)
SAVE_FILE_PATH = join(ROOT_PATH, args.save_checkpoints_path, model_name, dataset)
LOAD_FILE_PATH = join(ROOT_PATH, args.save_checkpoints_path, model_name, dataset, args.pretrained_checkpoint_name)
EXCEL_PATH = join(ROOT_PATH, args.save_excel_path)
BOARD_PATH = join(ROOT_PATH, 'tensorboard')

print('=' * 30)
print('DATA PATH:', DATA_PATH)
print('SAVE FILE PATH:', SAVE_FILE_PATH)
print('LOAD FILE PATH:', LOAD_FILE_PATH)
print('EXCEL PATH:', EXCEL_PATH)
print('BOARD PATH:', BOARD_PATH)
print('=' * 30)

# Making folder
os.makedirs(SAVE_FILE_PATH, exist_ok=True)
os.makedirs(EXCEL_PATH, exist_ok=True)
os.makedirs(BOARD_PATH, exist_ok=True)

# GPU
print('=' * 30)
print('Cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    GPU_NUM = args.gpu_num
    device = torch.device(f'cuda:{GPU_NUM}')
    torch.cuda.set_device(device)
    print('CUDA device:', torch.cuda.current_device())
# else:
# device = torch.device('cpu')
print('=' * 30)

# Multi-processing
multicore = args.multicore
CORES = multiprocessing.cpu_count() // 2
print('=' * 30)
print("Multicore:", multicore)
print("CORES:", CORES)
print('=' * 30)

# Excel results dict
excel_results_valid = {}
excel_results_valid['Model'] = []
excel_results_valid['Dataset'] = []
excel_results_valid['Epochs'] = []
excel_results_valid['Precision'] = []
excel_results_valid['Recall(HR)'] = []
excel_results_valid['Ndcg'] = []

excel_results_test = {}
excel_results_test['Model'] = []
excel_results_test['Dataset'] = []
excel_results_test['Epochs'] = []
excel_results_test['Precision'] = []
excel_results_test['Recall(HR)'] = []
excel_results_test['Ndcg'] = []
