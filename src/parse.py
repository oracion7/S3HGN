import argparse


def parse_args():
    parser = argparse.ArgumentParser()

    # Model

    parser.add_argument('--addRatio', type=float, default=0, help='Robustness to Noisy Interactions.')

    parser.add_argument('--model', type=str, default="S3HGN",
                        choices={"S3HGN", "S3HGN_None", "S3HGN_Aug", "SGL", "LightGCN", "HMLET", "BPR"},
                        help="model type")
    parser.add_argument('--embedding_dim', type=int, default=64,
                        help="the embedding size")

    parser.add_argument('--non_linear_acti', type=str, default="elu",
                        choices={"relu", "leaky-relu", "elu"},
                        help="activation function to use in non-linear aggregation")
    parser.add_argument('--dropout', type=int, default=1,
                        help="using the dropout or not")
    parser.add_argument('--keep_prob', type=float, default=0.6,
                        help="keep probability of the graph edge dropout")

    # Simplified self-supervised learning (Sec. 3.3)

    parser.add_argument('--lambda1', type=float, default=1e-5,
                        help='weight of the self-supervised contrastive loss (Eq. 24).')
    parser.add_argument('--ssl_ratio', type=float, default=0.5,
                        help='probability of ssl data augmentation (S3HGN_Aug / SGL only).')
    parser.add_argument('--gamma', type=float, default=0.5,
                        help='temperature of InfoNCE (Eq. 19-20).')
    parser.add_argument('--layer', type=int, default=3,
                        help="the layer num of lightGCN")
    parser.add_argument('--aug_type', type=float, default=0,
                        help='data augmentation type: 0 ND, 1 ED, 2 RW (S3HGN_Aug / SGL only).')

    parser.add_argument('--drop_rate', type=float, default=0.5,
                        help="dropout rate of the simplified augmentation (Eq. 17-18)")

    # Dataset
    parser.add_argument('--dataset', type=str, default='ciao',
                        choices={"gowalla", "yelp2018", "amazon-book", 'ciao', 'lastfm', 'douban', 'yelp', 'epinions', 'cb12'},
                        help="dataset")
    parser.add_argument('--bpr_batch', type=int, default=2048,
                        help="the batch size for bpr loss training procedure")

    # Gumbel-Softmax (the temperature tau of the STGS in Eq. 13)
    parser.add_argument('--tau_start', type=float, default=0.7,
                        help='start temperature')
    parser.add_argument('--tau_min', type=float, default=0.01,
                        help='min temperature')
    parser.add_argument('--tau_decay', type=float, default=0.005,
                        help='value of temperature decay')
    parser.add_argument('--tau_decay_epoch', type=int, default=1,
                        help='epoch to apply temperature decay')
    parser.add_argument('--division_noise', type=float, default=3,
                        help="division number of noise")

    # Train
    parser.add_argument('--epochs', type=int, default=10000,
                        help='train epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help="the learning rate")
    parser.add_argument('--lambda2', type=float, default=1e-4,
                        help="the L2 regularization coefficient (Eq. 24)")

    # Test
    parser.add_argument('--topks', nargs='?', default="[5,10,20,30,40,50]",
                        help="@k test list")
    parser.add_argument('--testbatch', type=int, default=100,
                        help="the batch size of users for testing")
    parser.add_argument('--a_split', default=0,
                        help="split large adj matrix or not")
    parser.add_argument('--a_n_fold', type=int, default=100,
                        help="the fold num used to split large adj matrix")

    # Util
    parser.add_argument('--pretrain', type=int, default=0,
                        help='using pretrained weight or not')
    parser.add_argument('--pretrained_checkpoint_name', type=str, default='',
                        help='file name of pretrained model')
    parser.add_argument('--load_epoch', type=int, default=1,
                        help='epoch of pretrained model')
    parser.add_argument('--seed', type=int, default=2020,
                        help='random seed')
    parser.add_argument('--multicore', type=int, default=0,
                        help='using multiprocessing or not')
    parser.add_argument('--gpu_num', type=int, default=0,
                        help='gpu number')
    parser.add_argument('--save_checkpoints_path', type=str, default="checkpoints",
                        help="path to save weights")
    parser.add_argument('--save_excel_path', type=str, default="excel",
                        help="path to save eval files")
    parser.add_argument('--tensorboard', type=int, default=0,
                        help="enable tensorboard")

    return parser.parse_args()
