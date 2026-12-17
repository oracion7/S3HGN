import os
from time import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score
from torch import nn, optim

import world
import multiprocessing

try:
    from cppimport import imp_from_filepath
    from os.path import join, dirname

    path = join(dirname(__file__), "./sources/sampling.cpp")
    sampling = imp_from_filepath(path)
    sampling.seed(world.seed)
    sample_ext = True
except:
    print("Cpp extension not loaded")
    sample_ext = False


class BPRLoss:
    def __init__(self,
                 model):
        self.model = model
        self.weight_decay = world.lambda2
        self.lambda1 = world.config['lambda1']

        self.lr = world.lr
        self.opt = optim.Adam(model.parameters(), lr=self.lr)

    def stageOne(self, users, pos, neg, tau, hard):
        gating_dist, embs = None, None
        if world.model_name == "S3HGN_None":
            loss, reg_loss, gating_dist, embs = self.model.bpr_loss(users, pos, neg, tau, hard)
            reg_loss = reg_loss * self.weight_decay
            loss = loss + reg_loss

        if world.model_name == "S3HGN":
            loss, reg_loss, gating_dist, embs = self.model.bpr_loss(users, pos, neg, tau, hard)
            ssl_user, ssl_item = self.model.ssl_loss(users, pos)
            ssl_loss = (ssl_user + ssl_item) * self.lambda1
            reg_loss = reg_loss * self.weight_decay
            loss = loss + reg_loss + ssl_loss

        if world.model_name == "HMLET":
            loss, reg_loss, gating_dist, embs = self.model.bpr_loss(users, pos, neg, tau, hard)
            reg_loss = reg_loss * self.weight_decay
            loss = loss + reg_loss

        if world.model_name == "LightGCN":
            loss, reg_loss = self.model.bpr_loss(users, pos, neg)
            reg_loss = reg_loss * self.weight_decay
            loss = loss + reg_loss

        if world.model_name == "BPR":
            loss, reg_loss = self.model.bpr_loss(users, pos, neg)
            reg_loss = reg_loss * self.weight_decay
            loss = loss + reg_loss

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        return loss.cpu().item(), gating_dist, embs

    def stageOneSGL(self, users, pos, neg, tau, hard, graph1, graph2):
        gating_dist, embs = None, None
        if world.model_name == "SGL":
            loss, reg_loss = self.model.bpr_loss(users, pos, neg)
            ssl_user, ssl_item = self.model.ssl_loss(users, pos, graph1, graph2)
            ssl_loss = (ssl_user + ssl_item) * self.lambda1
            reg_loss = reg_loss * self.weight_decay
            loss = loss + reg_loss + ssl_loss

        if world.model_name == "S3HGN_Aug":
            loss, reg_loss, gating_dist, embs = self.model.bpr_loss(users, pos, neg, tau, hard)
            ssl_user, ssl_item = self.model.ssl_loss(users, pos, tau, hard, graph1, graph2)
            ssl_loss = (ssl_user + ssl_item) * self.lambda1
            reg_loss = reg_loss * self.weight_decay
            loss = loss + reg_loss + ssl_loss

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        return loss.cpu().item(), gating_dist, embs


def get_masked_graph(trainUser, trainItem, aug_type, n_users, n_items, ssl_ratio):
    n_nodes = n_users + n_items

    # data augmentation type --- 0: Node Dropout; 1: Edge Dropout; 2: Random Walk
    # Node Dropout: drop users/items with probability ssl_ratio
    if aug_type == 0:
        drop_user_idx = np.random.choice(n_users, size=int(n_users * ssl_ratio), replace=False)
        drop_item_idx = np.random.choice(n_items, size=int(n_items * ssl_ratio), replace=False)
        indicator_user = np.ones(n_users, dtype=np.float32)
        indicator_item = np.ones(n_items, dtype=np.float32)
        indicator_user[drop_user_idx] = 0.
        indicator_item[drop_item_idx] = 0.
        # Build sparse diagonal matrices from the indicator vectors
        diag_indicator_user = sp.diags(indicator_user)
        diag_indicator_item = sp.diags(indicator_item)
        # Compress into a CSR matrix
        R = sp.csr_matrix(
            (np.ones_like(trainUser, dtype=np.float32), (trainUser, trainItem)),
            shape=(n_users, n_items))

        R_prime = diag_indicator_user.dot(R).dot(diag_indicator_item)
        (user_np_keep, item_np_keep) = R_prime.nonzero()
        ratings_keep = R_prime.data
        tmp_adj = sp.csr_matrix((ratings_keep, (user_np_keep, item_np_keep + n_users)),
                                shape=(n_nodes, n_nodes))
    if aug_type in [1, 2]:
        keep_idx = np.random.choice(len(trainUser), size=int(len(trainUser) * (1 - ssl_ratio)),
                                    replace=False)
        user_np = np.array(trainUser)[keep_idx]
        item_np = np.array(trainItem)[keep_idx]
        ratings = np.ones_like(user_np, dtype=np.float32)
        tmp_adj = sp.csr_matrix((ratings, (user_np, np.int32(item_np) + np.int32(n_users))), shape=(n_nodes, n_nodes))

    adj_mat = tmp_adj + tmp_adj.T

    # pre adjcency matrix
    rowsum = np.array(adj_mat.sum(1))
    d_inv = np.power(rowsum, -0.5).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat_inv = sp.diags(d_inv)
    norm_adj_tmp = d_mat_inv.dot(adj_mat)
    adj_matrix = norm_adj_tmp.dot(d_mat_inv)
    adj_matrix = adj_matrix.tocsr()
    graph = convert_sp_mat_to_sp_tensor(adj_matrix)
    graph = graph.coalesce().to(world.device)
    return graph


def convert_sp_mat_to_sp_tensor(X):
    coo = X.tocoo().astype(np.float32)
    row = torch.Tensor(coo.row).long()
    col = torch.Tensor(coo.col).long()
    index = torch.stack([row, col])
    data = torch.FloatTensor(coo.data)
    return torch.sparse.FloatTensor(index, data, torch.Size(coo.shape))


def UniformSample_original(dataset, neg_ratio=1):
    allPos = dataset.allPos
    start = time()
    if sample_ext:
        S = sampling.sample_negative(dataset.n_users, dataset.m_items,
                                     dataset.trainDataSize, allPos, neg_ratio)

    else:
        S = UniformSample_original_python(dataset)
        users = torch.Tensor(S[:, 0]).long()
        posItems = torch.Tensor(S[:, 1]).long()
        negItems = torch.Tensor(S[:, 2]).long()
        return users, posItems, negItems


def UniformSample_original_python(dataset):
    """
    the original impliment of BPR Sampling in LightGCN
    :return:
        np.array
    """
    total_start = time()
    user_num = dataset.trainDataSize
    users = np.random.randint(0, dataset.n_users, user_num)
    allPos = dataset.allPos
    S = []
    sample_time1 = 0.
    sample_time2 = 0.
    for i, user in enumerate(users):
        start = time()
        posForUser = allPos[user]
        if len(posForUser) == 0:
            continue
        sample_time2 += time() - start
        posindex = np.random.randint(0, len(posForUser))
        positem = posForUser[posindex]
        while True:
            negitem = np.random.randint(0, dataset.m_items)
            if negitem in posForUser:
                continue
            else:
                break
        S.append([user, positem, negitem])
        end = time()
        sample_time1 += end - start
    total = time() - total_start
    return np.array(S)


class EarlyStopManager:

    def __init__(self, earlyStopPatience):

        self.earlyStopPatience = earlyStopPatience
        self.count = 0
        self.max_metric = 0

    def step(self, metric):

        if metric > self.max_metric:
            self.max_metric = metric
            self.count = 0
            return False, True
        else:
            self.count = self.count + 1
            if self.count > self.earlyStopPatience:
                return True, False
            return False, False


# ===================end samplers==========================
# =====================utils====================================

def set_seed(seed):
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def getFileName():
    if world.model_name == 'mf':
        file = f"mf-{world.dataset}-{world.config['latent_dim_rec']}.pth.tar"
    elif world.model_name == 'lgn':
        file = f"lgn-{world.dataset}-{world.config['lightGCN_n_layers']}-{world.config['latent_dim_rec']}.pth.tar"
    return os.path.join(world.FILE_PATH, file)


def minibatch(*tensors, **kwargs):
    batch_size = kwargs.get('batch_size', world.bpr_batch_size)

    if len(tensors) == 1:
        tensor = tensors[0]
        for i in range(0, len(tensor), batch_size):
            yield tensor[i:i + batch_size]
    else:
        for i in range(0, len(tensors[0]), batch_size):
            yield tuple(x[i:i + batch_size] for x in tensors)


def shuffle(*arrays, **kwargs):
    require_indices = kwargs.get('indices', False)

    if len(set(len(x) for x in arrays)) != 1:
        raise ValueError('All inputs to shuffle must be '
                         'the same length.')

    shuffle_indices = np.arange(len(arrays[0]))
    np.random.shuffle(shuffle_indices)

    if len(arrays) == 1:
        result = arrays[0][shuffle_indices]
    else:
        result = tuple(x[shuffle_indices] for x in arrays)

    if require_indices:
        return result, shuffle_indices
    else:
        return result


class timer:
    """
    Time context manager for code block
        with timer():
            do something
        timer.get()
    """
    from time import time
    TAPE = [-1]  # global time record
    NAMED_TAPE = {}

    @staticmethod
    def get():
        if len(timer.TAPE) > 1:
            return timer.TAPE.pop()
        else:
            return -1

    @staticmethod
    def dict(select_keys=None):
        hint = "|"
        if select_keys is None:
            for key, value in timer.NAMED_TAPE.items():
                hint = hint + f"{key}:{value:.2f}|"
        else:
            for key in select_keys:
                value = timer.NAMED_TAPE[key]
                hint = hint + f"{key}:{value:.2f}|"
        return hint

    @staticmethod
    def zero(select_keys=None):
        if select_keys is None:
            for key, value in timer.NAMED_TAPE.items():
                timer.NAMED_TAPE[key] = 0
        else:
            for key in select_keys:
                timer.NAMED_TAPE[key] = 0

    def __init__(self, tape=None, **kwargs):
        if kwargs.get('name'):
            timer.NAMED_TAPE[kwargs['name']] = timer.NAMED_TAPE[
                kwargs['name']] if timer.NAMED_TAPE.get(kwargs['name']) else 0.
            self.named = kwargs['name']
            if kwargs.get("group"):
                # TODO: add group function
                pass
        else:
            self.named = False
            self.tape = tape or timer.TAPE

    def __enter__(self):
        self.start = timer.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.named:
            timer.NAMED_TAPE[self.named] += timer.time() - self.start
        else:
            self.tape.append(timer.time() - self.start)


# ====================Metrics==============================
# =========================================================
def RecallPrecision_ATk(test_data, r, k):
    """
    test_data should be a list? cause users may have different amount of pos items. shape (test_batch, k)
    pred_data : shape (test_batch, k) NOTE: pred_data should be pre-sorted
    k : top-k
    """
    right_pred = r[:, :k].sum(1)
    precis_n = k
    recall_n = np.array([len(test_data[i]) for i in range(len(test_data))])
    recall = np.sum(right_pred / recall_n)
    precis = np.sum(right_pred) / precis_n
    return {'recall': recall, 'precision': precis}


def MRRatK_r(r, k):
    """
    Mean Reciprocal Rank
    """
    pred_data = r[:, :k]
    scores = np.log2(1. / np.arange(1, k + 1))
    pred_data = pred_data / scores
    pred_data = pred_data.sum(1)
    return np.sum(pred_data)


def NDCGatK_r(test_data, r, k):
    """
    Normalized Discounted Cumulative Gain
    rel_i = 1 or 0, so 2^{rel_i} - 1 = 1 or 0
    """
    assert len(r) == len(test_data)
    pred_data = r[:, :k]

    test_matrix = np.zeros((len(pred_data), k))
    for i, items in enumerate(test_data):
        length = k if k <= len(items) else len(items)
        test_matrix[i, :length] = 1
    max_r = test_matrix
    idcg = np.sum(max_r * 1. / np.log2(np.arange(2, k + 2)), axis=1)
    dcg = pred_data * (1. / np.log2(np.arange(2, k + 2)))
    dcg = np.sum(dcg, axis=1)
    idcg[idcg == 0.] = 1.
    ndcg = dcg / idcg
    ndcg[np.isnan(ndcg)] = 0.
    return np.sum(ndcg)


def AUC(all_item_scores, dataset, test_data):
    """
        design for a single user
    """
    r_all = np.zeros((dataset.m_items,))
    r_all[test_data] = 1
    r = r_all[all_item_scores >= 0]
    test_item_scores = all_item_scores[all_item_scores >= 0]
    return roc_auc_score(r, test_item_scores)


def getLabel(test_data, pred_data):
    r = []
    for i in range(len(test_data)):
        groundTrue = test_data[i]
        predictTopK = pred_data[i]
        pred = list(map(lambda x: x in groundTrue, predictTopK))
        pred = np.array(pred).astype("float")
        r.append(pred)
    return np.array(r).astype('float')

# ====================end Metrics=============================
# =========================================================
