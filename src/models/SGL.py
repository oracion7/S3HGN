import world
import torch
from torch import nn
import numpy as np
import torch.nn.functional as F



class BasicModel(nn.Module):
    def __init__(self):
        super(BasicModel, self).__init__()

    def getUsersRating(self, users):
        raise NotImplementedError


class SGL(BasicModel):
    """SGL baseline (Wu et al., SIGIR 2021): LightGCN encoder + contrastive
    self-supervised task on two graph-augmented views (SGL-ND / SGL-ED / SGL-RW
    via --aug_type)."""
    def __init__(self,
                 config,
                 dataset):
        super(SGL, self).__init__()
        self.config = config
        self.dataset=dataset
        self.__init_weight()

    def __init_weight(self):
        self.num_users = self.dataset.n_users
        self.num_items = self.dataset.m_items
        self.latent_dim = self.config['embedding_dim']
        self.n_layers = self.config['lightGCN_n_layers']
        self.keep_prob = self.config['keep_prob']
        self.A_split = self.config['A_split']
        self.embedding_user = torch.nn.Embedding(
            num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(
            num_embeddings=self.num_items, embedding_dim=self.latent_dim)
        if self.config['pretrain'] == 0:
            #             nn.init.xavier_uniform_(self.embedding_user.weight, gain=1)
            #             nn.init.xavier_uniform_(self.embedding_item.weight, gain=1)
            #             print('use xavier initilizer')
            # random normal init seems to be a better choice when lightGCN actually don't use any non-linear activation function
            nn.init.normal_(self.embedding_user.weight, std=0.1)
            nn.init.normal_(self.embedding_item.weight, std=0.1)
            print('use NORMAL distribution initilizer')
        else:
            self.embedding_user.weight.data.copy_(torch.from_numpy(self.config['user_emb']))
            self.embedding_item.weight.data.copy_(torch.from_numpy(self.config['item_emb']))
            print('use pretarined data')
        self.f = nn.Sigmoid()
        self.Graph = self.dataset.getSparseGraph()
        print(f"lgn is already to go(dropout:{self.config['dropout']})")

        # print("save_txt")

    def __dropout_x(self, x, keep_prob):
        size = x.size()
        index = x.indices().t()
        values = x.values()
        random_index = torch.rand(len(values)) + keep_prob
        random_index = random_index.int().bool()
        index = index[random_index]
        values = values[random_index] / keep_prob
        g = torch.sparse.FloatTensor(index.t(), values, size)
        return g

    def __dropout(self, keep_prob):
        if self.A_split:
            graph = []
            for g in self.Graph:
                graph.append(self.__dropout_x(g, keep_prob))
        else:
            graph = self.__dropout_x(self.Graph, keep_prob)
        return graph

    def computer(self):
        """
        propagate methods for lightGCN
        """
        users_emb = self.embedding_user.weight
        items_emb = self.embedding_item.weight
        all_emb = torch.cat([users_emb, items_emb])
        #   torch.split(all_emb , [self.num_users, self.num_items])
        embs = [all_emb]
        if self.config['dropout']:
            if self.training:
                #print("droping")
                g_droped = self.__dropout(self.keep_prob)
            else:
                g_droped = self.Graph
        else:
            g_droped = self.Graph

        for layer in range(self.n_layers):
            if self.A_split:
                temp_emb = []
                for f in range(len(g_droped)):
                    temp_emb.append(torch.sparse.mm(g_droped[f], all_emb))
                side_emb = torch.cat(temp_emb, dim=0)
                all_emb = side_emb
            else:
                all_emb = torch.sparse.mm(g_droped, all_emb)
            embs.append(all_emb)
        embs = torch.stack(embs, dim=1)
        # print(embs.size())
        light_out = torch.mean(embs, dim=1)
        users, items = torch.split(light_out, [self.num_users, self.num_items])
        return users, items

    def getUsersRating(self, users):
        all_users, all_items = self.computer()
        users_emb = all_users[users.long()]
        items_emb = all_items
        rating = self.f(torch.matmul(users_emb, items_emb.t()))
        return rating

    def getEmbedding(self, users, pos_items, neg_items):
        all_users, all_items = self.computer()
        users_emb = all_users[users]
        pos_emb = all_items[pos_items]
        neg_emb = all_items[neg_items]
        users_emb_ego = self.embedding_user(users)
        pos_emb_ego = self.embedding_item(pos_items)
        neg_emb_ego = self.embedding_item(neg_items)
        return users_emb, pos_emb, neg_emb, users_emb_ego, pos_emb_ego, neg_emb_ego

    def bpr_loss(self, users, pos, neg):
        (users_emb, pos_emb, neg_emb,
         userEmb0, posEmb0, negEmb0) = self.getEmbedding(users.long(), pos.long(), neg.long())
        reg_loss = (1 / 2) * (userEmb0.norm(2).pow(2) +
                              posEmb0.norm(2).pow(2) +
                              negEmb0.norm(2).pow(2)) / float(len(users))
        pos_scores = torch.mul(users_emb, pos_emb)
        pos_scores = torch.sum(pos_scores, dim=1)
        neg_scores = torch.mul(users_emb, neg_emb)
        neg_scores = torch.sum(neg_scores, dim=1)

        loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))

        return loss, reg_loss

    def computer_ssl(self, graph1,graph2):
        users_emb = self.embedding_user.weight
        items_emb = self.embedding_item.weight
        all_emb1 = torch.cat([users_emb, items_emb])
        all_emb2 = torch.cat([users_emb, items_emb])

        #   torch.split(all_emb , [self.num_users, self.num_items])
        embs1 = [all_emb1]
        embs2 = [all_emb2]

        for layer in range(self.n_layers):
            if self.A_split:
                temp_emb = []
                for f in range(len(graph1)):
                    temp_emb.append(torch.sparse.mm(graph1[f], all_emb1))
                side_emb1 = torch.cat(temp_emb, dim=0)
                all_emb1 = side_emb1
            else:
                all_emb1 = torch.sparse.mm(graph1, all_emb1)
            embs1.append(all_emb1)
        embs1 = torch.stack(embs1, dim=1)
        # print(embs.size())
        light_out1 = torch.mean(embs1, dim=1)
        users1, items1 = torch.split(light_out1, [self.num_users, self.num_items])

        for layer in range(self.n_layers):
            if self.A_split:
                temp_emb = []
                for f in range(len(graph2)):
                    temp_emb.append(torch.sparse.mm(graph2[f], all_emb2))
                side_emb2 = torch.cat(temp_emb, dim=0)
                all_emb2 = side_emb2
            else:
                all_emb2 = torch.sparse.mm(graph2, all_emb2)
            embs2.append(all_emb2)
        embs2 = torch.stack(embs2, dim=1)
        # print(embs.size())
        light_out2 = torch.mean(embs2, dim=1)
        users2, items2 = torch.split(light_out2, [self.num_users, self.num_items])

        return users1, items1, users2, items2

    def ssl_loss(self, users, pos, graph1,graph2):
        users1, items1, users2, items2 = self.computer_ssl( graph1, graph2)
        users1_emb = users1[users]
        users2_emb = users2[users]
        users1_emb_norm = F.normalize(users1_emb)
        users2_emb_norm = F.normalize(users2_emb)
        users2_emb_norm_all = F.normalize(users2)
        pos_score_user = torch.sum(users1_emb_norm * users2_emb_norm, dim=1)
        ttl_score_user = torch.mm(users1_emb_norm, users2_emb_norm_all.T)
        ttl_score_user = torch.sum(torch.exp(ttl_score_user / self.config['gamma']), dim=1)
        ssl_loss_user = -torch.sum(torch.log(pos_score_user / ttl_score_user))

        items1_pos_emb = items1[pos]
        items2_pos_emb = items2[pos]
        items1_emb_norm = F.normalize(items1_pos_emb)
        items2_emb_norm = F.normalize(items2_pos_emb)
        items2_emb_norm_all = F.normalize(items2)
        pos_score_item = torch.sum(items1_emb_norm * items2_emb_norm, dim=1)
        ttl_score_item = torch.mm(items1_emb_norm, items2_emb_norm_all.T)
        ttl_score_item = torch.sum(torch.exp(ttl_score_item / self.config['gamma']), dim=1)
        ssl_loss_item = -torch.sum(torch.log(pos_score_item / ttl_score_item))

        return ssl_loss_user, ssl_loss_item

    def forward(self, users, items):
        # compute embedding
        all_users, all_items = self.computer()
        # print('forward')
        # all_users, all_items = self.computer()
        users_emb = all_users[users]
        items_emb = all_items[items]
        inner_pro = torch.mul(users_emb, items_emb)
        score = torch.sum(inner_pro, dim=1)
        return score
