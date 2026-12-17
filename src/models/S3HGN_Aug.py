import torch
import torch.nn.functional as F
from torch import nn

import world
from .gating_module import Gating_Module


class S3HGN_Aug(nn.Module):
	"""S3HGN whose self-supervised task uses conventional graph augmentation
	(S3HGN-ND / -ED / -RW ablations, Sec. 4.3): two augmented graphs are built per
	epoch according to --aug_type (0: Node Dropout, 1: Edge Dropout, 2: Random Walk),
	and each view is propagated through the hybrid-propagation encoder."""
	def __init__(self,
                 config: dict,
                 dataset):
		super(S3HGN_Aug, self).__init__()
		self.config = config
		self.dataset = dataset
		self.__init_model()

	def __init_model(self):
		self.num_users = self.dataset.n_users
		self.num_items = self.dataset.m_items
		self.embedding_dim = self.config['embedding_dim']

		self.n_layers = 4
		self.dropout = self.config['dropout']
		self.keep_prob = self.config['keep_prob']
		self.A_split = self.config['a_split']

		# Embedding
		self.embedding_user = torch.nn.Embedding(
			num_embeddings=self.num_users, embedding_dim=self.embedding_dim)
		self.embedding_item = torch.nn.Embedding(
			num_embeddings=self.num_items, embedding_dim=self.embedding_dim)

		# Normal distribution initilizer
		nn.init.normal_(self.embedding_user.weight, std=0.1)
		nn.init.normal_(self.embedding_item.weight, std=0.1)

		# Activation function
		selected_activation_function = self.config['activation_function']

		if selected_activation_function == 'relu':
			self.r = nn.ReLU()
			self.activation_function = self.r
		if selected_activation_function == 'leaky-relu':
			self.leaky = nn.LeakyReLU(0.1)
			self.activation_function = self.leaky
		elif selected_activation_function == 'elu':
			self.elu = nn.ELU()
			self.activation_function = self.elu
		print('activation_function:', self.activation_function)

		self.g_train = self.dataset.getSparseGraph()

		# Gating Module with Gumbel-Softmax
		self.gating_module_list = []
		for i in range(2):
			self.gating_module_list.append(
				Gating_Module(embedding_dim=self.embedding_dim, mlp_dims=self.config['gating_mlp_dims']).to(world.device))

	def __choosing_one(self, features, gumbel_out):
		feature = torch.sum(torch.mul(features, gumbel_out),
                            dim=1)  # batch x embedding_dim (or batch x embedding_dim x layer_num)
		return feature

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

	def computer(self, tau, hard):

		self.Graph = self.g_train
		if self.dropout:
			if self.training:
				g_droped = self.__dropout(self.keep_prob)
			else:
				g_droped = self.Graph
		else:
			g_droped = self.Graph

		# Init users & items embeddings
		users_emb = self.embedding_user.weight
		items_emb = self.embedding_item.weight

		## Layer 0
		all_emb_0 = torch.cat([users_emb, items_emb])

		# Residual embeddings
		embs = [all_emb_0]

		## Layer 1
		all_emb_lin_1 = torch.sparse.mm(g_droped, all_emb_0)

		# Residual embeddings
		embs.append(all_emb_lin_1)

		## layer 2
		all_emb_lin_2 = torch.sparse.mm(g_droped, all_emb_lin_1)

		# Residual embeddings
		embs.append(all_emb_lin_2)

		## layer 3
		all_emb_lin_3 = torch.sparse.mm(g_droped, all_emb_lin_2)
		all_emb_non_1 = self.activation_function(torch.sparse.mm(g_droped, all_emb_0))

		# Gating
		stack_embedding_1 = torch.stack([all_emb_lin_3, all_emb_non_1], dim=1)
		concat_embeddings_1 = torch.cat((all_emb_lin_3, all_emb_non_1), -1)

		gumbel_out_1, lin_count_3, non_count_3 = self.gating_module_list[0](concat_embeddings_1, tau, hard,
                                                                             self.config['division_noise'])
		embedding_1 = self.__choosing_one(stack_embedding_1, gumbel_out_1)

		# Residual embeddings
		embs.append(embedding_1)

		# layer 4
		all_emb_lin_4 = torch.sparse.mm(g_droped, embedding_1)
		all_emb_non_2 = self.activation_function(torch.sparse.mm(g_droped, embedding_1))

		# Gating
		stack_embedding_2 = torch.stack([all_emb_lin_4, all_emb_non_2], dim=1)
		concat_embeddings_2 = torch.cat((all_emb_lin_4, all_emb_non_2), -1)

		gumbel_out_2, lin_count_4, non_count_4 = self.gating_module_list[1](concat_embeddings_2, tau, hard,
                                                                             self.config['division_noise'])
		embedding_2 = self.__choosing_one(stack_embedding_2, gumbel_out_2)

		# Residual embeddings
		embs.append(embedding_2)

		## Stack & mean residual embeddings
		embs = torch.stack(embs, dim=1)
		light_out = torch.mean(embs, dim=1)

		users, items = torch.split(light_out, [self.num_users, self.num_items])

		return users, items, [lin_count_3, non_count_3, lin_count_4, non_count_4], embs

	def getUsersRating(self, users, tau, hard):
		all_users, all_items, gating_dist, embs = self.computer(tau, hard)

		users_emb = all_users[users.long()]
		items_emb = all_items

		rating = self.activation_function(torch.matmul(users_emb, items_emb.t()))

		return rating, gating_dist, embs

	def getEmbedding(self, users, pos_items, neg_items, tau, hard):
		all_users, all_items, gating_dist, embs = self.computer(tau, hard)

		users_emb = all_users[users]
		pos_emb = all_items[pos_items]
		neg_emb = all_items[neg_items]

		users_emb_ego = self.embedding_user(users)
		pos_emb_ego = self.embedding_item(pos_items)
		neg_emb_ego = self.embedding_item(neg_items)

		return users_emb, pos_emb, neg_emb, users_emb_ego, pos_emb_ego, neg_emb_ego, gating_dist, embs

	def bpr_loss(self, users, pos, neg, tau, hard):
		(users_emb, pos_emb, neg_emb,
		 userEmb0, posEmb0, negEmb0, gating_dist, embs) = self.getEmbedding(users.long(), pos.long(), neg.long(),
                                                                            tau, hard)

		reg_loss = (1 / 2) * (userEmb0.norm(2).pow(2) +
		                      posEmb0.norm(2).pow(2) +
		                      negEmb0.norm(2).pow(2)) / float(len(users))

		pos_scores = torch.mul(users_emb, pos_emb)
		pos_scores = torch.sum(pos_scores, dim=1)
		neg_scores = torch.mul(users_emb, neg_emb)
		neg_scores = torch.sum(neg_scores, dim=1)

		loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))

		return loss, reg_loss, gating_dist, embs

	def computer_ssl(self, tau, hard, graph1,graph2):
		# Init users & items embeddings, then apply feature dropout before propagation
		users = self.embedding_user.weight
		users_emb1 = torch.dropout(users, world.drop_rate, train=True)
		users_emb2 = torch.dropout(users, world.drop_rate, train=True)

		items = self.embedding_item.weight
		items_emb1 = torch.dropout(items, world.drop_rate, train=True)
		items_emb2 = torch.dropout(items, world.drop_rate, train=True)

		## Layer 0
		all_emb1_0 = torch.cat([users_emb1, items_emb1])
		all_emb2_0 = torch.cat([users_emb2, items_emb2])

		# Residual embeddings
		embs1 = [all_emb1_0]
		embs2 = [all_emb2_0]

		## Layer 1
		all_emb1_lin_1 = torch.sparse.mm(graph1, all_emb1_0)
		all_emb2_lin_1 = torch.sparse.mm(graph2, all_emb2_0)

		# Residual embeddings
		embs1.append(all_emb1_lin_1)
		embs2.append(all_emb2_lin_1)

		## layer 2
		all_emb1_lin_2 = torch.sparse.mm(graph1, all_emb1_lin_1)
		all_emb2_lin_2 = torch.sparse.mm(graph2, all_emb1_lin_1)

		# Residual embeddings
		embs1.append(all_emb1_lin_2)
		embs2.append(all_emb2_lin_2)

		## layer 3
		# graph1
		all_emb1_lin_3 = torch.sparse.mm(graph1, all_emb1_lin_2)
		all_emb1_non_1 = self.activation_function(torch.sparse.mm(graph1, all_emb1_0))
		# graph2
		all_emb2_lin_3 = torch.sparse.mm(graph2, all_emb2_lin_2)
		all_emb2_non_1 = self.activation_function(torch.sparse.mm(graph2, all_emb2_0))

		# Gating
		# graph1
		stack_embedding1_1 = torch.stack([all_emb1_lin_3, all_emb1_non_1], dim=1)
		concat_embeddings1_1 = torch.cat((all_emb1_lin_3, all_emb1_non_1), -1)

		gumbel_out1_1, lin_count1_3, non_count1_3 = self.gating_module_list[0](concat_embeddings1_1, tau, hard,
		                                                                        self.config['division_noise'])
		embedding1_1 = self.__choosing_one(stack_embedding1_1, gumbel_out1_1)

		# graph2
		stack_embedding2_1 = torch.stack([all_emb2_lin_3, all_emb2_non_1], dim=1)
		concat_embeddings2_1 = torch.cat((all_emb2_lin_3, all_emb2_non_1), -1)

		gumbel_out2_1, lin_count2_3, non_count2_3 = self.gating_module_list[0](concat_embeddings2_1, tau, hard,
		                                                                        self.config['division_noise'])
		embedding2_1 = self.__choosing_one(stack_embedding2_1, gumbel_out2_1)

		# Residual embeddings
		embs1.append(embedding1_1)
		embs2.append(embedding2_1)

		# layer 4
		# Graph1
		all_emb1_lin_4 = torch.sparse.mm(graph1, embedding1_1)
		all_emb1_non_2 = self.activation_function(torch.sparse.mm(graph1, embedding1_1))
		# Graph2
		all_emb2_lin_4 = torch.sparse.mm(graph2, embedding2_1)
		all_emb2_non_2 = self.activation_function(torch.sparse.mm(graph2, embedding2_1))

		# Gating
		# Graph1
		stack_embedding1_2 = torch.stack([all_emb1_lin_4, all_emb1_non_2], dim=1)
		concat_embeddings1_2 = torch.cat((all_emb1_lin_4, all_emb1_non_2), -1)

		gumbel_out1_2, lin_count1_4, non_count1_4 = self.gating_module_list[1](concat_embeddings1_2, tau, hard,
		                                                                        self.config['division_noise'])
		embedding1_2 = self.__choosing_one(stack_embedding1_2, gumbel_out1_2)
		# Graph2
		stack_embedding2_2 = torch.stack([all_emb2_lin_4, all_emb2_non_2], dim=1)
		concat_embeddings2_2 = torch.cat((all_emb2_lin_4, all_emb2_non_2), -1)

		gumbel_out2_2, lin_count2_4, non_count2_4 = self.gating_module_list[1](concat_embeddings2_2, tau, hard,
		                                                                        self.config['division_noise'])
		embedding2_2 = self.__choosing_one(stack_embedding2_2, gumbel_out2_2)

		# Residual embeddings
		embs1.append(embedding1_2)
		embs2.append(embedding2_2)

		## Stack & mean residual embeddings
		embs1 = torch.stack(embs1, dim=1)
		light_out1 = torch.mean(embs1, dim=1)
		embs2 = torch.stack(embs2, dim=1)
		light_out2 = torch.mean(embs2, dim=1)

		users1, items1 = torch.split(light_out1, [self.num_users, self.num_items])
		users2, items2 = torch.split(light_out2, [self.num_users, self.num_items])

		return users1, items1, users2, items2

	def ssl_loss(self, users, pos, tau, hard, graph1,graph2):
		users1, items1, users2, items2 = self.computer_ssl(tau, hard, graph1,graph2)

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

	def forward(self, users, items, tau, hard):
		# compute embedding
		all_users, all_items, gating_dist, embs = self.computer(tau, hard)

		users_emb = all_users[users]
		items_emb = all_items[items]

		inner_pro = torch.mul(users_emb, items_emb)
		score = torch.sum(inner_pro, dim=1)

		return score, gating_dist, embs
