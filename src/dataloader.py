import gc
import json
import logging
import os
import re
from time import time

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import torch
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split, GroupShuffleSplit

import world


class PairDataset:
    def __init__(self, src="lastfm"):
        self.src = src
        try:
            self.trainSet = pd.read_csv(f'./data/{src}/output/trainSet.txt')
            self.valSet = pd.read_csv(f'./data/{src}/output/valSet.txt')
            self.testSet = pd.read_csv(f'./data/{src}/output/testSet.txt')
            self.n_user = pd.concat([self.trainSet, self.valSet, self.testSet])['user'].nunique()
            self.m_item = pd.concat([self.trainSet, self.valSet, self.testSet])['item'].nunique()

        except IOError:
            self.interactionNet, self.n_user, self.m_item = loadInteraction(src)
            self.trainSet, self.valSet, self.testSet = splitDataset(self.interactionNet)
            self.trainSet.to_csv(f'./data/{src}/output/trainSet.txt', index=False)
            self.valSet.to_csv(f'./data/{src}/output/valSet.txt', index=False)
            self.testSet.to_csv(f'./data/{src}/output/testSet.txt', index=False)

        self.addRatio =world.addRatio
        # self.addInteraction()
        self.trainUser = np.array(self.trainSet['user'])
        self.trainItem = np.array(self.trainSet['item'])
        self._trainDataSize = len(self.trainSet)
        self._testDataSize = len(self.testSet)
        logging.info(f"{self._trainDataSize} interactions for training")
        logging.info(f"{self._trainDataSize} interactions for training")
        logging.info(f"{self._testDataSize} interactions for testing")
        logging.info(f"Number of users: {self.n_user}, Number of items: {self.m_item}")
        logging.info(f"Number of Ratings: {self._trainDataSize + self._testDataSize}")
        logging.info(
            f"{world.dataset} Rating Density: {(self._trainDataSize + self._testDataSize) / self.n_user / self.m_item}")

        self.testGroup = ['0-10', '0-20', '0-30', '0-40']
        self.UserItemNet = csr_matrix((np.ones(len(self.trainSet)), (self.trainUser, self.trainItem)),
                                      shape=(self.n_user, self.m_item))
        #  user's history interacted items
        self._allPos = self.getUserPosItems(list(range(self.n_user)))
        # get validate dictionary
        self._valDict = self.__buildVal()
        # get test dictionary
        self._testDict = self.__buildTest()
        # self._coldTestDict = self.__buildColdTest()
        self._groupTestList = self.__buildGroupTest()
        # self._userDict, self._itemDict = self._getInteractionDict()

    def addInteraction(self):
        user_num = len(self.trainSet['user'])
        users = np.random.randint(0, self.n_user, user_num)
        UserItemNet = csr_matrix((np.ones(len(self.trainSet)), (np.array(self.trainSet['user']), np.array(self.trainSet['item']))),
                                      shape=(self.n_user, self.m_item))
        addInteraction = []
        for i, user in enumerate(users):
            while True:
                negitem = np.random.randint(0, self.m_item)
                if negitem in UserItemNet[user].nonzero()[1]:
                    continue
                else:
                    break
            addInteraction.append([user, negitem])
            if len(addInteraction) > self.addRatio * len(self.trainSet):
                break

        self.trainSet = self.trainSet.append(pd.DataFrame(addInteraction, columns=['user', 'item']), ignore_index=True)


    @property
    def validDict(self):
        return self._valDict

    @property
    def testDict(self):
        return self._testDict

    @property
    def groupTestList(self):
        return self._groupTestList

    @property
    def allPos(self):
        return self._allPos

    @property
    def n_users(self):
        return self.n_user

    @property
    def m_items(self):
        return self.m_item

    @property
    def trainDataSize(self):
        return self._trainDataSize

    def getUserPosItems(self, users):
        """
        Method of get user all positive items
        Returns
        -------
        [ndarray0,...,ndarray_users]
        """
        posItems = []
        for user in users:
            posItems.append(self.UserItemNet[user].nonzero()[1])
            # item_u = self.UserItemNet[self.UserItemNet['user'] == user]
            # item_u = item_u['item'].values
            # posItems.append(item_u)
        return posItems

    def __buildVal(self):
        valData = {}
        for i in range(len(self.valSet)):
            user = self.valSet['user'][i]
            item = self.valSet['item'][i]
            if valData.get(user):
                valData[user].append(item)
            else:
                valData[user] = [item]
        return valData

    def __buildTest(self):
        """
        Method of build test dictionary
        Returns
        -------
            dict: {user: [items]}
        """
        testData = {}
        for i in range(len(self.testSet)):
            user = self.testSet['user'][i]
            item = self.testSet['item'][i]
            if testData.get(user):
                testData[user].append(item)
            else:
                testData[user] = [item]
        return testData

    def __buildGroupTest(self):
        test_data = self._testDict
        test_list = [{} for _ in self.testGroup]
        value_count = self.trainSet['user'].value_counts()
        for i in list(test_data.keys()):
            try:
                if value_count[i] < 10:
                    test_list[0][i] = test_data[i]
                if value_count[i] < 20:
                    test_list[1][i] = test_data[i]
                if value_count[i] < 30:
                    test_list[2][i] = test_data[i]
                if value_count[i] < 40:
                    test_list[3][i] = test_data[i]
            except:
                # not in the training set -> assign to the first (< 10) group
                test_list[0][i] = test_data[i]
            # if 64 <= value_count[i]:
            #     test_list[4][i] = test_data[i]

        return test_list

    def _getInteractionDict(self):
        user_interaction = {}
        item_interaction = {}

        def getDict(_set):
            for i in range(len(_set)):
                user = _set['user'][i]
                item = _set['item'][i]
                if user_interaction.get(user):
                    user_interaction[user].append(item)
                else:
                    user_interaction[user] = [item]
                if item_interaction.get(item):
                    item_interaction[item].append(user)
                else:
                    item_interaction[item] = [user]

        getDict(self.trainSet)
        getDict(self.valSet)
        getDict(self.testSet)
        return user_interaction, item_interaction

    @staticmethod
    def _convert_sp_mat_to_sp_tensor(X):
        coo = X.tocoo().astype(np.float32)
        row = torch.Tensor(coo.row).long()
        col = torch.Tensor(coo.col).long()
        index = torch.stack([row, col])
        data = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(index, data, torch.Size(coo.shape))


class GraphDataset(PairDataset):
    def __init__(self, src):
        super(GraphDataset, self).__init__(src)
        # build (users,items), bipartite graph
        self.interactionGraph = None

    def getSparseGraph(self):
        if self.interactionGraph is None:
            try:
                norm_adj = sp.load_npz(f'./data/{self.src}/output/interaction_adj_mat.npz')
                logging.debug("successfully loaded normalized interaction adjacency matrix")
            except IOError:
                logging.debug("generating adjacency matrix")
                start = time()
                adj_mat = sp.dok_matrix((self.n_user + self.m_item, self.n_user + self.m_item), dtype=np.float32)
                adj_mat = adj_mat.tolil()
                R = self.UserItemNet.tolil()
                adj_mat[:self.n_user, self.n_user:] = R
                adj_mat[self.n_user:, :self.n_user] = R.T
                adj_mat = adj_mat.todok()

                rowsum = np.array(adj_mat.sum(axis=1))
                d_inv = np.power(rowsum, -0.5).flatten()
                d_inv[np.isinf(d_inv)] = 0.
                d_mat = sp.diags(d_inv)

                norm_adj = d_mat.dot(adj_mat)
                norm_adj = norm_adj.dot(d_mat)
                norm_adj = norm_adj.tocsr()
                sp.save_npz(f'./data/{self.src}/output/interaction_adj_mat.npz', norm_adj)
                logging.debug(f"costing {time() - start}s, saved normalized interaction adjacency matrix")

            self.interactionGraph = self._convert_sp_mat_to_sp_tensor(norm_adj)
            self.interactionGraph = self.interactionGraph.coalesce().to(world.device)
        return self.interactionGraph


def loadInteraction(src='lastfm', prepro='origin', binary=True, posThreshold=None, level='ui'):
    """
        Method of loading certain raw data
        Parameters
        ----------
        src : str, the name of dataset
        prepro : str, way to pre-process raw data input, expect 'origin', f'{N}core', f'{N}filter', N is integer value
        binary : boolean, whether to transform rating to binary label as CTR or not as Regression
        posThreshold : float, if not None, treat rating larger than this threshold as positive sample
        level : str, which level to do with f'{N}core' or f'{N}filter' operation
        (it only works when prepro contains 'core' or 'filter')

        Returns
        -------
        df : pd.DataFrame, rating information with columns: user, item, rating, (options: timestamp)
        user_num : int, the number of users
        item_num : int, the number of items
        """
    df = pd.DataFrame()
    # which dataset will use
    if src == 'ml-100k':
        df = pd.read_csv(f'./data/{src}/u.data', sep='\t', header=None,
                         names=['user', 'item', 'rating', 'timestamp'], engine='python')

    elif src == 'ml-1m':
        df = pd.read_csv(f'./data/{src}/ratings.dat', sep='::', header=None,
                         names=['user', 'item', 'rating', 'timestamp'], engine='python')
        # only consider rating >=4 for data density
        # df = df.query('rating >= 4').reset_index(drop=True).copy()

    elif src == 'ml-10m':
        df = pd.read_csv(f'./data/{src}/ratings.dat', sep='::', header=None,
                         names=['user', 'item', 'rating', 'timestamp'], engine='python')
        # df = df.query('rating >= 4').reset_index(drop=True).copy()

    elif src == 'ml-20m':
        df = pd.read_csv(f'./data/{src}/ratings.csv')
        df.rename(columns={'userId': 'user', 'movieId': 'item'}, inplace=True)
        # df = df.query('rating >= 4').reset_index(drop=True)

    elif src == 'netflix':
        cnt = 0
        tmp_file = open(f'./data/{src}/training_data.csv', 'w')
        tmp_file.write('user,item,rating,timestamp' + '\n')
        for f in os.listdir(f'./data/{src}/training_set/'):
            cnt += 1
            if cnt % 5000 == 0:
                print(f'Finish Process {cnt} file......')
            txt_file = open(f'./data/{src}/training_set/{f}', 'r')
            contents = txt_file.readlines()
            item = contents[0].strip().split(':')[0]
            for val in contents[1:]:
                user, rating, timestamp = val.strip().split(',')
                tmp_file.write(','.join([user, item, rating, timestamp]) + '\n')
            txt_file.close()

        tmp_file.close()

        df = pd.read_csv(f'./data/{src}/training_data.csv')
        df['rating'] = df.rating.astype(float)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

    elif src == 'bx':
        df = pd.read_csv(f'./data/{src}/BX-Book-Ratings.csv', delimiter=";", encoding="latin1")
        df.rename(columns={'User-ID': 'user', 'ISBN': 'item', 'Book-Rating': 'rating'}, inplace=True)

    elif src == 'amazon-cloth':
        df = pd.read_csv(f'./data/{src}/ratings_Clothing_Shoes_and_Jewelry.csv',
                         names=['user', 'item', 'rating', 'timestamp'])

    elif src == 'amazon-electronic':
        df = pd.read_csv(f'./data/{src}/ratings_Electronics.csv',
                         names=['user', 'item', 'rating', 'timestamp'])

    elif src == 'amazon-book':
        df = pd.read_csv(f'./data/{src}/ratings_Books.csv',
                         names=['user', 'item', 'rating', 'timestamp'], low_memory=False)
        df = df[df['timestamp'].str.isnumeric()].copy()
        df['timestamp'] = df['timestamp'].astype(int)

    elif src == 'amazon-music':
        df = pd.read_csv(f'./data/{src}/ratings_Digital_Music.csv',
                         names=['user', 'item', 'rating', 'timestamp'])

    elif src == 'citeulike':
        user = 0
        dt = []
        for line in open(f'./data/{src}/users.dat', 'r'):
            val = line.split()
            for item in val:
                dt.append([user, item])
            user += 1
        df = pd.DataFrame(dt, columns=['user', 'item'])
        # fake timestamp column
        df['timestamp'] = 1

    elif src == 'lastfm':
        # user_artists.dat
        df = pd.read_csv(f'./data/{src}/user_artists.dat', sep='\t')
        df.rename(columns={'userID': 'user', 'artistID': 'item', 'weight': 'rating'}, inplace=True)

    elif src == 'epinions':
        d = sio.loadmat(f'./data/{src}/rating_with_timestamp.mat')
        prime = []
        for val in d['rating_with_timestamp']:
            user, item, rating, timestamp = val[0], val[1], val[3], val[5]
            prime.append([user, item, rating, timestamp])
        df = pd.DataFrame(prime, columns=['user', 'item', 'rating', 'timestamp'])
        del prime, d, user
        gc.collect()

    elif src == 'ciao':
        d = sio.loadmat(f'./data/{src}/rating_with_timestamp.mat')
        prime = []
        for val in d['rating']:
            user, item, rating, timestamp = val[0], val[1], val[3], val[5]
            prime.append([user, item, rating, timestamp])
        df = pd.DataFrame(prime, columns=['user', 'item', 'rating', 'timestamp'])
        del prime, d, user, item, rating, timestamp
        gc.collect()

    elif src == 'gowalla':
        df = pd.read_csv(f'./data/{src}/Gowalla_totalCheckins.txt', sep='\t',
                         names=['user', 'timestamp', 'latitude', 'longitude', 'item'])
        df['rating'] = 1.0
        df = df[['user', 'item', 'rating', 'timestamp']]

    elif src in ['douban', 'yelp', 'cb12']:
        # CB12 (CareerBuilder job-application data, Kaggle): expects src/data/cb12/ratings.txt
        # in the same 'user item rating' triple format (see src/data/cb12/README.txt).
        df = pd.read_csv(f'./data/{src}/ratings.txt', sep=' ', names=['user', 'item', 'rating'])

    else:
        raise ValueError('Invalid Dataset Error')

    # set rating >= threshold as positive samples
    if posThreshold is not None:
        df = df.query(f'rating >= {posThreshold}').reset_index(drop=True)

    # reset rating to interaction, here just treat all rating as 1
    if binary:
        df['rating'] = 1.0

    # which type of pre-dataset will use
    if prepro == 'origin':
        pass

    elif prepro.endswith('filter'):
        pattern = re.compile(r'\d+')
        filter_num = int(pattern.findall(prepro)[0])

        # count user's item
        tmp1 = df.groupby(['user'], as_index=False)['item'].count()
        tmp1.rename(columns={'item': 'cnt_item'}, inplace=True)
        # count item's user
        tmp2 = df.groupby(['item'], as_index=False)['user'].count()
        tmp2.rename(columns={'user': 'cnt_user'}, inplace=True)
        # add column of count numbers
        df = df.merge(tmp1, on=['user']).merge(tmp2, on=['item'])
        if level == 'ui':
            df = df.query(f'cnt_item >= {filter_num} and cnt_user >= {filter_num}').reset_index(drop=True)
        elif level == 'u':
            df = df.query(f'cnt_item >= {filter_num}').reset_index(drop=True)
        elif level == 'i':
            df = df.query(f'cnt_user >= {filter_num}').reset_index(drop=True)
        else:
            raise ValueError(f'Invalid level value: {level}')

        df.drop(['cnt_item', 'cnt_user'], axis=1, inplace=True)
        del tmp1, tmp2
        gc.collect()

    elif prepro.endswith('core'):
        pattern = re.compile(r'\d+')
        core_num = int(pattern.findall(prepro)[0])

        def filter_user(df):
            tmp = df.groupby(['user'], as_index=False)['item'].count()
            tmp.rename(columns={'item': 'cnt_item'}, inplace=True)
            df = df.merge(tmp, on=['user'])
            df = df.query(f'cnt_item >= {core_num}').reset_index(drop=True).copy()
            df.drop(['cnt_item'], axis=1, inplace=True)

            return df

        def filter_item(df):
            tmp = df.groupby(['item'], as_index=False)['user'].count()
            tmp.rename(columns={'user': 'cnt_user'}, inplace=True)
            df = df.merge(tmp, on=['item'])
            df = df.query(f'cnt_user >= {core_num}').reset_index(drop=True).copy()
            df.drop(['cnt_user'], axis=1, inplace=True)

            return df

        if level == 'ui':
            while 1:
                df = filter_user(df)
                df = filter_item(df)
                chk_u = df.groupby('user')['item'].count()
                chk_i = df.groupby('item')['user'].count()
                if len(chk_i[chk_i < core_num]) <= 0 and len(chk_u[chk_u < core_num]) <= 0:
                    break
        elif level == 'u':
            df = filter_user(df)
        elif level == 'i':
            df = filter_item(df)
        else:
            raise ValueError(f'Invalid level value: {level}')

        gc.collect()

    else:
        raise ValueError('Invalid dataset preprocess type, origin/Ncore/Nfilter (N is int number) expected')

    # encoding user_id and item_id
    userId = pd.Categorical(df['user'])
    itemId = pd.Categorical(df['item'])
    df['user'] = userId.codes
    df['item'] = itemId.codes

    userCodeDict = {int(value): code for code, value in enumerate(userId.categories.values)}
    itemCodeDict = {int(value): code for code, value in enumerate(itemId.categories.values)}

    outputPath = f"./data/{src}/output"
    if not os.path.exists(outputPath):
        os.makedirs(outputPath)
    with open(f"./data/{src}/output/userReindex.json", "w") as f:
        f.write(json.dumps(userCodeDict))
    with open(f"./data/{src}/output/itemReindex.json", "w") as f:
        f.write(json.dumps(itemCodeDict))

    userNum = df['user'].nunique()
    itemNum = df['item'].nunique()

    logging.info(f'Finish loading [{src}]-[{prepro}] dataset')
    return df[['user', 'item']], userNum, itemNum


def reIndex(x, userReindex):
    if str(x) in userReindex.keys():
        return userReindex[str(x)]
    else:
        return -1


def splitDataset(df, testMethod='fo', testSize=.2):
    """
    method of splitting data into training data and test data
    Parameters
    ----------
    df : pd.DataFrame raw data waiting for test set splitting
    testMethod : str, way to split test set
                    'fo': split by ratio
                    'tfo': split by ratio with timestamp
                    'tloo': leave one out with timestamp
                    'loo': leave one out
                    'ufo': split by ratio in user level
                    'utfo': time-aware split by ratio in user level
    testSize : float, size of test set
    valSize : float, size of validate set

    Returns
    -------
    train_set : pd.DataFrame training dataset
    test_set : pd.DataFrame test dataset

    """
    # 'fo' is the only modified mode here: it additionally carves out a validation set

    train_set, test_set = pd.DataFrame(), pd.DataFrame()
    val_set = None
    if testMethod == 'ufo':
        driver_ids = df['user']
        _, driver_indices = np.unique(np.array(driver_ids), return_inverse=True)
        gss = GroupShuffleSplit(n_splits=1, test_size=testSize, random_state=2020)
        for train_idx, test_idx in gss.split(df, groups=driver_indices):
            train_set, test_set = df.loc[train_idx, :].copy(), df.loc[test_idx, :].copy()

    elif testMethod == 'utfo':
        df = df.sort_values(['user', 'timestamp']).reset_index(drop=True)

        def time_split(grp):
            start_idx = grp.index[0]
            split_len = int(np.ceil(len(grp) * (1 - testSize)))
            split_idx = start_idx + split_len
            end_idx = grp.index[-1]
            return list(range(split_idx, end_idx + 1))

        test_index = df.groupby('user').apply(time_split).explode().values
        test_set = df.loc[test_index, :]
        train_set = df[~df.index.isin(test_index)]

    elif testMethod == 'tfo':
        # df = df.sample(frac=1)
        df = df.sort_values(['timestamp']).reset_index(drop=True)
        split_idx = int(np.ceil(len(df) * (1 - testSize)))
        train_set, test_set = df.iloc[:split_idx, :].copy(), df.iloc[split_idx:, :].copy()

    elif testMethod == 'fo':
        other_set, test_set = train_test_split(df, test_size=testSize, random_state=2020)
        train_set, val_set = train_test_split(other_set, test_size=0.125, random_state=2020)

    elif testMethod == 'tloo':
        # df = df.sample(frac=1)
        df = df.sort_values(['timestamp']).reset_index(drop=True)
        df['rank_latest'] = df.groupby(['user'])['timestamp'].rank(method='first', ascending=False)
        train_set, test_set = df[df['rank_latest'] > 1].copy(), df[df['rank_latest'] == 1].copy()
        del train_set['rank_latest'], test_set['rank_latest']

    elif testMethod == 'loo':
        # # slow method
        # test_set = df.groupby(['user']).apply(pd.DataFrame.sample, n=1).reset_index(drop=True)
        # test_key = test_set[['user', 'item']].copy()
        # train_set = df.set_index(['user', 'item']).drop(pd.MultiIndex.from_frame(test_key)).reset_index().copy()

        # # quick method
        test_index = df.groupby(['user']).apply(lambda grp: np.random.choice(grp.index))
        test_set = df.loc[test_index, :].copy()
        train_set = df[~df.index.isin(test_index)].copy()

    else:
        raise ValueError('Invalid data_split value, expect: loo, fo, tloo, tfo')

    train_set, test_set = train_set.reset_index(drop=True), test_set.reset_index(drop=True)
    if val_set is not None:
        val_set = val_set.reset_index(drop=True)

    return train_set, val_set, test_set


def renameID(user_id, friendNet):
    user_code_dict = {value: code for code, value in enumerate(user_id.categories.values)}
    # friendNet['friend'] = friendNet['friend'].apply(lambda x: user_code_dict[x])
    # friendNet['user'] = friendNet['user'].apply(lambda x: user_code_dict[x])
    user, friend = [], []
    for j in range(len(friendNet)):
        try:
            friendNet.loc[j, 'user'] = user_code_dict[friendNet.loc[j, 'user']]
        except:
            user.append(j)
        try:
            friendNet.loc[j, 'friend'] = user_code_dict[friendNet.loc[j, 'friend']]
        except:
            friend.append(j)
    # print(user+friend)
    friendNet = friendNet.drop(labels=friend, axis=0).reset_index(drop=True)
    # friendNet['friend'].drop(labels=friend, axis=0)
    return friendNet


if __name__ == '__main__':
    # interaction, n_user, m_item = loadInteraction('epinions')
    pass
