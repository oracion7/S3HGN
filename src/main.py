import math
import time
import datetime
from os.path import join

import pandas as pd
import torch
from tensorboardX import SummaryWriter

import Procedure
import dataloader
import utils
import world

if __name__ == '__main__':
    utils.set_seed(world.SEED)

    dataset = dataloader.GraphDataset(world.dataset)

    model = world.MODELS[world.model_name](world.config, dataset)
    model = model.to(world.device)
    bpr = utils.BPRLoss(model)

    # Pretrain
    if world.pretrain:
        try:
            pretrained_file = world.LOAD_FILE_PATH
            model.load_state_dict(torch.load(pretrained_file))
            print(f"loaded model weights from {pretrained_file}")
        except FileNotFoundError:
            print(f"{pretrained_file} not exists, start from beginning")

    # Tensorboard
    if world.tensorboard:
        w: SummaryWriter = SummaryWriter(
            join(world.BOARD_PATH, time.strftime("%m-%d-%Hh%Mm%Ss-"))
        )
    else:
        w = None
        print("not enable tensorflowboard")

    try:
        start_epoch = world.load_epoch
        tau = world.tau_start

        # 加上earlystop
        normalEarlyStop = utils.EarlyStopManager(100)
        normalStop = False
        bestNormalEpoch = 0

        bestNormalWeight = world.SAVE_FILE_PATH + '/' + world.model_name + '_' + world.dataset + \
                           f"_{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}.pth.tar"
        for epoch in range(start_epoch, world.EPOCHS + 1):
            start = time.time()

            print('Train', epoch, '=' * 30)
            print('tau:', tau)
            output_information = Procedure.BPR_train_original(dataset, model, bpr, world.EPOCHS, tau,
                                                              hard=world.train_hard, w=w)
            print(f'EPOCH[{epoch}/{world.EPOCHS}] {output_information}')

            end = time.time()
            print('train time:', end - start)

            if epoch % world.tau_decay_epoch == 0:
                # Temp decay
                tau = world.tau_start * math.exp(-world.tau_decay * epoch)
                tau = max(tau, world.tau_min)
                print('decay tau:', tau)

            print('Valid', '=' * 50)
            ## 验证
            valid_results, valid_excel_data = Procedure.Test(dataset, dataset.validDict, model, epoch, tau,
                                                             hard=world.test_hard,
                                                             mode='valid', w=w, multicore=world.multicore)

            xlxs_dir = world.EXCEL_PATH + '/valid_' + str(world.model_name) + '_' + str(world.dataset) + '_' + str(
                world.config['embedding_dim']) + '_' + str(world.tau_start) + '_' + str(
                world.tau_decay) + '_' + str(world.tau_min) + '_' + str(world.tau_decay_epoch) + '_' + str(
                world.config['division_noise']) + '_' + str(world.config['dropout']) + '_' + str(
                world.config['keep_prob']) + '_' + str(world.topks) + '.xlsx'

            with pd.ExcelWriter(xlxs_dir) as writer:
                valid_excel_data.to_excel(writer, sheet_name='result')
            normalStop, bestNormalEpoch = normalEarlyStop.step(valid_results['recall'][-1])

            if bestNormalEpoch:
                torch.save(model.state_dict(), bestNormalWeight)

            if normalStop:
                print(f"Stop at Epoch: {epoch}")
                break

        print('Test', '=' * 50)
        model.load_state_dict(torch.load(bestNormalWeight))
        test_results, test_excel_data = Procedure.Test(dataset, dataset.testDict, model, epoch, tau,
                                                       hard=world.test_hard, mode='test',
                                                       w=w, multicore=world.multicore)
        for i in range(len(dataset.groupTestList)):
            test_results, test_excel_data = Procedure.Test(dataset, dataset.groupTestList[i], model, epoch, tau,
                                                           hard=world.test_hard, mode='test',
                                                           w=w, multicore=world.multicore)

        xlxs_dir = world.EXCEL_PATH + '/test_' + str(world.model_name) + '_' + str(world.dataset) + '_' + str(
            world.config['embedding_dim']) + '_' + str(world.tau_start) + '_' + str(world.tau_decay) + '_' + str(
            world.tau_min) + '_' + str(world.tau_decay_epoch) + '_' + str(world.config['division_noise']) + '_' + str(
            world.config['dropout']) + '_' + str(world.config['keep_prob']) + '_' + str(world.topks) + '.xlsx'

        with pd.ExcelWriter(xlxs_dir) as writer:
            test_excel_data.to_excel(writer, sheet_name='result')

    finally:
        if world.tensorboard:
            w.close()
