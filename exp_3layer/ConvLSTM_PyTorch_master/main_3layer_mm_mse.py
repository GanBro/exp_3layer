#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from encoder import Encoder
from decoder import Decoder
from model import ED
from net_params_mse import convlstm_encoder_params, convlstm_decoder_params, convgru_encoder_params, convgru_decoder_params
from net_paramsB import convlstm_encoder_paramsB, convlstm_decoder_paramsB, \
    convgru_encoder_paramsB, convgru_decoder_paramsB
from data_loader import load_era5
import torch
from torch import nn
from torch.optim import lr_scheduler
import torch.optim as optim
import sys
from earlystopping import EarlyStopping
from tqdm import tqdm
import numpy as np
from tensorboardX import SummaryWriter
import argparse
import utils 
import loss_functions
import matplotlib.pyplot as plt 
from ConvCNN import CNNModel
from API.metrics import metric
import time 
import pickle 
import gc
import datetime
#torch.backends.cudnn.enabled = False
# sys.path.append('/hdd/liudufu/project/ReproductionOfPaper/rain/cyclegan/old_cycle/exp_3layer/')
from data.sevir.sevir_loader_256_3layer_mse import load_data
from exp_metric.pre_index import test_sevir

root = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/ConvLSTM_PyTorch_master/exp_3layer/'
''''
# sevirlayer3: mae
vil
'''
parser = argparse.ArgumentParser()
parser.add_argument('--model', default='convlstm', help='convlstm, convgru or convcnn')
parser.add_argument('--num_layers', default=4, help='2, 3, 4 or 5')
parser.add_argument('--num_years', default=42, help='number of years of wind speed data')
parser.add_argument('--begin_testset', default=40, help='from which year to begin the testset')
parser.add_argument('--frames_predict',default=20,type=int,help='sum of predict frames')
parser.add_argument('--device',default='cpu')
parser.add_argument('--loss',default='mae')
parser.add_argument('--hpa',default=1000, help='1000, 925, 850 or 775')
parser.add_argument('--p0',default=90, help='lower control-point of the SERA loss')
parser.add_argument('--p1',default=99, help='upper control-point of the SERA loss')
parser.add_argument('--weighting_method',default='inv', help='inverse (inv) or linear (lin)')
parser.add_argument('--dataset_name', default='3layer_vil',type=str, help='')
parser.add_argument('--version', default='deeprnnlayer3_vil',type=str, help='')

# training/optimization related:
parser.add_argument('--batch_size', default=1, type=int, help='mini-batch size')
parser.add_argument('--val_batch_size', default=1, type=int, help='mini-batch size')
parser.add_argument('--n_cpu', default=8, type=int, help='cpu count')
parser.add_argument('--m', default=6, type=int, help='training time step')
parser.add_argument('--L', default=7, type=int, help='forcast time step')
parser.add_argument('--width', default=296, type=int, help='image h,w')
parser.add_argument('--lr', default=1e-5, type=float, help='learning rate')
parser.add_argument('--epochs', default=200, type=int, help='sum of epochs')
parser.add_argument('--log_step', default=1, type=int)
parser.add_argument('--start', default=0, type=int)

parser.add_argument("--save_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deep3layer/exp_vil/tes/",
                    help="metric path")
parser.add_argument("--save_dir_tes", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deep3layer/exp_vil/tes/",
                    help="metric path")
parser.add_argument("--savedata_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deep3layer/exp_vil/tes/",
                    help="metric path")

args = parser.parse_args()

args.device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
# device = args.device
cuda = torch.cuda.is_available()
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
if args.model == 'convlstm':
    model_name = 'convlstm.pth'
elif args.model == 'convgru':
    model_name = 'convgru.pth'
elif args.model == 'convcnn':
    model_name = 'convcnn.pth'
else:
    raise Exception('Model must be either \'convlstm\', \'convgru\' or \'convcnn\'!')

random_seed = 128
np.random.seed(random_seed)
torch.manual_seed(random_seed)
if torch.cuda.device_count() > 1:
    torch.cuda.manual_seed_all(random_seed)
else:
    torch.cuda.manual_seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False    
    

def compute_distr(data):
    l, r = -5, 10 #data.min(), data.max()
    bins = np.linspace(l, r, (r-l)*10+1)
    hist, bin_edges = np.histogram(data, bins)
    return hist, bins 


def vali(net, netB, epoch, vali_loader):
    net.eval()
    netB.eval()
    preds_lst, trues_lst, total_loss, train_cycleloss = [], [], [], []
    t = tqdm(vali_loader, leave=False, total=len(vali_loader))
    p_y = None
    t_y = None
    for i, (inputVar, targetVar) in enumerate(t):
        # if i == 3000:
        #    break
        inputs = inputVar.to(device)
        targets = targetVar.to(device)
        B, T, C, H, W = inputs.shape
        B2, T2, C2, H2, W2 = targets.shape
        inputs = inputs.float()
        targets = targets.float()

        x = None
        vil_input_images = inputs[:, :, :, :, :]
        vil_future_images = targets[:, T2 - (C2 - 1):T2, C2 - 1:C2, :, :]
        pred = net(vil_input_images)

        p_y = pred if p_y is None else torch.cat((p_y, pred), dim=0)
        t_y = vil_future_images if t_y is None else torch.cat((t_y, vil_future_images), dim=0)

        list(map(lambda data, lst: lst.append(data.detach().cpu().numpy()), [
            pred, vil_future_images], [preds_lst, trues_lst]))

        loss = loss_functions.choose_loss(device, pred, vil_future_images, x, args).requires_grad_()
        t.set_description(
            'vali loss: {:.4f}'.format(loss.mean().item()))
        total_loss.append(loss.mean().item())

        pred_xy = net(vil_input_images)
        concat_pred_y = targets.clone()

        # 根据规则赋值b到a
        for j in range(1, C2):
            concat_pred_y[:, T2 - j:, j:j + 1, :, :] = pred_xy[:, :j, :, :, :]

        pred_x = netB(targets)
        recov_x = netB(concat_pred_y)
        loss_cycle_x = loss_functions.choose_loss(device, recov_x, vil_input_images, x, args).requires_grad_()
        loss_cycle_prex = loss_functions.choose_loss(device, pred_x, vil_input_images, x, args).requires_grad_()

        loss_GB = loss_cycle_prex + loss_cycle_x

        train_cycleloss.append(loss_GB.item())
        t.set_description('vali_cycleloss: {:.4f}'.format(loss_GB.item() / 2))

        # record validation loss
        # print ("validloss: {:.6f},  epoch : {:02d}".format(loss_aver,epoch),end = '\r', flush=True)

    test_sevir(p_y.cpu().numpy(), t_y.cpu().numpy(), epoch=epoch, method='deeprnn10_mse_x', save_dir=args.save_dir)
    total_loss = np.average(total_loss)
    train_cycleloss = np.average(train_cycleloss)
    preds = np.concatenate(preds_lst, axis=0)
    trues = np.concatenate(trues_lst, axis=0)
    mse, mae, ssim, psnr = metric(preds, trues, 0, 1, True)
    return total_loss, train_cycleloss, mse, mae, ssim, psnr


def tes(generator, epoch,test_loader):
    generator.eval()
    pred_data = []
    truth_data = []
    preds_lst, trues_lst, total_loss = [], [], []
    p_y = None
    t_y = None
    t = tqdm(test_loader, leave=False, total=len(test_loader))
    with torch.no_grad():
        for i, (inputVar, targetVar) in enumerate(t):
            # 测试步骤
            # 1. 生成预测
            real_A = inputVar.to(device)
            real_B = targetVar.to(device)

            B2, T2, C2, H2, W2 = real_B.shape

            images = real_A.float()
            future_images = real_B.float()

            pred_y = generator(images)
            # vil_future_images = future_images[:, T2 - (C2-1):T2, C2 - 1:C2, :, :]
            vil_future_images = future_images[:, :, :, :, :]

            p_y =pred_y if p_y is None else torch.cat((p_y, pred_y), dim=0)
            t_y = vil_future_images if t_y is None else torch.cat((t_y, vil_future_images),dim = 0)


            # si_future_images = vil_future_images[-1, :, :, :, :]
            # si_future_images = si_future_images[:, -1, :, :]
            # 将提取的数据添加到列表中
           # truth_data.append(si_future_images)

            list(map(lambda data, lst: lst.append(data.detach().cpu().numpy()), [
                pred_y, vil_future_images], [preds_lst, trues_lst]))

            x= None
            loss_GAN_AB = loss_functions.choose_loss(device, pred_y, vil_future_images, x, args)
            total_loss.append(loss_GAN_AB.mean().item())

            t.set_description('tes_gloss: {:.4f}'.format(loss_GAN_AB.item()))
            # tmp_data = pred_y.squeeze(0)
            # tmp_data = tmp_data[:, -1, :, :]
            # pred_data.append(tmp_data)

    test_sevir(p_y.cpu().numpy(), t_y.cpu().numpy(), epoch=epoch, method='deeprnn3layer_vil', save_dir=args.save_dir_tes)
    total_loss = np.average(total_loss)
    preds = np.concatenate(preds_lst, axis=0)
    trues = np.concatenate(trues_lst, axis=0)
    mse, mae_2, ssim, psnr = metric(preds, trues, 0, 1, True)

    # pred_data = torch.cat(pred_data,dim=0)
    # truth_data = torch.cat(truth_data, dim=0)
    # pred_data = torch.where(pred_data < 0.005, torch.tensor(0.0, device=pred_data.device), pred_data)
    return  total_loss,mse, mae_2, ssim, psnr

def train(STAMP, args, save_model=True):
    '''
    main function to run the training
    
    STAMP:    Stamp of this model run 
    Validation set within [a,b] where a and b are fractions of the dataset up until c years. Everything outside of [a,b] is used for training.
    The years beyond c are used for testing. The full dataset consists of 42 years, so setting c=40 means that the last two years are used for testing. 
    In addition, setting a=0.75 and b=1.0 means that the fraction [0.75,1.0] of the 40 years is used as validation and [0.0,0.75] is used for training. 
    '''

    save_dir = root + 'saved_models_final/' + STAMP
    run_dir = root + 'runs_final/' + STAMP
    
    print(args.model, 'with', args.loss, 'loss at', args.hpa, 'hpa')
    print('device:', args.device)
    print('STAMP: ', STAMP)
    print('batch size:', args.batch_size)
    print('epochs:', args.epochs)
    
    # trainLoader, validLoader = load_era5(root=data_root, args=args, a=a, b=b, c=c, training=True)
    trainLoader, validLoader = load_data(args.batch_size, args.val_batch_size, args.n_cpu, args.m, args.L, 'train')
    test_loader = load_data(args.batch_size, args.val_batch_size, args.n_cpu, args.m, args.L, 'test')

    if args.model == 'convlstm':
        encoder_params = convlstm_encoder_params(args.num_layers, input_len=args.frames_predict, width=args.width)
        decoder_params = convlstm_decoder_params(args.num_layers, output_len=args.frames_predict, width=args.width)

    elif args.model == 'convgru':
        encoder_params = convgru_encoder_params(args.num_layers, input_len=args.frames_predict)
        decoder_params = convgru_decoder_params(args.num_layers, output_len=args.frames_predict)
     
    if args.model=='convcnn':
        net = CNNModel()
        netB = CNNModel()
    else:
        encoder = Encoder(encoder_params[0], encoder_params[1]).to(device)
        decoder = Decoder(decoder_params[0], decoder_params[1], args.num_layers, args.frames_predict).to(device)


        net = ED(encoder, decoder)
        # netB = ED(encoderB, decoderB)
    

    net.to(device)
    # netB.to(device)
    
    
    if os.path.exists(os.path.join(save_dir, 'checkpointA.pth.tar')):
        # load existing model
        print('==> loading existing model')
        model_info = torch.load(os.path.join(save_dir, 'checkpointA.pth.tar'))
        model_infoB = torch.load(os.path.join(save_dir, 'checkpointB.pth.tar'))
        net.load_state_dict(model_info['state_dict'])
        # netB.load_state_dict(model_infoB['state_dict'])
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        # optimizerB = torch.optim.Adam(netB.parameters(), lr=args.lr)
        optimizer.load_state_dict(model_info['optimizer'])
        # optimizerB.load_state_dict(model_infoB['optimizer'])
        cur_epoch = model_info['epoch'] + 1
        early_stopping = pickle.load(open(os.path.join(save_dir,"early_stopping.p"),"rb"))
        early_stopping.counter = 0
        avg_train_losses = pickle.load(open(os.path.join(save_dir,"avg_train_losses.p"),"rb"))
        avg_valid_losses = pickle.load(open(os.path.join(save_dir,"avg_valid_losses.p"),"rb"))
        print(avg_valid_losses)
    else:
        if save_model:
            if not os.path.isdir(save_dir):
                os.makedirs(save_dir)

        cur_epoch = 0   
        # initialize the early_stopping object
        early_stopping = EarlyStopping(patience=20, verbose=True)
        # to track the average training loss per epoch as the model trains
        avg_train_losses = []
        # to track the average validation loss per epoch as the model trains
        avg_valid_losses = []

    if args.start != 0:
        print('==> loading existing model')
        net.load_state_dict(torch.load('saved_models/sevir11/G_AB_42_0.02695_inf.pth'))
        # netB.load_state_dict(torch.load('saved_models/sevir11/G_BA_42_0.02695_inf.pth'))
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        # optimizerB = torch.optim.Adam(netB.parameters(), lr=args.lr)
        cur_epoch = args.start + 1

    print('Number of parameters: %s M.\n'%(utils.count_parameters(net)/1e6))
    
    if save_model: 
        with open(save_dir + "/model_params.txt", 'wt') as f:
            print('%s with %s loss.\n'%(args.model, args.loss), file=f)
            print('Number of parameters: %s.\n'%utils.count_parameters(net), file=f)
            print(net, file=f)

            
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    # optimizerB = optim.Adam(netB.parameters(), lr=args.lr)
    
    pla_lr_scheduler = lr_scheduler.ReduceLROnPlateau(optimizer,
                                                     factor=0.8,
                                                     mode='min',
                                                     patience=4000,
                                                     verbose=True)

    train_losses = []
    # to track the validation loss as the model trains
    valid_losses = []
    train_cycleloss = []
    for epoch in range(cur_epoch, args.epochs + 1):
        ###################
        # train the model #
        ###################
        gc.collect()
        train_loss = []
        train_cycle = []
        t = tqdm(trainLoader, leave=False, total=len(trainLoader))
        
        preds=[]
        for i, (inputVar, targetVar) in enumerate(t):
            inputs = inputVar.to(device)  
            targets = targetVar.to(device)
            B, T, C, H, W = inputs.shape
            B2, T2, C2, H2, W2 = targets.shape
            inputs = inputs.float()
            targets = targets.float()

            x = None

            optimizer.zero_grad()
            net.train()
            vil_input_images = inputs[:, :,:, :, :]
            # vil_future_images = targets[:, T2 - (C2 - 1):T2, C2 - 1:C2, :, :]
            vil_future_images = targets[:, :, :, :, :]

            # test_input = torch.randn(1, 20, 2, 288, 288).to(device)
            # test_input = torch.randn(1, 20, 2, 296, 296).to(device)
            # test_pred = net(test_input)
            #
            pred = net(vil_input_images)
            preds.append(pred.detach().cpu().numpy())


            loss = loss_functions.choose_loss(device, pred, vil_future_images,x, args).requires_grad_()

            train_loss.append(loss.item())
            loss_aver = loss.item() / args.batch_size
            train_losses.append(loss_aver)
            t.set_description('train loss: {:.4f}'.format(loss.item()))

            loss.backward()
            torch.nn.utils.clip_grad_value_(net.parameters(), clip_value=10.0)
            optimizer.step()

        train_loss = np.average(train_loss)
        train_cycleloss = 0

        # 打印每个epoch 的平均损失
        epoch_result = ("\n[%d/%d/%d][%s][Epoch %d/%d] [Average G loss: %f, cycle_loss: %f]"
                        % (
                            datetime.date.today().year,
                            datetime.date.today().month,
                            datetime.date.today().day,
                            args.version,
                            epoch,
                            args.epochs,
                            train_loss,
                            train_cycleloss,
                        ))
        with open("loss_result/training_losses_%s.txt" % (args.version), "a+") as f:
            # 将结果写入文件
            f.write(epoch_result)
            f.write("\n")
            f.flush()

        ######################
        # validate the model #
        ######################

        with torch.no_grad():
            # vali_loss, vali_cycle_loss, mse, mae, ssim, psnr = vali(net, netB, epoch, validLoader)
            vali_loss, tes_mse, tes_mae_2, tes_avg_ssim, tes_avg_psnr = tes(net, epoch, test_loader)
            epoch_val_result = (
                    "\n[%d/%d/%d][%s][Epoch %d/%d] [Average G loss: %f] [Average Cycle_loss: 0]"
                    "[mse: %f][mae: %f],[ssim: %f],[psnr: %f]"
                    % (
                        datetime.date.today().year,
                        datetime.date.today().month,
                        datetime.date.today().day,
                        args.version,
                        epoch,
                        args.epochs,
                        vali_loss,
                       # vali_cycle_loss,
                        tes_mse,
                        tes_mae_2,
                        tes_avg_ssim,
                        tes_avg_psnr
                    ))
            with open("loss_result/val_losses_%s.txt" % (args.version), "a+") as f:
                # 将结果写入文件
                f.write(epoch_val_result)
                f.write("\n")
                f.flush()
            print("Epoch: {0} | Train Loss: {1:.4f} Vali Loss: {2:.4f}\n".format(
                    epoch, train_loss, vali_loss))
            if (epoch + 1) % (args.log_step * 1) == 0:
                torch.save(net.state_dict(),
                           "saved_models/%s/G_AB_%d_%.5f_%.5f.pth" % (
                           args.dataset_name, epoch, vali_loss, tes_avg_psnr))
                # torch.save(netB.state_dict(),
                #            "saved_models/%s/G_BA_%d_%.5f_%.5f.pth" % (
                #            args.dataset_name, epoch, vali_loss, tes_avg_psnr))

        # if save_model:
        #     tb.add_scalar('ValidLoss', loss_aver, epoch)
        torch.cuda.empty_cache()

        avg_train_losses.append(train_loss)
        avg_valid_losses.append(vali_loss)
                    
        epoch_len = len(str(args.epochs))


        train_losses = []
        valid_losses = []
        #pla_lr_scheduler.step(valid_loss)  # lr_scheduler
        model_dict = {
            'epoch': epoch,
            'state_dict': net.state_dict(),
            'optimizer': optimizer.state_dict()
        }

        
        early_stopping(vali_loss.item(), model_dict, epoch, save_dir)

        if save_model: 
            pickle.dump(early_stopping, open(os.path.join(save_dir,"early_stopping.p"),"wb"))
            pickle.dump(avg_train_losses, open(os.path.join(save_dir,"avg_train_losses.p"),"wb"))
            pickle.dump(avg_valid_losses, open(os.path.join(save_dir,"avg_valid_losses.p"),"wb"))
        
        if early_stopping.early_stop:
            print("Early stopping")
            break
            
    gc.collect()
    return min(avg_valid_losses)


if __name__ == "__main__":
    model_name = 'mti_test'
    train(model_name, args, save_model=True)
    