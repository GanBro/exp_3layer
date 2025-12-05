#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from encoder import Encoder
from decoder import Decoder
from model import ED
from net_params import convlstm_encoder_params, convlstm_decoder_params, convgru_encoder_params, convgru_decoder_params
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
sys.path.append('/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/')
from data.sevir.sevir_loader_256 import load_data

from torch.utils.data import DataLoader
from torchvision import datasets
from torch.autograd import Variable
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity as cal_ssim

from utils import *
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
import torch

import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score
from API import *
from API.metrics import PSNR
from eie_sevir.sevir.display import get_cmap
from exp_metric.pre_index import test_sevir
parser = argparse.ArgumentParser()
# Set-up parameters

parser.add_argument('--model', default='convlstm', help='convlstm, convgru or convcnn')
parser.add_argument('--num_layers', default=4, help='2, 3, 4 or 5')
parser.add_argument('--num_years', default=42, help='number of years of wind speed data')
parser.add_argument('--begin_testset', default=40, help='from which year to begin the testset')
parser.add_argument('--frames_predict',default=6,type=int,help='sum of predict frames')
parser.add_argument('--device',default='cpu')
parser.add_argument('--loss',default='astloss')
parser.add_argument('--hpa',default=1000, help='1000, 925, 850 or 775')
parser.add_argument('--p0',default=90, help='lower control-point of the SERA loss')
parser.add_argument('--p1',default=99, help='upper control-point of the SERA loss')
parser.add_argument('--weighting_method',default='inv', help='inverse (inv) or linear (lin)')
parser.add_argument('--dataset_name', default='sevir6',type=str, help='')
parser.add_argument('--version', default='deeprnn6_v1',type=str, help='')

# training/optimization related:
parser.add_argument('--batch_size', default=1, type=int, help='mini-batch size')
parser.add_argument('--val_batch_size', default=1, type=int, help='mini-batch size')
parser.add_argument('--n_cpu', default=8, type=int, help='cpu count')
parser.add_argument('--m', default=6, type=int, help='training time step')
parser.add_argument('--L', default=7, type=int, help='forcast time step')
parser.add_argument('--width', default=256, type=int, help='image h,w')
parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
parser.add_argument('--epochs', default=200, type=int, help='sum of epochs')
parser.add_argument('--log_step', default=1, type=int)
parser.add_argument('--start', default=38, type=int)

parser.add_argument("--save_dir", type=str, default="/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper"
                                                    "/rain/cyclegan/exp_metric/results/deeprnn_astloss/",
                    help="metric path")
parser.add_argument("--savedata_dir", type=str, default="/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper"
                                                        "/rain/cyclegan/exp_metric/pre_data/deeprnn_astloss/",
                    help="metric path")
args = parser.parse_args()
print(args)

# Create sample and checkpoint directories
os.makedirs("/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/ConvLSTM_PyTorch_master/results/images/%s" % args.version, exist_ok=True)
os.makedirs("/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/ConvLSTM_PyTorch_master/results/images/%s/%s" % (args.version, args.start), exist_ok=True)
# os.makedirs("saved_models/%s" % opt.dataset_name, exist_ok=True)

save_dir = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/ConvLSTM_PyTorch_master/results/images/%s/%s/' \
           % (args.version, args.start)

# torch.cuda.set_device('cuda:0')
# cuda = torch.cuda.is_available()
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")
# Losses
# criterion_GAN = torch.nn.MSELoss()

if args.model == 'convlstm':
    encoder_params = convlstm_encoder_params(args.num_layers, input_len=args.frames_predict, width=args.width)
    decoder_params = convlstm_decoder_params(args.num_layers, output_len=args.frames_predict, width=args.width)
    encoder_paramsB = convlstm_encoder_paramsB(args.num_layers, input_len=args.frames_predict, width=args.width)
    decoder_paramsB = convlstm_decoder_paramsB(args.num_layers, output_len=args.frames_predict, width=args.width)
elif args.model == 'convgru':
    encoder_params = convgru_encoder_params(args.num_layers, input_len=args.frames_predict)
    decoder_params = convgru_decoder_params(args.num_layers, output_len=args.frames_predict)

if args.model == 'convcnn':
    net = CNNModel()
    netB = CNNModel()
else:
    encoder = Encoder(encoder_params[0], encoder_params[1]).to(device)
    decoder = Decoder(decoder_params[0], decoder_params[1], args.num_layers, args.frames_predict).to(device)

    encoderB = Encoder(encoder_paramsB[0], encoder_paramsB[1]).to(device)
    decoderB = Decoder(decoder_paramsB[0], decoder_paramsB[1], args.num_layers, args.frames_predict).to(device)
    net = ED(encoder, decoder).to(device)
    netB = ED(encoderB, decoderB).to(device)


best_model_path = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper' \
                  '/rain/cyclegan/SimVP/results/Debug/' + 'checkpoint.pth'
train_model_path = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/' \
                   'ConvLSTM_PyTorch_master/saved_models/sevir6/G_AB_38_0.23601_35.90499.pth'


net.load_state_dict(torch.load(train_model_path,map_location=device))

def loss_hinge_gen(score_generated):
    """Generator hinge loss."""
    loss = -torch.mean(score_generated)
    return loss
def loss_hinge_disc(score_generated, score_real):
    """Discriminator hinge loss."""
    l1 = F.relu(1.0 - score_real)
    loss = torch.mean(l1)
    l2 = F.relu(1.0 + score_generated)
    loss += torch.mean(l2)
    return loss
def grid_cell_regularizer(generated_samples, batch_targets):
    """Grid cell regularizer.

    Args:
      generated_samples: Tensor of size [n_samples, batch_size, 18, 256, 256, 1].
      batch_targets: Tensor of size [batch_size, 18, 256, 256, 1].

    Returns:
      loss: A tensor of shape [batch_size].
    """
    gen_mean = torch.mean(generated_samples, dim=0)
    # TODO Possibly change clip here?
    weights = torch.clip(batch_targets, 0.0, 24.0)
    loss = torch.mean(torch.abs(gen_mean - batch_targets) * weights)
    return loss

config = args.__dict__
test_loader = load_data(args.batch_size, args.val_batch_size, args.n_cpu, args.m, args.L, 'test')
# Tensor = torch.cuda.FloatTensor if cuda else torch.Tensor
Tensor = torch.Tensor
vil_cmap,vil_norm,vil_vmin,vil_vmax = get_cmap('vil',encoded=True)

avg_ssim, avg_psnr = 0, 0

def tes(generator, test_loader):
    generator.eval()
    pred_data = []
    truth_data = []
    preds_lst, trues_lst, total_loss = [], [], []
    p_y = None
    t_y = None
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            # 测试步骤
            # 1. 生成预测
            real_A = Variable(batch[0].type(Tensor).to(device))
            real_B = Variable(batch[1].type(Tensor).to(device))

            B2, T2, C2, H2, W2 = real_B.shape

            images = real_A.float()
            future_images = real_B.float()

            pred_y = generator(images)
            vil_future_images = future_images[:, T2 - (C2-1):T2, C2 - 1:C2, :, :]

            p_y =pred_y if p_y is None else torch.cat((p_y, pred_y), dim=0)
            t_y = vil_future_images if t_y is None else torch.cat((t_y, vil_future_images),dim = 0)


            si_future_images = vil_future_images[-1, :, :, :, :]
            si_future_images = si_future_images[:, -1, :, :]
            # 将提取的数据添加到列表中
            truth_data.append(si_future_images)

            list(map(lambda data, lst: lst.append(data.detach().cpu().numpy()), [
                pred_y, vil_future_images], [preds_lst, trues_lst]))

            x = None
            loss_GAN_AB = loss_functions.choose_loss(device, pred_y, vil_future_images, x, args)
            total_loss.append(loss_GAN_AB.mean().item())

            print("\r[Batch %d/%d] [G loss: %f, ]"
                  % (
                      i,
                      len(test_loader),
                      loss_GAN_AB.item(),
                  ))
            tmp_data = pred_y.squeeze(0)
            tmp_data = tmp_data[:, -1, :, :]
            pred_data.append(tmp_data)

    test_sevir(p_y.cpu().numpy(), t_y.cpu().numpy(), epoch=args.start, method='deeprnn', save_dir=args.save_dir)
    total_loss = np.average(total_loss)
    preds = np.concatenate(preds_lst, axis=0)
    trues = np.concatenate(trues_lst, axis=0)
    mse, mae_2, ssim, psnr = metric(preds, trues, 0, 1, True)

    pred_data = torch.cat(pred_data,dim=0)
    truth_data = torch.cat(truth_data, dim=0)
    pred_data = torch.where(pred_data < 0.005, torch.tensor(0.0, device=pred_data.device), pred_data)
    return pred_data,truth_data, total_loss,mse, mae_2, ssim, psnr


def anomaly_correlation(truth,pred):
    """
    计算异常相关系数（ACC）
    :param obs: 观测数据，numpy数组
    :param pred: 模型预测数据，numpy数组
    :return: 异常相关系数，float类型
    """
    anom_truth = truth - np.mean(truth)
    anom_pred = pred - np.mean(pred)
    acc, _ = pearsonr(anom_truth, anom_pred)
    return acc


def calculate_metrics(truth, pred):
    mae = mean_absolute_error(truth, pred)
    rmse = np.sqrt(mean_squared_error(truth, pred))
    if isinstance(truth, torch.Tensor):
        truth = truth.cpu().numpy()
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    mba = np.mean(pred) - np.mean(truth)
    acc = anomaly_correlation(truth, pred)

    return mae, rmse, mba, acc


def draw(truth, pred, avg_loss):
    truth = truth[:,:,:] * 255.0
    pred = pred[:,:,:] * 255.0

    # 将PyTorch张量转换为NumPy数组
    truth_np = truth.cpu().numpy()
    pred_np = pred.cpu().numpy()

    os.makedirs(args.savedata_dir+"%s" % (args.start), exist_ok=True)
    # 保存truth和pred为.npy文件
    np.save(args.savedata_dir+'{}/truth.npy'.format(args.start), truth_np)
    np.save(args.savedata_dir+'{}/pred.npy'.format(args.start), pred_np)


    B, H, W = truth.shape
    name = ["vil"]
    i = 0
    z = 0
    while i < (B // 200):
        os.makedirs("results/images/%s/%s/%s" % (args.version, args.start, z+1), exist_ok=True)
        for k in range(args.m):
            for j,name1 in enumerate(name):

                # Create the map
                fig, axs = plt.subplots(1, 2, figsize=(24, 8))

                mae, rmse, mba, acc = calculate_metrics(truth[i+k].cpu().flatten(), pred[i+k].cpu().flatten())
                psnr = PSNR(pred[i+k, :, :].cpu(), truth[i+k, :, :].cpu())
                ssim = cal_ssim(pred[i+k, :, :].cpu().numpy(), truth[i+k, :, :].cpu().numpy(), multichannel=True,
                         data_range=255.0)
                # Set the common title for the subplots
                fig.suptitle("{:4s}:{:2d} mae: {:2.2f} rmse: {:2.2f} mba:{:2.2f}  acc:{:1.4f} ssim:{:2.2f} "
                             " psnr:{:1.4f} ".format(name1,i+1,mae, rmse, mba, acc,ssim, psnr), fontsize=16)
                im0 = axs[0].imshow(pred[i+k, :, :].cpu().numpy(),aspect='auto',cmap=vil_cmap,
                                    norm=vil_norm,vmin=vil_vmin,vmax=vil_vmax)
                axs[0].set_title('Pred: {:2.2f} avg_ssim:{:2.2f} avg_psnr:{:2.2f}'.format(avg_loss, avg_ssim, avg_psnr))
                fig.colorbar(im0, ax=axs[0], orientation='vertical')

                im1 = axs[1].imshow(truth[i+k, :, :].cpu().numpy(), aspect='auto',cmap=vil_cmap,
                                    norm=vil_norm,vmin=vil_vmin,vmax=vil_vmax)
                axs[1].set_title('Truth')#标题
                fig.colorbar(im1, ax=axs[1], orientation='vertical')
                # Display the plot
                # plt.show()
                plt.savefig(save_dir + "{}/{}_{}_{}.png".format(z+1,args.start,k+1,ssim))
                plt.close()

        i += args.m
        z +=1



# 将列表转换为一个大的 tensor，大小为 (500, 128, 128)

pred_data,truth_data, avg_loss, mse, mae_2, avg_ssim, avg_psnr = tes(net, test_loader)

draw(truth_data, pred_data, avg_loss=avg_loss)
print(1)


