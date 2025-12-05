#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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
from data.sevir.sevir_2_3 import load_data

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
import lpips
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score
from API import *
from API.metrics import PSNR
from eie_sevir.sevir.display import get_cmap
from exp_metric.pre_index import test_sevir
import properscoring as ps
# Set-up parameters

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='convlstm', help='convlstm, convgru or convcnn')
parser.add_argument('--num_layers', default=4, help='2, 3, 4 or 5')
parser.add_argument('--num_years', default=42, help='number of years of wind speed data')
parser.add_argument('--begin_testset', default=40, help='from which year to begin the testset')
parser.add_argument('--frames_predict',default=6,type=int,help='sum of predict frames')
parser.add_argument('--device',default='cpu')
parser.add_argument('--loss',default='mae_x')
parser.add_argument('--hpa',default=1000, help='1000, 925, 850 or 775')
parser.add_argument('--p0',default=90, help='lower control-point of the SERA loss')
parser.add_argument('--p1',default=99, help='upper control-point of the SERA loss')
parser.add_argument('--weighting_method',default='inv', help='inverse (inv) or linear (lin)')
parser.add_argument('--dataset_name', default='mae_xNoSTI',type=str, help='')
parser.add_argument('--version', default='deeprnnmae_xNoSTI',type=str, help='')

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
parser.add_argument('--start', default=42, type=int)

# parser.add_argument("--save_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mae_x/",
#                     help="metric path")
# parser.add_argument("--save_dir_tes", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mae_x/",
#                     help="metric path")
# parser.add_argument("--savedata_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mae_x/",
#                     help="metric path")

# parser.add_argument("--save_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mse/",
#                     help="metric path")
# parser.add_argument("--save_dir_tes", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mse/",
#                     help="metric path")
# parser.add_argument("--savedata_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mse/",
#                     help="metric path")
#
# parser.add_argument("--save_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mseNoSTI/",
#                     help="metric path")
# parser.add_argument("--save_dir_tes", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mseNoSTI/",
#                     help="metric path")
# parser.add_argument("--savedata_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mseNoSTI/",
#                     help="metric path")

parser.add_argument("--save_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mae_xNoSTI/",
                    help="metric path")
parser.add_argument("--save_dir_tes", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mae_xNoSTI/",
                    help="metric path")
parser.add_argument("--savedata_dir", type=str, default="/mnt/nas/b103/Liudufu/metric_result/deeprnn_mae_xNoSTI/",
                    help="metric path")
args = parser.parse_args()
print(args)


#
# saveimg_dir = os.path.join(args.saveimg_dir, str(args.start))
#
# if not os.path.exists(saveimg_dir):
#     os.makedirs(saveimg_dir)
#     print(f"Directory created: {saveimg_dir}")
# else:
#     print(f"Directory already exists: {saveimg_dir}")
# torch.cuda.set_device('cuda:0')
# cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# device = torch.device("cpu")
# Losses
# criterion_GAN = torch.nn.MSELoss()
random_seed = 128
np.random.seed(random_seed)
torch.manual_seed(random_seed)
if torch.cuda.device_count() > 1:
    torch.cuda.manual_seed_all(random_seed)
else:
    torch.cuda.manual_seed(random_seed)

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
    net = ED(encoder, decoder)
    netB = ED(encoderB, decoderB)


best_model_path = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper' \
                  '/rain/cyclegan/SimVP/results/Debug/' + 'checkpoint.pth'
train_model_path = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/' \
                   'ConvLSTM_PyTorch_master/saved_models/sevir11/G_AB_42_0.02695_inf.pth'
# mse
# train_model_path = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/' \
#                    'ConvLSTM_PyTorch_master/saved_models/sevir/G_AB_32_0.00407_35.98470.pth'

# mae_xNoSTI
# train_model_path = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/' \
#                    'ConvLSTM_PyTorch_master/saved_models/mae_xNoSTI/G_AB_36_0.02717_inf.pth'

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



def tes(generator, test_loader):
    generator.eval()
    pred_data1, truth_data1 = [], []
    pred_data2, truth_data2 = [], []
    pred_data3, truth_data3 = [], []
    # p_y = None
    # t_y = None
    # p_y3 = None
    # t_y3 = None
    # p_y1 = None
    # t_y1 = None
    # 用于保存最终传递给 test_sevir 的结果
    p_y1_list, t_y1_list = [], []
    p_y2_list, t_y2_list = [], []
    p_y3_list, t_y3_list = [], []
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

            h1_images = images[:,:6,:,:,:]
            h2_images = images[:,6:12,:,:,:]
            h3_images = images[:, 12:18, :, :, :]

            h1_vil_future_images = future_images[:,:6,:,:,:]
            h2_vil_future_images = future_images[:, 6:12, :, :, :]
            h3_vil_future_images = future_images[:, 12:18, :, :, :]

            pred_y1 = generator(h1_images)

            # p_y1 =pred_y if p_y1 is None else torch.cat((p_y1, pred_y), dim=0)
            # t_y1 = h1_vil_future_images if t_y1 is None else torch.cat((t_y1, h1_vil_future_images),dim = 0)

            h2_images[:, :, 3:4, :, :] = pred_y1.detach()
            pred_y2 = generator(h2_images)

            # p_y =pred_y2 if p_y is None else torch.cat((p_y, pred_y2), dim=0)
            # t_y = h2_vil_future_images if t_y is None else torch.cat((t_y, h2_vil_future_images),dim = 0)

            h3_images[:, :, 3:4, :, :] = pred_y2.detach()
            pred_y3 = generator(h3_images)

            # p_y3 =pred_y3 if p_y3 is None else torch.cat((p_y3, pred_y3), dim=0)
            # t_y3 = h3_vil_future_images if t_y3 is None else torch.cat((t_y3, h3_vil_future_images),dim = 0)

            p_y1_list.append(pred_y1.cpu())
            t_y1_list.append(h1_vil_future_images.cpu())
            p_y2_list.append(pred_y2.cpu())
            t_y2_list.append(h2_vil_future_images.cpu())
            p_y3_list.append(pred_y3.cpu())
            t_y3_list.append(h3_vil_future_images.cpu())


            # 将提取的数据添加到列表中
            truth_data1.append(h1_vil_future_images.squeeze(0)[:, -1, :, :].cpu())
            pred_data1.append(pred_y1.squeeze(0)[:, -1, :, :].cpu())

            truth_data2.append(h2_vil_future_images.squeeze(0)[:, -1, :, :].cpu())
            pred_data2.append(pred_y2.squeeze(0)[:, -1, :, :].cpu())

            truth_data3.append(h3_vil_future_images.squeeze(0)[:, -1, :, :].cpu())
            pred_data3.append(pred_y3.squeeze(0)[:, -1, :, :].cpu())

            t.set_description(f"[Batch {i}/{len(test_loader)}]")


    # 将拼接后的张量用于 test_sevir
    p_y1 = torch.cat(p_y1_list, dim=0)
    t_y1 = torch.cat(t_y1_list, dim=0)
    p_y2 = torch.cat(p_y2_list, dim=0)
    t_y2 = torch.cat(t_y2_list, dim=0)
    p_y3 = torch.cat(p_y3_list, dim=0)
    t_y3 = torch.cat(t_y3_list, dim=0)

    test_sevir(p_y1.numpy(), t_y1.numpy(), epoch=args.start, method='deeprnn_h1_draw_maeNoSTI',
               save_dir=args.save_dir)
    # test_sevir(p_y2.numpy(), t_y2.numpy(), epoch=args.start, method='deeprnn_h2_draw_maeNoSTI',
    #            save_dir=args.save_dir)
    # test_sevir(p_y3.numpy(), t_y3.numpy(), epoch=args.start, method='deeprnn_h3_draw_maeNoSTI',
    #            save_dir=args.save_dir)
    # total_loss = np.average(total_loss)
    # preds = np.concatenate(preds_lst, axis=0)
    # trues = np.concatenate(trues_lst, axis=0)
    # mse, mae_2, ssim, psnr = metric(preds, trues, 0, 1, True)

    pred_data1 = torch.cat(pred_data1,dim=0)
    truth_data1 = torch.cat(truth_data1, dim=0)
    pred_data1 = torch.where(pred_data1 < 0.005, torch.tensor(0.0, device=pred_data1.device), pred_data1)

    # pred_data2 = torch.cat(pred_data2,dim=0)
    # truth_data2 = torch.cat(truth_data2, dim=0)
    # pred_data2 = torch.where(pred_data2 < 0.005, torch.tensor(0.0, device=pred_data2.device), pred_data2)
    #
    # pred_data3 = torch.cat(pred_data3,dim=0)
    # truth_data3 = torch.cat(truth_data3, dim=0)
    # pred_data3 = torch.where(pred_data3 < 0.005, torch.tensor(0.0, device=pred_data3.device), pred_data3)


    return pred_data1, truth_data1
    # return pred_data1,truth_data1,pred_data2,truth_data2, pred_data3, truth_data3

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

def calculate_crps(pred, truth):
    """
    计算CRPS指标，pred和truth都是三维数组，形状为 (N, H, W)
    pred 是预测值，truth 是真实值
    """
    crps_scores = []

    # 假设pred和truth是 (N, H, W) 形状的数组
    # N 是样本数量，H 和 W 是图像的高和宽
    for i in range(pred.shape[0]):
        # 对每个样本，计算 CRPS
        pred_sample = pred[i]  # (H, W)
        truth_sample = truth[i]  # (H, W)

        # properscoring库要求预测分布为一维的样本集合
        # 假设预测是连续的，我们可以将图像展平成一维数组
        crps_score = ps.crps_ensemble(truth_sample.flatten(), pred_sample.flatten())
        crps_scores.append(crps_score)

    # 返回CRPS的平均值
    return np.mean(crps_scores)


def cal_batch_lpips(preds, trues):
    #  [batch_size, seq_len, 1, 64, 64]
    lpips_fn = lpips.LPIPS(net='alex', verbose=False)
    def trans(seq: np.ndarray):
        seq = torch.from_numpy(seq).float()
        seq = seq.repeat(1, 1, 3, 1, 1) if len(seq.shape) == 5 else seq.unsqueeze(2).repeat(1, 1, 3, 1, 1)
        # seq = seq / self.value_scale
        # seq = seq * 2.0 - 1.0
        # if torch.cuda.is_available():
        #     seq = seq.cuda()
        return seq

    preds = trans(preds)
    trues = trans(trues)

    lpips_seq = []
    for t in range(preds.shape[1]):
        lpips_frame = lpips_fn(preds[:, t], trues[:, t]).detach().cpu().numpy()
        lpips_seq.append(lpips_frame)
    lpips_seq = np.array(lpips_seq).squeeze()
    # lpips_seq = lpips_seq.transpose(1, 0)
    lpips_batch = np.mean(lpips_seq)
    return lpips_batch



def tescrps(pred, truth, batch):
    t = pred
    x1 = np.where(t <= 5, 0, t)
    x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
    x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
    pred = x3

    t = truth
    x1 = np.where(t <= 5, 0, t)
    x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
    x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
    true = x3

    result = ""
    dir = args.save_dir
    filename = f'deeprnn_mseNoSTI_epoch_25.txt'
    if not os.path.exists(dir):
        os.makedirs(dir)
    filename = os.path.join(dir, filename)
    # 循环六次，每次选择不同的起始下标
    with open(filename, "a") as f:
        for i in range(6):
            # 选择下标为 i, i+6, i+12, ..., 直到 5994 的数据
            indices = np.arange(i, batch, 6)
            sel_pred = pred[indices]  # shape will be (1000, 256, 256)
            sel_truth = true[indices]
            crps_result = calculate_crps(sel_pred, sel_truth)

            exsel_pred_data = np.expand_dims(np.expand_dims(sel_pred, axis=1), axis=2)
            exsel_truth_data = np.expand_dims(np.expand_dims(sel_truth, axis=1), axis=2)
            Lpips = cal_batch_lpips(exsel_pred_data, exsel_truth_data)

            result_str = "第{:2d}帧\t{:.4f}\t{:.4f}\n".format(i + 1, crps_result,Lpips)
            # print(f"CRPS的平均值为: {crps_result:.4f}")
            print(result_str, end='')
            f.write(result_str)

        f.write("=========================\n")


def draw(truth, pred, num):
    truth = truth[:,:,:] * 255.0
    pred = pred[:,:,:] * 255.0

    # 将PyTorch张量转换为NumPy数组
    truth_np = truth.cpu().numpy()
    pred_np = pred.cpu().numpy()

    # os.makedirs(args.savedata_dir+"%s" % (args.start), exist_ok=True)
    # 保存truth和pred为.npy文件
    np.save(args.savedata_dir+'images{}/truth_h{}.npy'.format(num,num), truth_np)
    np.save(args.savedata_dir+'images{}/pred_h{}.npy'.format(num,num), pred_np)


    B, H, W = truth.shape
    tescrps(pred_np,truth_np, B)

    name = ["vil"]
    i = 0
    z = 0
    titles = ['+10 Min', '+20 Min', '+30 Min', '+40 Min', '+50 Min', '+60 Min']
    while i < (B // 2):
        # dansaveimg_dir = os.path.join(saveimg_dir, str(z+1))
        # if not os.path.exists(dansaveimg_dir):
        #     os.makedirs(dansaveimg_dir)
        #     print(f"Directory created: {dansaveimg_dir}")
        # else:
        #     print(f"Directory already exists: {dansaveimg_dir}")

        fig, axs = plt.subplots(2, 7, figsize=(20, 6), constrained_layout=True)

        print(f"id of axs: {z}")
        for k in range(6):
            im = axs[0, k].imshow(truth_np[i+k, :, :], aspect='auto', cmap=vil_cmap,
                                  norm=vil_norm, vmin=vil_vmin, vmax=vil_vmax)
            axs[0, k].set_title(titles[k], fontsize=18)
            axs[0, k].axis('off')  # 隐藏坐标轴

        true_image6 = truth_np[i + 5, :, :]
        # t = true_image6
        # x1 = np.where(t <= 5, 0, t)
        # x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
        # x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
        # true_image6 = x3
        axs[0, 6].axis('off')
        for k in range(6):
            im2 = axs[1, k].imshow(pred_np[i+k, :, :], aspect='auto', cmap=vil_cmap,
                                  norm=vil_norm, vmin=vil_vmin, vmax=vil_vmax)
            axs[1, k].axis('off')  # 隐藏坐标轴

        pred_image6 = pred_np[i + 5, :, :]
        # t = pred_image6
        # x1 = np.where(t <= 5, 0, t)
        # x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
        # x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
        # pred_image6 = x3

        diff_np = true_image6 - pred_image6

        im_diff = axs[1, 6].imshow(diff_np, aspect='auto', cmap="bwr",
                                   vmin=-np.max(np.abs(diff_np)), vmax=np.max(np.abs(diff_np)))


        axs[1, 6].axis('on')
        axs[1, 6].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)  # 隐藏刻度线和标签
        # 显示边框
        for spine in axs[1, 6].spines.values():
            spine.set_edgecolor('black')  # 设置边框颜色
            spine.set_linewidth(0.5)        # 设置边框宽度

        # cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
        # cbar = fig.colorbar(im_diff, cax=cbar_ax, orientation='vertical',
        #                     ticks=np.linspace(-np.max(np.abs(diff_np)), np.max(np.abs(diff_np)), 5))

        plt.subplots_adjust(wspace=0.05, hspace=0.05)
        plt.savefig(args.save_dir + "images{}/{}_{}.png".format(num,args.start,i))
        plt.close()

        i += 6
        z +=1



# 将列表转换为一个大的 tensor，大小为 (500, 128, 128)

with torch.no_grad():
    pred_data1,truth_data1 = tes(net, test_loader)
    # draw(truth_data1, pred_data1,1)
    # draw(truth_data2, pred_data2,2)
    # draw(truth_data3, pred_data3,3)
    print(1)


