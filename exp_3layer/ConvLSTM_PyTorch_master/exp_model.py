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
import time
import pickle
import gc
# torch.backends.cudnn.enabled = False
sys.path.append('/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/')
from data.sevir.sevir_loader_256 import load_data

root = '/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/'

data_root = root + 'data/'

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='convlstm', help='convlstm, convgru or convcnn')
parser.add_argument('--num_layers', default=3, help='2, 3, 4 or 5')
parser.add_argument('--num_years', default=42, help='number of years of wind speed data')
parser.add_argument('--begin_testset', default=40, help='from which year to begin the testset')
parser.add_argument('--frames_predict', default=6, type=int, help='sum of predict frames')
parser.add_argument('--device', default='cpu')
parser.add_argument('--hpa', default=1000, help='1000, 925, 850 or 775')
parser.add_argument('--p0', default=90, help='lower control-point of the SERA loss')
parser.add_argument('--p1', default=99, help='upper control-point of the SERA loss')
parser.add_argument('--weighting_method', default='inv', help='inverse (inv) or linear (lin)')

# training/optimization related:
parser.add_argument('--batch_size', default=4, type=int, help='mini-batch size')
parser.add_argument('--val_batch_size', default=4, type=int, help='mini-batch size')
parser.add_argument('--n_cpu', default=8, type=int, help='cpu count')
parser.add_argument('--m', default=6, type=int, help='training time step')
parser.add_argument('--L', default=7, type=int, help='forcast time step')
parser.add_argument('--width', default=256, type=int, help='image h,w')
parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
parser.add_argument('--epochs', default=200, type=int, help='sum of epochs')

args = parser.parse_args()

args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device = args.device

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

x = torch.rand((4, 6, 4, 256, 256)).to(device)
encoder_params = convlstm_encoder_params(args.num_layers, input_len=args.frames_predict, width=args.width)
decoder_params = convlstm_decoder_params(args.num_layers, output_len=args.frames_predict, width=args.width)
encoder = Encoder(encoder_params[0], encoder_params[1]).to(device)
decoder = Decoder(decoder_params[0], decoder_params[1], args.num_layers, args.frames_predict).to(device)
net = ED(encoder, decoder)
net.to(device)
x2 = torch.rand((4, 6, 7, 256, 256)).to(device)
encoder_params = convlstm_encoder_paramsB(args.num_layers, input_len=args.frames_predict, width=args.width)
decoder_params = convlstm_decoder_paramsB(args.num_layers, output_len=args.frames_predict, width=args.width)
encoder = Encoder(encoder_params[0], encoder_params[1]).to(device)
decoder = Decoder(decoder_params[0], decoder_params[1], args.num_layers, args.frames_predict).to(device)
net2 = ED(encoder, decoder)
net2.to(device)

pred = net(x)
pred2 = net2(x2)
print(1)
def compute_distr(data):
    l, r = -5, 10  # data.min(), data.max()
    bins = np.linspace(l, r, (r - l) * 10 + 1)
    hist, bin_edges = np.histogram(data, bins)
    return hist, bins


def train(STAMP, args, a, b, c, save_model=True):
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

    if args.model == 'convlstm':
        encoder_params = convlstm_encoder_params(args.num_layers, input_len=args.frames_predict)
        decoder_params = convlstm_decoder_params(args.num_layers, output_len=args.frames_predict)
    elif args.model == 'convgru':
        encoder_params = convgru_encoder_params(args.num_layers, input_len=args.frames_predict)
        decoder_params = convgru_decoder_params(args.num_layers, output_len=args.frames_predict)

    if args.model == 'convcnn':
        net = CNNModel()
    else:
        encoder = Encoder(encoder_params[0], encoder_params[1]).to(device)
        decoder = Decoder(decoder_params[0], decoder_params[1], args.num_layers).to(device)
        net = ED(encoder, decoder)

    if save_model:
        if not os.path.isdir(run_dir):
            os.makedirs(run_dir)
        tb = SummaryWriter(run_dir)

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    net.to(device)

    if os.path.exists(os.path.join(save_dir, 'checkpoint.pth.tar')):
        # load existing model
        print('==> loading existing model')
        model_info = torch.load(os.path.join(save_dir, 'checkpoint.pth.tar'))
        net.load_state_dict(model_info['state_dict'])
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        optimizer.load_state_dict(model_info['optimizer'])
        cur_epoch = model_info['epoch'] + 1
        early_stopping = pickle.load(open(os.path.join(save_dir, "early_stopping.p"), "rb"))
        early_stopping.counter = 0
        avg_train_losses = pickle.load(open(os.path.join(save_dir, "avg_train_losses.p"), "rb"))
        avg_valid_losses = pickle.load(open(os.path.join(save_dir, "avg_valid_losses.p"), "rb"))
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

    print('Number of parameters: %s M.\n' % (utils.count_parameters(net) / 1e6))

    if save_model:
        with open(save_dir + "/model_params.txt", 'wt') as f:
            print('%s with %s loss.\n' % (args.model, args.loss), file=f)
            print('Number of parameters: %s.\n' % utils.count_parameters(net), file=f)
            print(net, file=f)

    optimizer = optim.Adam(net.parameters(), lr=args.lr)

    # pla_lr_scheduler = lr_scheduler.ReduceLROnPlateau(optimizer,
    #                                                  factor=0.5,
    #                                                  patience=4,
    #                                                  verbose=True)

    # to track the training loss as the model trains
    train_losses = []
    # to track the validation loss as the model trains
    valid_losses = []