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
from data.sevir.sevir_loader_256 import load_data
from exp_metric.pre_index import test_sevir

class GradientDifferenceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(GradientDifferenceLoss, self).__init__()

    def forward(self, inputs, targets):

        gradient_diff = (inputs.diff(axis=-1)-targets.diff(axis=-1)).pow(2).sum() + (inputs.diff(axis=-2)-targets.diff(axis=-2)).pow(2).sum()
        loss_gdl = gradient_diff/inputs.numel()

        return loss_gdl


# version adaptation for PyTorch > 1.7.1
IS_HIGH_VERSION = tuple(map(int, torch.__version__.split('+')[0].split('.'))) > (1, 7, 1)
if IS_HIGH_VERSION:
    import torch.fft
class FocalFrequencyLoss(nn.Module):
    """The torch.nn.Module class that implements focal frequency loss - a
    frequency domain loss function for optimizing generative models.

    Ref:
    Focal Frequency Loss for Image Reconstruction and Synthesis. In ICCV 2021.
    <https://arxiv.org/pdf/2012.12821.pdf>

    Args:
        loss_weight (float): weight for focal frequency loss. Default: 1.0
        alpha (float): the scaling factor alpha of the spectrum weight matrix for flexibility. Default: 1.0
        patch_factor (int): the factor to crop image patches for patch-based focal frequency loss. Default: 1
        ave_spectrum (bool): whether to use minibatch average spectrum. Default: False
        log_matrix (bool): whether to adjust the spectrum weight matrix by logarithm. Default: False
        batch_matrix (bool): whether to calculate the spectrum weight matrix using batch-based statistics. Default: False
    """

    def __init__(self, loss_weight=1.0, alpha=1.0, patch_factor=1, ave_spectrum=False, log_matrix=False, batch_matrix=False):
        super(FocalFrequencyLoss, self).__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        self.patch_factor = patch_factor
        self.ave_spectrum = ave_spectrum
        self.log_matrix = log_matrix
        self.batch_matrix = batch_matrix

    def tensor2freq(self, x):
        # crop image patches
        patch_factor = self.patch_factor
        _, _, h, w = x.shape
        assert h % patch_factor == 0 and w % patch_factor == 0, (
            'Patch factor should be divisible by image height and width')
        patch_list = []
        patch_h = h // patch_factor
        patch_w = w // patch_factor
        for i in range(patch_factor):
            for j in range(patch_factor):
                patch_list.append(x[:, :, i * patch_h:(i + 1) * patch_h, j * patch_w:(j + 1) * patch_w])

        # stack to patch tensor
        y = torch.stack(patch_list, 1)

        # perform 2D DFT (real-to-complex, orthonormalization)
        if IS_HIGH_VERSION:
            freq = torch.fft.fft2(y, norm='ortho')
            freq = torch.stack([freq.real, freq.imag], -1)
        else:
            freq = torch.rfft(y, 2, onesided=False, normalized=True)
        return freq

    def loss_formulation(self, recon_freq, real_freq, matrix=None):
        # spectrum weight matrix
        if matrix is not None:
            # if the matrix is predefined
            weight_matrix = matrix.detach()
        else:
            # if the matrix is calculated online: continuous, dynamic, based on current Euclidean distance
            matrix_tmp = (recon_freq - real_freq) ** 2
            matrix_tmp = torch.sqrt(matrix_tmp[..., 0] + matrix_tmp[..., 1]) ** self.alpha

            # whether to adjust the spectrum weight matrix by logarithm
            if self.log_matrix:
                matrix_tmp = torch.log(matrix_tmp + 1.0)

            # whether to calculate the spectrum weight matrix using batch-based statistics
            if self.batch_matrix:
                matrix_tmp = matrix_tmp / matrix_tmp.max()
            else:
                matrix_tmp = matrix_tmp / matrix_tmp.max(-1).values.max(-1).values[:, :, :, None, None]

            matrix_tmp[torch.isnan(matrix_tmp)] = 0.0
            matrix_tmp = torch.clamp(matrix_tmp, min=0.0, max=1.0)
            weight_matrix = matrix_tmp.clone().detach()

        assert weight_matrix.min().item() >= 0 and weight_matrix.max().item() <= 1, (
            'The values of spectrum weight matrix should be in the range [0, 1], '
            'but got Min: %.10f Max: %.10f' % (weight_matrix.min().item(), weight_matrix.max().item()))

        # frequency distance using (squared) Euclidean distance
        tmp = (recon_freq - real_freq) ** 2
        freq_distance = tmp[..., 0] + tmp[..., 1]

        # dynamic spectrum weighting (Hadamard product)
        loss = weight_matrix * freq_distance
        return torch.mean(loss)

    def forward(self, pred, target, matrix=None, **kwargs):
        """Forward function to calculate focal frequency loss.

        Args:
            pred (torch.Tensor): of shape (N, C, H, W). Predicted tensor.
            target (torch.Tensor): of shape (N, C, H, W). Target tensor.
            matrix (torch.Tensor, optional): Element-wise spectrum weight matrix.
                Default: None (If set to None: calculated online, dynamic).
        """
        pred = pred[-1, :, :, :]
        target = target[-1, :, :, :]
        pred_freq = self.tensor2freq(pred)
        target_freq = self.tensor2freq(target)

        # whether to use minibatch average spectrum
        if self.ave_spectrum:
            pred_freq = torch.mean(pred_freq, 0, keepdim=True)
            target_freq = torch.mean(target_freq, 0, keepdim=True)

        # calculate focal frequency loss
        return self.loss_formulation(pred_freq, target_freq, matrix) * self.loss_weight



parser = argparse.ArgumentParser()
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
parser.add_argument('--batch_size', default=2, type=int, help='mini-batch size')
parser.add_argument('--val_batch_size', default=2, type=int, help='mini-batch size')
parser.add_argument('--n_cpu', default=8, type=int, help='cpu count')
parser.add_argument('--m', default=6, type=int, help='training time step')
parser.add_argument('--L', default=7, type=int, help='forcast time step')
parser.add_argument('--width', default=256, type=int, help='image h,w')
parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
parser.add_argument('--epochs', default=200, type=int, help='sum of epochs')
parser.add_argument('--log_step', default=1, type=int)
parser.add_argument('--start', default=0, type=int)

parser.add_argument("--save_dir", type=str, default="/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/"
                                                    "rain/cyclegan/Deep_RNN/ConvLSTM_PyTorch_master/results/metric/",
                    help="metric path")
parser.add_argument("--savedata_dir", type=str, default="/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper"
                                                        "/rain/cyclegan/exp_metric/pre_data/deeprnn/",
                    help="metric path")

args = parser.parse_args()




cuda = torch.cuda.is_available()
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


pred = torch.rand((1, 6, 1, 256, 256)).to(device)
vil_input_images = torch.rand((1, 6, 1, 256, 256)).to(device)
x = None

ffloss = FocalFrequencyLoss()

loss =((pred-vil_input_images)**2).mean()
sqs = ((vil_input_images ** 2).mean() / ((pred-vil_input_images)**2).mean()).sqrt()
lpLoss = (((pred-vil_input_images)**2).mean() / (vil_input_images ** 2).mean())

print(f'mse:{loss.item()}')
print(f'sqs:{sqs.item()}')
print(f'lpLoss:{lpLoss.item()}')
gdloss = GradientDifferenceLoss()
print(f'gdloss:{gdloss.forward(pred, vil_input_images).item()}')
print(f'gdloss:{gdloss(pred, vil_input_images).item()}')

gdl = gdloss(pred, vil_input_images)
ms = ((pred-vil_input_images)**2).mean()
a = (((vil_input_images)**2).mean() / (pred ** 2).mean())
b = (((pred-vil_input_images)**2).mean() / (vil_input_images ** 2).mean())
c = ((vil_input_images).mean()*3.5).exp()
weitloss = ms + a * b * gdl
weitloss2 = ms + a * gdl
weitloss3 = ms + a * c* gdl
weitloss4 = ms + a *b* c* gdl
print(f'weitloss:{weitloss.item()}')
print(f'weitloss2:{weitloss2.item()}')
print(f'weitloss3:{weitloss3.item()}')
print(f'weitloss4:{weitloss4.item()}')
ast_gdloss = (((pred-vil_input_images)**2).mean() / (vil_input_images ** 2).mean()) * gdloss.forward(pred, vil_input_images)
print(f'ast_gdloss:{ast_gdloss.item()}')
print(vil_input_images.mean())
print(vil_input_images.mean().exp())
print((vil_input_images ** 2).mean())
a = (vil_input_images ** 2).mean().exp()
miast_sdloss = ast_gdloss*a
print(f'miast_sdloss:{miast_sdloss.item()}')



astloss = loss_functions.choose_loss(device, pred, vil_input_images,x, args).requires_grad_()

print(f'stiLoss:{astloss.item()}')

fflosses = ffloss(pred, vil_input_images)
print(f'fflosses:{fflosses.item()}')

adst_loss = (((pred-vil_input_images)**2).mean() / (pred ** 2).mean()) + (((vil_input_images)**2).mean() / (pred ** 2).mean()) * fflosses
print(f'adstff_loss:{adst_loss.item()}')

adst_loss = (((pred-vil_input_images)**2).mean() / (pred ** 2).mean()).sqrt() + (((vil_input_images)**2).mean() / (pred ** 2).mean()).sqrt() * fflosses
print(f'adst_loss:{adst_loss.item()}')




