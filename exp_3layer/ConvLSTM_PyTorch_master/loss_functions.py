import torch 
import numpy as np 
import torch.nn.functional as F
import torch.nn as nn

def choose_loss(device, preds, targets, x, args):
    if args.loss=='wmae':
        return weighted_loss(preds, targets, x, loss='l1')
    elif args.loss=='wmse':
        return weighted_loss(preds, targets, x, loss='l2')
    elif args.loss=='sera':
        return sera_loss(preds, targets, x)
    elif args.loss=='sti':
        return (((preds-targets)**2).mean() / (targets ** 2).mean()) + diff_div_reg(preds, targets)
    elif args.loss=='astloss':
        gdl = GradientDifferenceLoss()
        gdloss = gdl.forward(preds, targets)
        a = (((preds-targets)**2).mean() / (targets ** 2).mean())
        return  a * gdloss
    elif args.loss=='mi_astloss':
        gdl = GradientDifferenceLoss()
        gdloss = gdl.forward(preds, targets)
        a = (((preds-targets)**2).mean() / (targets ** 2).mean())
        b= ((targets).mean()*3.5).exp()
        return  a * b*gdloss
    elif args.loss=='mse_x':
        gdl = GradientDifferenceLoss()
        gdloss = gdl.forward(preds, targets)
        ms = ((preds-targets)**2).mean()
        a = (((targets)**2).mean() / (preds ** 2).mean())
        return  ms + a*gdloss
    elif args.loss=='mae_x':
        gdl = GradientDifferenceLoss()
        gdloss = gdl.forward(preds, targets)
        ms = abs(preds-targets).mean()
        a = (((targets)**2).mean() / (preds ** 2).mean())
        return  ms + a*gdloss
    elif args.loss=='mse_mae':
        ms = abs(preds-targets).mean()
        ma = ((preds-targets)**2).mean()
        return 0.5*(ms + ma)
    elif args.loss=='mae_xNoa':
        gdl = GradientDifferenceLoss()
        gdloss = gdl.forward(preds, targets)
        ms = abs(preds-targets).mean()
        return  ms + gdloss
    elif args.loss=='mae':
        return abs(preds-targets).mean() # standard_loss(device, loss='l1')
    elif args.loss=='mse':
        return ((preds-targets)**2).mean() #standard_loss(device, loss='l2')
    else: 
        raise Exception('args.loss must be either \'wmae\', \'wmse\', \'sera\', \'mae\', or \'mse\'!')
    


def diff_div_reg(pred_y, batch_y, tau=0.1, eps=1e-12):
    B, T, C = pred_y.shape[:3]
    if T <= 2:  return 0
    gap_pred_y = (pred_y[:, 1:] - pred_y[:, :-1]).reshape(B, T-1, -1)
    gap_batch_y = (batch_y[:, 1:] - batch_y[:, :-1]).reshape(B, T-1, -1)
    softmax_gap_p = F.softmax(gap_pred_y / tau, -1)
    softmax_gap_b = F.softmax(gap_batch_y / tau, -1)
    loss_gap = softmax_gap_p * \
        torch.log(softmax_gap_p / (softmax_gap_b + eps) + eps)
    return loss_gap.mean()



def weighted_loss(preds, targets, weights, loss='l1'):
    """
    weighted loss function
    
    preds:        Tensor of size (batch_size, frames_predict, 64, 64) holding model predictions 
    targets:      Tensor of size (batch_size, frames_predict, 64, 64) holding targets 
    weights:      Tensor of size (batch_size, frames_predict, 64, 64) holding weights as computed by the data loader
    loss:         'l1' for MAE loss and 'l2' for MSE loss
    """            
    
    if loss=='l1':
        return (weights *abs(preds - targets)).mean()
    elif loss=='l2': 
        return (weights *(preds - targets)**2).mean()
    else: 
        raise Exception('loss must be either \'l1\' or \'l2\'!')

        
def sera_loss(preds, targets, relevances):
    """
    SERA loss function
    
    preds:        Tensor of size (batch_size, frames_predict, 64, 64) holding model predictions 
    targets:      Tensor of size (batch_size, frames_predict, 64, 64) holding targets 
    relevances:   Tensor of size (batch_size, frames_predict, 64, 64) holding relevance values as computed by the data loader
    """
    dt = 0.1
    sera = 0.
    for t in np.arange(0., 1.+dt, dt): 
        indices = relevances >= t 
        if indices.sum() > 0: 
            ser_t = ((preds[indices]-targets[indices])**2).mean()
            sera += ser_t*dt 
    return sera


def standard_loss(device, loss='l1'):
    """
    Standard MAE or MSE loss
    
    loss:   'l1' for MAE loss and 'l2' for MSE loss
    """
    
    if loss=='l1':
        return torch.nn.L1Loss().to(device)
    elif loss=='l2':
        return torch.nn.MSELoss().to(device)
    else: 
        raise Exception('loss must be either \'l1\' or \'l2\'!')
        
        
def encoder_decoder_loss(preds, targets, model, c1=1.0, c2=1.0):
    """
    https://openaccess.thecvf.com/content_cvpr_2017/papers/Lu_Flexible_Spatio-Temporal_Networks_CVPR_2017_paper.pdf
    """
    #encoder loss 
    loss_encoder = ((model.encode(preds.unsqueeze(2))-model.encode(targets.unsqueeze(2)))**2).mean()
    #decoder loss
    loss_decoder = ((preds - targets)**2).mean()
    return c1*loss_encoder + c2*loss_decoder


class GradientDifferenceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(GradientDifferenceLoss, self).__init__()

    def forward(self, inputs, targets):

        gradient_diff = (inputs.diff(axis=-1)-targets.diff(axis=-1)).pow(2).sum() +\
                        (inputs.diff(axis=-2)-targets.diff(axis=-2)).pow(2).sum()
        loss_gdl = gradient_diff/inputs.numel()

        return loss_gdl

class MSE_and_GDL(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(MSE_and_GDL, self).__init__()

    def forward(self, inputs, targets, lambda_mse, lambda_gdl):

        squared_error = (inputs - targets).pow(2)
        gradient_diff_i = (inputs.diff(axis=-1)-targets.diff(axis=-1)).pow(2)
        gradient_diff_j = (inputs.diff(axis=-2)-targets.diff(axis=-2)).pow(2)
        loss = (lambda_mse*squared_error.sum() + lambda_gdl*gradient_diff_i.sum() + lambda_gdl*gradient_diff_j.sum())/inputs.numel()

        return loss

