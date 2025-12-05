import numpy as np
import sys
sys.path.append('/mnt/hdd1/liudufu/project/YunCheNet/ReproductionOfPaper/rain/cyclegan/Deep_RNN/ConvLSTM_PyTorch_master/exp_metric')
from metrics import MAE,MSE,MAE_1,MSE_1
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
import os
import properscoring as ps
import torch
import lpips
def prep_clf(obs,pre, threshold=0.1):

    '''
    func: 计算二分类结果-混淆矩阵的四个元素
    inputs:
        obs: 观测值，即真实值；
        pre: 预测值；
        threshold: 阈值，判别正负样本的阈值,默认0.1,气象上默认格点 >= 0.1才判定存在降水。

    returns:
        hits, misses, falsealarms, correctnegatives
        #aliases: TP, FN, FP, TN
    '''
    #根据阈值分类为 0, 1
    obs = np.where(obs >= threshold, 1, 0)
    pre = np.where(pre >= threshold, 1, 0)

    # True positive (TP)
    hits = np.sum((obs == 1) & (pre == 1))

    # False negative (FN)
    misses = np.sum((obs == 1) & (pre == 0))

    # False positive (FP)
    falsealarms = np.sum((obs == 0) & (pre == 1))

    # True negative (TN)
    correctnegatives = np.sum((obs == 0) & (pre == 0))

    return hits, misses, falsealarms, correctnegatives


def POD(obs, pre, threshold=0.1):
    '''
    func : 计算命中率 hits / (hits + misses)
    pod - Probability of Detection
    Args:
        obs (numpy.ndarray): observations
        pre (numpy.ndarray): prediction
        threshold (float)  : threshold for rainfall values binaryzation
                             (rain/no rain)
    Returns:
        float: PDO value
    '''
    hits, misses, falsealarms, correctnegatives = prep_clf(obs=obs, pre = pre,threshold=threshold)

    return hits / (hits + misses)

def FAR(obs, pre, threshold=0.1):
    '''
    func: 计算误警率。falsealarms / (hits + falsealarms)
    FAR - false alarm rate
    Args:
        obs (numpy.ndarray): observations
        pre (numpy.ndarray): prediction
        threshold (float)  : threshold for rainfall values binaryzation
                             (rain/no rain)
    Returns:
        float: FAR value
    '''
    hits, misses, falsealarms, correctnegatives = prep_clf(obs=obs, pre = pre,
                                                           threshold=threshold)

    return falsealarms / (hits + falsealarms)

def crps(y_true, y_pred, sample_weight=None):
    num_samples = y_pred.shape[0]
    absolute_error = np.mean(np.abs(y_pred - y_true), axis=0)

    if num_samples == 1:
        return np.average(absolute_error, weights=sample_weight)

    y_pred = np.sort(y_pred, axis=0)
    diff = y_pred[1:] - y_pred[:-1]
    weight = np.arange(1, num_samples) * np.arange(num_samples - 1, 0, -1)
    weight = np.expand_dims(weight, -1)

    per_obs_crps = absolute_error - np.sum(diff * weight, axis=0) / num_samples ** 2
    return np.average(per_obs_crps, weights=sample_weight)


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
def CSI(obs, pre, threshold=0.1):

    '''
    func: 计算TS评分: TS = hits/(hits + falsealarms + misses)
          alias: TP/(TP+FP+FN)
    inputs:
        obs: 观测值，即真实值；
        pre: 预测值；
        threshold: 阈值，判别正负样本的阈值,默认0.1,气象上默认格点 >= 0.1才判定存在降水。
    returns:
        dtype: float
    '''

    hits, misses, falsealarms, correctnegatives = prep_clf(obs=obs, pre = pre, threshold=threshold)

    return hits/(hits + falsealarms + misses)

def HSS(obs, pre, threshold=0.1):
    '''
    HSS - Heidke skill score
    Args:
        obs (numpy.ndarray): observations
        pre (numpy.ndarray): pre
        threshold (float)  : threshold for rainfall values binaryzation
                             (rain/no rain)
    Returns:
        float: HSS value
    '''
    hits, misses, falsealarms, correctnegatives = prep_clf(obs=obs, pre = pre,
                                                           threshold=threshold)

    HSS_num = 2 * (hits * correctnegatives - misses * falsealarms)
    HSS_den = (misses**2 + falsealarms**2 + 2*hits*correctnegatives +
               (misses + falsealarms)*(hits + correctnegatives))

    return HSS_num / HSS_den

def metric1(pred, true):
    pred=pred/1000.
    true=true/1000.
    mae = MAE(pred, true)
    mse = MSE(pred, true)

    B,T,C,H,W = pred.shape
    list_SSIM = []
    list_PSNR = []

    for i in tqdm(range(B)):
        for j in range(T):
            list_SSIM.append(ssim(pred[i][j][0],true[i][j][0],data_range = 79.26))

            t = psnr(pred[i][j][0],true[i][j][0],data_range = 79.26)
            if t > 10000:
                continue
            else:
                list_PSNR.append(t)


    SSIM = np.mean(np.array(list_SSIM))
    PSNR = np.mean(np.array(list_PSNR))

    return mse, mae, SSIM, PSNR

def metric1_1(pred, true):

    mae = MAE_1(pred, true)
    mse = MSE_1(pred, true)

    B,C,H,W = pred.shape
    list_SSIM = []
    list_PSNR = []
    # list_crps = []



    for i in range(B):
        list_SSIM.append(ssim(pred[i][0],true[i][0],data_range = 79.26))

        t = psnr(pred[i][0],true[i][0],data_range = 79.26)
        if t > 10000:
            continue
        else:
            list_PSNR.append(t)

    crps_result = calculate_crps(pred[-1,:,:], true[-1,:,:])


    SSIM = np.mean(np.array(list_SSIM))
    PSNR = np.mean(np.array(list_PSNR))
    # CRPS = np.mean(np.array(list_crps))
    Lpips = cal_batch_lpips(pred, true)
    return mse, mae, SSIM, PSNR,crps_result,Lpips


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

def Accuracy(pre, obs, threshold=0.1):
    hits, misses, falsealarms, correctnegatives = prep_clf(obs=obs, pre=pre, threshold=threshold)
    return (hits + correctnegatives)/ (hits + misses + falsealarms + correctnegatives)


def metric2(pred, true,threshold=0.1):
    return POD(pred, true ,threshold),FAR(pred, true ,threshold),CSI(pred,true,threshold),HSS(pred,true,threshold), Accuracy(pred,true,threshold)

def test_sevir(pred, true, epoch, method, save_dir):
    pred = np.uint8(np.round(np.clip(pred * 255.0, 0., 255.)))
    true = np.uint8(np.round(np.clip(true * 255.0, 0., 255.)))

    t = pred
    x1 = np.where(t <= 5, 0, t)
    x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
    x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
    pred = x3

    t = true
    x1 = np.where(t <= 5, 0, t)
    x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
    x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
    true = x3

    print("============================MSE_MAE_SSIM_PSNR============================")
    result = ''
    for i in range(6):
        MSE_min, MAE_min, SSIM_min, PSNR_min, CRPS,Lpips = metric1_1(pred[:,i,:,:,:],true[:,i,:,:,:])

        print("第{:2d}帧\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(i + 1,MSE_min, MAE_min, SSIM_min, PSNR_min, CRPS,Lpips))
        result += "第{:2d}帧\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\n".format(i + 1,MSE_min, MAE_min, SSIM_min, PSNR_min,CRPS,Lpips)

        # print()


    # MSE_2000, MAE_2000, SSIM_2000, PSNR_2000 = metric1(pred,true)
    # print("{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(MSE_2000, MAE_2000, SSIM_2000, PSNR_2000))

    print("============================POD_FAR_CSI_HSS============================")
    for t in range(6):
        th = ['0.15', '0.78', '3.53', '7.07', '12.14', '32.23']
        # th = ['0.1', '0.3', '1.4']
        for i in (th):
            threshold = float(i)
            POD_2000, FAR_2000, CSI_2000, HSS_2000, acc = metric2(pred[:,t,:,:,:].flatten(),true[:,t,:,:,:].flatten(),threshold)
            print("第{:2d}帧\t阈值{:s}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t\t".format(t+1,i,POD_2000, FAR_2000, CSI_2000, HSS_2000, acc), end='')
            result += "第{:2d}帧\t阈值{:s}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t\t".format(t+1,i,POD_2000, FAR_2000, CSI_2000, HSS_2000,acc)
        result += '\n'
        print()

    dir = save_dir
    filename = f'{method}_epoch_{epoch}.txt'
    if not os.path.exists(dir):
        os.makedirs(dir)
    filename = os.path.join(dir, filename)
    with open(filename, mode='a+') as f :
        f.write(result)


if __name__=='__main__':


    pred = np.load("/mnt/hdd1/zhengpeng1/zhanghonghu/SimVP_ZP/results/18/results/18/sv/preds.npy")[:,:,:,:,:]
    true = np.load("/mnt/hdd1/zhengpeng1/zhanghonghu/SimVP_ZP/results/18/results/18/sv/trues.npy")[:,:,:,:,:]

    pred = np.uint8(np.round(np.clip(pred * 254.0, 0., 254.)))
    true = np.uint8(np.round(np.clip(true * 254.0, 0., 254.)))

    t = pred
    x1 = np.where(t <= 5, 0, t)
    x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
    x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
    pred = x3

    t = true
    x1 = np.where(t <= 5, 0, t)
    x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
    x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
    true = x3

    print("============================MSE_MAE_SSIM_PSNR============================")

    for i in range(6):
        MSE_min, MAE_min, SSIM_min, PSNR_min = metric1_1(pred[:,i,:,:,:],true[:,i,:,:,:])
        print("{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(MSE_min, MAE_min, SSIM_min, PSNR_min))

        # print()


    # MSE_2000, MAE_2000, SSIM_2000, PSNR_2000 = metric1(pred,true)
    # print("{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(MSE_2000, MAE_2000, SSIM_2000, PSNR_2000))

    print("============================POD_FAR_CSI_HSS============================")
    for t in range(6):
        th = ['0.15', '0.78', '3.53', '7.07', '12.14', '32.23']
        # th = ['0.1', '0.3', '1.4']
        for i in (th):
            threshold = float(i)
            POD_2000, FAR_2000, CSI_2000, HSS_2000 = metric2(pred[:,t,:,:,:].flatten(),true[:,t,:,:,:].flatten(),threshold)
            print("{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t\t".format(POD_2000, FAR_2000, CSI_2000, HSS_2000), end='')

        print()

