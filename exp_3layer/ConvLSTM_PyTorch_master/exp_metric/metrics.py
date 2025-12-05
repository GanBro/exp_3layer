import numpy as np
# from skimage.metrics import structural_similarity as cal_ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def MAE(pred, true):
    return np.mean(np.abs(pred-true),axis=(0,1,2,3,4))

def MAE_1(pred, true):
    return np.mean(np.abs(pred-true),axis=(0,1,2,3))

def MSE(pred, true):
    return np.mean((pred-true)**2,axis=(0,1,2,3,4))

def MSE_1(pred, true):
    return np.mean((pred-true)**2,axis=(0,1,2,3))

# cite the `PSNR` code from E3d-LSTM, Thanks!
# https://github.com/google/e3d_lstm/blob/master/src/trainer.py line 39-40
# def PSNR(pred, true):
#     mse = np.mean((np.uint8(pred * 255)-np.uint8(true * 255))**2)
#     return 20 * np.log10(255) - 10 * np.log10(mse)

def metric(pred, true):

    # pred=np.uint8(np.round(np.clip(pred*254.0, 0.,254.)))
    # true=np.uint8(np.round(np.clip(true*254.0, 0.,254.)))

    pred = np.uint8(np.round(np.clip(pred * 254.0, 0., 254.)))
    true = np.uint8(np.round(np.clip(true * 254.0, 0., 254.)))

    # for v in ['pred', 'true']:
    #     t = vars()[v]
    #
    #     x1 = np.where(t <= 5, 0, t)
    #     x2 = np.where((x1 > 5) & (x1 <= 18), (x1 - 2) / 90.66, x1)
    #     x3 = np.where(x2 > 18, np.exp((x2 - 83.9) / 38.9), x2)
    #     vars()[v] = x3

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

    # pred = pred * 79.0
    # true = true * 79.0


    mae = MAE(pred, true)
    mse = MSE(pred, true)

    B,T,C,H,W = pred.shape
    list_SSIM = []
    list_PSNR = []

    for i in range(B):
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