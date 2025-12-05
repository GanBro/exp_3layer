import numpy as np
import torch
import torch.utils.data as data
from scipy.ndimage import zoom
# from API.metrics import MSE,MAE
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


class Sevir(data.Dataset):
    def __init__(self,m = 4, L = 2, train=True, test=False):
        super(Sevir, self).__init__()

        self.data = np.load("/mnt/nas/b103/Liudufu/SevirData/0000/event_ids_10000_sample.npy")
        self.m = m
        self.L = L
        if train:
            self.data = self.data[:8000]
        elif not train and not test:
            self.data = self.data[8000:9000]
        elif test:
            self.data = self.data[9000:10000]

    # 定义插值函数
    def resize_volume(self, data, target_shape):
        factors = (target_shape[0] / data.shape[0], target_shape[1] / data.shape[1], 1)
        resized_data = zoom(data, factors, order=3)  # 使用双三次插值
        return resized_data

    def center_crop(self, tensor, crop_size):
        h, w, d = tensor.shape
        new_h, new_w = crop_size
        top = (h - new_h) // 2
        left = (w - new_w) // 2
        return tensor[top:top+new_h, left:left+new_w, :]

    def __getitem__(self, idx):
        # 调整维度
        crop_size = (256, 256, 49)
        name = self.data[idx]
        # vis_input_target = np.load(f"/mnt/nas/b103/Liudufu/SevirData/event_wanzheng/{name}.npz")["vis"][:,:,::2]
        # vis_input_target = self.resize_volume(vis_input_target, crop_size)
        # vis_resized = (np.clip(vis_input_target, -10., 9000.) + 10) / 9010

        ir069_input_target = np.load(f"/mnt/nas/b103/Liudufu/SevirData/event_wanzheng/{name}.npz")["ir069"][:,:,::2]
        ir069_resized = self.resize_volume(ir069_input_target, crop_size)
        ir069_resized = (np.clip(ir069_resized, -7000., 0.) + 7000) / 7000

        # ir107_input_target = np.load(f"/mnt/nas/b103/Liudufu/SevirData/event_wanzheng/{name}.npz")["ir107"][:,:,::2]
        # ir107_resized = self.resize_volume(ir107_input_target, crop_size)
        # ir107_resized = (np.clip(ir107_resized, -7000., 2500.) + 7000) / 9500

        vil_input_target = np.load(f"/mnt/nas/b103/Liudufu/SevirData/event_wanzheng/{name}.npz")["vil"][:,:, ::2]
        vil_resized = self.resize_volume(vil_input_target, crop_size)
        vil_resized = vil_resized / 255.0

        # vis_resized = self.center_crop(vis_input_target, crop_size)
        # ir069_resized = self.center_crop(ir069_input_target, crop_size)
        # ir107_resized = self.center_crop(ir107_input_target, crop_size)
        # vil_resized = self.center_crop(vil_input_target, crop_size)

        # vis_resized = np.where(vis_resized < 0.05, 0, vis_resized)
        ir069_resized = np.where(ir069_resized < 0.05, 0, ir069_resized)
        # ir107_resized = np.where(ir107_resized < 0.05, 0, ir107_resized)
        vil_resized = np.where(vil_resized < 0.005, 0, vil_resized)

        # combined_data = np.stack([vis_resized, ir069_resized, ir107_resized, vil_resized], axis=0)
        # combined_data = np.stack([ir069_resized, ir107_resized, vil_resized], axis=0)
        combined_data = np.stack([ir069_resized, vil_resized], axis=0)
        input = combined_data[:, :, :, :6]
        target = combined_data[1:2, :, :, 6:12]

        target = torch.from_numpy(target).contiguous().float()
        input = torch.from_numpy(input).contiguous().float()

        input = input.permute(3, 0, 1, 2)
        target = target.permute(3, 0, 1, 2)


        # window_size = self.m
        # num_windows = self.L
        # # 初始化一个数组来存放最终结果
        # final_result = np.zeros((window_size, num_windows, 256, 256))
        #
        # for i in range(num_windows):
        #     start_idx = i
        #     end_idx = start_idx + window_size
        #     window_data = target[start_idx:end_idx]  # shape: (4, 1, 384, 384)
        #     final_result[:, i, :, :] = window_data[:, 0, :, :]


        return input[:,:,:,:], target[:,:,:,:]

    def __len__(self):
        return len(self.data)


def load_data(
        batch_size, val_batch_size,
        num_workers, m, l, mode):
    if mode == 'train':
        train_set = Sevir(m, l, train=True)
        test_set = Sevir(m, l, train=False, test=False)
        dataloader_train = torch.utils.data.DataLoader(
            train_set, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=num_workers)
        dataloader_validation = torch.utils.data.DataLoader(
            test_set, batch_size=val_batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)
        return dataloader_train, dataloader_validation

    elif mode == 'test':
        test_set = Sevir(m, l, train=False, test=True)
        dataloader_test = torch.utils.data.DataLoader(
            test_set, batch_size=val_batch_size, shuffle=False, pin_memory=False, num_workers=num_workers)
        # for batch in dataloader_test:
        #     # 打印输入和标签的形状
        #     inputs, labels = batch
        #     print(f'Inputs shape: {inputs.shape}')
        #     print(f'Labels shape: {labels.shape}')
        #     break  # 只需要查看第一个批次的数据维度，遍历一次后即可退出循环

        return dataloader_test



def reverse_data(test_data, m, l):
    # 初始化一个空的列表来存储提取后的数据
    extracted_data = []

    # 遍历 dataloader
    for batch in test_data:
        # 提取每个 batch 中的 [3:4, 1:2, :, :] 的数据
        data = batch[3:4, 1:2, :, :]
        # 由于我们只提取了一个数据，batch_size 的维度是 1，所以我们可以用 squeeze 移除这个维度
        data = data.squeeze(0).squeeze(0)
        # 将提取的数据添加到列表中
        extracted_data.append(data)


    # 将列表转换为一个大的 tensor，大小为 (500, 128, 128)
    result = torch.stack(extracted_data)
    return result

if __name__ == '__main__':
   load_data(4, 4, 2, 4, 2, 'test')
   truth_data = []

   # x = torch.rand((1, 4, 2, 128, 128))
   # x =x[-1, :, :, : , :]
   # data = x[3:4, 1:2, :, :]
   # data = data.squeeze(0).squeeze(0)
   # # 将提取的数据添加到列表中
   # truth_data.append(data)
   # print(1)





