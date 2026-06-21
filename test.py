import argparse
import torch
import torch.utils.data as Data
import os
import os.path as osp
import time
import logging
from thop import profile
from thop import clever_format
import random
import numpy as np
from tqdm import tqdm
from sklearn.metrics import auc
import matplotlib.pyplot as plt
from torchvision.utils import save_image
from torch.utils.tensorboard import SummaryWriter
from utils.data import TrainDataset
from DSDFNet.model.DSDFNet import *
from utils.metric_basic import PD_FA, mIoU, F_metric, ROCMetric

def parse_args():
    parser = argparse.ArgumentParser(description='Test Script for Model')
    parser.add_argument('--dataset-root', type=str, default='./dataset', help='Dataset root directory')
    parser.add_argument('--dataset', type=str, default='NUDT-SIRST', help='Dataset name: IRSTD-1k, NUAA-SIRST, NUDT-SIRST')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for testing (must be 1)')
    parser.add_argument('--ngpu', type=int, default=0, help='GPU id to use')
    parser.add_argument('--base-size', type=int, default=None)
    parser.add_argument('--crop-size', type=int, default=None)
    parser.add_argument('--weight-path', type=str, default='/home/gysyz/dzy/GSFANet/weight/NUDT-SIRST/jixian/weight-NUDT-SIRST.pkl', help='Path to trained weight file')
    parser.add_argument('--log-root', type=str, default='test_logs', help='Root directory for logs')
    parser.add_argument('--exp-name', type=str, default='test_experiment_NUDT-SIRST', help='Experiment name')
    args = parser.parse_args()

    if args.dataset == 'IRSTD-1k':
        args.base_size = 512 if args.base_size is None else args.base_size
        args.crop_size = 512 if args.crop_size is None else args.crop_size
    elif args.dataset in ['NUAA-SIRST', 'NUDT-SIRST']:
        args.base_size = 256 if args.base_size is None else args.base_size
        args.crop_size = 256 if args.crop_size is None else args.crop_size
    else:
        args.base_size = 256 if args.base_size is None else args.base_size
        args.crop_size = 256 if args.crop_size is None else args.crop_size
    return args

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def denormalize(tensor, mean, std):
    img_255 = tensor * std + mean
    img_01 = img_255 / 255.0
    return torch.clamp(img_01, 0.0, 1.0)

class Tester:
    def __init__(self, args):
        self.args = args
        # 创建日志目录
        self.log_dir = osp.join(args.log_root, args.exp_name, time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.log_dir, exist_ok=True)
        # 配置日志
        self._setup_logging()
        # 配置TensorBoard
        self.writer = SummaryWriter(self.log_dir)
        self.writer.add_text('Config', str(args))
        # 设备配置
        self.device = torch.device(f'cuda:{args.ngpu}' if torch.cuda.is_available() else 'cpu')
        # 数据加载
        self._init_dataloader()
        # 模型初始化
        self._init_model()
        # 计算模型复杂度
        self._compute_model_complexity()
        # 指标初始化
        self._init_metrics()

    def _setup_logging(self):
        log_file = osp.join(self.log_dir, 'test.log')
        logging.basicConfig(filename=log_file, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger()
        self.logger.info("Testing started.")

    def _init_dataloader(self):
        self.valset = TrainDataset(self.args, mode='val')
        self.test_loader = Data.DataLoader(self.valset, batch_size=self.args.batch_size, shuffle=False, num_workers=0, pin_memory=False)
        self._save_val_images()

    def _save_val_images(self):
        """保存验证集原始图像和标签到TensorBoard"""
        for i, (data, mask) in enumerate(tqdm(self.test_loader, desc='Saving val images')):
            mean = self.valset.img_norm_cfg['mean']
            std = self.valset.img_norm_cfg['std']
            data_denorm = denormalize(data, mean, std)
            self.writer.add_images('Val/Original', data_denorm, i, dataformats='NCHW')
            self.writer.add_images('Val/Label', mask, i, dataformats='NCHW')

    def _init_model(self):
        self.model = DSDFNet(self.args.crop_size, 1)
        self.model.to(self.device)
        weight = torch.load(self.args.weight_path, map_location=self.device)
        self.model.load_state_dict(weight, strict=False)
        self.model.eval()
        self.logger.info(f"Model loaded from {self.args.weight_path}")

    def _init_metrics(self):
        self.mIoU_metric = mIoU()
        self.PD_FA_metric = PD_FA()
        self.F_metric = F_metric(nclass=1)
        self.roc_metric = ROCMetric(nclass=1, bins=100)
    
    def _compute_model_complexity(self):
        from thop import profile
        import time
        self.model.eval()
        input_tensor = torch.randn(1, 1, self.args.crop_size, self.args.crop_size).to(self.device)
        flops, params = profile(self.model, inputs=(input_tensor, False), verbose=False)
        params_m = params / 1e6
        flops_g = flops / 1e9

        warmup = 50
        test_times = 200
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(input_tensor, tag=False)
        torch.cuda.synchronize()
        start_time = time.time()
        with torch.no_grad():
            for _ in range(test_times):
                _ = self.model(input_tensor, tag=False)
        torch.cuda.synchronize()
        end_time = time.time()
        total_time = end_time - start_time
        fps = test_times / total_time
        latency_ms = (total_time / test_times) * 1000
        log_msg = (
            f"\n{'='*50}\n"
            f"Model Complexity:\n"
            f"{'='*50}\n"
            f"Input Size : 1x1x{self.args.crop_size}x{self.args.crop_size}\n"
            f"Params     : {params_m:.3f} M\n"
            f"FLOPs      : {flops_g:.3f} GFLOPs\n"
            f"FPS        : {fps:.2f}\n"
            f"Latency    : {latency_ms:.2f} ms\n"
            f"{'='*50}\n")
        print(log_msg)
        self.logger.info(log_msg)
        self.writer.add_scalar('Model/Params_M', params_m, 0)
        self.writer.add_scalar('Model/FLOPs_G', flops_g, 0)
        self.writer.add_scalar('Model/FPS', fps, 0)
        self.writer.add_scalar('Model/Latency_ms', latency_ms, 0)

    def test(self):
        self.logger.info("Starting testing...")
        self._reset_metrics()
        with torch.no_grad():
            tbar = tqdm(self.test_loader, desc='Testing')
            for i, (data, mask) in enumerate(tbar):
                data, mask = data.to(self.device), mask.to(self.device)
                h, w = data.shape[2], data.shape[3]
                _, pred = self.model(data, tag=False)
                self._update_metrics(pred, mask, (h, w))
                self._save_results(i, data, pred, mask)
                _, current_iou = self.mIoU_metric.get()
                tbar.set_description(f'Testing - IoU: {current_iou:.4f}')
        self._log_final_results()
        self.writer.close()
        self.logger.info("Testing completed.")

    def _reset_metrics(self):
        self.mIoU_metric.reset()
        self.PD_FA_metric.reset()
        self.F_metric.reset()
        self.roc_metric.reset()

    def _update_metrics(self, pred, mask, img_size):
        h, w = img_size
        pred_sigmoid = pred.sigmoid()
        pred_binary = (pred_sigmoid > 0.5).cpu()
        mask_cpu = mask.cpu()
        self.mIoU_metric.update(pred_binary, mask_cpu)
        self.PD_FA_metric.update(pred_binary[0, 0], mask_cpu[0, 0], (h, w))
        self.F_metric.update(pred_binary, mask_cpu)
        self.roc_metric.update(pred_sigmoid, mask)

    def _save_results(self, idx, data, pred, mask):
        """保存测试结果图像"""
        mean = self.valset.img_norm_cfg['mean']
        std = self.valset.img_norm_cfg['std']
        data_denorm = denormalize(data, mean, std)
        pred_sigmoid = pred.sigmoid()
        pred_binary = (pred_sigmoid > 0.5).float()
        
        # 1. 保存原始预测概率图
        output_dir = osp.join(self.log_dir, 'output_raw')
        os.makedirs(output_dir, exist_ok=True)
        save_image(pred_sigmoid, osp.join(output_dir, f'raw_{idx+1}.png'))
        self.writer.add_images('Result/Raw', pred_sigmoid, idx)
        
        # 2. 保存二值化结果
        binary_dir = osp.join(self.log_dir, 'output_binary')
        os.makedirs(binary_dir, exist_ok=True)
        save_image(pred_binary, osp.join(binary_dir, f'binary_{idx+1}.png'))
        self.writer.add_images('Result/Binary', pred_binary, idx)
        
        # 3. 保存可视化叠加图
        overlay_dir = osp.join(self.log_dir, 'output_overlay')
        os.makedirs(overlay_dir, exist_ok=True)
        if data_denorm.shape[1] == 1:
            data_denorm_rgb = data_denorm.repeat(1, 3, 1, 1)  # (1,1,H,W) -> (1,3,H,W)
        else:
            data_denorm_rgb = data_denorm
        overlay = self._create_overlay(data_denorm_rgb, pred_binary)
        save_image(overlay, osp.join(overlay_dir, f'overlay_{idx+1}.png'))
        self.writer.add_images('Result/Overlay', overlay, idx)

    def _create_overlay(self, img, mask):
        """创建预测结果叠加图"""
        overlay_color = torch.tensor([1.0, 0.0, 0.0], device=self.device).view(1, 3, 1, 1)
        alpha = 0.6
        mask_3ch = mask.repeat(1, 3, 1, 1)
        return img * (1 - alpha * mask_3ch) + overlay_color * (alpha * mask_3ch)

    def _log_final_results(self):
        """计算并记录最终测试结果"""
        # 获取基础指标
        pixAcc, mIoU = self.mIoU_metric.get()
        FA, PD = self.PD_FA_metric.get()
        prec, recall, f1 = self.F_metric.get()
        # 获取额外指标
        tp_rates, fp_rates = self.roc_metric.get()
        auc_value = auc(fp_rates, tp_rates)
        # 单位转换
        mIoU_pct = mIoU * 100
        f1_pct = f1 * 100
        PD_pct = PD * 100
        FA_per_million = FA * 1e6
        # 记录日志
        log_msg = (
            f"\n{'='*50}\n"
            f"Final Test Results:\n"
            f"{'='*50}\n"
            f"Pixel Accuracy: {pixAcc:.4f}\n"
            f"mIoU:           {mIoU_pct:.4f}%\n"
            f"F1 Score:       {f1_pct:.4f}%\n"
            f"PD (Recall):    {PD_pct:.4f}%\n"
            f"FA:             {FA_per_million:.4f}/Mpix\n"
            f"AUC:            {auc_value:.4f}\n"
            f"{'='*50}\n"
            f"ROC Curve Data:\n"
            f"  TP Rates:  {np.array2string(tp_rates, precision=4, separator=', ')}\n"
            f"  FP Rates:  {np.array2string(fp_rates, precision=4, separator=', ')}\n"
            f"{'='*50}\n"
        )
        self.logger.info(log_msg)
        print(log_msg)
        # 写入TensorBoard
        self.writer.add_scalar('Metrics/mIoU', mIoU_pct, 0)
        self.writer.add_scalar('Metrics/F1', f1_pct, 0)
        self.writer.add_scalar('Metrics/PD', PD_pct, 0)
        self.writer.add_scalar('Metrics/FA', FA_per_million, 0)
        self.writer.add_scalar('Metrics/AUC', auc_value, 0)
        # 绘制曲线
        self._plot_curves(fp_rates, tp_rates, auc_value)

    def _plot_curves(self, fp_rates, tp_rates, auc_value):
        import numpy as np
        import matplotlib.pyplot as plt
        import os.path as osp
        plt.rcParams.update({
            'font.size': 14,            # 全局默认字体大小
            'axes.linewidth': 2.5,      # 坐标轴边框粗细
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.major.width': 1.5,   # X轴主刻度线粗细
            'ytick.major.width': 1.5,   # Y轴主刻度线粗细
            'xtick.minor.width': 1.0,   # X轴次刻度线粗细
            'ytick.minor.width': 1.0,}) # Y轴次刻度线粗细

        fp_rates = np.array(fp_rates)
        tp_rates = np.array(tp_rates)
        sort_idx = np.argsort(fp_rates)
        fp_rates = fp_rates[sort_idx]
        tp_rates = tp_rates[sort_idx]
        low_fp_mask = fp_rates <= 5e-4
        if len(fp_rates[low_fp_mask]) == 0:
            self.logger.warning("Low FP region has no valid data, auto use full range")
            fp_plot = fp_rates * 1e4
            tp_plot = tp_rates
        else:
            fp_plot = fp_rates[low_fp_mask] * 1e4
            tp_plot = tp_rates[low_fp_mask]
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_xlim([0, 5])
        ax.set_ylim([0, 1])
        ax.set_xticks(np.arange(0, 5, 1))
        ax.set_yticks(np.arange(0, 1.0, 0.1))
        ax.text(1.01, -0.03, r'$\times 10^{-4}$', transform=ax.transAxes, fontsize=16)

        ax.minorticks_on()
        # 主网格粗细（虚线）
        ax.grid(True, which='major', linestyle='--', color='#333333', linewidth=2.0, alpha=0.8)
        # 次网格粗细（细实线）
        ax.grid(True, which='minor', linestyle='-', color='#999999', linewidth=2.0, alpha=0.5)
        mark_step = max(1, len(fp_plot) // 50)
        ax.plot(fp_plot, tp_plot,
                color='#ff0000',
                linestyle='--',
                linewidth=2,                  # ROC曲线线条粗细
                marker='s',
                markersize=8,                 # 数据点标记（方块）大小
                markeredgecolor='#ff0000',
                markeredgewidth=2.5,          # 数据点标记边框粗细
                markerfacecolor='white',
                markevery=mark_step,
                label=f'Ours (AUC={auc_value:.4f})')
        ax.set_title('ROC Curve on IRSTD-1k', fontsize=18, pad=15)      # 标题字体大小
        ax.set_ylabel('True Positive Rate', fontsize=16, labelpad=10)   # Y轴标签字体大小
        ax.set_xlabel('False Positive Rate', fontsize=16, labelpad=15)  # X轴标签字体大小
        legend = ax.legend(loc='lower right',
                            fontsize=12,       # 图例字体大小
                            frameon=True,
                            facecolor='white',
                            edgecolor='black',
                            borderpad=1)
        plt.tight_layout()
        plt.savefig(osp.join(self.log_dir, 'roc_final.png'), dpi=300, bbox_inches='tight')
        plt.savefig(osp.join(self.log_dir, 'roc_final.pdf'), dpi=300, bbox_inches='tight')
        self.writer.add_figure('ROC_final', fig, 0)
        plt.close(fig)

if __name__ == '__main__':
    args = parse_args()
    set_seed(42)  
    tester = Tester(args)
    tester.test()