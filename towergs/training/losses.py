"""
损失函数模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class PhotometricLoss(nn.Module):
    """
    光度损失：L1 + SSIM + 正则项

    3DGS 标准损失，权重 0.8 * L1 + 0.2 * (1 - SSIM)
    + 可选的 SDF 正则 + DC 值域正则
    """

    def __init__(self, lambda_dssim: float = 0.2, lambda_dc_reg: float = 0.01, lambda_scale: float = 0.0):
        super().__init__()
        self.lambda_dssim = lambda_dssim
        self.lambda_dc_reg = lambda_dc_reg
        self.lambda_scale = lambda_scale
        self._ssim_window = None  # 缓存高斯窗口，避免每步重建

    def forward(
        self,
        pred: torch.Tensor,  # [3, H, W]
        gt: torch.Tensor,    # [3, H, W]
        sdf_loss: torch.Tensor = None,  # 可选 SDF 正则
        dc_features: torch.Tensor = None,  # [N, 3] SH_DC 系数，用于值域正则
        scales: torch.Tensor = None,  # [N, 3] 高斯scale (log空间)，用于scale正则
    ) -> Tuple[torch.Tensor, Dict]:
        """
        计算光度损失 + 正则项

        Args:
            pred: 渲染图像 [3, H, W]
            gt: GT 图像 [3, H, W]
            sdf_loss: 可选 SDF 正则项
            dc_features: [N, 3] SH_DC 系数 (从 gaussians._features_dc.squeeze(1) 得到)
            scales: [N, 3] 高斯scale在log空间 (从 gaussians._scaling 得到)

        Returns:
            loss: 标量
            loss_dict: {'l1', 'ssim', 'dc_reg'?, 'scale_reg'?, 'sdf'?, 'total'}
        """
        # L1 损失
        loss_l1 = F.l1_loss(pred, gt)

        # SSIM 损失
        # ★缓存 SSIM 窗口避免每步重建（Python 循环 + exp 很慢）
        if self._ssim_window is None or self._ssim_window.device != pred.device:
            # ★必须 .to(pred.device): 窗口建在 CPU 上的话, 下一步判断永远不等, 每步都重建
            self._ssim_window = self._create_window(11, pred.size(0)).to(pred.device)
        loss_ssim = 1.0 - self._ssim(pred.unsqueeze(0), gt.unsqueeze(0), window=self._ssim_window)

        # 组合光度损失
        total_loss = (1.0 - self.lambda_dssim) * loss_l1 + self.lambda_dssim * loss_ssim

        loss_dict = {
            'l1': loss_l1.item(),
            'ssim': 1.0 - loss_ssim.item(),  # 报告 SSIM 值而非损失
        }

        # DC 值域正则: SH_DC 合理范围 [-2, 2] (对应 RGB [0,1])
        # 超出部分用 ReLU(|dc| - 2)^2 惩罚
        if dc_features is not None and self.lambda_dc_reg > 0:
            dc_exceed = torch.relu(dc_features.abs() - 2.0)  # [N, 3]
            loss_dc_reg = dc_exceed.pow(2).mean()
            total_loss = total_loss + self.lambda_dc_reg * loss_dc_reg
            loss_dict['dc_reg'] = loss_dc_reg.item()

        # Scale 正则: 惩罚过大的scale，鼓励紧凑的高斯
        # scale在log空间，mean(scale_log)越大表示高斯越大
        if scales is not None and scales.numel() > 0 and self.lambda_scale > 0:
            # 计算实际scale的平均值并取log作为惩罚
            scale_actual = torch.exp(scales)  # [N, 3]
            scale_mean = scale_actual.mean()
            loss_scale_reg = torch.log(scale_mean + 1e-7)  # log空间的惩罚
            total_loss = total_loss + self.lambda_scale * loss_scale_reg
            loss_dict['scale_reg'] = loss_scale_reg.item()

        # SDF 正则
        if sdf_loss is not None:
            total_loss = total_loss + sdf_loss
            loss_dict['sdf'] = sdf_loss.item()

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict

    @staticmethod
    def _ssim(
        img1: torch.Tensor,
        img2: torch.Tensor,
        window_size: int = 11,
        size_average: bool = True,
        window: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        计算 SSIM（结构相似性）

        Args:
            img1, img2: [B, C, H, W]
            window_size: 高斯窗口大小
            size_average: 是否对所有像素取平均
            window: 预先计算的高斯窗口 [C, 1, K, K]，传入可避免每次重建

        Returns:
            ssim: 标量或 [B, C, H, W]
        """
        channel = img1.size(1)

        if window is None:
            window = PhotometricLoss._create_window(window_size, channel)
        window = window.to(img1.device).type_as(img1)

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        # 计算均值
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        # 计算方差和协方差
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

        # SSIM 公式
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)

    @staticmethod
    def _create_window(window_size: int, channel: int) -> torch.Tensor:
        """创建高斯窗口"""
        def _gaussian(window_size, sigma):
            gauss = torch.Tensor([
                torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)))
                for x in range(window_size)
            ])
            return gauss / gauss.sum()

        _1D_window = _gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window


class TotalVariationLoss(nn.Module):
    """
    全变分损失（可选，用于正则化）

    鼓励图像平滑
    """

    def __init__(self, weight: float = 1e-4):
        super().__init__()
        self.weight = weight

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: [B, C, H, W]

        Returns:
            loss: 标量
        """
        batch_size, _, h, w = img.size()

        tv_h = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).sum()
        tv_w = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).sum()

        return self.weight * (tv_h + tv_w) / (batch_size * h * w)


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """
    计算 PSNR（峰值信噪比）

    Args:
        pred, gt: [C, H, W] 或 [B, C, H, W]，范围 [0, 1]

    Returns:
        psnr: dB
    """
    mse = F.mse_loss(pred, gt)
    if mse < 1e-10:
        return 100.0  # 完美匹配
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
    return psnr.item()


def compute_ssim(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """
    计算 SSIM

    Args:
        pred, gt: [C, H, W]

    Returns:
        ssim: [0, 1]
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        gt = gt.unsqueeze(0)

    ssim = PhotometricLoss._ssim(pred, gt)
    return ssim.item()


class CombinedLoss(nn.Module):
    """
    组合损失：光度 + SDF（可选）

    用于 TowerGS 的联合训练
    """

    def __init__(
        self,
        lambda_dssim: float = 0.2,
        lambda_sdf: float = 0.1,
        lambda_dc_reg: float = 0.01,
        use_sdf: bool = True,
        lambda_scale: float = 0.0,
    ):
        super().__init__()
        self.photometric_loss = PhotometricLoss(lambda_dssim, lambda_dc_reg, lambda_scale)
        self.lambda_sdf = lambda_sdf
        self.use_sdf = use_sdf

    def forward(
        self,
        pred_image: torch.Tensor,
        gt_image: torch.Tensor,
        sdf_loss: torch.Tensor = None,
        dc_features: torch.Tensor = None,
        scales: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        计算总损失

        Args:
            pred_image: [3, H, W] 渲染图像
            gt_image: [3, H, W] GT 图像
            sdf_loss: 标量，SDF 几何损失（可选）
            dc_features: [N, 3] SH_DC 系数，用于值域正则（可选）
            scales: [N, 3] 高斯scale在log空间，用于scale正则（可选）

        Returns:
            total_loss: 标量
            loss_dict: 各项损失详细值
        """
        # 光度损失
        photo_loss, photo_dict = self.photometric_loss(
            pred_image, gt_image, sdf_loss=None, dc_features=dc_features, scales=scales)

        total_loss = photo_loss
        loss_dict = {'photometric': photo_dict['total']}
        loss_dict.update({f'photo_{k}': v for k, v in photo_dict.items()})

        # SDF 损失（如果启用）
        if self.use_sdf and sdf_loss is not None:
            total_loss = total_loss + self.lambda_sdf * sdf_loss
            loss_dict['sdf'] = sdf_loss.item()
            loss_dict['lambda_sdf'] = self.lambda_sdf

        loss_dict['total'] = total_loss.item()

        # ★PSNR/SSIM 指标每步算很贵（SSIM 要做高斯卷积），训练循环不用它们。
        #   只在需要时（评测、日志）才算，不放进每步的 loss_dict。
        # psnr = compute_psnr(pred_image, gt_image)
        # ssim = compute_ssim(pred_image, gt_image)
        # loss_dict['psnr'] = psnr
        # loss_dict['ssim'] = ssim

        return total_loss, loss_dict
