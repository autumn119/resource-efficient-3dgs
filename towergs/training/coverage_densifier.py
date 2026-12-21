"""
低覆盖区域强制 Densify

解决 TowerGS 覆盖率不足的问题（85.5% vs vanilla 94.3%）
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple

from ..core.gaussian import GaussianModel, Camera


class CoverageDensifier:
    """
    检测并填充低覆盖区域

    策略：
    1. 将 3D 空间划分为体素网格
    2. 统计每个体素的高斯密度
    3. 在低密度体素中添加高斯种子点
    """

    def __init__(
        self,
        grid_resolution: int = 32,
        density_threshold_ratio: float = 0.1,
        points_per_voxel: int = 5,
        max_augment_points: int = 5000,
    ):
        """
        Args:
            grid_resolution: 体素网格分辨率
            density_threshold_ratio: 低密度阈值（相对平均密度）
            points_per_voxel: 每个低密度体素添加的点数
            max_augment_points: 单次最多添加的点数
        """
        self.grid_res = grid_resolution
        self.density_threshold_ratio = density_threshold_ratio
        self.points_per_voxel = points_per_voxel
        self.max_augment_points = max_augment_points

    def detect_and_augment(
        self,
        gaussians: GaussianModel,
    ) -> Tuple[torch.Tensor, int]:
        """
        检测低覆盖区域并生成增强点

        Returns:
            augment_points: [M, 3] 增强点坐标
            num_low_density_voxels: 低密度体素数量
        """
        xyz = gaussians.get_xyz()
        device = xyz.device

        # 计算场景边界
        scene_min = xyz.min(dim=0).values
        scene_max = xyz.max(dim=0).values
        scene_extent = (scene_max - scene_min).max()

        # 体素大小
        voxel_size = scene_extent / self.grid_res

        # 计算每个点的体素索引
        voxel_idx = ((xyz - scene_min) / voxel_size).long()
        voxel_idx = voxel_idx.clamp(0, self.grid_res - 1)

        # 展平为 1D 索引
        voxel_flat_idx = (
            voxel_idx[:, 0] * self.grid_res * self.grid_res +
            voxel_idx[:, 1] * self.grid_res +
            voxel_idx[:, 2]
        )

        # 统计每个体素的点数
        voxel_counts = torch.zeros(self.grid_res ** 3, device=device)
        voxel_counts.scatter_add_(
            0, voxel_flat_idx,
            torch.ones_like(voxel_flat_idx, dtype=torch.float32)
        )

        # 计算平均密度
        occupied_voxels = (voxel_counts > 0).sum().item()
        if occupied_voxels == 0:
            return torch.empty(0, 3, device=device), 0

        avg_density = voxel_counts[voxel_counts > 0].mean()

        # 低密度阈值
        low_density_threshold = avg_density * self.density_threshold_ratio

        # 找到低密度体素（包括空体素）
        low_density_mask = voxel_counts < low_density_threshold
        low_density_voxel_indices = low_density_mask.nonzero(as_tuple=False).squeeze(1)

        num_low_density_voxels = len(low_density_voxel_indices)

        if num_low_density_voxels == 0:
            return torch.empty(0, 3, device=device), 0

        # 在低密度体素中采样点
        augment_points = self._sample_from_voxels(
            low_density_voxel_indices,
            scene_min,
            scene_max,
            voxel_size,
        )

        # 限制总数
        if len(augment_points) > self.max_augment_points:
            indices = torch.randperm(len(augment_points), device=device)[:self.max_augment_points]
            augment_points = augment_points[indices]

        return augment_points, num_low_density_voxels

    def _sample_from_voxels(
        self,
        voxel_indices: torch.Tensor,
        scene_min: torch.Tensor,
        scene_max: torch.Tensor,
        voxel_size: float,
    ) -> torch.Tensor:
        """
        在指定体素内均匀采样点

        Args:
            voxel_indices: [N] 体素的 1D 索引
            scene_min: [3] 场景最小坐标
            scene_max: [3] 场景最大坐标
            voxel_size: 体素大小

        Returns:
            points: [N*points_per_voxel, 3] 采样点
        """
        device = voxel_indices.device
        N = len(voxel_indices)

        # 将 1D 索引转换为 3D 索引
        voxel_idx_z = voxel_indices % self.grid_res
        voxel_idx_y = (voxel_indices // self.grid_res) % self.grid_res
        voxel_idx_x = voxel_indices // (self.grid_res * self.grid_res)

        voxel_idx_3d = torch.stack([voxel_idx_x, voxel_idx_y, voxel_idx_z], dim=1)  # [N, 3]

        # 每个体素采样多个点
        voxel_idx_3d = voxel_idx_3d.repeat_interleave(self.points_per_voxel, dim=0)  # [N*P, 3]

        # 在体素内随机采样
        voxel_min = scene_min + voxel_idx_3d.float() * voxel_size
        random_offset = torch.rand(len(voxel_idx_3d), 3, device=device) * voxel_size

        points = voxel_min + random_offset

        # 确保在场景边界内
        points = torch.clamp(points, scene_min, scene_max)

        return points


def add_gaussians_at_points(
    gaussians: GaussianModel,
    points: torch.Tensor,
    initial_opacity: float = 0.1,
    initial_scale_factor: float = 0.02,
):
    """
    在指定位置添加新高斯

    Args:
        gaussians: 高斯模型
        points: [M, 3] 新高斯的位置
        initial_opacity: 初始不透明度
        initial_scale_factor: 初始尺度（相对场景范围）
    """
    if len(points) == 0:
        return

    device = points.device
    M = len(points)

    # 计算场景尺度
    xyz = gaussians.get_xyz()
    scene_extent = (xyz.max(dim=0).values - xyz.min(dim=0).values).max().item()

    # 初始化新高斯的参数
    new_xyz = points
    new_opacity = torch.ones(M, 1, device=device) * initial_opacity
    new_scale = torch.ones(M, 3, device=device) * (initial_scale_factor * scene_extent)
    new_rotation = torch.tensor([1, 0, 0, 0], device=device, dtype=torch.float32).repeat(M, 1)

    # Features: 从最近邻插值
    if len(xyz) > 0:
        # 计算距离矩阵（分批处理避免 OOM）
        batch_size = 1000
        nearest_features = []

        for i in range(0, M, batch_size):
            batch_points = new_xyz[i:i+batch_size]
            dists = torch.cdist(batch_points, xyz)  # [B, N]
            nearest_idx = dists.argmin(dim=1)  # [B]

            if hasattr(gaussians, '_features') and gaussians._features is not None:
                batch_features = gaussians._features[nearest_idx]
            else:
                # 灰色
                num_sh = gaussians.get_features().shape[1] if hasattr(gaussians, 'get_features') else 16
                batch_features = torch.zeros(len(batch_points), num_sh, device=device)

            nearest_features.append(batch_features)

        new_features = torch.cat(nearest_features, dim=0)
    else:
        num_sh = 16
        new_features = torch.zeros(M, num_sh, device=device)

    # 拼接到现有高斯（使用 nn.Parameter 包装）
    gaussians._xyz = nn.Parameter(
        torch.cat([gaussians._xyz.data, new_xyz], dim=0),
        requires_grad=True
    )
    gaussians._opacity = nn.Parameter(
        torch.cat([gaussians._opacity.data, new_opacity], dim=0),
        requires_grad=True
    )
    gaussians._scaling = nn.Parameter(
        torch.cat([gaussians._scaling.data, torch.log(new_scale)], dim=0),
        requires_grad=True
    )
    gaussians._rotation = nn.Parameter(
        torch.cat([gaussians._rotation.data, new_rotation], dim=0),
        requires_grad=True
    )

    if hasattr(gaussians, '_features'):
        gaussians._features = nn.Parameter(
            torch.cat([gaussians._features.data, new_features], dim=0),
            requires_grad=True
        )

    # 更新梯度累积缓冲区
    if hasattr(gaussians, 'grad_accum_2d'):
        new_grad_accum = torch.zeros(M, device=device)
        gaussians.grad_accum_2d = torch.cat([gaussians.grad_accum_2d, new_grad_accum], dim=0)

    if hasattr(gaussians, 'visit_count'):
        new_visit_count = torch.zeros(M, device=device, dtype=torch.int32)
        gaussians.visit_count = torch.cat([gaussians.visit_count, new_visit_count], dim=0)
