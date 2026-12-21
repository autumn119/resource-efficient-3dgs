"""
Sparse Region Augmentation

实现论文 Line 2: AugmentSparseRegionsUsingPixelSplat + VisualHull
解决 COLMAP 远场稀疏问题，这是 TowerGS 性能差的核心原因之一。
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

from towergs.core.gaussian import GaussianModel
from towergs.utils.camera import Camera


@dataclass
class SparseAugmentationConfig:
    """稀疏增强配置"""

    # 稀疏检测阈值
    sparse_depth_threshold: float = 20.0  # 深度阈值（米），超过此值认为是远场
    sparse_density_threshold: float = 0.01  # 点密度阈值，低于此值触发增强

    # PixelSplat 配置
    use_pixelsplat: bool = True  # 是否使用 PixelSplat
    pixelsplat_model: str = "pixelsplat-v1"  # PixelSplat 模型版本
    pixelsplat_num_points: int = 50000  # PixelSplat 生成点数

    # Visual Hull 配置
    use_visual_hull: bool = True  # 是否使用 Visual Hull
    voxel_resolution: int = 256  # 体素网格分辨率
    silhouette_threshold: float = 0.5  # 轮廓提取阈值

    # 增强点初始化
    initial_opacity: float = 0.1  # 增强点初始不透明度
    initial_scale: float = 0.05  # 增强点初始尺度（相对场景范围）

    # 调试
    verbose: bool = True


class SparseRegionAugmenter:
    """
    稀疏区域增强器

    检测并填充 COLMAP 初始化中的稀疏区域（尤其是远场）。

    流程：
    1. 检测稀疏区域（基于深度分布和点密度）
    2. 使用 PixelSplat 生成初始深度估计
    3. 使用 Visual Hull 约束几何
    4. 在稀疏区域添加高斯种子点
    """

    def __init__(self, config: SparseAugmentationConfig):
        self.config = config

        # 延迟加载模型（避免启动时加载）
        self._pixelsplat_model = None

    def augment(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
        images: Optional[torch.Tensor] = None,
    ) -> GaussianModel:
        """
        增强稀疏区域

        Args:
            gaussians: COLMAP 初始化的高斯模型
            cameras: 相机列表
            images: 可选的图像数据 [N, H, W, 3]

        Returns:
            增强后的高斯模型
        """
        if self.config.verbose:
            print("\n=== Sparse Region Augmentation ===")
            print(f"  Initial Gaussians: {gaussians.num_gaussians:,}")

        # 1. 检测稀疏区域
        sparse_mask = self._detect_sparse_regions(gaussians, cameras)
        num_sparse = sparse_mask.sum().item()

        if self.config.verbose:
            print(f"  Sparse regions detected: {num_sparse:,} / {len(sparse_mask):,} "
                  f"({num_sparse/len(sparse_mask)*100:.1f}%)")

        if num_sparse == 0:
            if self.config.verbose:
                print("  No sparse regions detected, skipping augmentation")
            return gaussians

        # 2. 生成增强点
        augment_points = []

        if self.config.use_pixelsplat and images is not None:
            if self.config.verbose:
                print("  Running PixelSplat initialization...")
            pixelsplat_points = self._pixelsplat_augment(cameras, images)
            augment_points.append(pixelsplat_points)
            if self.config.verbose:
                print(f"    Generated {len(pixelsplat_points):,} points")

        if self.config.use_visual_hull and images is not None:
            if self.config.verbose:
                print("  Running Visual Hull augmentation...")
            vh_points = self._visual_hull_augment(cameras, images)
            augment_points.append(vh_points)
            if self.config.verbose:
                print(f"    Generated {len(vh_points):,} points")

        if not augment_points:
            if self.config.verbose:
                print("  No augmentation methods enabled, skipping")
            return gaussians

        # 3. 合并增强点
        all_augment_points = torch.cat(augment_points, dim=0)

        # 4. 过滤增强点（只保留稀疏区域内的）
        filtered_points = self._filter_augment_points(
            all_augment_points, gaussians, cameras, sparse_mask
        )

        if self.config.verbose:
            print(f"  Filtered to {len(filtered_points):,} points in sparse regions")

        # 5. 添加到高斯模型
        gaussians = self._add_augment_gaussians(gaussians, filtered_points)

        if self.config.verbose:
            print(f"  Final Gaussians: {gaussians.num_gaussians:,}")
            print("=== Augmentation Complete ===\n")

        return gaussians

    def _detect_sparse_regions(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
    ) -> torch.Tensor:
        """
        检测稀疏区域

        策略：
        1. 深度分区：z > threshold 的远场
        2. 密度检测：在体素网格中计算点密度
        3. 投影覆盖：检测相机视图中的空洞

        Returns:
            bool mask [num_spatial_regions]，True 表示该区域稀疏
        """
        device = gaussians.get_xyz().device
        xyz = gaussians.get_xyz()  # [N, 3]

        # 计算场景边界
        scene_min = xyz.min(dim=0).values
        scene_max = xyz.max(dim=0).values
        scene_extent = (scene_max - scene_min).max().item()

        # 策略 1: 深度分区
        # 计算每个点到场景中心的距离
        scene_center = (scene_min + scene_max) / 2
        depths = torch.norm(xyz - scene_center, dim=1)

        # 远场标记
        is_far_field = depths > self.config.sparse_depth_threshold

        # 策略 2: 体素密度检测
        # 将空间划分为体素网格，统计每个体素的点数
        grid_res = 32  # 粗网格，快速检测
        voxel_size = scene_extent / grid_res

        # 计算每个点的体素索引
        voxel_idx = ((xyz - scene_min) / voxel_size).long().clamp(0, grid_res - 1)
        voxel_flat_idx = (voxel_idx[:, 0] * grid_res * grid_res +
                          voxel_idx[:, 1] * grid_res +
                          voxel_idx[:, 2])

        # 统计每个体素的点数
        voxel_counts = torch.zeros(grid_res ** 3, device=device)
        voxel_counts.scatter_add_(0, voxel_flat_idx, torch.ones_like(voxel_flat_idx, dtype=torch.float32))

        # 计算平均密度
        avg_density = voxel_counts.mean()
        sparse_density_threshold = avg_density * self.config.sparse_density_threshold

        # 每个体素是否稀疏
        voxel_is_sparse = voxel_counts < sparse_density_threshold

        # 映射回点
        point_in_sparse_voxel = voxel_is_sparse[voxel_flat_idx]

        # 合并两个条件：远场 OR 稀疏体素
        sparse_mask = is_far_field | point_in_sparse_voxel

        return sparse_mask

    def _pixelsplat_augment(
        self,
        cameras: List[Camera],
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        使用 PixelSplat 生成深度估计并采样点云

        PixelSplat 是一个前馈模型，从稀疏视图直接预测 3D 高斯。
        我们使用它生成远场的初始深度估计。

        Returns:
            点云坐标 [M, 3]
        """
        # TODO: 实现 PixelSplat 集成
        # 这需要：
        # 1. 加载预训练的 PixelSplat 模型
        # 2. 准备输入（图像 + 相机参数）
        # 3. 运行推理得到深度图
        # 4. 从深度图反投影得到点云

        # 当前返回占位符（随机采样）
        print("    [PLACEHOLDER] PixelSplat not implemented, using random sampling")

        # 从相机视锥内随机采样
        device = images.device
        num_points = self.config.pixelsplat_num_points

        # 简化版：在场景范围内随机撒点
        # TODO: 替换为真实的 PixelSplat 推理
        scene_min = torch.tensor([-50, -50, 0], device=device)
        scene_max = torch.tensor([50, 50, 100], device=device)

        points = torch.rand(num_points, 3, device=device) * (scene_max - scene_min) + scene_min

        return points

    def _visual_hull_augment(
        self,
        cameras: List[Camera],
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        使用 Visual Hull 约束生成点云

        Visual Hull 通过多视图轮廓的交集重建几何。

        流程：
        1. 从每个视图提取前景轮廓（简单阈值或语义分割）
        2. 在 3D 空间中构建体素网格
        3. 保留在所有视图中都投影到前景的体素
        4. 从这些体素中采样点

        Returns:
            点云坐标 [M, 3]
        """
        # TODO: 实现 Visual Hull
        # 这需要：
        # 1. 轮廓提取（背景分离）
        # 2. 体素雕刻（Voxel Carving）
        # 3. 表面采样

        print("    [PLACEHOLDER] Visual Hull not implemented, using random sampling")

        device = images.device
        num_points = self.config.pixelsplat_num_points // 2  # Visual Hull 生成较少点

        scene_min = torch.tensor([-50, -50, 0], device=device)
        scene_max = torch.tensor([50, 50, 100], device=device)

        points = torch.rand(num_points, 3, device=device) * (scene_max - scene_min) + scene_min

        return points

    def _filter_augment_points(
        self,
        points: torch.Tensor,
        gaussians: GaussianModel,
        cameras: List[Camera],
        sparse_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        过滤增强点，只保留在稀疏区域内的点

        策略：
        1. 距离最近已有点 > threshold
        2. 在相机视锥内
        3. 深度 > sparse_depth_threshold（远场）
        """
        xyz = gaussians.get_xyz()
        scene_center = xyz.mean(dim=0)

        # 计算深度
        depths = torch.norm(points - scene_center, dim=1)
        is_far = depths > self.config.sparse_depth_threshold

        # 距离现有点足够远（避免密集区域重复）
        # 使用 kNN 检测
        if len(xyz) > 0:
            # 简化版：计算到最近点的距离
            dists = torch.cdist(points, xyz)  # [M, N]
            min_dists = dists.min(dim=1).values  # [M]
            is_far_from_existing = min_dists > (xyz.std() * 0.5)  # 距离 > 0.5 倍标准差
        else:
            is_far_from_existing = torch.ones(len(points), dtype=torch.bool, device=points.device)

        # 合并条件
        keep_mask = is_far & is_far_from_existing

        return points[keep_mask]

    def _add_augment_gaussians(
        self,
        gaussians: GaussianModel,
        points: torch.Tensor,
    ) -> GaussianModel:
        """
        将增强点添加为新的高斯

        初始化参数：
        - xyz: 增强点坐标
        - opacity: initial_opacity
        - scale: initial_scale * scene_extent
        - rotation: 单位四元数
        - features: 随机初始化或从最近邻插值
        """
        if len(points) == 0:
            return gaussians

        device = points.device
        num_new = len(points)

        # 计算场景尺度
        xyz = gaussians.get_xyz()
        scene_extent = (xyz.max(dim=0).values - xyz.min(dim=0).values).max().item()

        # 初始化新高斯的参数
        new_xyz = points
        new_opacity = torch.ones(num_new, 1, device=device) * self.config.initial_opacity
        new_scale = torch.ones(num_new, 3, device=device) * (self.config.initial_scale * scene_extent)
        new_rotation = torch.tensor([1, 0, 0, 0], device=device).repeat(num_new, 1)  # 单位四元数

        # Features (SH coefficients): 从最近邻插值
        if hasattr(gaussians, '_features') and gaussians._features is not None:
            # 找最近邻
            dists = torch.cdist(new_xyz, xyz)  # [M, N]
            nearest_idx = dists.argmin(dim=1)  # [M]
            new_features = gaussians._features[nearest_idx]
        else:
            # 如果没有 features，使用灰色
            num_sh_coeffs = gaussians.get_features().shape[1] if hasattr(gaussians, 'get_features') else 16
            new_features = torch.zeros(num_new, num_sh_coeffs, device=device)

        # 添加到模型
        # TODO: 实现 GaussianModel.add_gaussians() 方法
        # 当前使用临时方案：直接拼接张量
        gaussians._xyz = torch.cat([gaussians._xyz, new_xyz], dim=0)
        gaussians._opacity = torch.cat([gaussians._opacity, new_opacity], dim=0)
        gaussians._scaling = torch.cat([gaussians._scaling, torch.log(new_scale)], dim=0)  # scale 是 log 空间
        gaussians._rotation = torch.cat([gaussians._rotation, new_rotation], dim=0)
        if hasattr(gaussians, '_features'):
            gaussians._features = torch.cat([gaussians._features, new_features], dim=0)

        return gaussians
