"""
初始稀疏增强（一次性）

在训练开始前添加远场种子点，解决 COLMAP 远场稀疏问题
"""

import torch
import numpy as np
from typing import List

from ..core.gaussian import GaussianModel, Camera


class InitialSparseAugmenter:
    """
    一次性稀疏增强器

    在训练开始前（iter=0）添加远场种子点
    """

    def __init__(
        self,
        num_augment_points: int = 5000,
        far_distance_ratio: float = 3.0,
        sample_cameras: int = 20,
    ):
        """
        Args:
            num_augment_points: 添加的种子点数量
            far_distance_ratio: 远场距离比例（相对场景中心到边界）
            sample_cameras: 使用的相机数量
        """
        self.num_augment_points = num_augment_points
        self.far_distance_ratio = far_distance_ratio
        self.sample_cameras = sample_cameras

    def augment(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
    ) -> int:
        """
        添加远场种子点

        Returns:
            添加的点数
        """
        xyz = gaussians.get_xyz()
        device = xyz.device

        # 计算场景范围
        scene_min = xyz.min(dim=0).values
        scene_max = xyz.max(dim=0).values
        scene_center = (scene_min + scene_max) / 2
        scene_extent = (scene_max - scene_min).max().item()

        # 远场距离
        far_distance = scene_extent * self.far_distance_ratio

        # 从相机生成远场采样点
        augment_points = []

        # 使用前 N 个相机
        num_cams = min(self.sample_cameras, len(cameras))
        for i in range(num_cams):
            cam = cameras[i]

            # 相机位置
            cam_pos = torch.tensor(
                cam.camera_center,
                dtype=torch.float32,
                device=device
            )

            # 生成射线（采样图像上的点）
            num_rays_per_cam = self.num_augment_points // num_cams
            ray_points = self._generate_camera_rays(
                cam, cam_pos, num_rays_per_cam, far_distance, device
            )

            augment_points.append(ray_points)

        augment_points = torch.cat(augment_points, dim=0)

        # 去重：移除距离现有点太近的点
        if len(xyz) > 0:
            augment_points = self._filter_duplicates(
                augment_points, xyz, min_distance=scene_extent * 0.05
            )

        # 限制总数
        if len(augment_points) > self.num_augment_points:
            indices = torch.randperm(len(augment_points), device=device)[:self.num_augment_points]
            augment_points = augment_points[indices]

        # 添加到模型
        if len(augment_points) > 0:
            self._add_gaussians(gaussians, augment_points, scene_extent)

        return len(augment_points)

    def _generate_camera_rays(
        self,
        camera: Camera,
        cam_pos: torch.Tensor,
        num_rays: int,
        far_distance: float,
        device: torch.device,
    ) -> torch.Tensor:
        """
        从相机生成远场采样点

        Returns:
            [N, 3] 远场点坐标
        """
        # 相机的观察方向（Z 轴）
        # R 是 3x3 旋转矩阵，最后一列是 Z 轴方向
        R = torch.tensor(camera.R, dtype=torch.float32, device=device)
        view_dir = R[:, 2]  # Z 轴（指向相机后方）

        # 生成视锥内的随机方向
        # 使用相机 FOV 生成锥形分布
        fov = camera.FovX  # 水平 FOV

        # 在视锥内均匀采样
        # 使用球坐标：theta（俯仰角），phi（方位角）
        half_fov = fov / 2
        theta = torch.rand(num_rays, device=device) * half_fov - half_fov / 2
        phi = torch.rand(num_rays, device=device) * half_fov - half_fov / 2

        # 转换为笛卡尔坐标（相机空间）
        # 前方为 -Z，右为 X，上为 Y
        dx = torch.tan(theta)
        dy = torch.tan(phi)
        dz = torch.ones_like(dx)

        # 归一化
        rays_cam = torch.stack([-dx, -dy, -dz], dim=1)  # [N, 3]
        rays_cam = rays_cam / rays_cam.norm(dim=1, keepdim=True)

        # 转换到世界空间
        rays_world = (R @ rays_cam.T).T  # [N, 3]

        # 远场点 = 相机位置 + 方向 * 距离
        far_points = cam_pos + rays_world * far_distance

        return far_points

    def _filter_duplicates(
        self,
        new_points: torch.Tensor,
        existing_points: torch.Tensor,
        min_distance: float,
    ) -> torch.Tensor:
        """
        移除距离现有点太近的新点

        Args:
            new_points: [M, 3]
            existing_points: [N, 3]
            min_distance: 最小距离阈值

        Returns:
            [K, 3] 过滤后的点（K <= M）
        """
        # 分批计算距离（避免 OOM）
        batch_size = 1000
        keep_mask = torch.ones(len(new_points), dtype=torch.bool, device=new_points.device)

        for i in range(0, len(new_points), batch_size):
            batch = new_points[i:i+batch_size]
            # 计算到所有现有点的最小距离
            dists = torch.cdist(batch, existing_points)  # [B, N]
            min_dists = dists.min(dim=1).values  # [B]
            keep_mask[i:i+batch_size] = min_dists > min_distance

        return new_points[keep_mask]

    def _add_gaussians(
        self,
        gaussians: GaussianModel,
        points: torch.Tensor,
        scene_extent: float,
    ):
        """
        添加新高斯到模型

        Args:
            gaussians: 高斯模型
            points: [M, 3] 新点坐标
            scene_extent: 场景范围
        """
        import torch.nn as nn

        M = len(points)
        device = points.device

        # 初始化参数（低 opacity，避免噪声）
        new_xyz = points
        new_opacity = torch.ones(M, 1, device=device) * 0.05  # 很低的初始 opacity
        new_scale = torch.ones(M, 3, device=device) * (scene_extent * 0.03)  # 3% 场景尺度
        new_rotation = torch.tensor([1, 0, 0, 0], device=device, dtype=torch.float32).repeat(M, 1)

        # Features: 从最近邻插值（使用分离的 dc + rest 结构）
        xyz = gaussians.get_xyz()
        if len(xyz) > 0:
            # 计算最近邻（分批）
            batch_size = 1000
            nearest_dc = []
            nearest_rest = []

            for i in range(0, M, batch_size):
                batch_points = new_xyz[i:i+batch_size]
                dists = torch.cdist(batch_points, xyz)
                nearest_idx = dists.argmin(dim=1)

                # 从现有高斯复制 SH 系数
                batch_dc = gaussians._features_dc.data[nearest_idx]  # [batch, 1, 3]
                batch_rest = gaussians._features_rest.data[nearest_idx]  # [batch, 15, 3]

                nearest_dc.append(batch_dc)
                nearest_rest.append(batch_rest)

            new_dc = torch.cat(nearest_dc, dim=0)
            new_rest = torch.cat(nearest_rest, dim=0)
        else:
            # 默认灰色（DC=0 对应 RGB=0.5）
            new_dc = torch.zeros(M, 1, 3, device=device)
            new_rest = torch.zeros(M, 15, 3, device=device)

        # 拼接（使用 nn.Parameter）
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
        gaussians._features_dc = nn.Parameter(
            torch.cat([gaussians._features_dc.data, new_dc], dim=0),
            requires_grad=True
        )
        gaussians._features_rest = nn.Parameter(
            torch.cat([gaussians._features_rest.data, new_rest], dim=0),
            requires_grad=True
        )

        # 更新梯度累积缓冲区和统计量
        if hasattr(gaussians, 'grad_accum_2d'):
            new_grad_accum = torch.zeros(M, device=device)
            gaussians.grad_accum_2d = torch.cat([gaussians.grad_accum_2d, new_grad_accum], dim=0)

        if hasattr(gaussians, 'visit_count'):
            new_visit_count = torch.zeros(M, device=device, dtype=torch.int32)
            gaussians.visit_count = torch.cat([gaussians.visit_count, new_visit_count], dim=0)

        if hasattr(gaussians, 'min_depth'):
            new_min_depth = torch.full((M,), float('inf'), device=device)
            gaussians.min_depth = torch.cat([gaussians.min_depth, new_min_depth], dim=0)
