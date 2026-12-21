"""
远场种子点生成工具
用于解决 COLMAP 点云远场稀疏问题
"""
import numpy as np
import torch
import torch.nn as nn
from typing import List


def add_far_field_seeds(
    gaussians,
    cameras: List,
    depth_range: tuple = (20, 40),
    target_ratio: float = 0.10,
):
    """
    在远场相机视锥内添加种子点

    Args:
        gaussians: GaussianModel 实例
        cameras: 训练相机列表
        depth_range: 远场深度范围 (min_depth, max_depth)
        target_ratio: 目标远场点占比（相对总点数）

    Returns:
        n_added: 添加的种子点数量
    """
    device = gaussians._xyz.device
    xyz = gaussians._xyz.detach().cpu().numpy()

    # 1. 统计当前远场点数
    z_coords = xyz[:, 2]
    far_mask = (z_coords >= depth_range[0]) & (z_coords <= depth_range[1])
    n_far_existing = far_mask.sum()
    n_total = len(xyz)

    current_ratio = n_far_existing / n_total if n_total > 0 else 0
    print(f"  Current far-field ratio: {current_ratio*100:.2f}% ({n_far_existing} / {n_total})")

    if current_ratio >= target_ratio:
        print(f"  Far-field already sufficient, skipping seed generation")
        return 0

    # 2. 计算需要添加的点数
    n_target = int(n_total * target_ratio)
    n_to_add = max(0, n_target - n_far_existing)

    if n_to_add == 0:
        return 0

    print(f"  Target far-field points: {n_target}, need to add: {n_to_add}")

    # 3. 计算场景边界（从相机位置推断）
    cam_positions = np.array([cam.position.cpu().numpy() for cam in cameras])
    cam_center = cam_positions.mean(axis=0)
    cam_radius = np.linalg.norm(cam_positions - cam_center, axis=1).max()

    # 4. 在远场深度范围内均匀采样
    # 策略：在相机中心周围的圆柱体内采样（xy 平面内随机，z 在 depth_range）
    np.random.seed(42)  # 固定随机种子保证可复现

    # xy: 在 cam_center 周围半径 2*cam_radius 的圆内均匀采样
    angles = np.random.uniform(0, 2*np.pi, n_to_add)
    radii = np.sqrt(np.random.uniform(0, 1, n_to_add)) * cam_radius * 2
    x_samples = cam_center[0] + radii * np.cos(angles)
    y_samples = cam_center[1] + radii * np.sin(angles)

    # z: 在 depth_range 内均匀采样
    z_samples = np.random.uniform(depth_range[0], depth_range[1], n_to_add)

    new_xyz = np.stack([x_samples, y_samples, z_samples], axis=1)

    # 5. 初始化种子点属性
    # scale: 使用远场平均 scale（如果有远场点）或全局 scale
    if n_far_existing > 0:
        far_scales = gaussians._scaling[far_mask].detach().cpu().numpy()
        init_scale = np.median(far_scales, axis=0, keepdims=True)
    else:
        # 使用全局 scale 的较大值（远场高斯需要更大）
        all_scales = gaussians._scaling.detach().cpu().numpy()
        init_scale = np.percentile(all_scales, 75, axis=0, keepdims=True)

    new_scaling = np.tile(init_scale, (n_to_add, 1))

    # rotation: 单位四元数
    new_rotation = np.tile([1, 0, 0, 0], (n_to_add, 1))

    # opacity: 较低初始值（0.01），让优化器决定是否保留
    # ★使用 inverse sigmoid，因为存储的是 logit
    init_opacity_value = 0.01
    logit = np.log(init_opacity_value / (1 - init_opacity_value))
    new_opacity = np.full((n_to_add, 1), logit)

    # features: 使用远场平均颜色或灰色
    if n_far_existing > 0:
        far_dc = gaussians._features_dc[far_mask].detach().cpu().numpy()
        init_color = np.median(far_dc, axis=0, keepdims=True)
    else:
        # 灰色 (0.5, 0.5, 0.5)
        init_color = np.array([[[0.5, 0.5, 0.5]]])

    new_features_dc = np.tile(init_color, (n_to_add, 1, 1))
    new_features_rest = np.zeros((n_to_add, gaussians.sh_dim - 1, 3))
    new_features = np.concatenate([new_features_dc, new_features_rest], axis=1)

    # 6. 添加到 gaussians
    new_xyz_t = torch.from_numpy(new_xyz).float().to(device)
    new_scaling_t = torch.from_numpy(new_scaling).float().to(device)
    new_rotation_t = torch.from_numpy(new_rotation).float().to(device)
    new_opacity_t = torch.from_numpy(new_opacity).float().to(device)
    new_features_t = torch.from_numpy(new_features).float().to(device)

    gaussians.add_gaussians(
        new_xyz_t,
        new_scaling_t,
        new_rotation_t,
        new_opacity_t,
        new_features_t
    )

    return n_to_add
