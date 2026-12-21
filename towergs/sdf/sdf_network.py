"""
TowerGS SDF 模块
实现论文 §3.4 的联合 SDF 优化与 mesh 提取
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional

from ..config.config import SDFConfig


class SDFNetwork(nn.Module):
    """
    Signed Distance Field 网络

    输入：3D 世界坐标 [N, 3]
    输出：SDF 值 [N, 1]（负值表示内部，正值表示外部）
    """

    def __init__(self, config: SDFConfig):
        super().__init__()
        self.config = config

        layers = []
        in_dim = 3
        for _ in range(config.num_layers - 1):
            layers.append(nn.Linear(in_dim, config.hidden_dim))
            layers.append(nn.ReLU())
            in_dim = config.hidden_dim

        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: [N, 3] 世界坐标

        Returns:
            sdf: [N, 1] SDF 值
        """
        return self.net(x)

    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算 SDF 梯度 ∇f(x)

        用于 Eikonal 损失 ||∇f|| = 1

        Args:
            x: [N, 3] 世界坐标

        Returns:
            grad: [N, 3] 梯度向量
        """
        x.requires_grad_(True)
        sdf = self.forward(x)
        grad = torch.autograd.grad(
            outputs=sdf,
            inputs=x,
            grad_outputs=torch.ones_like(sdf),
            create_graph=True,
            retain_graph=True,
        )[0]
        return grad


class SDFPretrainer:
    """
    SDF 预训练器

    在联合训练前将 SDF 初始化为场景中心的球体，避免早期梯度消失
    """

    def __init__(self, config: SDFConfig):
        self.config = config

    def pretrain(
        self,
        sdf_net: SDFNetwork,
        scene_center: torch.Tensor,
        scene_radius: float,
    ):
        """
        预训练 SDF 为球体

        Args:
            sdf_net: SDF 网络
            scene_center: [3] 场景中心
            scene_radius: 场景半径
        """
        optimizer = torch.optim.Adam(sdf_net.parameters(), lr=self.config.pretrain_lr)

        device = next(sdf_net.parameters()).device
        scene_center = scene_center.to(device)

        for step in range(self.config.pretrain_iters):
            # 在场景包围盒内均匀采样
            bbox_size = 2.4 * scene_radius
            points = torch.rand(1024, 3, device=device) * bbox_size
            points = points + (scene_center - bbox_size / 2)

            # GT: 球体 SDF
            dist_to_center = torch.norm(points - scene_center, dim=1, keepdim=True)
            sdf_gt = dist_to_center - scene_radius

            # 预测 SDF
            sdf_pred = sdf_net(points)

            # L2 损失
            loss = ((sdf_pred - sdf_gt) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 100 == 0:
                print(f"  SDF pretrain [{step}/{self.config.pretrain_iters}] loss: {loss.item():.6f}")


class SDFLoss:
    """
    SDF 几何损失

    包含：
    1. Eikonal 项：||∇f|| = 1（保证 SDF 性质）
    2. 深度对齐项：SDF 零交点 ≈ Gaussian 渲染深度
    """

    def __init__(self, config: SDFConfig):
        self.config = config

    def compute(
        self,
        sdf_net: SDFNetwork,
        sample_points: torch.Tensor,
        gaussian_depths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        计算 SDF 损失

        Args:
            sdf_net: SDF 网络
            sample_points: [N, 3] 采样点
            gaussian_depths: [M] Gaussian 渲染的深度（可选）

        Returns:
            loss: 标量损失
            loss_dict: 各项损失的详细值
        """
        loss_dict = {}

        # 1. Eikonal 损失
        grad = sdf_net.gradient(sample_points)
        grad_norm = torch.norm(grad, dim=1)
        loss_eikonal = ((grad_norm - 1.0) ** 2).mean()
        loss_dict['eikonal'] = loss_eikonal.item()

        total_loss = self.config.lambda_eikonal * loss_eikonal

        # 2. 深度对齐损失（如果提供了 Gaussian 深度）
        if gaussian_depths is not None and self.config.lambda_depth > 0:
            # 简化实现：沿相机光线采样，找零交点
            # 完整实现需要 sphere tracing，这里占位
            loss_depth = torch.tensor(0.0, device=sample_points.device)
            loss_dict['depth_align'] = loss_depth.item()
            total_loss = total_loss + self.config.lambda_depth * loss_depth

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


class MeshExtractor:
    """
    Mesh 提取器

    使用 Marching Cubes 从 SDF 零等值面提取三角网格
    """

    def __init__(self, config: SDFConfig):
        self.config = config

    def extract(
        self,
        sdf_net: SDFNetwork,
        bbox_min: torch.Tensor,
        bbox_max: torch.Tensor,
        resolution: int = 128,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取 mesh

        Args:
            sdf_net: SDF 网络
            bbox_min: [3] 包围盒最小点
            bbox_max: [3] 包围盒最大点
            resolution: 体素分辨率

        Returns:
            vertices: [V, 3] 顶点坐标
            faces: [F, 3] 三角面片索引
        """
        device = next(sdf_net.parameters()).device
        bbox_min = bbox_min.to(device)
        bbox_max = bbox_max.to(device)

        # 生成体素网格
        # ★torch.linspace 的 start/end 只接受 Python number, 传 0-d Tensor 会报
        #   "argument 'start' must be Number, not Tensor"。调用方传的 bbox 是
        #   positions.min(dim=0).values 算出来的 Tensor, 所以必须显式取标量。
        lo = [float(v) for v in bbox_min]
        hi = [float(v) for v in bbox_max]
        x = torch.linspace(lo[0], hi[0], resolution, device=device)
        y = torch.linspace(lo[1], hi[1], resolution, device=device)
        z = torch.linspace(lo[2], hi[2], resolution, device=device)

        grid = torch.stack(torch.meshgrid(x, y, z, indexing='ij'), dim=-1)  # [res, res, res, 3]

        # 评估 SDF（分批避免 OOM）
        batch_size = 1024 * 64
        grid_flat = grid.reshape(-1, 3)
        sdf_values = []

        with torch.no_grad():
            for i in range(0, len(grid_flat), batch_size):
                batch = grid_flat[i:i + batch_size]
                sdf_batch = sdf_net(batch).squeeze(-1)
                sdf_values.append(sdf_batch.cpu())

        sdf_values = torch.cat(sdf_values).reshape(resolution, resolution, resolution).numpy()

        # Marching Cubes
        try:
            from skimage.measure import marching_cubes
            vertices, faces, _, _ = marching_cubes(sdf_values, level=0.0)

            # 从体素坐标转回世界坐标
            vertices = vertices / (resolution - 1)  # 归一化到 [0, 1]
            vertices = vertices * (bbox_max - bbox_min).cpu().numpy() + bbox_min.cpu().numpy()

            return vertices, faces

        except ImportError:
            print("Warning: scikit-image not installed, cannot extract mesh")
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)

    def save_ply(self, vertices: np.ndarray, faces: np.ndarray, output_path: str):
        """保存 mesh 为 PLY 格式"""
        with open(output_path, 'w') as f:
            # 头部
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(vertices)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")

            # 顶点
            for v in vertices:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

            # 面片
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

        print(f"Mesh saved to: {output_path}")
