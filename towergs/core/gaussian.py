"""
TowerGS: Depth-Aware Gaussian Splatting
核心模块 - Gaussian 数据结构与场景管理
"""
import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class GaussianPrimitive:
    """单个3D高斯原语的数据容器"""
    position: torch.Tensor      # [3] 世界坐标
    scale: torch.Tensor         # [3] xyz轴尺度
    rotation: torch.Tensor      # [4] 四元数 (w, x, y, z)
    opacity: torch.Tensor       # [1] 不透明度
    sh_coeffs: torch.Tensor     # [K, 3] 球谐系数，K取决于SH阶数

    # 训练时累积的统计量
    grad_accum: float = 0.0     # 位置梯度累积
    visit_count: int = 0        # 被多少个相机访问过
    min_depth: float = float('inf')  # 在所有相机中的最小深度

    def clone(self):
        """深拷贝高斯"""
        return GaussianPrimitive(
            position=self.position.clone().detach(),
            scale=self.scale.clone().detach(),
            rotation=self.rotation.clone().detach(),
            opacity=self.opacity.clone().detach(),
            sh_coeffs=self.sh_coeffs.clone().detach(),
            grad_accum=0.0,
            visit_count=0,
            min_depth=float('inf'),
        )


class GaussianModel(nn.Module):
    """
    3D Gaussian 集合的 PyTorch 模型

    管理所有高斯的参数、优化器、以及批量操作接口
    """
    def __init__(self, sh_degree: int = 3):
        super().__init__()
        self.sh_degree = sh_degree
        self.sh_dim = (sh_degree + 1) ** 2

        # 参数（作为 nn.Parameter 注册到模型）
        self._xyz = nn.Parameter(torch.empty(0, 3))
        self._scaling = nn.Parameter(torch.empty(0, 3))
        self._rotation = nn.Parameter(torch.empty(0, 4))
        self._opacity = nn.Parameter(torch.empty(0, 1))
        self._features_dc = nn.Parameter(torch.empty(0, 1, 3))  # SH 0阶（DC）
        self._features_rest = nn.Parameter(torch.empty(0, self.sh_dim - 1, 3))  # SH 高阶

        # 非参数的统计量（不参与梯度）
        self.register_buffer('grad_accum_2d', torch.empty(0))
        self.register_buffer('visit_count', torch.empty(0, dtype=torch.int32))
        self.register_buffer('min_depth', torch.empty(0))

        self.active_sh_degree = 0  # 当前激活的SH阶数（训练中逐步提升）

    @property
    def num_gaussians(self) -> int:
        return self._xyz.shape[0]

    def get_xyz(self) -> torch.Tensor:
        return self._xyz

    def get_scaling(self) -> torch.Tensor:
        """返回激活后的scale（确保正值）"""
        return torch.exp(self._scaling)

    def get_rotation(self) -> torch.Tensor:
        """返回归一化的四元数"""
        return torch.nn.functional.normalize(self._rotation, dim=-1)

    def get_opacity(self) -> torch.Tensor:
        """返回sigmoid激活后的不透明度 [0,1]"""
        return torch.sigmoid(self._opacity)

    def get_features(self) -> torch.Tensor:
        """返回当前激活阶数的球谐系数 [N, K_active, 3]

        ★注意: 不要把这个结果传给光栅器 —— 见 get_all_features()。
        本方法只用于诊断/分析(如按阶数统计 SH 能量)。
        """
        features = torch.cat([self._features_dc, self._features_rest], dim=1)
        return features[:, : (self.active_sh_degree + 1) ** 2, :]

    def get_all_features(self) -> torch.Tensor:
        """返回【全部】球谐系数 [N, 16, 3]，供光栅器使用。

        ★光栅器要求始终传满 (sh_degree+1)^2 = 16 个系数，实际参与求值的阶数由
          raster_settings.sh_degree 控制。若按 active_sh_degree 截断，反向传播
          回来的梯度形状会与参数形状不符，degree≥1 时报
          "Function _RasterizeGaussiansBackward returned an invalid gradient"。
        """
        return torch.cat([self._features_dc, self._features_rest], dim=1)

    def initialize_from_points(self, points: np.ndarray, colors: np.ndarray,
                               vanilla_init: bool = False):
        """
        从COLMAP点云初始化高斯

        Args:
            points: [N, 3] 世界坐标
            colors: [N, 3] RGB [0,255]
            vanilla_init: True 时 scale 与 DC 的初始化对齐 vanilla
                (gaussian_model.py:152,159-160):
                - scale = sqrt(到最近 3 个邻点的平均平方距离)
                - DC = RGB2SH(rgb) = (rgb - 0.5) / C0
                False 保持原写法(0.5×最近邻距离; DC 直接存 rgb, 渲染出来
                是 0.282×rgb+0.5, 初始颜色被压到 0.5~0.78)
        """
        N = points.shape[0]
        device = self._xyz.device

        # 位置
        self._xyz = nn.Parameter(torch.from_numpy(points).float().to(device))

        # 尺度：初始化为最近邻距离
        from scipy.spatial import KDTree
        tree = KDTree(points)
        if vanilla_init:
            dists, _ = tree.query(points, k=4)  # 第一个是自己
            dist2 = np.clip((dists[:, 1:] ** 2).mean(axis=1, keepdims=True), 1e-7, None)
            init_scale = np.log(np.sqrt(dist2))
        else:
            dists, _ = tree.query(points, k=2)  # k=2 因为第一个是自己
            init_scale = np.log(np.clip(dists[:, 1:2] * 0.5, 1e-7, None))  # log空间
        self._scaling = nn.Parameter(
            torch.from_numpy(np.tile(init_scale, (1, 3))).float().to(device)
        )

        # 旋转：初始化为单位四元数
        self._rotation = nn.Parameter(
            torch.tensor([[1, 0, 0, 0]] * N, dtype=torch.float32, device=device)
        )

        # 不透明度：初始化为0.1（sigmoid逆）
        self._opacity = nn.Parameter(
            torch.logit(torch.ones(N, 1, device=device) * 0.1)
        )

        # 球谐系数：DC分量用RGB，高阶初始化为0
        rgb_normalized = torch.from_numpy(colors / 255.0).float().to(device)
        if vanilla_init:
            rgb_normalized = (rgb_normalized - 0.5) / 0.28209479177387814  # RGB2SH
        self._features_dc = nn.Parameter(rgb_normalized[:, None, :])
        self._features_rest = nn.Parameter(
            torch.zeros(N, self.sh_dim - 1, 3, device=device)
        )

        # 统计量
        self.grad_accum_2d = torch.zeros(N, device=device)
        self.visit_count = torch.zeros(N, dtype=torch.int32, device=device)
        self.min_depth = torch.full((N,), float('inf'), device=device)

    def add_gaussians(self, new_xyz, new_scaling, new_rotation, new_opacity, new_features):
        """添加新高斯（densification时调用）"""
        self._xyz = nn.Parameter(torch.cat([self._xyz, new_xyz], dim=0))
        self._scaling = nn.Parameter(torch.cat([self._scaling, new_scaling], dim=0))
        self._rotation = nn.Parameter(torch.cat([self._rotation, new_rotation], dim=0))
        self._opacity = nn.Parameter(torch.cat([self._opacity, new_opacity], dim=0))

        new_dc = new_features[:, :1, :]
        new_rest = new_features[:, 1:, :]
        self._features_dc = nn.Parameter(torch.cat([self._features_dc, new_dc], dim=0))
        self._features_rest = nn.Parameter(torch.cat([self._features_rest, new_rest], dim=0))

        # 扩展统计量
        N_new = new_xyz.shape[0]
        self.grad_accum_2d = torch.cat([
            self.grad_accum_2d,
            torch.zeros(N_new, device=self._xyz.device)
        ])
        self.visit_count = torch.cat([
            self.visit_count,
            torch.zeros(N_new, dtype=torch.int32, device=self._xyz.device)
        ])
        self.min_depth = torch.cat([
            self.min_depth,
            torch.full((N_new,), float('inf'), device=self._xyz.device)
        ])

    def prune_gaussians(self, mask: torch.Tensor):
        """
        删除高斯（pruning时调用）

        Args:
            mask: [N] bool tensor，True表示保留
        """
        self._xyz = nn.Parameter(self._xyz[mask])
        self._scaling = nn.Parameter(self._scaling[mask])
        self._rotation = nn.Parameter(self._rotation[mask])
        self._opacity = nn.Parameter(self._opacity[mask])
        self._features_dc = nn.Parameter(self._features_dc[mask])
        self._features_rest = nn.Parameter(self._features_rest[mask])

        self.grad_accum_2d = self.grad_accum_2d[mask]
        self.visit_count = self.visit_count[mask]
        self.min_depth = self.min_depth[mask]

    def reset_opacity(self, value: float = 0.01, clamp_only: bool = False):
        """重置不透明度（opacity reset 机制）

        Args:
            clamp_only:
                True  = 对齐 vanilla 的写法, opacities_new =
                        inverse_sigmoid(min(get_opacity, value)),
                        即【只压高的、不动低的】
                False = 无条件全部设为 value

        ★两种语义都实测过, 结论与"照抄 vanilla 就更好"的直觉相反:
            clamp_only=False -> PSNR 22.714, op p10/p50/p90 = 0.013/0.075/0.622
            clamp_only=True  -> PSNR 21.024, op p10/p50/p90 = 0.002/0.066/0.917
          开 clamp_only 后低 opacity 高斯不再被抬升, 一路衰减(p10 掉到 1/6),
          高的那批又恢复更快(p90 升到 0.92), 分布被推向两极; 而 vanilla 的
          目标形态 0.177 是居中单峰。故默认保持 False, 详见 OpacityResetConfig。
        """
        if clamp_only:
            cur = torch.sigmoid(self._opacity.data)
            capped = torch.minimum(cur, torch.full_like(cur, value))
            self._opacity.data = torch.logit(capped.clamp(1e-6, 1 - 1e-6))
        else:
            self._opacity.data = torch.full_like(
                self._opacity.data, float(torch.logit(torch.tensor(value))))

    def update_stats(self, cam_idx: int, depths: torch.Tensor, grads_2d: torch.Tensor):
        """
        更新统计量（每次渲染后调用）

        Args:
            cam_idx: 相机索引
            depths: [N] 每个高斯在此相机下的深度
            grads_2d: [N] 每个高斯在此相机下的2D梯度范数
        """
        self.grad_accum_2d += grads_2d
        self.visit_count += 1
        self.min_depth = torch.minimum(self.min_depth, depths)


class Camera:
    """相机参数封装"""
    def __init__(
        self,
        R: np.ndarray,          # [3, 3] 旋转矩阵
        T: np.ndarray,          # [3] 平移向量
        fx: float, fy: float,   # 焦距
        cx: float, cy: float,   # 主点
        width: int, height: int,
        image_name: str = "",
    ):
        self.R = torch.from_numpy(R).float()
        self.T = torch.from_numpy(T).float()
        self.fx, self.fy = fx, fy
        self.cx, self.cy = cx, cy
        self.width, self.height = width, height
        self.image_name = image_name

        # 世界坐标系相机位置
        self.position = -torch.matmul(self.R.T, self.T)
        # 兼容性别名
        self.camera_center = self.position

        # 计算视场角（Field of View）
        import math
        self.FovX = 2 * math.atan(width / (2 * fx))
        self.FovY = 2 * math.atan(height / (2 * fy))

    def to(self, device):
        """迁移到GPU"""
        self.R = self.R.to(device)
        self.T = self.T.to(device)
        self.position = self.position.to(device)
        self.camera_center = self.position  # 保持别名同步
        return self

    def rescale(self, target_width: int):
        """
        缩放相机以匹配目标图像分辨率

        Args:
            target_width: 目标图像宽度

        Returns:
            缩放后的相机副本
        """
        if target_width == self.width:
            return self

        scale = target_width / self.width
        new_height = int(self.height * scale)

        import copy
        new_cam = copy.copy(self)
        new_cam.fx = self.fx * scale
        new_cam.fy = self.fy * scale
        new_cam.cx = self.cx * scale
        new_cam.cy = self.cy * scale
        new_cam.width = target_width
        new_cam.height = new_height

        return new_cam

    def world_to_camera(self, xyz: torch.Tensor) -> torch.Tensor:
        """世界坐标转相机坐标 [N, 3] -> [N, 3]"""
        return torch.matmul(xyz, self.R.T) + self.T

    def project(self, xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        投影到图像平面

        Returns:
            uv: [N, 2] 像素坐标
            depth: [N] 深度
        """
        xyz_cam = self.world_to_camera(xyz)
        depth = xyz_cam[:, 2]

        u = self.fx * xyz_cam[:, 0] / depth + self.cx
        v = self.fy * xyz_cam[:, 1] / depth + self.cy

        return torch.stack([u, v], dim=-1), depth


class Scene:
    """场景数据管理"""
    def __init__(self, source_path: str):
        self.source_path = source_path
        self.train_cameras: List[Camera] = []
        self.test_cameras: List[Camera] = []
        self.point_cloud: Optional[np.ndarray] = None
        self.point_colors: Optional[np.ndarray] = None
        self.extent: float = 0.0  # 场景范围

    def load_colmap(self):
        """加载COLMAP输出（占位，实际实现在utils/colmap_loader.py）"""
        raise NotImplementedError("Use utils.colmap_loader.load_colmap_scene()")

    def compute_extent(self) -> float:
        """计算场景范围（最远相机距离）"""
        if not self.train_cameras:
            return 1.0

        positions = torch.stack([cam.position for cam in self.train_cameras])
        center = positions.mean(dim=0)
        extent = torch.norm(positions - center, dim=1).max().item()

        self.extent = extent
        return extent
