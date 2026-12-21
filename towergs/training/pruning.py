"""
TowerGS 剪枝模块
实现论文 §3.3 的 depth-aware pruning
"""
import torch
from typing import List

from ..core.gaussian import GaussianModel, Camera
from ..config.config import PruningConfig


class DepthAwarePruner:
    """
    深度感知剪枝器

    核心思想：
    1. 远场高斯使用更低的不透明度阈值（0.003 vs 0.005）
    2. 屏幕空间剪枝用联合判据（大半径 AND 高不透明度）
    """

    def __init__(self, config: PruningConfig, scene_extent: float, depth_ref: float = 12.0):
        """
        Args:
            config: 剪枝配置
            scene_extent: 场景范围
            depth_ref: 远场/近场分界深度。★由调用方从 DensificationConfig 传入,
                       保证与致密化用同一个分界值 —— 两者若不一致, 会出现
                       "按远场配额长出来、按近场阈值剪掉"的矛盾。
        """
        self.config = config
        self.scene_extent = scene_extent
        self.depth_ref = depth_ref

    def should_prune(self, iteration: int, densify_end_iter: int = None) -> bool:
        """判断当前迭代是否应该执行剪枝

        Args:
            iteration: 当前迭代步数
            densify_end_iter: 致密化结束步数。传入时且 prune_after_densify=False，
                             超过此步数后不再剪枝（对齐 vanilla）。
        """
        if iteration % self.config.interval != 0:
            return False
        # ★vanilla 在 densify 结束后不再剪枝，只在窗口内删点
        if not self.config.prune_after_densify and densify_end_iter is not None:
            if iteration >= densify_end_iter:
                return False
        return True

    def prune(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
        return_mask: bool = False,
    ):
        """
        执行剪枝

        Args:
            return_mask: True 时额外返回 keep_mask, 供调用方迁移
                         优化器动量 (见 training/optimizer_utils.py)

        Returns:
            return_mask=False: n_pruned
            return_mask=True:  (keep_mask, n_pruned)
        """
        N = gaussians.num_gaussians
        device = gaussians.get_xyz().device

        # 初始化保留mask（全True）
        keep_mask = torch.ones(N, dtype=torch.bool, device=device)

        # 1. 不透明度剪枝（深度感知）
        opacities = gaussians.get_opacity().squeeze()
        min_depths = gaussians.min_depth

        # 远场/近场分区（depth_ref 与致密化共用同一个值，构造时传入）
        far_mask = min_depths >= self.depth_ref

        # 远场用更低阈值
        opacity_threshold = torch.where(
            far_mask,
            torch.tensor(self.config.opacity_far, device=device),
            torch.tensor(self.config.opacity_near, device=device),
        )

        keep_mask &= opacities >= opacity_threshold

        # 2. 尺度剪枝（不分区）
        scales = gaussians.get_scaling()
        max_scale = scales.max(dim=1).values
        max_allowed_scale = self.config.max_scale_ratio * self.scene_extent
        keep_mask &= max_scale <= max_allowed_scale

        # 3. 屏幕空间联合判据（大半径 AND 高不透明度）
        # ★★zc_prune_or(第十六轮)证伪: 改成 vanilla 的 OR 逻辑后训练崩溃
        #   (PSNR 6.623, SSIM 0.104)。根因: 语义不同 ——
        #   vanilla 用 max_radii2D(光栅化器实际输出, 已考虑投影/裁剪),
        #   我方用 smax*fx/depth 手工估算, 系统性偏大。
        #   联合判据实际是【保护机制】: 半径估算不准, 加 opacity 条件避免误删。
        #   改 OR 后大量该保留的高斯被误删 => 必须保留 AND 逻辑。
        screen_mask = self._compute_screen_prune_mask(gaussians, cameras, opacities)
        keep_mask &= ~screen_mask  # 反向mask（True表示删除）

        # 4. 保护: 不允许把高斯全剪光
        if keep_mask.sum() == 0:
            if return_mask:
                return torch.ones_like(keep_mask), 0
            return 0

        # 5. 执行剪枝
        n_pruned = int((~keep_mask).sum().item())
        if n_pruned > 0:
            gaussians.prune_gaussians(keep_mask)

        if return_mask:
            return keep_mask, n_pruned
        return n_pruned

    def _compute_screen_prune_mask(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
        opacities: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算屏幕空间剪枝mask

        仅删除"大半径 且 高不透明度"的高斯（近场遮挡物）
        """
        N = gaussians.num_gaussians
        device = gaussians.get_xyz().device

        # ★显存优化(修 OOM): 实测 275 万高斯 × 75 相机时在此处 OOM,
        #   而且是【静默失效】—— 训练照常跑完, 只是那次 prune 被跳过,
        #   约束不生效。三处改动:
        #   1) scales.max() 与相机无关, 原来在 75 次循环里重复算 75 次
        #   2) 用 (xyz-pos).pow(2).sum() 代替 torch.norm(xyz-pos),
        #      避免每次分配 [N,3] 中间张量(275万 x 3 x 4B = 33MB/次)
        #   3) 只在候选集上算: 联合判据要求 opacity > 阈值, 先筛掉大部分,
        #      循环只处理这个子集
        with torch.no_grad():
            # 先按 opacity 筛出候选 —— 联合判据的另一半, 与相机无关
            high_op = opacities > self.config.screen_opacity_threshold
            if not high_op.any():
                return torch.zeros(N, dtype=torch.bool, device=device)

            cand_idx = torch.where(high_op)[0]
            xyz_c = gaussians.get_xyz()[cand_idx]                 # [M,3]
            # 与相机无关, 提到循环外算一次
            smax_c = gaussians.get_scaling()[cand_idx].max(dim=1).values  # [M]

            max_radius_c = torch.zeros(len(cand_idx), device=device)
            for cam in cameras:
                pos = cam.position.to(device)
                # 逐分量算平方距离, 避免 (xyz_c - pos) 这个 [M,3] 中间张量
                d2 = ((xyz_c[:, 0] - pos[0]) ** 2 +
                      (xyz_c[:, 1] - pos[1]) ** 2 +
                      (xyz_c[:, 2] - pos[2]) ** 2)
                depth = d2.clamp_(min=1e-4).sqrt_()
                radius = smax_c * float(cam.fx) / depth
                torch.maximum(max_radius_c, radius, out=max_radius_c)

            prune_mask = torch.zeros(N, dtype=torch.bool, device=device)
            prune_mask[cand_idx] = (
                max_radius_c > self.config.screen_radius_threshold)

        return prune_mask


    def _compute_screen_prune_mask_vanilla(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
    ) -> torch.Tensor:
        """
        计算屏幕空间剪枝mask（vanilla 风格）

        对齐 vanilla: big_points_vs = max_radii2D > max_screen_size
        不需要联合 opacity 判据，大半径就删
        """
        N = gaussians.num_gaussians
        device = gaussians.get_xyz().device

        with torch.no_grad():
            xyz = gaussians.get_xyz()
            scales = gaussians.get_scaling()
            smax = scales.exp().max(dim=1).values  # [N]

            # 计算每个高斯在所有相机中的最大屏幕半径
            max_radius = torch.zeros(N, device=device)

            for cam in cameras:
                cam_pos = cam.position.to(device)
                # 深度: 到相机的距离
                d2 = (xyz - cam_pos).pow(2).sum(dim=1)
                depth = d2.clamp_(min=1e-4).sqrt_()
                # 屏幕半径: scale * fx / depth
                radius = smax * float(cam.fx) / depth
                torch.maximum(max_radius, radius, out=max_radius)

            # vanilla 的判据: max_radii2D > max_screen_size
            prune_mask = max_radius > self.config.screen_radius_threshold

        return prune_mask


class OpacityResetter:
    """
    不透明度重置器

    每隔固定步数强制重置所有高斯不透明度，让它们重新"证明"自己
    """

    def __init__(self, config):
        self.interval = config.interval
        self.value = config.value
        # reset 语义开关, 见 OpacityResetConfig 里的三轮实测对照表
        self.clamp_only = getattr(config, "clamp_only", False)
        self.zero_momentum = getattr(config, "zero_momentum_on_reset", False)
        # 分区reset配置
        self.use_depth_based_reset = getattr(config, "use_depth_based_reset", False)
        self.far_reset_value = getattr(config, "far_reset_value", 0.05)

    def should_reset(self, iteration: int, densify_start: int,
                     densify_end: int = None,
                     total_iterations: int = None,
                     recovery_steps: int = 1500) -> bool:
        """判断是否应该重置

        Args:
            densify_end: 致密化结束步。★给定时, 此后【不再 reset】——
                         对齐 vanilla: 它的 reset_opacity() 在
                         `if iteration < densify_until_iter:` 块【内】
                         (train.py:164 缩进下的 173-174 行), 致密化窗口
                         一结束 reset 就彻底停止。
            total_iterations: 训练总步数。给定时, 末尾 recovery_steps 步内
                              不再 reset —— reset 把 opacity 压到 0.01 后需要
                              约 1500 步才能挣回来, 训练末尾 reset 等于纯粹
                              破坏最终模型。
            recovery_steps: 预留的恢复步数

        ★实测事故: iterations=30000 与 interval=3000 成倍数, 于是最后一步
          恰好 reset, 最终模型 opacity 全为 0.01, PSNR 8.4 (真实约 13.7)。

        ★★缺 densify_end 上界的后果(本次定位): interval=3000 时
            vanilla reset 5 次 (3000..15000, densify_until_iter=15000 后停)
            我方   reset 9 次 (3000..27000, 只有末尾 1500 步保护)
          多出的 4 次全落在致密化已结束、本该让 opacity 收敛爬升的后半程,
          且 iter 27000 那次之后只剩 3000 步恢复。
          与观测吻合: op_p50 我 0.08~0.13 vs vanilla 0.20~0.26 (约 2 倍),
          sum(opacity) 仅 vanilla 的 0.45~0.76x (总遮挡能力不足)。
          ☆这解释了为何调 reset 的【语义】(clamp_only / 清零动量)都没用 ——
            问题不在单次 reset 怎么做, 而在做了太多次。
        """
        if iteration <= densify_start:
            return False
        # 致密化结束后不再 reset (对齐 vanilla)
        if densify_end is not None and iteration > densify_end:
            return False
        if iteration % self.interval != 0:
            return False
        # 末尾保护: 剩余步数不足以恢复就不 reset
        if total_iterations is not None:
            if total_iterations - iteration < recovery_steps:
                return False
        print(f"[OpacityReset] iter {iteration}: should_reset=True")
        return True

    def reset(self, gaussians: GaussianModel, optimizer=None, depth_ref: float = None):
        """执行重置

        Args:
            gaussians: 高斯模型
            optimizer: 高斯参数的 Adam。仅当 zero_momentum_on_reset=True 时
                才会清零 opacity 的 Adam 动量。
            depth_ref: 深度阈值（用于分区reset，从densification config传入）

        ★清零动量是"对齐 vanilla"的写法(它的 replace_tensor_to_optimizer 在
          reset 时把 exp_avg / exp_avg_sq 都置零, gaussian_model.py:321-322),
          理论依据是"残留动量会把参数往错方向推 + 二阶动量压低有效学习率"。
          但【单变量隔离实测 -0.45 dB】(20.460 -> 20.014, 11 视角同口径),
          故默认关闭。详见 OpacityResetConfig 的三轮对照表。
          我曾把三场景 op_p50 只有 vanilla 1/3 当作"动量未清零"的证据 ——
          方向搞反了: 清零后 p50 确实升到 0.107, PSNR 反而降。
        """
        # 分区reset：远场和近场使用不同的reset值
        if self.use_depth_based_reset and depth_ref is not None:
            print(f"[OpacityReset] Executing depth-based reset: near={self.value}, far={self.far_reset_value}, depth_ref={depth_ref}")

            # 获取每个高斯的最小深度
            min_depths = gaussians.min_depth

            # 远场和近场mask
            far_mask = min_depths >= depth_ref
            near_mask = ~far_mask

            # 每个高斯的目标值: 近场 value, 远场 far_reset_value
            cur = torch.sigmoid(gaussians._opacity.data)
            target = torch.full_like(cur, self.value)
            target[far_mask] = self.far_reset_value
            if self.clamp_only:
                # clamp模式：只压高的
                target = torch.minimum(cur, target)
            # GaussianModel 没有 inverse_sigmoid / set_opacity, 直接写 logit
            gaussians._opacity.data = torch.logit(target.clamp(1e-6, 1 - 1e-6))

            print(f"  Near: {near_mask.sum().item():,} gaussians reset to {self.value}")
            print(f"  Far:  {far_mask.sum().item():,} gaussians reset to {self.far_reset_value}")
        else:
            # 原有的统一reset逻辑
            print(f"[OpacityReset] Executing reset to {self.value}, zero_momentum={self.zero_momentum}, clamp_only={self.clamp_only}")
            gaussians.reset_opacity(self.value, clamp_only=self.clamp_only)

        if optimizer is not None and self.zero_momentum:
            for group in optimizer.param_groups:
                if group.get("name") != "opacity":
                    continue
                p = group["params"][0]
                st = optimizer.state.get(p)
                if st is not None:
                    if "exp_avg" in st:
                        st["exp_avg"].zero_()
                    if "exp_avg_sq" in st:
                        st["exp_avg_sq"].zero_()
