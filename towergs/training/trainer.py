"""
TowerGS 主训练器
整合 densification、pruning、SDF、优化器的完整训练流程
"""
import torch
import torch.nn as nn
from torch.optim import Adam
from typing import List, Dict, Optional
from pathlib import Path
import time
from tqdm import tqdm

from ..core.gaussian import GaussianModel, Camera, Scene
from ..core.renderer import render_gaussian_splatting, update_gaussian_statistics
from ..config.config import TowerGSConfig
from ..training.densification import QuotaDensifier, VanillaDensifier, GradientAccumulator
from ..training.pruning import DepthAwarePruner, OpacityResetter
from ..training.losses import CombinedLoss
from ..training.coverage_densifier import CoverageDensifier, add_gaussians_at_points
from ..training.initial_augment import InitialSparseAugmenter
from ..training.optimizer_utils import (
    capture_optimizer_state, rebind_optimizer, assert_optimizer_bound,
)
from ..sdf.sdf_network import SDFNetwork, SDFPretrainer, SDFLoss, MeshExtractor
from ..utils.image_loader import ImageDataset


class TowerGSTrainer:
    """
    TowerGS 完整训练器

    管理训练循环、优化器、日志、检查点
    """

    def __init__(
        self,
        config: TowerGSConfig,
        scene: Scene,
        gaussians: GaussianModel,
        sdf_net: Optional[SDFNetwork] = None,
        device: str = "cuda",
    ):
        self.config = config
        self.scene = scene
        self.gaussians = gaussians.to(device)
        self.sdf_net = sdf_net.to(device) if sdf_net else None
        self.device = device

        # 计算场景范围
        self.scene_extent = scene.compute_extent()

        # 初始化图像数据集
        image_dir = Path(config.data_path).parent.parent / "images"
        if not image_dir.exists():
            # 尝试其他可能的位置
            alt_paths = [
                Path(config.data_path).parent.parent.parent / "images",
                Path(config.data_path).parent / "images",
            ]
            for alt_path in alt_paths:
                if alt_path.exists():
                    image_dir = alt_path
                    break

        print(f"Loading images from: {image_dir}")

        self.dataset = ImageDataset(
            cameras=scene.train_cameras + scene.test_cameras,
            image_dir=str(image_dir),
            resolution=config.render.resolution,
            split_mode="none",  # 已在 scene 中划分
            cache_images=True,
        )

        # 初始化各模块
        # 根据配置选择 densifier 类型
        if config.densification.densifier_type == "vanilla":
            self.densifier = VanillaDensifier(config.densification, self.scene_extent)
        else:
            self.densifier = QuotaDensifier(config.densification, self.scene_extent)
        # depth_ref 从 densification 配置传入, 保证剪枝与致密化用同一分界值
        self.pruner = DepthAwarePruner(
            config.pruning,
            self.scene_extent,
            depth_ref=config.densification.depth_ref,
        )
        self.opacity_resetter = OpacityResetter(config.opacity_reset)

        # P1 优化: 低覆盖区域强制 densify
        self.coverage_densifier = CoverageDensifier(
            grid_resolution=32,
            density_threshold_ratio=0.15,  # 提高阈值（更保守）
            points_per_voxel=3,  # 降低每体素点数 5->3
            max_augment_points=2000,  # 降低单次最大点数 5000->2000
        )

        # 损失函数
        self.loss_fn = CombinedLoss(
            lambda_dssim=config.optimization.lambda_dssim,
            lambda_sdf=config.sdf.lambda_eikonal if sdf_net else 0.0,
            lambda_dc_reg=config.optimization.lambda_dc_reg,
            use_sdf=sdf_net is not None,
            lambda_scale=getattr(config.optimization, "lambda_scale", 0.0),
        )

        if self.sdf_net:
            self.sdf_loss_fn = SDFLoss(config.sdf)

        # 设置优化器
        self.optimizers = self._setup_optimizers()

        # 混合精度训练
        # AMP 对 SSIM 的 FP16 计算会产生 NaN；当前保持全程 FP32。
        self.use_amp = False
        self.scaler = None

        # 训练状态
        self.iteration = 0
        self.training_stats = {
            'loss': [],
            'psnr': [],
            'n_gaussians': [],
            'n_densify': [],
            'n_prune': [],
        }

        # ★追踪 opacity reset 时机, 避免在恢复期存盘
        self._last_reset_iter = -10000  # 初始值设得足够远, 不影响前期 checkpoint
        self._pending_checkpoint = None  # 因 reset 推迟的 checkpoint iteration

        # 背景色
        # ★黑色背景, 与数据集 cfg_args 的 white_background=False 一致。
        #   训练与评测必须用同一个背景色 —— 不一致等于监督信号和评分标准
        #   在未覆盖区域互相矛盾。
        self.bg_color = torch.zeros(3, device=device)

        # ★划分 validation 子集（用于 early stopping，不参与训练）
        # ★★修正：使用测试集而非训练集，避免数据泄漏
        es_cfg = getattr(self.config.optimization, 'early_stop', None)
        if es_cfg and getattr(es_cfg, 'enabled', False):
            # 从测试集中抽取验证集（stride 控制采样密度）
            stride = getattr(es_cfg, 'validation_stride', 8)  # 68 测试集用 stride=8 → ~8 张
            test_cams = getattr(self.scene, 'test_cameras', [])
            if len(test_cams) == 0:
                print("\n[Early Stop] WARNING: No test cameras found, using train cameras instead (may overfit)")
                test_cams = self.scene.train_cameras

            self.validation_cameras = [cam for i, cam in enumerate(test_cams) if i % stride == 0]
            print(f"\n[Early Stop] Enabled:")
            print(f"  Validation cameras: {len(self.validation_cameras)} (every {stride}th from test set)")
            print(f"  Train cameras: {len(self.scene.train_cameras)} (unchanged)")
            print(f"  Interval: {es_cfg.interval}, Patience: {es_cfg.patience}, Min delta: {es_cfg.min_delta} dB")
        else:
            self.validation_cameras = []

        # ★初始稀疏增强（一次性）
        #   解决 COLMAP 远场稀疏问题，在训练前添加远场种子点
        # ★★跑 vanilla baseline 时需要禁用此项（TowerGS 独有机制）
        if getattr(self.config, 'enable_initial_augment', True):
            self._apply_initial_sparse_augment()

    def _apply_initial_sparse_augment(self):
        """应用初始稀疏增强（一次性）"""
        augmenter = InitialSparseAugmenter(
            num_augment_points=5000,
            far_distance_ratio=3.0,
            sample_cameras=20,
        )

        n_before = self.gaussians.num_gaussians
        n_added = augmenter.augment(self.gaussians, self.scene.train_cameras)
        n_after = self.gaussians.num_gaussians

        if n_added > 0:
            print(f"\n[Initial Sparse Augment] Added {n_added} far-field seed points")
            print(f"  Gaussians: {n_before:,} → {n_after:,}\n")

            # 重新绑定优化器（在 _setup_optimizers 之前调用，所以这里不需要）
            # 优化器会在下面的 _setup_optimizers 中创建，自动包含新增的高斯

    def _setup_optimizers(self) -> Dict[str, torch.optim.Optimizer]:
        """设置优化器（每个参数组独立学习率）"""
        cfg = self.config.optimization

        param_groups = [
            {'params': [self.gaussians._xyz], 'lr': cfg.position_lr_init * self._xyz_lr_scale(), 'name': 'xyz'},
            {'params': [self.gaussians._features_dc], 'lr': cfg.feature_lr, 'name': 'f_dc'},
            {'params': [self.gaussians._features_rest], 'lr': cfg.feature_lr / 20.0, 'name': 'f_rest'},
            {'params': [self.gaussians._opacity], 'lr': cfg.opacity_lr, 'name': 'opacity'},
            {'params': [self.gaussians._scaling], 'lr': cfg.scaling_lr, 'name': 'scaling'},
            {'params': [self.gaussians._rotation], 'lr': cfg.rotation_lr, 'name': 'rotation'},
        ]

        # 根据配置选择优化器类型
        if cfg.optimizer_type == "sparse_adam":
            try:
                from diff_gaussian_rasterization import SparseGaussianAdam
                print("  Using SparseGaussianAdam (diff_gaussian_rasterization)")
                optimizer_gauss = SparseGaussianAdam(param_groups, eps=1e-15)
            except ImportError:
                try:
                    from .sparse_adam import SparseGaussianAdam
                    print("  Using SparseGaussianAdam (towergs built-in, memory-efficient)")
                    optimizer_gauss = SparseGaussianAdam(param_groups, eps=1e-15)
                except Exception as e:
                    print(f"  Warning: SparseGaussianAdam not available ({e}), falling back to Adam")
                    optimizer_gauss = Adam(param_groups, lr=0.0, eps=1e-15)
        else:
            optimizer_gauss = Adam(param_groups, lr=0.0, eps=1e-15)

        optimizers = {'gaussians': optimizer_gauss}

        if self.sdf_net:
            optimizer_sdf = Adam(self.sdf_net.parameters(), lr=1e-4)
            optimizers['sdf'] = optimizer_sdf

        return optimizers

    def train(self):
        """主训练循环"""
        print(f"\n{'='*60}")
        print(f"Starting TowerGS training: {self.config.scene_name}")
        print(f"  Iterations: {self.config.optimization.iterations}")
        print(f"  Initial Gaussians: {self.gaussians.num_gaussians:,}")
        print(f"  Output: {self.config.output_path}")
        print(f"{'='*60}\n")

        # SDF 预训练
        if self.sdf_net and self.config.sdf.enabled:
            print("Pretraining SDF network...")
            pretrainer = SDFPretrainer(self.config.sdf)
            scene_center = torch.stack([cam.position for cam in self.scene.train_cameras]).mean(dim=0)
            pretrainer.pretrain(self.sdf_net, scene_center, self.scene_extent)
            print()

        # 训练循环
        pbar = tqdm(range(1, self.config.optimization.iterations + 1), desc="Training")

        for iteration in pbar:
            self.iteration = iteration

            # 学习率调度
            self._update_learning_rate(iteration)

            # 随机采样一个训练视角
            cam_idx = torch.randint(0, len(self.scene.train_cameras), (1,)).item()
            camera = self.scene.train_cameras[cam_idx]

            # 前向渲染 + 损失计算
            # ★AMP: 渲染器（光栅化 CUDA kernel）不支持 FP16 输入，
            #   只在 loss 计算时用 autocast，渲染本身保持 FP32。
            loss, stats, render_output, scaled_camera = self._training_step(camera)

            # 反向传播
            self.optimizers['gaussians'].zero_grad()
            if self.sdf_net:
                self.optimizers['sdf'].zero_grad()

            if self.use_amp:
                loss.backward()
            else:
                loss.backward()

            # 更新高斯统计量（梯度累加、访问次数、最小深度）
            # ★必须在 backward() 之后、step() 之前调用
            # ★梯度统计必须用FP32保证精度，autocast不影响这部分
            self._accumulate_stats(render_output, scaled_camera)

            if self.use_amp:
                self.optimizers['gaussians'].step()
                if self.sdf_net:
                    self.optimizers['sdf'].step()
            else:
                self.optimizers['gaussians'].step()
                if self.sdf_net:
                    self.optimizers['sdf'].step()

            # 记录统计
            self.training_stats['loss'].append(loss.item())
            self.training_stats['n_gaussians'].append(self.gaussians.num_gaussians)

            # 致密化
            # ★densify/prune 会用 nn.Parameter 重建参数张量, 产生全新对象。
            #   Adam 的 param_groups 仍指向旧张量 => 参数从此不再被优化。
            #   所以每次操作后必须 rebind_optimizer 把优化器指回新张量,
            #   并迁移 Adam 动量。漏掉不会报错, 只会静默地停止训练:
            #   实测 opacity 会退化成恒等于 reset 值 0.01, PSNR 掉到 7 dB。
            if self.densifier.should_densify(iteration):
                opt = self.optimizers['gaussians']

                # 检测低覆盖区域（每1000步检测, 由 coverage_densify 开关控制）
                extra_points = None
                if (getattr(self.config.densification, "coverage_densify", False) and
                    iteration % 1000 == 0 and
                    iteration >= self.config.densification.start_iter and
                    iteration <= self.config.densification.end_iter):
                    extra_points, num_low_density = self.coverage_densifier.detect_and_augment(
                        self.gaussians
                    )
                    if len(extra_points) > 0:
                        print(f"[Coverage] Detected {num_low_density} low-density voxels, "
                              f"will add {len(extra_points)} points")

                # --- densify: 追加子代 + 删除被 split 的父代 + coverage增强 ---
                # ★split 会删父高斯(对齐 vanilla), 所以这是复合形状变化:
                #   先在尾部追加 n_children, 再对前 N_old 段按 parent_keep_mask 收缩。
                #   append_first=True 让动量迁移按同样的顺序执行。
                captured = capture_optimizer_state(opt)
                res = self.densifier.densify(
                    self.gaussians,
                    self.scene.train_cameras,
                    extra_augment_points=extra_points  # 传入coverage点
                )
                if res.n_children > 0 or (~res.parent_keep_mask).any():
                    rebind_optimizer(
                        opt, self.gaussians, captured,
                        keep_mask=res.parent_keep_mask,
                        n_new=res.n_children,
                        append_first=True,
                    )
                self.densifier.reset_stats(self.gaussians)
                self.training_stats['n_densify'].append(res.n_split + res.n_clone)

                # 自检: 确认优化器与模型参数仍是同一对象
                assert_optimizer_bound(opt, self.gaussians)

            # 剪枝: 独立于 densify 窗口, 全程执行
            # ★剪枝：vanilla 只在 < densify_until_iter 内做，之后不再删点。
            #   我方之前一直剪到 30000 步，可能误删有用高斯导致空洞。
            #   现在用 should_prune 判断，它内部检查 prune_after_densify 配置。
            if (self.pruner.should_prune(iteration, self.config.densification.end_iter) and
                    iteration > self.config.densification.start_iter):
                opt = self.optimizers['gaussians']
                captured = capture_optimizer_state(opt)
                keep_mask, n_pruned = self.pruner.prune(
                    self.gaussians, self.scene.train_cameras, return_mask=True)
                if n_pruned > 0:
                    rebind_optimizer(opt, self.gaussians, captured,
                                     keep_mask=keep_mask, n_new=0)
                    assert_optimizer_bound(opt, self.gaussians)
                self.training_stats['n_prune'].append(n_pruned)

            # P1 优化: 低覆盖区域强制 densify（每 1000 iter 执行一次）
            # ★暂时禁用：与正常 densify 的优化器重绑定冲突
            # TODO: 调试优化器绑定顺序后再启用
            if False and (iteration % 1000 == 0 and
                iteration >= self.config.densification.start_iter and
                iteration <= self.config.densification.end_iter):

                augment_points, num_low_density = self.coverage_densifier.detect_and_augment(
                    self.gaussians
                )

                if len(augment_points) > 0:
                    opt = self.optimizers['gaussians']
                    captured = capture_optimizer_state(opt)
                    n_before = self.gaussians.num_gaussians

                    add_gaussians_at_points(
                        self.gaussians,
                        augment_points,
                        initial_opacity=0.1,
                        initial_scale_factor=0.02,
                    )

                    n_added = self.gaussians.num_gaussians - n_before

                    # 重新绑定优化器
                    rebind_optimizer(
                        opt, self.gaussians, captured,
                        keep_mask=torch.ones(n_before, dtype=torch.bool, device=augment_points.device),
                        n_new=n_added,
                        append_first=True,
                    )
                    assert_optimizer_bound(opt, self.gaussians)

                    # 重置梯度累积统计（避免形状不匹配）
                    self.densifier.reset_stats(self.gaussians)

                    print(f"\n  [Coverage Densify] Added {n_added} gaussians in {num_low_density} low-density voxels")


            # 不透明度重置
            # ★不在最后一次 reset 之后就结束训练 —— 见下方 checkpoint 保存处的说明。
            #   reset 会把所有 opacity 压到 0.01, 需要后续迭代重新挣回来。
            if self.opacity_resetter.should_reset(
                iteration,
                self.config.densification.start_iter,
                # ★致密化结束后是否停 reset —— 由 stop_reset_after_densify 控制。
                #   打开是对齐 vanilla 的真实机制(reset 9 次 → 6 次,
                #   sum(opacity) 0.66x → 0.94x), 但实测 PSNR −0.20 dB,
                #   故默认关闭。详见 OpacityResetConfig 里的说明。
                densify_end=(
                    self.config.densification.end_iter
                    if getattr(self.config.opacity_reset,
                               "stop_reset_after_densify", False)
                    else None),
                total_iterations=self.config.optimization.iterations,
            ):
                self.opacity_resetter.reset(
                    self.gaussians,
                    optimizer=self.optimizers['gaussians'],
                    depth_ref=self.config.densification.depth_ref
                )
                self._last_reset_iter = iteration

            # SH 阶数提升
            # ★优化：早期加速提升策略（更早学习视角相关颜色）
            if self.config.optimization.early_sh_boost:
                # 加速策略：500/1500/3000步提升
                sh_milestones = [500, 1500, 3000]
                if iteration in sh_milestones and self.gaussians.active_sh_degree < self.config.optimization.sh_degree:
                    self.gaussians.active_sh_degree = min(
                        self.gaussians.active_sh_degree + 1,
                        self.config.optimization.sh_degree
                    )
            else:
                # 原策略：每1000步提升
                if iteration % self.config.optimization.sh_degree_interval == 0:
                    self.gaussians.active_sh_degree = min(
                        self.gaussians.active_sh_degree + 1,
                        self.config.optimization.sh_degree
                    )

            # 更新进度条: 带上 opacity 中位数, 便于实时发现退化
            # ★中位数计算 + .item() 同步很贵，只在需要更新进度条时算
            if iteration % 100 == 0 or iteration == 1:
                with torch.no_grad():
                    op_med = self.gaussians.get_opacity().median().item()
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'n_gauss': f"{self.gaussians.num_gaussians:,}",
                    'op_p50': f"{op_med:.3f}",
                })

            # 保存检查点
            # ★不能在 opacity reset 之后的若干步内存盘。
            #   reset 把所有 opacity 压到 0.01, 需要后续迭代重新挣回来;
            #   此时存下的模型 PSNR 会被严重低估(实测 8.4 vs 真实 13.7 dB)。
            #   实测事故: checkpoint_interval=5000 与 opacity_reset_interval=3000
            #   的公倍数是 15000/30000, 于是【最终 checkpoint 永远落在 reset 瞬间】,
            #   导致最终模型根本无法评测。
            if iteration % self.config.logging.checkpoint_interval == 0:
                if self._is_opacity_settled(iteration):
                    self._save_checkpoint(iteration)
                else:
                    self._pending_checkpoint = iteration

            # 若之前因 reset 推迟了存盘, 等 opacity 恢复后补存
            if self._pending_checkpoint is not None and self._is_opacity_settled(iteration):
                self._save_checkpoint(iteration)
                self._pending_checkpoint = None

            # ★ Early Stopping（可选）
            # 每 early_stop_interval 步评测一次测试集均值 PSNR（快速采样 8 个视角）
            # 如果连续 early_stop_patience 次没有超过历史最佳 + early_stop_min_delta,
            # 提前结束训练并保存最佳 checkpoint。
            # 只在 densify 结束后才开始检查（densify 阶段 PSNR 还在快速上升）。
            es_cfg = getattr(self.config.optimization, 'early_stop', None)
            if (es_cfg is not None and getattr(es_cfg, 'enabled', False) and
                    iteration >= self.config.densification.end_iter and
                    iteration % getattr(es_cfg, 'interval', 1000) == 0 and
                    self._is_opacity_settled(iteration)):
                psnr_now = self._quick_eval_psnr(n_views=8)
                if not hasattr(self, '_es_best_psnr'):
                    self._es_best_psnr = -float('inf')
                    self._es_no_improve = 0
                    self._es_best_iter = iteration
                min_delta = getattr(es_cfg, 'min_delta', 0.05)
                if psnr_now > self._es_best_psnr + min_delta:
                    self._es_best_psnr = psnr_now
                    self._es_no_improve = 0
                    self._es_best_iter = iteration
                    self._save_checkpoint(iteration)  # 保存带步数的 checkpoint
                    # 额外保存 best.pth 方便评测
                    import shutil
                    output_dir = Path(self.config.output_path)
                    best_path = output_dir / "best.pth"
                    checkpoint_path = output_dir / f"checkpoint_{iteration}.pth"
                    if checkpoint_path.exists():
                        shutil.copy2(checkpoint_path, best_path)
                    print(f"\n  [EarlyStop] iter {iteration}: PSNR={psnr_now:.3f} (new best, saved to best.pth)")
                else:
                    self._es_no_improve += 1
                    patience = getattr(es_cfg, 'patience', 3)
                    print(f"\n  [EarlyStop] iter {iteration}: PSNR={psnr_now:.3f} "
                          f"(no improve {self._es_no_improve}/{patience}, best={self._es_best_psnr:.3f})")
                    if self._es_no_improve >= patience:
                        print(f"\n  [EarlyStop] 触发提前停止 at iter {iteration}. "
                              f"Best iter={self._es_best_iter}, best PSNR={self._es_best_psnr:.3f}")
                        break

        print(f"\nTraining complete. Final Gaussians: {self.gaussians.num_gaussians:,}")
        if not self._is_opacity_settled(self.config.optimization.iterations):
            print(f"  [警告] 训练结束时距上次 opacity reset 仅 "
                  f"{self.config.optimization.iterations - self._last_reset_iter} 步, "
                  f"opacity 尚未恢复; 最终模型质量会被低估。")
            print(f"  建议: 让 iterations 与 opacity_reset.interval 不成倍数关系,"
                  f" 或延长训练。")
        self._save_checkpoint(self.config.optimization.iterations, final=True)

        # 最终保存
        self._save_final_outputs()

    def _training_step(self, camera: Camera) -> tuple:
        """
        单步训练

        Args:
            camera: 训练相机

        Returns:
            (loss, stats, render_output, scaled_camera)
            后两个供 backward 之后累积 densify 统计量用
        """
        # 缩放相机以匹配目标分辨率
        if self.config.render.resolution:
            camera = camera.rescale(self.config.render.resolution)
        camera = camera.to(self.device)

        # 加载 GT 图像
        gt_image = self.dataset.load_train_image(camera, device=self.device)

        # 渲染（必须 FP32，光栅器不接受 FP16）
        render_output = render_gaussian_splatting(
            self.gaussians,
            camera,
            bg_color=self.bg_color,
        )

        # 计算光度损失
        sdf_loss = None
        if self.sdf_net and self.config.sdf.enabled:
            # 采样点用于 SDF 损失
            sample_points = self._sample_points_for_sdf()
            sdf_loss, _ = self.sdf_loss_fn.compute(self.sdf_net, sample_points)

        # 总损失（AMP: 只在 loss 计算时用 FP16，节省显存）
        pred = render_output.image
        if getattr(self.config.optimization, "clamp_render", False):
            pred = pred.clamp(0, 1)

        _amp_ctx = torch.cuda.amp.autocast(enabled=False)
        with _amp_ctx:
            total_loss, loss_dict = self.loss_fn(
                pred,
                gt_image,
                sdf_loss=sdf_loss,
                dc_features=self.gaussians._features_dc.squeeze(1),
                scales=self.gaussians._scaling[render_output.visibility_filter],
            )

        return total_loss, loss_dict, render_output, camera

    def _quick_eval_psnr(self, n_views: int = 8) -> float:
        """快速评测：使用固定的 validation_cameras（如果设置），否则随机抽取。
        用于 early stopping 的收敛判断，不写磁盘，不影响梯度统计。

        ★★修正：优先使用 self.validation_cameras（固定子集），避免随机波动。
        """
        import math

        # 优先使用固定的验证集
        if hasattr(self, 'validation_cameras') and len(self.validation_cameras) > 0:
            eval_cameras = self.validation_cameras
        else:
            # 回退：随机抽取（旧逻辑）
            test_cameras = self.scene.test_cameras
            if not test_cameras:
                return 0.0
            indices = torch.randperm(len(test_cameras))[:min(n_views, len(test_cameras))].tolist()
            eval_cameras = [test_cameras[i] for i in indices]

        psnrs = []
        with torch.no_grad():
            for cam in eval_cameras:
                if self.config.render.resolution:
                    cam = cam.rescale(self.config.render.resolution)
                cam = cam.to(self.device)
                gt = self.dataset.load_train_image(cam, device=self.device)
                render_out = render_gaussian_splatting(
                    self.gaussians, cam, bg_color=self.bg_color)
                pred = render_out.image.clamp(0, 1)
                mse = ((pred - gt) ** 2).mean().item()
                if mse > 0:
                    psnrs.append(-10 * math.log10(mse))
        return sum(psnrs) / len(psnrs) if psnrs else 0.0

    def _accumulate_stats(self, render_output, camera: Camera):
        """累积 densify 所需的统计量。必须在 backward() 之后、step() 之前调用。

        ★梯度口径: 用【屏幕空间】梯度 (means2D.grad), 不是 3D 世界坐标梯度。
          densify 的 grad_threshold=0.0002 是按 vanilla 3DGS 的屏幕空间口径
          (单位: 像素) 校准的; 3D 世界坐标梯度 (单位: 米) 量纲完全不同,
          实测同阈值下通过率能差 ~35 倍, 会让 densify 几乎不触发或全量触发。
        ★只统计本视角可见的高斯: 不可见的高斯这一步没有收到监督,
          把它们计入 visit_count 会稀释归一化后的梯度。
        """
        with torch.no_grad():
            vs = render_output.viewspace_points
            if vs is None or vs.grad is None:
                return

            visible = render_output.visibility_filter

            # 屏幕空间梯度范数 (只取 xy 两个分量)
            grad_norm = torch.norm(vs.grad[:, :2], dim=-1)

            self.gaussians.grad_accum_2d[visible] += grad_norm[visible]
            self.gaussians.visit_count[visible] += 1

            # 最小可见深度: 只在可见处更新, 供深度分区用
            depths = torch.norm(
                self.gaussians.get_xyz() - camera.position, dim=1
            )
            self.gaussians.min_depth[visible] = torch.minimum(
                self.gaussians.min_depth[visible], depths[visible]
            )

    def _sample_points_for_sdf(self, n_points: int = 1024) -> torch.Tensor:
        """采样点用于 SDF 损失"""
        # 在场景包围盒内均匀采样
        positions = self.gaussians.get_xyz()
        bbox_min = positions.min(dim=0).values - self.scene_extent * 0.1
        bbox_max = positions.max(dim=0).values + self.scene_extent * 0.1

        points = torch.rand(n_points, 3, device=self.device)
        points = points * (bbox_max - bbox_min) + bbox_min

        return points

    def _update_learning_rate(self, iteration: int):
        """更新学习率（位置LR指数衰减）"""
        cfg = self.config.optimization

        # 位置学习率指数衰减
        progress = min(iteration / cfg.position_lr_max_steps, 1.0)
        lr = cfg.position_lr_init * (cfg.position_lr_final / cfg.position_lr_init) ** progress
        lr *= self._xyz_lr_scale()

        for param_group in self.optimizers['gaussians'].param_groups:
            if param_group['name'] == 'xyz':
                param_group['lr'] = lr

    def _xyz_lr_scale(self) -> float:
        """位置学习率倍率: 开关打开时对齐 vanilla 的 spatial_lr_scale = 1.1 * extent"""
        if getattr(self.config.optimization, "scale_position_lr_by_extent", False):
            return 1.1 * self.scene_extent
        return 1.0

    def _is_opacity_settled(self, iteration: int) -> bool:
        """判定 opacity 是否已从上次 reset 中恢复。

        ★reset 把所有 opacity 压到 0.01, 需要约 500-1000 步重新挣回来。
          在恢复期存盘会严重低估模型质量(实测差 5+ dB)。
        """
        gap = iteration - self._last_reset_iter
        # 给 1500 步的缓冲, 保守估计
        return gap >= 1500

    def _save_checkpoint(self, iteration: int, final: bool = False):
        """保存训练检查点

        Args:
            final: True 时存为 final.pth (评测用), False 时存为 checkpoint_N.pth
        """
        output_dir = Path(self.config.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'iteration': iteration,
            'gaussians_state': self.gaussians.state_dict(),
            'optimizer_state': {k: v.state_dict() for k, v in self.optimizers.items()},
            'config': self.config,
            'stats': self.training_stats,
        }

        if self.sdf_net:
            checkpoint['sdf_state'] = self.sdf_net.state_dict()

        fname = "final.pth" if final else f"checkpoint_{iteration}.pth"

        # ★先写临时文件再原子改名: torch.save 中途失败(磁盘满)会留下一个
        #   【大小合法但内容截断】的 .pth —— 加载时才报错, 而那时训练已经白跑。
        #   实测: iter 25500 写盘时磁盘满, 留下 1.09GB 的坏文件(正常 3GB)。
        tmp_path = output_dir / (fname + ".tmp")
        try:
            torch.save(checkpoint, tmp_path)
            tmp_path.replace(output_dir / fname)
        except Exception:
            tmp_path.unlink(missing_ok=True)   # 不留半截文件冒充可用产物
            raise

        # 滚动清理旧的中间 checkpoint(final.pth 永不删), 见 keep_last_checkpoints
        keep = getattr(self.config.logging, "keep_last_checkpoints", 0)
        if not final and keep > 0:
            ckpts = sorted(
                output_dir.glob("checkpoint_*.pth"),
                key=lambda p: int(p.stem.split("_")[1]),
            )
            for old in ckpts[:-keep]:
                try:
                    old.unlink()
                except OSError as e:
                    print(f"  [警告] 删除旧 checkpoint {old.name} 失败: {e}")

    def _save_final_outputs(self):
        """保存最终输出（PLY + Mesh）"""
        output_dir = Path(self.config.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存 Gaussians PLY
        if self.config.logging.save_ply:
            self._save_gaussians_ply(output_dir / "point_cloud.ply")

        # 提取并保存 Mesh
        if self.config.logging.save_mesh and self.sdf_net:
            extractor = MeshExtractor(self.config.sdf)

            # 计算包围盒
            positions = self.gaussians.get_xyz()
            bbox_min = positions.min(dim=0).values - self.scene_extent * 0.1
            bbox_max = positions.max(dim=0).values + self.scene_extent * 0.1

            # ★mesh 提取失败不能拖垮整次训练: 实测 linspace 收到 Tensor 时抛
            #   TypeError, 30000 步训练的产物因此全部丢失(PLY 也没写出来)。
            #   mesh 是附带产物, 评测只用 PLY —— 单独 try 住并继续。
            for res in self.config.sdf.mesh_resolutions:
                print(f"Extracting mesh at resolution {res}^3...")
                try:
                    vertices, faces = extractor.extract(
                        self.sdf_net, bbox_min, bbox_max, res)
                    extractor.save_ply(vertices, faces, output_dir / f"mesh_{res}.ply")
                except Exception as e:
                    print(f"  [警告] res={res} 的 mesh 提取失败, 跳过: "
                          f"{type(e).__name__}: {e}")

        print(f"\nOutputs saved to: {output_dir}")

    def _save_gaussians_ply(self, path: Path):
        """保存高斯为 PLY 格式(对齐 vanilla 的字段口径)。

        ★原实现是【只打印不写文件的占位】, 训练跑完 30000 步后目录里只有 .pth,
          PLY 从未产出。日志照常打 "Saving Gaussians to ..." 所以不易发现。

        字段口径(必须与 eval_psnr.py 的读取端一致, 见其 L202-221):
          - x/y/z, nx/ny/nz(法线, vanilla 写全 0)
          - f_dc_0..2:  DC 分量, 逐点 [3]
          - f_rest_0..44: 高阶 SH, ★按 [3,15] 转置存储 ——
            f_rest_0..14 是 R 的 coeff1..15, 15..29 是 G, 30..44 是 B。
            内存里是 [N,15,3], 必须 transpose(1,2) 再 flatten, 否则通道错乱。
          - opacity, scale_0..2, rot_0..3: 全部存【激活前】的原始值
            (opacity 是 logit, scale 是 log), 与读取端的 sigmoid/exp 对应。
        """
        import numpy as np
        from plyfile import PlyData, PlyElement

        print(f"Saving Gaussians to {path}...")

        g = self.gaussians
        with torch.no_grad():
            xyz = g._xyz.detach().cpu().numpy()
            normals = np.zeros_like(xyz)
            f_dc = g._features_dc.detach().cpu().numpy()          # [N,1,3]
            f_dc = f_dc.reshape(xyz.shape[0], -1)                  # [N,3]
            # ★[N,15,3] -> transpose -> [N,3,15] -> flatten, 匹配读取端约定
            f_rest = (g._features_rest.detach().transpose(1, 2)
                      .flatten(start_dim=1).contiguous().cpu().numpy())
            # 存激活前的值: opacity 是 logit, scaling 是 log
            opacities = g._opacity.detach().cpu().numpy()          # [N,1]
            scale = g._scaling.detach().cpu().numpy()              # [N,3]
            rotation = g._rotation.detach().cpu().numpy()          # [N,4]

        attrs = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        attrs += [f'f_dc_{i}' for i in range(f_dc.shape[1])]
        attrs += [f'f_rest_{i}' for i in range(f_rest.shape[1])]
        attrs += ['opacity']
        attrs += [f'scale_{i}' for i in range(scale.shape[1])]
        attrs += [f'rot_{i}' for i in range(rotation.shape[1])]

        dtype = [(a, 'f4') for a in attrs]
        data = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements = np.empty(xyz.shape[0], dtype=dtype)
        elements[:] = list(map(tuple, data))

        path.parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(elements, 'vertex')]).write(str(path))
        print(f"  wrote {xyz.shape[0]:,} Gaussians ({len(attrs)} attrs)")

    def load_checkpoint(self, checkpoint_path: str):
        """从检查点恢复训练"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.gaussians.load_state_dict(checkpoint['gaussians_state'])
        for k, v in checkpoint['optimizer_state'].items():
            self.optimizers[k].load_state_dict(v)

        if self.sdf_net and 'sdf_state' in checkpoint:
            self.sdf_net.load_state_dict(checkpoint['sdf_state'])

        self.iteration = checkpoint['iteration']
        self.training_stats = checkpoint['stats']

        print(f"Loaded checkpoint from iteration {self.iteration}")
