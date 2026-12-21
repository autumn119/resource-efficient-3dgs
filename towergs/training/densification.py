"""
TowerGS 致密化模块
实现论文 §3.2 的 quota-based densification
"""
import torch
import torch.nn as nn
from typing import List, Tuple
import numpy as np

from dataclasses import dataclass

from ..core.gaussian import GaussianModel, Camera
from ..config.config import DensificationConfig


@dataclass
class DensifyResult:
    """densify 的结果。

    ★为什么需要结构化返回: split 现在会【删除父高斯】(对齐 vanilla),
      所以 densify 是"先追加子代、再删父代"的复合操作。优化器重绑定
      必须知道这两步的确切形状变化, 否则 Adam 动量会错位。
    """
    n_split: int
    n_clone: int
    # 针对 densify 【之前】那批高斯的保留掩码 (被 split 的父代为 False)
    parent_keep_mask: 'torch.Tensor'
    # 本次追加的子代数量 (split 的 2N + clone 的 M)
    n_children: int


class QuotaDensifier:
    """
    配额式致密化器

    核心思想：
    1. 按深度分区（远场/近场）
    2. 各区独立梯度排序
    3. 远场保证最低配额 β·m
    """

    def __init__(self, config: DensificationConfig, scene_extent: float):
        self.config = config
        self.scene_extent = scene_extent

    def should_densify(self, iteration: int) -> bool:
        """判断当前迭代是否应该执行致密化"""
        return (
            self.config.start_iter <= iteration <= self.config.end_iter
            and iteration % self.config.interval == 0
        )

    def densify(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
        extra_augment_points: torch.Tensor = None,
    ) -> Tuple[int, int]:
        """
        执行致密化

        Args:
            gaussians: 高斯模型
            cameras: 相机列表
            extra_augment_points: 额外的增强点（来自coverage densifier等）[N, 3]

        Returns:
            (n_split, n_clone): split和clone的数量
        """
        # 1. 筛选候选（平均梯度超过阈值）
        # ★★必须用【平均】梯度 grad_accum / visit_count, 不能用累加值。
        #   vanilla: grads = self.xyz_gradient_accum / self.denom
        #   (denom 即该高斯被累积的次数)
        #
        #   用累加值的后果(实测, 增冲场景累积 100 步):
        #     累加值口径通过率 66.87%  (阈值落在第 33 百分位)
        #     平均值口径通过率  0.77%  (符合 vanilla 的 p90-p99 语义)
        #   相差 87 倍。累加值随步数线性增长, 步数越多通过的越多,
        #   与"该不该加密"无关 => 阈值完全失去选择性。
        #
        #   由此导致的连锁现象(都已实测):
        #     - 每轮新增 66.87%, 指数增长, iter 1400-2000 就撞 max_gaussians
        #     - 提高上限 3M->5M 只是撞在更高位置(指数下翻倍只延后 1 轮),
        #       且多出的 200 万高斯是盲目生成的, PSNR 反降 19.30->18.78
        #
        #   visit_count 这个 buffer 一直在 _accumulate_stats 里维护,
        #   但 densify 从未使用 —— 那本身就是漏接线的线索。
        avg_grad = gaussians.grad_accum_2d / gaussians.visit_count.clamp(min=1)

        # 自适应梯度阈值：根据梯度分布动态调整
        if self.config.adaptive_grad_threshold:
            grad_threshold = torch.quantile(
                avg_grad,
                self.config.adaptive_grad_percentile
            ).clamp(
                self.config.adaptive_grad_min,
                self.config.adaptive_grad_max
            ).item()
        else:
            grad_threshold = self.config.grad_threshold

        grad_mask = avg_grad > grad_threshold
        candidates_idx = torch.where(grad_mask)[0]

        if len(candidates_idx) == 0:
            # ★早退也必须返回 DensifyResult —— 之前这里返回 (0, 0) 元组,
            #   调用方按 res.n_split 访问会 AttributeError。
            #   parent_keep_mask 全 True 表示没有父高斯被删。
            return DensifyResult(
                n_split=0,
                n_clone=0,
                parent_keep_mask=torch.ones(
                    gaussians.num_gaussians, dtype=torch.bool,
                    device=gaussians.get_xyz().device),
                n_children=0,
            )

        # 2. 计算每个候选的最小深度（已在训练中维护）
        min_depths = gaussians.min_depth[candidates_idx]

        # 3. 深度分区
        far_mask = min_depths >= self.config.depth_ref
        far_idx = candidates_idx[far_mask]
        near_idx = candidates_idx[~far_mask]

        # 4. 配额分配
        # ★cap_per_iter=0 表示【不限】(对齐 vanilla: 过了梯度门槛的全部处理),
        #   总量由 max_gaussians 兜底。注意不能让 0 走下面的 topk 分支 ——
        #   那会算出 m_far=m_near=0, 切片 [:0] 取空, densify 完全不工作。
        cap = self.config.cap_per_iter
        max_g = getattr(self.config, "max_gaussians", 0)

        # 先按 max_gaussians 算出本轮还能新增多少(split 净增 N, clone 净增 N,
        # 所以净增上限就是剩余空间)
        room = (max_g - gaussians.num_gaussians) if max_g > 0 else None
        if room is not None and room <= 0:
            return DensifyResult(
                n_split=0, n_clone=0,
                parent_keep_mask=torch.ones(
                    gaussians.num_gaussians, dtype=torch.bool,
                    device=gaussians.get_xyz().device),
                n_children=0,
            )

        if cap <= 0:
            # 不限: 全部候选入选, 仅受 room 约束
            m_total = len(candidates_idx) if room is None else min(
                len(candidates_idx), room)
        else:
            m_total = cap if room is None else min(cap, room)

        m_far = min(int(self.config.beta * m_total), len(far_idx))
        m_near = m_total - m_far

        # 5. 各区独立梯度排序
        # ★排序也必须用【平均】梯度 avg_grad, 与上面筛选同口径。
        #   若这里仍用累加值, 会优先选中"被访问次数多"的高斯而非
        #   "单次误差大"的高斯 —— 筛选和排序两个口径不一致。
        far_grads = avg_grad[far_idx]
        near_grads = avg_grad[near_idx]

        far_sorted = far_idx[torch.argsort(far_grads, descending=True)[:m_far]]
        near_sorted = near_idx[torch.argsort(near_grads, descending=True)[:m_near]]

        selected = torch.cat([far_sorted, near_sorted])

        # 6. 决定 split 还是 clone
        scales = gaussians.get_scaling()[selected]
        max_scale = scales.max(dim=1).values

        split_mask = max_scale > self.config.split_screen_size * self.scene_extent
        split_idx = selected[split_mask]
        clone_idx = selected[~split_mask]

        n_before = gaussians.num_gaussians

        # 7. 执行 split
        n_split = 0
        if len(split_idx) > 0:
            new_xyz, new_scaling, new_rotation, new_opacity, new_features = \
                self._split_gaussians(gaussians, split_idx)
            gaussians.add_gaussians(new_xyz, new_scaling, new_rotation, new_opacity, new_features)
            n_split = len(split_idx)

        # 8. 执行 clone
        n_clone = 0
        if len(clone_idx) > 0:
            new_xyz, new_scaling, new_rotation, new_opacity, new_features = \
                self._clone_gaussians(gaussians, clone_idx)
            gaussians.add_gaussians(new_xyz, new_scaling, new_rotation, new_opacity, new_features)
            n_clone = len(clone_idx)

        n_children = gaussians.num_gaussians - n_before

        # 9. ★★删除被 split 的父高斯 —— 对齐 vanilla。
        #   vanilla densify_and_split 末尾:
        #     prune_filter = cat(selected_pts_mask, zeros(N*count))
        #     self.prune_points(prune_filter)
        #   即"父高斯被两个子高斯【替换】", 而非保留。
        #
        #   ★漏掉这一步的后果(实测): 每次 split 变成"1 变 3", 父高斯原样保留
        #     并在后续轮次被反复 split。累积下来 scale 在各轴上被拉成极端比例:
        #     81.6% 的高斯退化成针状(max/min 中位 108, 最大 638 万),
        #     渲染呈放射状针刺纹理, SSIM 仅 0.18 而 PSNR 13(色调对、结构全无)。
        #     初始化时各轴比值恒为 1.00, 所以完全是这个 bug 拉出来的。
        #
        #   注意 clone 的父高斯【必须保留】—— clone 语义是"复制", 靠两个重合
        #   高斯收到不同梯度自行分开; split 语义是"细分替换"。
        parent_keep = torch.ones(n_before, dtype=torch.bool, device=gaussians.get_xyz().device)
        if len(split_idx) > 0:
            parent_keep[split_idx] = False
            full_keep = torch.ones(gaussians.num_gaussians, dtype=torch.bool,
                                   device=parent_keep.device)
            full_keep[:n_before] = parent_keep
            gaussians.prune_gaussians(full_keep)

        # 追加额外的增强点（来自coverage densifier等）
        n_children += self._append_extra_points(gaussians, extra_augment_points)

        return DensifyResult(
            n_split=n_split,
            n_clone=n_clone,
            parent_keep_mask=parent_keep,
            n_children=n_children,
        )

    def _append_extra_points(self, gaussians: GaussianModel,
                             points: torch.Tensor = None) -> int:
        """在尾部追加 coverage 补点, 返回追加数量。

        ★必须在 split 父代 prune 之后调用: rebind_optimizer(append_first=True)
          按"前 N_old 段收缩 + 尾部 n_children 新增"迁移动量, 补点放在最尾部
          才与这个顺序一致。
        """
        if points is None or len(points) == 0:
            return 0
        n = len(points)
        device = points.device
        # 小尺度各向同性球, 不透明度 0.1 (与 COLMAP 初始化一致), 灰色 SH
        scaling = torch.full((n, 3), float(np.log(self.scene_extent * 0.001)),
                             device=device)
        rotation = torch.zeros((n, 4), device=device)
        rotation[:, 0] = 1.0
        opacity = torch.full((n, 1), float(torch.logit(torch.tensor(0.1))),
                             device=device)
        features = torch.zeros(
            (n, gaussians.get_all_features().shape[1], 3), device=device)
        gaussians.add_gaussians(points, scaling, rotation, opacity, features)
        print(f"  [Densifier] Added {n} coverage augment points")
        return n

    def _split_gaussians(
        self, gaussians: GaussianModel, indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Split 操作（论文 §3.2 的几何修正）

        关键：在高斯的局部坐标系采样偏移，避免偏离表面
        """
        N = len(indices)
        device = gaussians.get_xyz().device

        parent_xyz = gaussians.get_xyz()[indices]
        parent_scaling = gaussians._scaling[indices]  # log空间
        parent_rotation = gaussians.get_rotation()[indices]
        parent_opacity = gaussians._opacity[indices]  # logit空间
        parent_features = torch.cat([
            gaussians._features_dc[indices],
            gaussians._features_rest[indices]
        ], dim=1)

        # ★★★属性错位 bug(已修): 原实现的 new_xyz 由双层循环产出, 顺序是
        #   【父优先】[父0子a, 父0子b, 父1子a, 父1子b, ...];
        #   而下面的属性用 parent_*.repeat(2, 1), 语义是【整块重复】
        #   [父0, 父1, ..., 父N-1, 父0, 父1, ..., 父N-1]。
        #   两者顺序不匹配 => 除首尾外, 每个子高斯拿到的 scale/rotation/
        #   opacity/SH 都来自【另一个父高斯】。
        #
        #   ★这是【静默】bug: 数量都是 2*len(indices), 不报错也不崩,
        #     只是属性配错。实测后果(增冲, 视锥内 p50, 我方 vs vanilla):
        #       scale  0.0381 vs 0.0191  = 2.0x  (四个视角一致 2.0~2.6x)
        #       op     0.090  vs 0.258
        #       sum(opacity) 仅 vanilla 的 0.69~0.76x => 覆盖不满, 黑背景
        #       透出来, 全场 render μ < gt μ (偏暗)
        #     近场小高斯的位置配上远场大高斯的 scale, 就得到一批过大的高斯。
        #
        #   修法: 属性改用 repeat_interleave(2, dim=0) 与父优先顺序对齐,
        #   同时把逐父的 Python 双层循环改成向量化(400 万高斯时循环极慢),
        #   向量化后的产出顺序天然就是 repeat_interleave 的顺序。
        n_child = 2
        scale_lin = torch.exp(parent_scaling)                    # [N,3]

        # 父优先展开: [父0,父0,父1,父1,...]
        p_xyz = parent_xyz.repeat_interleave(n_child, dim=0)      # [2N,3]
        p_scale = scale_lin.repeat_interleave(n_child, dim=0)     # [2N,3]
        p_rot = parent_rotation.repeat_interleave(n_child, dim=0)  # [2N,4]

        # 在各自父高斯的局部坐标系采样 N(0, scale), 再旋到世界系
        # ★用父高斯自己的 rotation, 才能保证偏移沿其主轴而非法线方向
        offset_local = torch.randn_like(p_scale) * p_scale        # [2N,3]
        R = self._quaternion_to_matrix_batch(p_rot)               # [2N,3,3]
        offset_world = torch.bmm(R, offset_local.unsqueeze(-1)).squeeze(-1)
        new_xyz = p_xyz + offset_world

        # 属性继承的展开方式 —— 由 correct_split_attrs 控制(见 config 里的说明)。
        # ★正常路径(True)必须与 new_xyz 同为【父优先】顺序, 即 repeat_interleave。
        #   False 仅用于单变量隔离, 复现原来的 repeat 错位。
        if getattr(self.config, "correct_split_attrs", True):
            expand = lambda t: t.repeat_interleave(n_child, dim=0)
        else:
            # ★★故意复现错位: repeat 是【整块重复】, 与父优先的 new_xyz 不匹配
            expand = lambda t: t.repeat(*([n_child] + [1] * (t.dim() - 1)))

        # 子高斯的scale缩小 1.6 倍（对齐 vanilla 的 0.8*N, N=2）
        new_scaling = expand(parent_scaling) - torch.log(
            torch.tensor(1.6, device=device))
        new_rotation = expand(parent_rotation)
        new_opacity = expand(parent_opacity)
        new_features = expand(parent_features)

        return new_xyz, new_scaling, new_rotation, new_opacity, new_features

    def _clone_gaussians(
        self, gaussians: GaussianModel, indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Clone 操作（位置不变，让优化自然分离）
        """
        new_xyz = gaussians.get_xyz()[indices].clone()
        new_scaling = gaussians._scaling[indices].clone()
        new_rotation = gaussians._rotation[indices].clone()
        new_opacity = gaussians._opacity[indices].clone()
        new_features = torch.cat([
            gaussians._features_dc[indices],
            gaussians._features_rest[indices]
        ], dim=1).clone()

        return new_xyz, new_scaling, new_rotation, new_opacity, new_features

    @staticmethod
    def _quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
        """四元数转旋转矩阵 [4] -> [3,3]"""
        w, x, y, z = q[0], q[1], q[2], q[3]
        return torch.tensor([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
            [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
            [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
        ], device=q.device)

    @staticmethod
    def _quaternion_to_matrix_batch(q: torch.Tensor) -> torch.Tensor:
        """四元数转旋转矩阵(批量) [N,4] -> [N,3,3]

        ★与上面的单个版本数学一致(同一组公式), 但:
          1) 不用 torch.tensor([...]) 构造 —— 那会逐元素同步到 CPU 再传回,
             400 万高斯时逐个调用极慢
          2) 与 vanilla 的 build_rotation 同约定: q = (w, x, y, z),
             且【先归一化】(优化过程中四元数不保持单位长度, 不归一化会
             把缩放混进旋转矩阵, 等价于额外放大 scale)
        """
        q = torch.nn.functional.normalize(q, dim=-1)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = torch.empty(q.shape[0], 3, 3, device=q.device, dtype=q.dtype)
        R[:, 0, 0] = 1 - 2 * (y * y + z * z)
        R[:, 0, 1] = 2 * (x * y - w * z)
        R[:, 0, 2] = 2 * (x * z + w * y)
        R[:, 1, 0] = 2 * (x * y + w * z)
        R[:, 1, 1] = 1 - 2 * (x * x + z * z)
        R[:, 1, 2] = 2 * (y * z - w * x)
        R[:, 2, 0] = 2 * (x * z - w * y)
        R[:, 2, 1] = 2 * (y * z + w * x)
        R[:, 2, 2] = 1 - 2 * (x * x + y * y)
        return R

    def reset_stats(self, gaussians: GaussianModel):
        """重置梯度累加器（每次densify后调用）

        ★visit_count 必须与 grad_accum_2d 一起清零 —— 它们是同一个
          平均值的分子与分母(densify 判据 = grad_accum_2d / visit_count,
          对齐 vanilla 的 xyz_gradient_accum / denom)。
          只清分子会让平均值被系统性地越拉越小(分母跨周期累积),
          densify 随训练推进越来越难触发。
          vanilla 的 densification_postfix 里 denom 也是一起归零的。

        ★min_depth 保留: 它是深度分区用的全局统计, 与梯度平均无关。
        """
        gaussians.grad_accum_2d.zero_()
        gaussians.visit_count.zero_()


class GradientAccumulator:
    """
    梯度累加器

    在每次渲染后累积屏幕空间位置梯度，用于致密化判断
    """

    @staticmethod
    def accumulate_gradients(
        gaussians: GaussianModel,
        xyz_screen_grad: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        """
        累积屏幕空间梯度

        Args:
            xyz_screen_grad: [N, 2] 屏幕空间位置梯度 (du/dx, dv/dx)
            valid_mask: [N] 此相机可见的高斯
        """
        grad_norm = torch.norm(xyz_screen_grad, dim=1)
        gaussians.grad_accum_2d[valid_mask] += grad_norm[valid_mask]
        gaussians.visit_count[valid_mask] += 1


class VanillaDensifier(QuotaDensifier):
    """
    vanilla 3DGS 风格的简单 densifier (继承 QuotaDensifier 复用 split/clone 实现)

    不分远近场配额，过梯度阈值就全部处理，只受 max_gaussians 总量限制。
    对齐 gaussian-splatting/scene/gaussian_model.py:densify_and_clone/split

    ★zc_vanilla(第十三轮): 取消 QuotaDensifier 的 beta 机制。
      beta 机制人为限制远场配额，导致：
        (1) 远场配额用不满时浪费(zc_beta: 3.4M vs 基准 4.0M)
        (2) 总高斯数被压低，覆盖不足
      vanilla 没有这个机制，过阈值就全处理，总数能达到 4M。
    """

    def __init__(self, config: DensificationConfig, scene_extent: float):
        super().__init__(config, scene_extent)

    def should_densify(self, iteration: int) -> bool:
        """判断当前迭代是否应该执行致密化"""
        return (
            self.config.start_iter <= iteration <= self.config.end_iter
            and iteration % self.config.interval == 0
        )

    def densify(
        self,
        gaussians: GaussianModel,
        cameras: List[Camera],
        extra_augment_points: torch.Tensor = None,
    ) -> DensifyResult:
        """
        执行致密化 (vanilla 风格: 不分配额, 过阈值就全处理)

        Args:
            extra_augment_points: coverage 补点 [M, 3], 追加在尾部

        Returns:
            DensifyResult
        """
        # 1. 筛选候选 (平均梯度超过阈值)
        visit = gaussians.visit_count.clamp(min=1)
        avg_grad = gaussians.grad_accum_2d / visit

        candidates_mask = avg_grad.squeeze() >= self.config.grad_threshold
        candidates_idx = torch.where(candidates_mask)[0]

        if len(candidates_idx) == 0:
            n_extra = self._append_extra_points(gaussians, extra_augment_points)
            return DensifyResult(
                n_split=0,
                n_clone=0,
                parent_keep_mask=torch.ones(
                    gaussians.num_gaussians - n_extra, dtype=torch.bool,
                    device=gaussians.get_xyz().device),
                n_children=n_extra,
            )

        # 2. 检查是否会超过 max_gaussians 上限
        max_g = getattr(self.config, "max_gaussians", 0)
        room = (max_g - gaussians.num_gaussians) if max_g > 0 else None

        if room is not None and room <= 0:
            return DensifyResult(
                n_split=0, n_clone=0,
                parent_keep_mask=torch.ones(
                    gaussians.num_gaussians, dtype=torch.bool,
                    device=gaussians.get_xyz().device),
                n_children=0,
            )

        # 3. 如果有 room 限制, 按梯度排序取 topk
        if room is not None and len(candidates_idx) > room:
            grads = avg_grad[candidates_idx]
            sorted_idx = torch.argsort(grads.squeeze(), descending=True)[:room]
            selected = candidates_idx[sorted_idx]
        else:
            selected = candidates_idx

        # 4. 决定 split 还是 clone
        scales = gaussians.get_scaling()[selected]
        max_scale = scales.max(dim=1).values

        split_mask = max_scale > self.config.split_screen_size * self.scene_extent
        split_idx = selected[split_mask]
        clone_idx = selected[~split_mask]

        n_before = gaussians.num_gaussians

        # 5. 执行 split (复用父类实现)
        n_split = 0
        if len(split_idx) > 0:
            new_xyz, new_scaling, new_rotation, new_opacity, new_features = \
                self._split_gaussians(gaussians, split_idx)
            gaussians.add_gaussians(new_xyz, new_scaling, new_rotation, new_opacity, new_features)
            n_split = len(split_idx)

        # 6. 执行 clone (复用父类实现)
        n_clone = 0
        if len(clone_idx) > 0:
            new_xyz, new_scaling, new_rotation, new_opacity, new_features = \
                self._clone_gaussians(gaussians, clone_idx)
            gaussians.add_gaussians(new_xyz, new_scaling, new_rotation, new_opacity, new_features)
            n_clone = len(clone_idx)

        # 7. 删除被 split 的父高斯 (对齐 vanilla 和 QuotaDensifier)
        parent_keep = torch.ones(n_before, dtype=torch.bool, device=selected.device)
        if n_split > 0:
            parent_keep[split_idx] = False
            full_keep = torch.ones(gaussians.num_gaussians, dtype=torch.bool,
                                   device=parent_keep.device)
            full_keep[:n_before] = parent_keep
            gaussians.prune_gaussians(full_keep)

        n_children = n_split * 2 + n_clone
        n_children += self._append_extra_points(gaussians, extra_augment_points)

        return DensifyResult(
            n_split=n_split,
            n_clone=n_clone,
            parent_keep_mask=parent_keep,
            n_children=n_children,
        )

    def reset_stats(self, gaussians: GaussianModel):
        """重置梯度累积统计"""
        gaussians.grad_accum_2d.zero_()
        gaussians.visit_count.zero_()

    @staticmethod
    def accumulate_gradients(
        gaussians: GaussianModel,
        xyz_screen_grad: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        """累积屏幕空间梯度 (与 QuotaDensifier 相同)"""
        grad_norm = torch.norm(xyz_screen_grad, dim=1)
        gaussians.grad_accum_2d[valid_mask] += grad_norm[valid_mask]
        gaussians.visit_count[valid_mask] += 1
