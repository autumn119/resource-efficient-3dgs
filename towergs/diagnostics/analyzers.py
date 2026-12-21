"""
TowerGS 诊断工具
用于分析训练问题：梯度通过率、深度分布、densification 行为等
"""
import torch
import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
from pathlib import Path

from ..core.gaussian import GaussianModel, Camera
from ..config.config import TowerGSConfig


class GradientThresholdAnalyzer:
    """
    梯度阈值诊断器

    用于回答论文 §5 假设 9：梯度阈值是否失效？
    测量有多少高斯通过 τ_g，对比 TowerGS 和 3DGS
    """

    @staticmethod
    def analyze(
        gaussians: GaussianModel,
        threshold: float = 0.0002,
    ) -> Dict:
        """
        分析梯度分布

        Returns:
            {
                'total': int,
                'passing': int,
                'passing_ratio': float,
                'grad_mean': float,
                'grad_std': float,
                'grad_percentiles': dict,
            }
        """
        grads = gaussians.grad_accum_2d.cpu().numpy()

        passing = (grads > threshold).sum()
        total = len(grads)

        percentiles = {
            'p50': np.percentile(grads, 50),
            'p75': np.percentile(grads, 75),
            'p90': np.percentile(grads, 90),
            'p95': np.percentile(grads, 95),
            'p99': np.percentile(grads, 99),
        }

        result = {
            'total': total,
            'passing': int(passing),
            'passing_ratio': passing / total if total > 0 else 0.0,
            'grad_mean': float(grads.mean()),
            'grad_std': float(grads.std()),
            'grad_percentiles': percentiles,
        }

        return result

    @staticmethod
    def compare_with_baseline(
        towergs_grads: torch.Tensor,
        baseline_grads: torch.Tensor,
        threshold: float = 0.0002,
    ):
        """
        对比 TowerGS 和基线（3DGS）的梯度分布

        Args:
            towergs_grads: TowerGS 的梯度累加器
            baseline_grads: 3DGS 的梯度累加器（需同场景同迭代）
        """
        tower_pass = (towergs_grads > threshold).float().mean().item()
        base_pass = (baseline_grads > threshold).float().mean().item()

        print(f"Gradient Threshold Analysis (τ_g = {threshold})")
        print(f"  TowerGS passing rate: {tower_pass * 100:.1f}%")
        print(f"  Baseline passing rate: {base_pass * 100:.1f}%")
        print(f"  Ratio: {tower_pass / base_pass:.2f}x")

        if tower_pass > 0.5:
            print("\n⚠️  WARNING: >50% passing rate suggests threshold has lost selectivity")


class DepthPartitionAnalyzer:
    """
    深度分区诊断器

    分析远场/近场高斯的分布和统计
    """

    @staticmethod
    def analyze(
        gaussians: GaussianModel,
        cameras: List[Camera],
        depth_ref: float = 12.0,
    ) -> Dict:
        """
        分析深度分区

        Returns:
            {
                'n_near': int,
                'n_far': int,
                'far_ratio': float,
                'near_grad_mean': float,
                'far_grad_mean': float,
                'grad_ratio': float,  # near / far
            }
        """
        min_depths = gaussians.min_depth.cpu().numpy()
        grads = gaussians.grad_accum_2d.cpu().numpy()

        far_mask = min_depths >= depth_ref
        near_mask = ~far_mask

        n_far = far_mask.sum()
        n_near = near_mask.sum()

        near_grad_mean = grads[near_mask].mean() if n_near > 0 else 0.0
        far_grad_mean = grads[far_mask].mean() if n_far > 0 else 0.0

        result = {
            'n_near': int(n_near),
            'n_far': int(n_far),
            'far_ratio': n_far / (n_near + n_far) if (n_near + n_far) > 0 else 0.0,
            'near_grad_mean': float(near_grad_mean),
            'far_grad_mean': float(far_grad_mean),
            'grad_ratio': near_grad_mean / far_grad_mean if far_grad_mean > 0 else float('inf'),
        }

        return result

    @staticmethod
    def plot_depth_distribution(
        gaussians: GaussianModel,
        depth_ref: float,
        output_path: str,
    ):
        """绘制深度分布直方图"""
        min_depths = gaussians.min_depth.cpu().numpy()
        min_depths = min_depths[np.isfinite(min_depths)]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.hist(min_depths, bins=50, alpha=0.7, edgecolor='black')
        ax.axvline(depth_ref, color='red', linestyle='--', linewidth=2, label=f'depth_ref={depth_ref}')

        ax.set_xlabel('Minimum Visible Depth (m)')
        ax.set_ylabel('Count')
        ax.set_title('Depth Distribution of Gaussians')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"Depth distribution plot saved to: {output_path}")


class DensificationMonitor:
    """
    致密化监控器

    记录每次 densification 的统计，用于事后分析
    """

    def __init__(self):
        self.history = []

    def record(
        self,
        iteration: int,
        n_split: int,
        n_clone: int,
        n_gaussians_before: int,
        n_gaussians_after: int,
        n_candidates: int,
    ):
        """记录一次 densification"""
        self.history.append({
            'iteration': iteration,
            'n_split': n_split,
            'n_clone': n_clone,
            'n_gaussians_before': n_gaussians_before,
            'n_gaussians_after': n_gaussians_after,
            'n_candidates': n_candidates,
            'growth_rate': (n_gaussians_after - n_gaussians_before) / n_gaussians_before
                           if n_gaussians_before > 0 else 0.0,
        })

    def plot(self, output_path: str):
        """绘制 densification 历史"""
        if not self.history:
            print("No densification history to plot")
            return

        iters = [h['iteration'] for h in self.history]
        n_gauss = [h['n_gaussians_after'] for h in self.history]
        n_split = [h['n_split'] for h in self.history]
        n_clone = [h['n_clone'] for h in self.history]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 高斯数增长曲线
        ax1.plot(iters, n_gauss, marker='o', markersize=3)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Number of Gaussians')
        ax1.set_title('Gaussian Count Over Training')
        ax1.grid(alpha=0.3)

        # Split/Clone 数量
        ax2.bar(iters, n_split, width=50, alpha=0.7, label='Split')
        ax2.bar(iters, n_clone, width=50, alpha=0.7, label='Clone', bottom=n_split)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Number of Operations')
        ax2.set_title('Densification Operations')
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"Densification history plot saved to: {output_path}")


class PerViewVarianceAnalyzer:
    """
    逐视角方差分析器

    测量 ΔPSNR 在测试集上的分布（论文 Table 2）
    """

    @staticmethod
    def compute_per_view_deltas(
        towergs_psnrs: List[float],
        baseline_psnrs: List[float],
    ) -> Dict:
        """
        计算逐视角 ΔPSNR 统计

        Returns:
            {
                'mean': float,
                'std': float,
                'min': float,
                'max': float,
                'n_wins': int,  # TowerGS 胜出的视角数
                'n_total': int,
            }
        """
        deltas = np.array(towergs_psnrs) - np.array(baseline_psnrs)

        result = {
            'mean': float(deltas.mean()),
            'std': float(deltas.std()),
            'min': float(deltas.min()),
            'max': float(deltas.max()),
            'n_wins': int((deltas > 0).sum()),
            'n_total': len(deltas),
        }

        return result

    @staticmethod
    def plot_distribution(
        deltas: np.ndarray,
        scene_name: str,
        output_path: str,
    ):
        """绘制 ΔPSNR 分布直方图"""
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.hist(deltas, bins=20, alpha=0.7, edgecolor='black')
        ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Δ=0')
        ax.axvline(deltas.mean(), color='green', linestyle='--', linewidth=2,
                   label=f'Mean={deltas.mean():.2f}')

        ax.set_xlabel('ΔPSNR (TowerGS - 3DGS)')
        ax.set_ylabel('Count')
        ax.set_title(f'Per-View PSNR Delta Distribution: {scene_name}')
        ax.legend()
        ax.grid(alpha=0.3)

        # 添加统计文本
        stats_text = f'μ={deltas.mean():.2f}, σ={deltas.std():.2f}\n'
        stats_text += f'min={deltas.min():.2f}, max={deltas.max():.2f}\n'
        stats_text += f'wins: {(deltas > 0).sum()} / {len(deltas)}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"Per-view variance plot saved to: {output_path}")


# 便捷诊断函数
def diagnose_training(
    checkpoint_path: str,
    config: TowerGSConfig,
    output_dir: str = "diagnostics",
):
    """
    从检查点加载模型并运行所有诊断

    Usage:
        diagnose_training("output/chaoli/checkpoint_10000.pth", config, "diagnostics/chaoli_10k")
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 重建 GaussianModel
    gaussians = GaussianModel(sh_degree=config.optimization.sh_degree)
    gaussians.load_state_dict(checkpoint['gaussians_state'])

    print(f"\n=== Checkpoint at iteration {checkpoint['iteration']} ===")
    print(f"Total Gaussians: {gaussians.num_gaussians:,}")

    # 1. 梯度阈值分析
    print("\n--- Gradient Threshold Analysis ---")
    grad_stats = GradientThresholdAnalyzer.analyze(
        gaussians, threshold=config.densification.grad_threshold
    )
    print(f"  Passing rate: {grad_stats['passing_ratio'] * 100:.1f}%")
    print(f"  Passing count: {grad_stats['passing']} / {grad_stats['total']}")
    print(f"  Mean gradient: {grad_stats['grad_mean']:.6f}")
    print(f"  Std gradient: {grad_stats['grad_std']:.6f}")

    if grad_stats['passing_ratio'] > 0.5:
        print("\n  ⚠️  WARNING: >50% passing rate suggests threshold selectivity is lost!")

    # 2. 深度分区分析（需要加载 cameras，这里占位）
    # depth_stats = DepthPartitionAnalyzer.analyze(gaussians, cameras, config.densification.depth_ref)

    # 3. 保存诊断报告
    report_path = output_dir / "diagnostic_report.txt"
    with open(report_path, 'w') as f:
        f.write(f"TowerGS Diagnostic Report\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Iteration: {checkpoint['iteration']}\n\n")
        f.write(f"Gradient Threshold Analysis:\n")
        for k, v in grad_stats.items():
            f.write(f"  {k}: {v}\n")

    print(f"\nDiagnostic report saved to: {report_path}")
