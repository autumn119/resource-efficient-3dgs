#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从训练日志中提取 Gaussian 数量时间序列
用于 Stage 1 任务 3 的曲线绘制

用法:
    python extract_gaussian_counts.py

输出:
    gaussian_counts.json - 所有实验的 Gaussian 数量轨迹
    figures/gaussian_curves_*.png - 各种对比曲线图
"""

import re
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 无界面环境

# 解析 tqdm 格式的日志行
# 示例: "15000/30000 [50:23<50:23, 4.95it/s] loss=0.0234, n_gauss=1,234,567, op_p50=0.123"
RE_TQDM = re.compile(r'(\d+)/\d+.*?n_gauss[=:](\d[\d,]*)')

def parse_log(log_path):
    """提取单个日志文件的 Gaussian 数量轨迹"""
    trajectory = []

    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            m = RE_TQDM.search(line)
            if m:
                iteration = int(m.group(1))
                n_gauss = int(m.group(2).replace(',', ''))
                trajectory.append({'iter': iteration, 'n_gauss': n_gauss})

    return trajectory

def extract_all_logs(runs_dir):
    """提取所有实验的轨迹"""
    runs_dir = Path(runs_dir)
    results = {}

    for log_path in runs_dir.glob('*/train.log'):
        exp_name = log_path.parent.name
        print(f"解析 {exp_name}...")
        traj = parse_log(log_path)
        if traj:
            results[exp_name] = traj
            print(f"  提取 {len(traj)} 个数据点")
        else:
            print(f"  ⚠️ 未找到有效数据")

    return results

def plot_threshold_comparison(data, output_dir):
    """绘制不同梯度阈值的对比曲线（从江场景）"""
    fig, ax = plt.subplots(figsize=(10, 6))

    configs = [
        ('cj_vanilla_s42', '0.0002 (Vanilla)', 'blue'),
        ('cj_medium_s42', '0.00025 (Medium)', 'green'),
        ('cj_lowmem_s42', '0.0003 (Lowmem)', 'red'),
    ]

    for exp_name, label, color in configs:
        if exp_name in data:
            traj = data[exp_name]
            iters = [p['iter'] for p in traj]
            counts = [p['n_gauss'] for p in traj]
            ax.plot(iters, counts, label=label, color=color, linewidth=2)

    ax.axvline(x=25000, color='gray', linestyle='--', alpha=0.5,
               label='Densify end (25k)')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Number of Gaussians', fontsize=12)
    ax.set_title('Gaussian Count vs Gradient Threshold (Congjiang)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'gaussian_curves_threshold.png', dpi=150)
    print(f"保存: gaussian_curves_threshold.png")
    plt.close()

def plot_scene_comparison(data, output_dir):
    """绘制不同场景的 Vanilla 配置对比"""
    fig, ax = plt.subplots(figsize=(10, 6))

    configs = [
        ('cj_vanilla_s42', 'Congjiang (479×269)', 'blue'),
        ('zl_vanilla_s42', 'Zeli (479×269)', 'green'),
        ('ql_vanilla_s42', 'Chaoli (478×269)', 'red'),
    ]

    for exp_name, label, color in configs:
        if exp_name in data:
            traj = data[exp_name]
            iters = [p['iter'] for p in traj]
            counts = [p['n_gauss'] for p in traj]
            ax.plot(iters, counts, label=label, color=color, linewidth=2)

    ax.axvline(x=25000, color='gray', linestyle='--', alpha=0.5,
               label='Densify end (25k)')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Number of Gaussians', fontsize=12)
    ax.set_title('Gaussian Count Across Scenes (Vanilla Config)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'gaussian_curves_scenes.png', dpi=150)
    print(f"保存: gaussian_curves_scenes.png")
    plt.close()

def plot_prune_ablation(data, output_dir):
    """绘制剪枝控制消融实验对比（朝利场景）"""
    fig, ax = plt.subplots(figsize=(10, 6))

    configs = [
        ('ql_medium_s42', 'Medium (prune_after=False)', 'green'),
        ('ql_wo_prunectl_s42', 'w/o Prune Control (prune_after=True)', 'red'),
    ]

    for exp_name, label, color in configs:
        if exp_name in data:
            traj = data[exp_name]
            iters = [p['iter'] for p in traj]
            counts = [p['n_gauss'] for p in traj]
            ax.plot(iters, counts, label=label, color=color, linewidth=2)

    ax.axvline(x=25000, color='gray', linestyle='--', alpha=0.5,
               label='Densify end (25k)')
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Number of Gaussians', fontsize=12)
    ax.set_title('Effect of Post-Densify Pruning (Chaoli)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'gaussian_curves_prune_ablation.png', dpi=150)
    print(f"保存: gaussian_curves_prune_ablation.png")
    plt.close()

def compute_peak_counts(data):
    """计算每个实验的峰值 Gaussian 数量"""
    peaks = {}
    for exp_name, traj in data.items():
        if traj:
            peak = max(p['n_gauss'] for p in traj)
            final = traj[-1]['n_gauss'] if traj else 0
            peaks[exp_name] = {
                'peak': peak,
                'final': final,
                'reduction': (peak - final) / peak * 100 if peak > 0 else 0
            }
    return peaks

def main():
    runs_dir = Path('/root/autodl-tmp/tf-logs/exp_v3/runs')
    output_dir = Path('results/figures')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("提取 Gaussian 数量时间序列")
    print("=" * 60)

    # 提取所有轨迹
    data = extract_all_logs(runs_dir)

    # 保存 JSON
    output_json = Path('results/gaussian_counts.json')
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\n保存轨迹数据: {output_json}")

    # 计算峰值
    peaks = compute_peak_counts(data)
    output_peaks = Path('results/gaussian_peaks.json')
    with open(output_peaks, 'w', encoding='utf-8') as f:
        json.dump(peaks, f, indent=2, ensure_ascii=False)
    print(f"保存峰值数据: {output_peaks}")

    # 绘制曲线
    print("\n绘制对比曲线...")
    plot_threshold_comparison(data, output_dir)
    plot_scene_comparison(data, output_dir)
    plot_prune_ablation(data, output_dir)

    # 打印峰值摘要
    print("\n" + "=" * 60)
    print("峰值 Gaussian 数量摘要")
    print("=" * 60)
    for exp_name in sorted(peaks.keys()):
        p = peaks[exp_name]
        print(f"{exp_name:30s}: Peak={p['peak']:,}, Final={p['final']:,}, "
              f"Reduction={p['reduction']:.1f}%")

    print("\n✅ 完成！曲线保存在 results/figures/")

if __name__ == '__main__':
    main()
