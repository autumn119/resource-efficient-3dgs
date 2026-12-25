#!/usr/bin/env python3
"""
Figure 1: Training Curves Comparison
从训练日志提取loss曲线并可视化
"""
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def extract_loss_from_log(log_path):
    """从训练日志提取iteration和loss"""
    iterations = []
    losses = []

    with open(log_path, 'r', errors='ignore') as f:
        content = f.read()
        # 匹配tqdm进度条格式: loss=0.1234, n_gauss=...
        pattern = r'(\d+)/30000.*?loss=([\d.]+)'
        for match in re.finditer(pattern, content):
            iter_num = int(match.group(1))
            loss = float(match.group(2))
            iterations.append(iter_num)
            losses.append(loss)

    return np.array(iterations), np.array(losses)

def smooth_curve(x, y, window=50):
    """平滑曲线（移动平均）"""
    if len(y) < window:
        return x, y

    # 使用卷积做移动平均
    kernel = np.ones(window) / window
    y_smooth = np.convolve(y, kernel, mode='valid')
    x_smooth = x[window//2:window//2+len(y_smooth)]

    return x_smooth, y_smooth

# 配置
LOG_DIR = Path('/root/autodl-tmp/output')  # 服务器路径
# 如果在本地测试，改为: LOG_DIR = Path('d:/path/to/logs')

configs = {
    'Vanilla': {
        'log': LOG_DIR / 'vanilla_ql_eval_a/train.log',
        'color': '#E63946',
        'label': 'Vanilla (1.73M Gaussians)',
    },
    'Medium': {
        'log': LOG_DIR / 'ql_medium_478_s42/train.log',
        'color': '#2A9D8F',
        'label': 'Medium (1.74M, Ours)',
    },
    'Lowmem': {
        'log': LOG_DIR / 'ql_lowmem_478_s42/train.log',
        'color': '#F4A261',
        'label': 'Lowmem (1.34M, Ours)',
    },
}

# 创建图表
fig, ax = plt.subplots(figsize=(12, 6))

for name, cfg in configs.items():
    log_path = cfg['log']

    if not log_path.exists():
        print(f"Warning: {log_path} not found, skipping {name}")
        continue

    print(f"Processing {name}...")
    iters, losses = extract_loss_from_log(log_path)

    if len(iters) == 0:
        print(f"  No data extracted from {name}")
        continue

    print(f"  Extracted {len(iters)} data points")

    # 平滑曲线
    iters_smooth, losses_smooth = smooth_curve(iters, losses, window=100)

    # 绘制原始曲线（半透明）
    ax.plot(iters, losses, color=cfg['color'], alpha=0.15, linewidth=0.5)

    # 绘制平滑曲线
    ax.plot(iters_smooth, losses_smooth, color=cfg['color'],
            linewidth=2.5, label=cfg['label'], alpha=0.9)

    # 标注最终loss
    final_loss = losses[-1]
    ax.text(iters[-1], final_loss, f' {final_loss:.4f}',
            va='center', ha='left', fontsize=9, color=cfg['color'],
            fontweight='bold')

ax.set_xlabel('Iteration', fontsize=13, fontweight='bold')
ax.set_ylabel('Training Loss (L1 + D-SSIM)', fontsize=13, fontweight='bold')
ax.set_title('Training Convergence Comparison (Chaoli Scene)',
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='upper right', framealpha=0.95, fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim(0, 30000)
ax.set_ylim(0, None)

# 添加densification结束标记
ax.axvline(x=15000, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
ax.text(15000, ax.get_ylim()[1]*0.95, 'Densification ends →',
        ha='right', va='top', fontsize=9, style='italic', color='gray')

plt.tight_layout()
plt.savefig('fig1_training_curves.png', dpi=300, bbox_inches='tight')
plt.savefig('fig1_training_curves.pdf', bbox_inches='tight')
print(f"\n✓ Figure 1 saved: fig1_training_curves.png/pdf")

# 打印统计信息
print("\n=== Training Statistics ===")
for name, cfg in configs.items():
    log_path = cfg['log']
    if log_path.exists():
        iters, losses = extract_loss_from_log(log_path)
        if len(losses) > 0:
            print(f"{name:12s}: Initial loss={losses[0]:.4f}, "
                  f"Final loss={losses[-1]:.4f}, "
                  f"Reduction={((losses[0]-losses[-1])/losses[0]*100):.1f}%")
