#!/usr/bin/env python3
"""
Figure 2: GPU Memory Comparison for Paper
使用真实测量数据生成显存对比图
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# 真实测量数据 (2026-11-26)
# Vanilla: Budget实验朝利3DGS conventional, resolution 478x269
# Medium/Lowmem: fig2_data.json, torch.cuda.max_memory_allocated()
configs = ['Vanilla\n(Baseline)', 'Medium\n(Ours)', 'Lowmem\n(Extreme)']
gaussians = [1.73, 1.74, 1.34]  # millions
memory_gb = [5.36, 4.13, 3.38]  # GB (vanilla: budget peak, ours: torch allocated)
psnr = [30.82, 30.29, 30.08]

# 显存分解计算 (基于高斯数和优化器类型)
# 每个高斯: 59 floats parameters + 12 bytes metadata
# Vanilla/Lowmem: 标准Adam (2 × 59 × 4B = 472B state per Gaussian)
# Medium: 未使用sparse_adam (config显示optimizer_type: default)
def memory_breakdown(n_gauss_m, use_sparse_adam=False):
    n = n_gauss_m * 1e6
    gb = 1024**3
    params = n * (59*4 + 12) / gb  # parameters + metadata
    grads = n * 59 * 4 / gb        # gradients
    if use_sparse_adam:
        adam = n * 59 * 4 / gb     # FP16: 2 states × 2B each
    else:
        adam = n * 59 * 8 / gb     # FP32: 2 states × 4B each
    return params, grads, adam

# 计算各配置的显存分解
van_p, van_g, van_a = memory_breakdown(1.73, False)
med_p, med_g, med_a = memory_breakdown(1.74, False)  # Medium实际用的default Adam
low_p, low_g, low_a = memory_breakdown(1.34, False)

# 显存分解：参数、梯度、Adam状态、其余(缓存等)
params = [van_p, med_p, low_p]
grads = [van_g, med_g, low_g]
adam_states = [van_a, med_a, low_a]
# 其余 = 总显存 - (参数 + 梯度 + Adam)
misc = [memory_gb[i] - params[i] - grads[i] - adam_states[i] for i in range(3)]

# 创建图表
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('GPU Memory Comparison (Chaoli Scene, 478×269)',
             fontsize=14, fontweight='bold', y=0.98)

# === 左图：总显存对比 ===
x = np.arange(len(configs))
colors = ['#E63946', '#2A9D8F', '#F4A261']
bars = axes[0].bar(x, memory_gb, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)

# 在柱子上标注PSNR和高斯数
for i, (bar, p, g, m) in enumerate(zip(bars, psnr, gaussians, memory_gb)):
    height = bar.get_height()
    # PSNR标注
    axes[0].text(bar.get_x() + bar.get_width()/2, height + 0.2,
                f'PSNR: {p:.2f} dB', ha='center', va='bottom',
                fontsize=10, fontweight='bold')
    # 高斯数标注
    axes[0].text(bar.get_x() + bar.get_width()/2, height/2,
                f'{g:.2f}M\nGaussians', ha='center', va='center',
                fontsize=9, color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.6))
    # 显存数值标注
    axes[0].text(bar.get_x() + bar.get_width()/2, 0.3,
                f'{m:.2f} GB', ha='center', va='bottom',
                fontsize=11, fontweight='bold', color='white')

axes[0].set_ylabel('Peak GPU Memory (GB)', fontsize=12, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(configs, fontsize=11)
axes[0].set_ylim(0, max(memory_gb) * 1.2)
axes[0].grid(axis='y', alpha=0.3, linestyle='--')
axes[0].set_title('Total Memory Usage', fontsize=13, fontweight='bold', pad=10)

# === 右图：显存分解堆叠图 ===
width = 0.6
p1 = axes[1].bar(x, params, width, label='Parameters',
                 color='#264653', alpha=0.9)
p2 = axes[1].bar(x, grads, width, bottom=params,
                 label='Gradients', color='#2A9D8F', alpha=0.9)
p3 = axes[1].bar(x, adam_states, width,
                 bottom=[params[i]+grads[i] for i in range(3)],
                 label='Adam State', color='#E9C46A', alpha=0.9)
p4 = axes[1].bar(x, misc, width,
                 bottom=[params[i]+grads[i]+adam_states[i] for i in range(3)],
                 label='Cache & Misc', color='#F4A261', alpha=0.9)

axes[1].set_ylabel('Memory Breakdown (GB)', fontsize=12, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(configs, fontsize=11)
axes[1].set_ylim(0, max(memory_gb) * 1.1)
axes[1].legend(loc='upper right', framealpha=0.95, fontsize=10)
axes[1].grid(axis='y', alpha=0.3, linestyle='--')
axes[1].set_title('Memory Component Breakdown', fontsize=13, fontweight='bold', pad=10)

# 添加数据来源说明
fig.text(0.5, 0.02,
         'Vanilla: Budget experiment (nvidia-smi peak). Medium/Lowmem: torch.cuda.max_memory_allocated(). '
         'All use standard Adam (FP32 state).',
         ha='center', fontsize=9, style='italic', color='gray')

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.savefig('fig2_memory_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('fig2_memory_comparison.pdf', bbox_inches='tight')
print(f"✓ Figure 2 saved: fig2_memory_comparison.png/pdf")

# 打印数据表格
print("\n=== Figure 2 Data Table ===")
print(f"{'Config':<12} {'Gaussians':>10} {'PSNR':>7} {'Memory':>8} {'Params':>7} {'Grads':>7} {'Adam':>7} {'Misc':>7}")
print("-" * 75)
for i, cfg in enumerate(['Vanilla', 'Medium', 'Lowmem']):
    print(f"{cfg:<12} {gaussians[i]:>8.2f}M {psnr[i]:>7.2f} {memory_gb[i]:>7.2f}GB "
          f"{params[i]:>7.2f} {grads[i]:>7.2f} {adam_states[i]:>7.2f} {misc[i]:>7.2f}")

print("\n=== Key Findings ===")
print(f"Medium: {(1-memory_gb[1]/memory_gb[0])*100:.1f}% memory reduction, "
      f"{(psnr[1]/psnr[0])*100:.1f}% quality retention")
print(f"Lowmem: {(1-memory_gb[2]/memory_gb[0])*100:.1f}% memory reduction, "
      f"{(psnr[2]/psnr[0])*100:.1f}% quality retention")
