#!/usr/bin/env python3
"""
Figure 3: Visual Quality Comparison
渲染并对比Vanilla、Medium、Ground Truth的视觉质量
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/tf-logs')

import torch
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from towergs.core.gaussian import GaussianModel
from towergs.core.renderer import render_gaussian_splatting
from towergs.utils.colmap_loader import load_colmap_scene
from towergs.utils.image_loader import ImageLoader
from towergs.training.losses import compute_psnr, compute_ssim

def _resize_to_checkpoint(model, ckpt_state):
    """调整模型大小以匹配checkpoint"""
    n = ckpt_state['_xyz'].shape[0]
    if model.num_gaussians != n:
        for name, param in model.named_parameters():
            if name in ckpt_state:
                target_shape = ckpt_state[name].shape
                param.data = torch.zeros(target_shape, dtype=param.dtype, device=param.device)

def load_and_render(ckpt_path, scene, camera, resolution):
    """加载checkpoint并渲染指定相机"""
    ckpt = torch.load(ckpt_path, map_location='cuda')

    model = GaussianModel(sh_degree=3)

    # 使用strict=False加载，忽略训练辅助张量（grad_accum_2d等）
    # 这些张量在推理时不需要
    missing, unexpected = model.load_state_dict(ckpt['gaussians_state'], strict=False)

    if missing:
        print(f"  Info: {len(missing)} keys not loaded (OK for inference)")

    model = model.cuda()

    # 渲染
    with torch.no_grad():
        render_out = render_gaussian_splatting(
            camera, model, bg_color=torch.zeros(3, device='cuda')
        )

    return render_out['render'].cpu()

def make_comparison_grid(images_dict, psnrs, ssims, zoom_box=None):
    """创建对比网格图"""
    n_cols = len(images_dict)

    # 主图 + 放大图（如果提供了zoom_box）
    if zoom_box:
        fig = plt.figure(figsize=(5*n_cols, 10))
        gs = GridSpec(2, n_cols, height_ratios=[2, 1], hspace=0.15, wspace=0.05)
    else:
        fig = plt.figure(figsize=(5*n_cols, 5))
        gs = GridSpec(1, n_cols, wspace=0.05)

    for i, (name, img) in enumerate(images_dict.items()):
        # 主图
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.axis('off')

        # 标题
        title = name
        if name != 'Ground Truth':
            title += f'\nPSNR: {psnrs[name]:.2f} dB'
            title += f'\nSSIM: {ssims[name]:.4f}'
        else:
            title += '\n(Reference)'

        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)

        # 如果有zoom_box，在主图上标记
        if zoom_box:
            x, y, w, h = zoom_box
            rect = plt.Rectangle((x, y), w, h, fill=False,
                                edgecolor='red', linewidth=2)
            ax.add_patch(rect)

            # 放大图
            ax_zoom = fig.add_subplot(gs[1, i])
            img_crop = img[y:y+h, x:x+w]
            ax_zoom.imshow(img_crop)
            ax_zoom.axis('off')
            ax_zoom.set_title('Zoomed Detail', fontsize=10, style='italic')

    return fig

# 配置
DATA_PATH = '/root/autodl-tmp/data/朝利/2dgs/sparse/0'
RESOLUTION = 478

checkpoints = {
    'Vanilla': '/root/autodl-tmp/output/vanilla_ql_eval_a/point_cloud/iteration_30000/point_cloud.ply',
    'Medium (Ours)': '/root/autodl-tmp/output/ql_medium_478_s42/final.pth',
}

# 选择有代表性的测试视角
# 视角#22 (DJI_0649_frame0038) PSNR较高，细节丰富
TARGET_VIEW = 'DJI_0649_frame0038.JPG'

# 放大区域 (x, y, width, height) - 可以手动调整
ZOOM_BOX = (150, 80, 120, 80)  # 树木或建筑细节区域

print("Loading scene...")
scene = load_colmap_scene(DATA_PATH)

# 找到目标相机
camera = None
for cam in scene.test_cameras:
    if cam.image_name == TARGET_VIEW:
        camera = cam
        break

if camera is None:
    print(f"Error: Camera {TARGET_VIEW} not found")
    print(f"Available cameras: {[c.image_name for c in scene.test_cameras[:5]]}")
    sys.exit(1)

print(f"Rendering view: {TARGET_VIEW}")

# 加载ground truth
# Scene对象只有source_path，需要构造images_dir
from pathlib import Path
images_dir = Path(scene.source_path).parent.parent / 'images'
img_loader = ImageLoader(str(images_dir), RESOLUTION)
gt_tensor = img_loader.load_image(camera, device='cpu')  # [3, H, W]
gt_img = gt_tensor.permute(1, 2, 0).clamp(0, 1).numpy()  # [H, W, 3]

images = {'Ground Truth': gt_img}
psnrs = {}
ssims = {}

# 渲染各配置
for name, ckpt_path in checkpoints.items():
    print(f"\nProcessing {name}...")

    if not Path(ckpt_path).exists():
        print(f"  Warning: {ckpt_path} not found, skipping")
        continue

    # Vanilla的PLY需要特殊处理
    if ckpt_path.endswith('.ply'):
        print("  Loading vanilla PLY...")
        # 这里需要用vanilla的加载方式，暂时跳过
        # 实际使用时需要调用gaussian-splatting的加载函数
        print("  Vanilla PLY loading not implemented in this script")
        continue

    render_out = load_and_render(ckpt_path, scene, camera, RESOLUTION)

    # 转为numpy [H, W, 3]
    render_img = render_out.permute(1, 2, 0).clamp(0, 1).numpy()
    images[name] = render_img

    # 计算指标
    psnr = compute_psnr(render_out, gt_tensor).item()
    ssim = compute_ssim(render_out.unsqueeze(0), gt_tensor.unsqueeze(0)).item()

    psnrs[name] = psnr
    ssims[name] = ssim

    print(f"  PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")

# 生成对比图
print("\nGenerating comparison figure...")
fig = make_comparison_grid(images, psnrs, ssims, zoom_box=ZOOM_BOX)

fig.suptitle(f'Visual Quality Comparison - {TARGET_VIEW}',
             fontsize=14, fontweight='bold', y=0.98)

plt.savefig('fig3_visual_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('fig3_visual_comparison.pdf', bbox_inches='tight')
print(f"\n✓ Figure 3 saved: fig3_visual_comparison.png/pdf")

print("\n=== Quality Metrics ===")
for name in images:
    if name != 'Ground Truth':
        print(f"{name:20s}: PSNR={psnrs[name]:.2f} dB, SSIM={ssims[name]:.4f}")
