#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
诊断: 渲染质量与训练收敛。回答"loss 卡在 0.55 是为什么"。

★动机: densify 修好后高斯数 74 万(旧代码 186 万), 但 loss 只从 0.564
  走到 0.546 —— 正常应降到 0.05 量级。需要定位是:
    (A) 渲染管线仍有错(颜色/背景/SH 求值), 图像本身不对
    (B) 渲染对但优化没推进(学习率/优化器接线)
    (C) 只是 densify 不足, 质量在慢慢爬

用法:
    python -m towergs.diag_render_quality <ply_or_output_dir> <data_path>
"""
import argparse
from pathlib import Path

import numpy as np
import torch


def _resize_to_checkpoint(g, state):
    """把空模型的参数预分配成 checkpoint 里的形状, 以便 load_state_dict。

    ★GaussianModel 初始化时参数是 [0, ...] 的空张量(高斯数由点云或
      densify 决定), 直接 load 会报 size mismatch。这里按 state_dict
      里的实际形状重建, 不改变 GaussianModel 本身的接口。
    """
    import torch.nn as nn
    n = state["_xyz"].shape[0]
    dev = g._xyz.device

    for name in ["_xyz", "_scaling", "_rotation", "_opacity",
                 "_features_dc", "_features_rest"]:
        if name in state:
            setattr(g, name, nn.Parameter(
                torch.zeros_like(state[name], device=dev)))

    for name in ["grad_accum_2d", "visit_count", "min_depth"]:
        if name in state:
            g.register_buffer(name, torch.zeros_like(state[name], device=dev))

    # 注意: num_gaussians 是只读 property (返回 _xyz.shape[0]), 不能赋值 ——
    # 上面重建 _xyz 之后它自然就是 n 了。
    assert g.num_gaussians == n, f"预分配后应为 {n}, 实际 {g.num_gaussians}"
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="checkpoint_*.pth 或 output 目录")
    ap.add_argument("data_path", help="COLMAP sparse/0 目录")
    ap.add_argument("--resolution", type=int, default=1600)
    ap.add_argument("--n_views", type=int, default=5)
    ap.add_argument("--save_dir", default="/root/diag_render")
    ap.add_argument("--train", action="store_true",
                    help="测训练集而非测试集")
    args = ap.parse_args()

    from towergs.core.gaussian import GaussianModel
    from towergs.core.renderer import render_gaussian_splatting
    from towergs.utils.colmap_loader import load_colmap_scene
    from towergs.utils.image_loader import ImageLoader
    from towergs.training.losses import compute_psnr, compute_ssim

    dev = "cuda"
    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)

    # 定位 checkpoint
    # ★按 iteration 数值排序, 不能用 sorted() 的字典序 ——
    #   字典序会把 checkpoint_10000 排在 checkpoint_5000 之前, 取到的不是最新的。
    p = Path(args.ckpt)
    if p.is_dir():
        cks = list(p.glob("checkpoint_*.pth"))
        if not cks:
            print(f"目录下没有 checkpoint_*.pth: {p}")
            return
        def _iter_of(path):
            try:
                return int(path.stem.split("_")[-1])
            except ValueError:
                return -1
        cks.sort(key=_iter_of)
        p = cks[-1]
        print(f"  (找到 {len(cks)} 个 checkpoint, 取 iteration 最大的)")
    print(f"加载: {p}")
    ck = torch.load(p, map_location="cpu")

    # ★空模型无法直接 load_state_dict: 参数形状是 [0,3], 而 checkpoint 里是 [N,3]。
    #   先按 checkpoint 的高斯数把参数预分配到正确形状。
    g = GaussianModel(sh_degree=3)
    _resize_to_checkpoint(g, ck["gaussians_state"])
    g.load_state_dict(ck["gaussians_state"])
    g = g.to(dev)
    g.active_sh_degree = 3
    print(f"  iteration: {ck.get('iteration', '?')}")
    print(f"  高斯数: {g.num_gaussians:,}")

    scene = load_colmap_scene(args.data_path)

    image_dir = Path(args.data_path).parent.parent / "images"
    if not image_dir.exists():
        for alt in [Path(args.data_path).parent.parent.parent / "images",
                    Path(args.data_path).parent / "images"]:
            if alt.exists():
                image_dir = alt; break
    loader = ImageLoader(str(image_dir), args.resolution, cache=False)

    # ---- 参数分布: 先看模型本身是否健康 ----
    print(f"\n--- 参数分布 ---")
    with torch.no_grad():
        op = g.get_opacity().squeeze()
        sc = g.get_scaling()
        dc = g._features_dc.squeeze(1)
        print(f"  opacity : p10={op.quantile(.1):.4f} p50={op.median():.4f} "
              f"p90={op.quantile(.9):.4f} mean={op.mean():.4f}")
        print(f"  scale   : p50={sc.median():.5f} max={sc.max():.5f}")
        print(f"  SH_DC   : min={dc.min():.3f} p50={dc.median():.3f} "
              f"max={dc.max():.3f}")
        print(f"    ★SH_DC 合理范围约 [-2, 2] (RGB≈(dc*0.2821+0.5))")
        rgb_est = dc.median().item() * 0.28209479 + 0.5
        print(f"    由 p50 反推的灰度 ≈ {rgb_est:.3f}")

    # ---- 逐视角 PSNR ----
    split_name = "训练" if args.train else "测试"
    cams = scene.train_cameras if args.train else scene.test_cameras
    cams = cams[:args.n_views] if cams else scene.train_cameras[:args.n_views]
    print(f"\n--- 逐视角质量 (前 {args.n_views} 个{split_name}视角) ---")

    psnrs, ssims = [], []
    for i, cam in enumerate(cams):
        c = cam.rescale(args.resolution).to(dev)
        gt = loader.load_image(c, device=dev)
        with torch.no_grad():
            out = render_gaussian_splatting(g, c)
        img = out.image.clamp(0, 1)

        ps = compute_psnr(img, gt)
        ss = compute_ssim(img, gt)
        psnrs.append(ps); ssims.append(ss)

        n_vis = int(out.visibility_filter.sum())
        print(f"  [{i}] {cam.image_name:16s} PSNR={ps:6.2f} SSIM={ss:.4f} "
              f"可见={n_vis:>8,}({n_vis/g.num_gaussians*100:5.1f}%) "
              f"render[{img.min():.3f},{img.max():.3f}]μ={img.mean():.3f} "
              f"gt μ={gt.mean():.3f}")

        # 存图供肉眼参考(但判据仍用 PSNR)
        if i < 3:
            import torchvision.utils as vutils
            vutils.save_image(torch.stack([img.cpu(), gt.cpu()]),
                              save / f"cmp_{i}.png", nrow=2)

    print(f"\n  平均 PSNR={np.mean(psnrs):.3f}  SSIM={np.mean(ssims):.4f}")

    # ---- 判读 ----
    print(f"\n--- 判读 ---")
    mp = np.mean(psnrs)
    print(f"  旧代码增冲基准: PSNR 22.202 / SSIM 0.8690 / 高斯 1,862,010")
    print(f"  本模型:         PSNR {mp:.3f} / SSIM {np.mean(ssims):.4f} / "
          f"高斯 {g.num_gaussians:,}")

    if mp < 12:
        print(f"\n  ★PSNR < 12: 渲染管线仍有实质错误, 不是 densify 不足。")
        print(f"     重点查: (1) SH_DC 是否在合理范围 (2) 渲染均值 vs GT 均值")
        print(f"     若渲染均值远高于 GT => 背景色/opacity 累积有问题")
    elif mp < 18:
        print(f"\n  ⚠ PSNR 12-18: 大方向对但明显欠拟合。")
        print(f"     检查学习率调度与 densify 总量(当前 {g.num_gaussians:,} "
              f"vs 旧代码 1.86M)")
    else:
        print(f"\n  PSNR >= 18: 接近可用, 差距主要来自 densify 量。")

    print(f"\n  对比图: {save}/cmp_*.png")


if __name__ == "__main__":
    main()
