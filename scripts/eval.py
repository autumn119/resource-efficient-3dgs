#!/usr/bin/env python3
"""
评测: 加载、渲染、PSNR/SSIM 与 towergs.diag_render_quality 完全相同
(复用其 _resize_to_checkpoint 和 towergs 的 compute_psnr/compute_ssim),
额外计算 LPIPS(VGG, 若 lpips 包可用)和渲染 FPS, 结果写成 JSON。

用法:
    python exp_v3/tgs_eval.py <final.pth> <data_path(sparse/0)> \
        --resolution 478 --save_dir <dir> --json <out.json> [--n_views 0]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def find_image_dir(data_path):
    # 与 diag_render_quality 的查找顺序一致
    image_dir = Path(data_path).parent.parent / "images"
    if not image_dir.exists():
        for alt in [Path(data_path).parent.parent.parent / "images",
                    Path(data_path).parent / "images"]:
            if alt.exists():
                image_dir = alt
                break
    return image_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="final.pth 路径")
    ap.add_argument("data_path", help="COLMAP sparse/0 目录")
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--n_views", type=int, default=0, help="0 = 全部测试视角")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--no_lpips", action="store_true")
    args = ap.parse_args()

    from towergs.core.gaussian import GaussianModel
    from towergs.core.renderer import render_gaussian_splatting
    from towergs.utils.colmap_loader import load_colmap_scene
    from towergs.utils.image_loader import ImageLoader
    from towergs.training.losses import compute_psnr, compute_ssim
    from towergs.diag_render_quality import _resize_to_checkpoint

    dev = "cuda"
    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu")
    g = GaussianModel(sh_degree=3)
    _resize_to_checkpoint(g, ck["gaussians_state"])
    g.load_state_dict(ck["gaussians_state"])
    g = g.to(dev)
    g.active_sh_degree = 3
    n_g = int(g.num_gaussians)
    print(f"加载: {args.ckpt}  iteration={ck.get('iteration', '?')}  高斯数: {n_g:,}")

    scene = load_colmap_scene(args.data_path)
    image_dir = find_image_dir(args.data_path)
    loader = ImageLoader(str(image_dir), args.resolution, cache=False)

    cams = scene.test_cameras
    if not cams:
        raise SystemExit("✗ test_cameras 为空, 测试集划分没有生效")
    if args.n_views > 0:
        cams = cams[:args.n_views]

    lp, lp_err = None, None
    if not args.no_lpips:
        try:
            import lpips
            lp = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
        except Exception as e:  # 没装包或下载不到 VGG 权重
            lp_err = f"{type(e).__name__}: {e}"
            print(f"  (LPIPS 不可用, 跳过: {lp_err})")

    per, render_ms = [], []
    for i, cam in enumerate(cams):
        c = cam.rescale(args.resolution).to(dev)
        gt = loader.load_image(c, device=dev)
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = render_gaussian_splatting(g, c)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
        img = out.image.clamp(0, 1)

        ps = float(compute_psnr(img, gt))
        ss = float(compute_ssim(img, gt))
        lv = None
        if lp is not None:
            with torch.no_grad():
                lv = float(lp(img[None] * 2 - 1, gt[None] * 2 - 1).item())
        if i > 0:  # 第一帧含 CUDA 预热, 不计入 FPS
            render_ms.append(dt_ms)
        per.append({"name": cam.image_name, "psnr": ps, "ssim": ss, "lpips": lv})
        print(f"  [{i}] {cam.image_name:16s} PSNR={ps:6.2f} SSIM={ss:.4f}"
              + (f" LPIPS={lv:.4f}" if lv is not None else ""))

        if i < 3:
            import torchvision.utils as vutils
            vutils.save_image(torch.stack([img.cpu(), gt.cpu()]),
                              save / f"cmp_{i}.png", nrow=2)

    psnr = float(np.mean([p["psnr"] for p in per]))
    ssim = float(np.mean([p["ssim"] for p in per]))
    lpv = float(np.mean([p["lpips"] for p in per])) if lp is not None else None
    fps = 1000.0 / float(np.mean(render_ms)) if render_ms else None

    line = f"\n  平均 PSNR={psnr:.3f}  SSIM={ssim:.4f}"
    if lpv is not None:
        line += f"  LPIPS={lpv:.4f}"
    if fps is not None:
        line += f"  FPS={fps:.1f}"
    print(line + f"  视角数={len(per)}")

    result = {
        "ckpt": str(args.ckpt),
        "iteration": ck.get("iteration"),
        "n_gaussians": n_g,
        "resolution": args.resolution,
        "n_views": len(per),
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lpv,
        "lpips_net": "vgg" if lp is not None else None,
        "lpips_error": lp_err,
        "render_fps": fps,
        "per_view": per,
    }
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
