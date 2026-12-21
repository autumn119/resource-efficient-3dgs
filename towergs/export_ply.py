#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 checkpoint (.pth) 补导出 PLY。

★动机: _save_gaussians_ply 曾是只打印不写文件的占位, 而 mesh 提取又会抛异常
  中断收尾流程 —— 结果 30000 步训练跑完只留下 .pth。两个 bug 都已修, 但已经
  训完的那批 checkpoint 需要补出 PLY 才能评测, 不必重跑训练。

用法:
    python -m towergs.export_ply <checkpoint.pth> <out.ply>
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from towergs.core.gaussian import GaussianModel
from towergs.training.trainer import TowerGSTrainer


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2

    ckpt_path, out_path = sys.argv[1], Path(sys.argv[2])
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    state = ckpt["gaussians_state"]
    print(f"  iteration: {ckpt.get('iteration', '?')}")

    g = GaussianModel(sh_degree=3)
    # checkpoint 里的张量形状就是训练结束时的高斯数, 与 GaussianModel 的
    # 空初始形状不同, 所以要先按 state 的形状把参数撑到位再 load。
    import torch.nn as nn
    for name in ["_xyz", "_scaling", "_rotation", "_opacity",
                 "_features_dc", "_features_rest"]:
        setattr(g, name, nn.Parameter(torch.empty_like(state[name])))
    for name in ["grad_accum_2d", "visit_count", "min_depth"]:
        if name in state:
            setattr(g, name, torch.empty_like(state[name]))

    g.load_state_dict(state)
    g.active_sh_degree = 3
    print(f"  Gaussians: {g.num_gaussians:,}")

    # 复用 trainer 的导出实现, 保证与训练时产出的 PLY 完全同口径
    TowerGSTrainer._save_gaussians_ply(SimpleNamespace(gaussians=g), out_path)
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"Done: {out_path} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
