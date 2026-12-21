#!/usr/bin/env python3
"""
训练包装: 原样调用 towergs.train.main(), 结束后在同一进程里打印
墙钟时间和整次训练的峰值显存。不修改 TowerGS 源码。

用法与 python -m towergs.train 相同:
    python exp_v3/tgs_train.py --config xxx.yaml --seed 42
"""
import sys
import time

import torch

from towergs.train import main


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    main()
    dt = time.perf_counter() - t0
    # 计时包含场景加载、30k 训练循环和最终 checkpoint/PLY 写盘
    print(f"[TIME] train_seconds={dt:.1f}")
    if torch.cuda.is_available():
        alloc = torch.cuda.max_memory_allocated() / 1024 ** 3
        resv = torch.cuda.max_memory_reserved() / 1024 ** 3
        print(f"[MEM] peak_allocated_GB={alloc:.3f} peak_reserved_GB={resv:.3f}")
    sys.stdout.flush()
