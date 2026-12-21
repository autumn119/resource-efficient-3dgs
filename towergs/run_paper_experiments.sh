#!/bin/bash
set -e

cd /root/autodl-tmp/tf-logs/towergs
export PYTHONPATH=/root/autodl-tmp/tf-logs:$PYTHONPATH
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/root/miniconda3/envs/3dgs/bin:$PATH

mkdir -p paper_results
LOG_DIR=paper_results

echo "=========================================="
echo "论文补实验批量训练"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# 1. 从江 vanilla baseline
echo -e "\n[1/6] 从江 Vanilla Baseline..."
python train_with_monitor.py \
    $LOG_DIR/cj_vanilla.json \
    python train.py --config config/cj_vanilla_479.yaml --output_path $LOG_DIR/cj_vanilla

# 2. 从江 medium
echo -e "\n[2/6] 从江 Medium..."
python train_with_monitor.py \
    $LOG_DIR/cj_medium.json \
    python train.py --config config/cj_medium_479.yaml --output_path $LOG_DIR/cj_medium

# 3. 从江 lowmem
echo -e "\n[3/6] 从江 Lowmem..."
python train_with_monitor.py \
    $LOG_DIR/cj_lowmem.json \
    python train.py --config config/cj_lowmem_479.yaml --output_path $LOG_DIR/cj_lowmem

# 4. 则里 vanilla baseline
echo -e "\n[4/6] 则里 Vanilla Baseline..."
python train_with_monitor.py \
    $LOG_DIR/zl_vanilla.json \
    python train.py --config config/zl_vanilla_479.yaml --output_path $LOG_DIR/zl_vanilla

# 5. 则里 medium
echo -e "\n[5/6] 则里 Medium..."
python train_with_monitor.py \
    $LOG_DIR/zl_medium.json \
    python train.py --config config/zl_medium_479.yaml --output_path $LOG_DIR/zl_medium

# 6. 则里 lowmem
echo -e "\n[6/6] 则里 Lowmem..."
python train_with_monitor.py \
    $LOG_DIR/zl_lowmem.json \
    python train.py --config config/zl_lowmem_479.yaml --output_path $LOG_DIR/zl_lowmem

# 汇总结果
echo -e "\n=========================================="
echo "所有实验完成！结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo -e "\n结果汇总："
for json in $LOG_DIR/*.json; do
    echo -e "\n--- $(basename $json) ---"
    python -c "import json; d=json.load(open('$json')); print(f\"用时: {d.get('elapsed_minutes',0):.1f}分钟\"); print(f\"显存: {d.get('torch_max_alloc_gb',0):.2f}GB\"); print(f\"PSNR: {d.get('psnr',0):.2f}dB\"); print(f\"高斯数: {d.get('n_gaussians',0):,}\")"
done

echo -e "\n完整结果保存在: $LOG_DIR/"
