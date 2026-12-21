#!/bin/bash
set -e

cd /root/autodl-tmp/tf-logs/towergs
export PYTHONPATH=/root/autodl-tmp/tf-logs:$PYTHONPATH

echo "批量评测 6 个模型..."

# 从江 vanilla
echo -e "\n=== 从江 Vanilla ==="
python eval_vanilla_test.py \
    paper_results/cj_vanilla/point_cloud.ply \
    /root/autodl-tmp/data/从江/2dgs/sparse/0 \
    --n_views 50 | tee paper_results/cj_vanilla_eval.txt

# 从江 medium
echo -e "\n=== 从江 Medium ==="
python eval_vanilla_test.py \
    paper_results/cj_medium/point_cloud.ply \
    /root/autodl-tmp/data/从江/2dgs/sparse/0 \
    --n_views 50 | tee paper_results/cj_medium_eval.txt

# 从江 lowmem
echo -e "\n=== 从江 Lowmem ==="
python eval_vanilla_test.py \
    paper_results/cj_lowmem/point_cloud.ply \
    /root/autodl-tmp/data/从江/2dgs/sparse/0 \
    --n_views 50 | tee paper_results/cj_lowmem_eval.txt

# 则里 vanilla
echo -e "\n=== 则里 Vanilla ==="
python eval_vanilla_test.py \
    paper_results/zl_vanilla/point_cloud.ply \
    /root/autodl-tmp/data/则里/2dgs/sparse/0 \
    --n_views 50 | tee paper_results/zl_vanilla_eval.txt

# 则里 medium
echo -e "\n=== 则里 Medium ==="
python eval_vanilla_test.py \
    paper_results/zl_medium/point_cloud.ply \
    /root/autodl-tmp/data/则里/2dgs/sparse/0 \
    --n_views 50 | tee paper_results/zl_medium_eval.txt

# 则里 lowmem
echo -e "\n=== 则里 Lowmem ==="
python eval_vanilla_test.py \
    paper_results/zl_lowmem/point_cloud.ply \
    /root/autodl-tmp/data/则里/2dgs/sparse/0 \
    --n_views 50 | tee paper_results/zl_lowmem_eval.txt

echo -e "\n=========================================="
echo "评测完成！提取结果汇总："
echo "=========================================="
for f in paper_results/*_eval.txt; do
    echo -e "\n--- $(basename $f .txt) ---"
    grep "平均 PSNR\|Loaded.*Gaussians" $f
done
