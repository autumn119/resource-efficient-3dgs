# Experiment Reproduction Guide

Complete guide to reproducing all experiments from the paper.

## Overview

This guide covers:
1. **Heritage Scenes** - Main experiments on three cultural heritage sites
2. **Mip-NeRF 360** - Generalization validation on benchmark scenes
3. **Ablation Studies** - Component analysis (if applicable)
4. **Result Analysis** - Interpreting and comparing results

## Prerequisites

- Complete installation ([INSTALL.md](INSTALL.md))
- Datasets prepared ([../data/README.md](../data/README.md))
- 10GB+ GPU memory (12GB+ recommended)

## Heritage Scenes Experiments

### Dataset

Three outdoor heritage sites from ethnic minority villages in China:

| Scene | Chinese Name | Resolution | Train Views | Test Views |
|-------|--------------|------------|-------------|------------|
| Congjiang | 从江 | 479×269 | 35 | 55 |
| Zeli | 则里 | 478×269 | 25 | 65 |
| Chaoli | 朝利 | 478×269 | 36 | 54 |

**Download:** See [data/README.md](../data/README.md) for dataset access.

### Experiment 1: Main Comparison

Compare three configurations on all heritage scenes.

#### Step 1: Run All Experiments

```bash
# Option A: Use batch script (recommended)
python scripts/run_experiments.py run

# Option B: Manual training (all 9 experiments)
for scene in congjiang zeli chaoli; do
    for config in vanilla medium lowmem; do
        python scripts/train.py \
            --config configs/scenes/${scene}_${config}.yaml \
            --output_path output/${scene}_${config}
    done
done
```

**Training time:** ~10-13 minutes per experiment (Medium config)
**Total time:** ~2-3 hours for all 9 experiments

#### Step 2: Evaluate All Models

```bash
# Batch evaluation
python scripts/run_experiments.py collect

# Or manual evaluation
for scene in congjiang zeli chaoli; do
    DATA_PATH=/path/to/${scene}/sparse/0
    for config in vanilla medium lowmem; do
        python scripts/eval.py \
            output/${scene}_${config}/checkpoint_30000.pth \
            $DATA_PATH \
            --resolution auto \
            --json output/${scene}_${config}/eval.json
    done
done
```

#### Step 3: Collect and Analyze Results

```bash
# Generate summary tables
python scripts/paper_figures/generate_paper_tables.py \
    --results output/*/eval.json \
    --output results/paper_tables/
```

### Expected Results (Heritage Scenes)

Average across three scenes (seed 42):

| Config | Gaussians | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Memory (GB) | Time (min) | FPS ↑ |
|--------|-----------|--------|--------|---------|-------------|------------|-------|
| **Vanilla** | 2.337M | 29.728 | 0.9492 | 0.0665 | 4.90 | 13.0 | 237 |
| **Medium** | 1.721M (-26.4%) | 29.463 (-0.265) | 0.9487 | 0.0689 | 3.89 (-20.6%) | 10.2 (-21.3%) | 297 (+25.3%) |
| **Lowmem** | 1.237M (-47.1%) | 28.730 (-0.998) | 0.9448 | 0.0765 | 3.23 (-34.1%) | 9.3 (-28.5%) | 313 (+32.1%) |

**Key findings:**
- Medium: 26.4% size reduction, only 0.265 dB PSNR loss
- Lowmem: 47.1% size reduction, 0.998 dB PSNR loss
- Both configs significantly improve FPS (+25-32%)

### Per-Scene Results

#### Congjiang (从江)

| Config | Gaussians | PSNR | SSIM | LPIPS | Mem (GB) | Time (min) | FPS |
|--------|-----------|------|------|-------|----------|------------|-----|
| Vanilla | 2.345M | 30.154 | 0.9512 | 0.0623 | 5.12 | 13.5 | 234 |
| Medium | 1.734M | 29.887 | 0.9507 | 0.0647 | 4.05 | 10.6 | 294 |
| Lowmem | 1.252M | 29.095 | 0.9472 | 0.0721 | 3.35 | 9.7 | 311 |

#### Zeli (则里)

| Config | Gaussians | PSNR | SSIM | LPIPS | Mem (GB) | Time (min) | FPS |
|--------|-----------|------|------|-------|----------|------------|-----|
| Vanilla | 2.318M | 29.512 | 0.9478 | 0.0687 | 4.78 | 12.8 | 241 |
| Medium | 1.698M | 29.254 | 0.9473 | 0.0712 | 3.81 | 10.1 | 299 |
| Lowmem | 1.213M | 28.587 | 0.9431 | 0.0788 | 3.18 | 9.2 | 316 |

#### Chaoli (朝利)

| Config | Gaussians | PSNR | SSIM | LPIPS | Mem (GB) | Time (min) | FPS |
|--------|-----------|------|------|-------|----------|------------|-----|
| Vanilla | 2.337M | 29.517 | 0.9485 | 0.0685 | 4.80 | 12.7 | 236 |
| Medium | 1.721M | 29.248 | 0.9481 | 0.0708 | 3.81 | 9.9 | 298 |
| Lowmem | 1.245M | 28.508 | 0.9441 | 0.0786 | 3.16 | 9.0 | 312 |

## Mip-NeRF 360 Validation

### Dataset

Validate generalization on Mip-NeRF 360 benchmark:
- **Garden** scene (800×800 resolution)
- **Bicycle** scene (800×800 resolution)

**Download:** See [data/README.md](../data/README.md#mip-nerf-360-dataset) for download instructions.

### Experiment 2: Mip-NeRF 360 Comparison

```bash
# Train on Garden
for config in vanilla medium lowmem; do
    python scripts/train.py \
        --config configs/${config}.yaml \
        --data_path data/mipnerf360/garden/sparse/0 \
        --resolution 800 \
        --output_path output/garden_${config}
done

# Train on Bicycle
for config in vanilla medium lowmem; do
    python scripts/train.py \
        --config configs/${config}.yaml \
        --data_path data/mipnerf360/bicycle/sparse/0 \
        --resolution 800 \
        --output_path output/bicycle_${config}
done

# Evaluate all
for scene in garden bicycle; do
    for config in vanilla medium lowmem; do
        python scripts/eval.py \
            output/${scene}_${config}/checkpoint_30000.pth \
            data/mipnerf360/${scene}/sparse/0 \
            --resolution 800 \
            --json output/${scene}_${config}/eval.json
    done
done
```

### Expected Results (Mip-NeRF 360)

#### Garden Scene

| Config | Gaussians | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|-----------|--------|--------|---------|
| Vanilla | 5.954M | 26.891 | 0.8536 | 0.1121 |
| Medium | 4.555M (-23.5%) | **27.183 (+0.292)** | 0.8578 | 0.1089 |
| Lowmem | 2.980M (-49.9%) | 26.512 (-0.379) | 0.8451 | 0.1187 |

**Key finding:** Medium config **improves** PSNR by 0.292 dB while reducing size by 23.5%.

#### Bicycle Scene

| Config | Gaussians | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|-----------|--------|--------|---------|
| Vanilla | 6.112M | 24.372 | 0.7472 | 0.2185 |
| Medium | 2.683M (-56.1%) | **24.754 (+0.382)** | 0.7589 | 0.2102 |
| Lowmem | 1.512M (-75.3%) | 23.918 (-0.454) | 0.7312 | 0.2301 |

**Key finding:** Medium config **improves** PSNR by 0.382 dB while reducing size by 56.1%.

**Analysis:** On Mip-NeRF 360, conservative threshold filters out over-fitting Gaussians, leading to both smaller models AND better quality.

## Generating Paper Figures

### Figure 3: Resource-Quality Trade-offs

```bash
python scripts/paper_figures/generate_fig3_visual_comparison.py \
    --results results/all_results.json \
    --output figures/figure3_tradeoffs.pdf
```

Generates plots showing:
- (a) Peak GPU Memory vs PSNR
- (b) Training Time vs PSNR

### Figure 4: Visual Quality Comparisons

Already created as PPT for interactive viewing:
- `figures/Figure4_视觉质量对比_可交互.pptx`

To regenerate comparison images:
```bash
python scripts/paper_figures/generate_visual_comparisons.py \
    --scenes congjiang zeli chaoli \
    --configs vanilla medium lowmem \
    --output figures/visual_comparisons/
```

### Figure 5: Mip-NeRF 360 Results

```bash
python scripts/paper_figures/generate_mipnerf360_figure.py \
    --garden_results output/garden_*/eval.json \
    --bicycle_results output/bicycle_*/eval.json \
    --output figures/figure5_mipnerf360.pdf
```

### Paper Tables

Generate all LaTeX tables:
```bash
python scripts/paper_figures/generate_paper_tables.py \
    --results results/all_results.json \
    --output results/paper_tables/
```

Outputs:
- `table1_main_results.tex` - Heritage scenes comparison
- `table2_mipnerf360.tex` - Mip-NeRF 360 validation
- `table3_resource_metrics.tex` - Memory and time breakdown

## Verification and Validation

### Checking Results

**1. Gaussian count matches expectations:**
```bash
# Medium should have ~26% fewer Gaussians than Vanilla
python scripts/extract_gaussian_counts.py \
    output/*/checkpoint_30000.pth
```

**2. Quality metrics within range:**
```bash
# PSNR should be within ±0.5 dB of reported values
python scripts/compare_metrics.py \
    --your_results output/*/eval.json \
    --paper_results results/paper_results.json
```

**3. Training logs:**
```bash
# Check training curves
grep "Iteration.*PSNR" output/congjiang_medium/train.log
```

### Common Variations

Results may vary slightly due to:
1. **Hardware differences** - GPU model affects speed, not quality
2. **PyTorch version** - Minor numerical differences
3. **CUDA version** - Rounding differences in CUDA operations
4. **Random seed** - Use `--seed 42` for exact reproduction

**Acceptable ranges:**
- PSNR: ±0.3 dB
- SSIM: ±0.005
- Gaussian count: ±5%
- Memory: ±10% (hardware-dependent)

## Reproducing Specific Results

### Paper Table 1 (Heritage Scenes Main Results)

```bash
# Run experiments with seed 42
export SEED=42

for scene in congjiang zeli chaoli; do
    for config in vanilla medium lowmem; do
        python scripts/train.py \
            --config configs/scenes/${scene}_${config}.yaml \
            --seed $SEED \
            --output_path output/seed42/${scene}_${config}
        
        python scripts/eval.py \
            output/seed42/${scene}_${config}/checkpoint_30000.pth \
            /data/${scene}/sparse/0 \
            --json output/seed42/${scene}_${config}/eval.json
    done
done

# Generate table
python scripts/paper_figures/generate_paper_tables.py \
    --results output/seed42/*/eval.json \
    --output results/table1_reproduction.tex
```

### Paper Figure 3 (Trade-off Analysis)

```bash
# Collect all metrics
python scripts/run_experiments.py collect

# Generate figure
python scripts/paper_figures/generate_fig3_tradeoffs.py \
    --results results/all_results.json \
    --output figures/figure3_reproduction.pdf
```

Compare with paper Figure 3:
- Memory vs PSNR should show Medium at (3.89 GB, 29.463)
- Time vs PSNR should show Medium at (10.2 min, 29.463)

## Troubleshooting

### Results Don't Match Paper

**Problem:** PSNR differs by >0.5 dB.

**Solutions:**
1. Check data: Verify COLMAP reconstruction matches expected format
2. Check config: Ensure using correct configuration file
3. Check seed: Use `--seed 42` for exact reproduction
4. Check resolution: Verify training resolution matches scene native resolution

### Out of Memory

**Problem:** GPU OOM during Vanilla config training.

**Solution:** This is expected on <12GB GPUs. Use Medium or Lowmem configs instead.

### Training Takes Too Long

**Problem:** Training exceeds expected time significantly.

**Solution:**
1. Check GPU utilization (`nvidia-smi`)
2. Ensure CUDA is properly installed
3. Use `sparse_adam` optimizer (Medium/Lowmem configs)

## Beyond Paper Experiments

### Testing on Your Own Scenes

1. Prepare COLMAP reconstruction
2. Start with Medium config
3. Adjust parameters based on results

```bash
# Quick test
python scripts/train.py --config configs/medium.yaml \
    --data_path /data/my_scene/sparse/0 \
    --output_path output/my_scene_medium

python scripts/eval.py \
    output/my_scene_medium/checkpoint_30000.pth \
    /data/my_scene/sparse/0 \
    --json output/my_scene_medium/eval.json
```

### Parameter Exploration

Explore different gradient thresholds:
```bash
for thresh in 0.00020 0.00022 0.00025 0.00028 0.00030; do
    python scripts/train.py --config configs/medium.yaml \
        --grad_threshold $thresh \
        --data_path /data/scene/sparse/0 \
        --output_path output/sweep_thresh_${thresh}
done
```

## Citation

If you use these experiments or reproduce our results, please cite:

```bibtex
@article{tao2024resource,
  title   = {Resource-Efficient 3D Gaussian Splatting for Cultural Heritage
             Digitalization: A Training Strategy Based on Conservative
             Gradient Thresholds},
  author  = {Tao, Jiaxing and Zhou, Yuhan and Huang, Wantao},
  journal = {The Visual Computer},
  year    = {2024}
}
```

## Support

For issues with experiment reproduction:
1. Check [GitHub Issues](https://github.com/autumn119/resource-efficient-3dgs/issues)
2. Provide:
   - Your eval.json files
   - Training logs
   - System info (GPU, CUDA, PyTorch versions)
   - Commands used
