# Usage Guide

Complete guide for training, evaluating, and rendering with Resource-Efficient 3DGS.

## Quick Start

### Train a Model (Medium Config - Recommended)

```bash
python scripts/train.py \
    --config configs/medium.yaml \
    --data_path /path/to/your/scene/sparse/0 \
    --output_path output/my_scene_medium
```

### Evaluate Trained Model

```bash
python scripts/eval.py \
    output/my_scene_medium/checkpoint_30000.pth \
    /path/to/your/scene/sparse/0 \
    --resolution 800 \
    --json output/my_scene_medium/eval_results.json
```

### Results

Check outputs in `output/my_scene_medium/`:
- `checkpoint_30000.pth` - Final trained model
- `eval_results.json` - Evaluation metrics (PSNR, SSIM, LPIPS, FPS)
- Training logs and statistics

## Training

### Basic Training Command

```bash
python scripts/train.py --config <config_file> --data_path <scene_path>
```

### Configuration Files

Use pre-defined configurations:

| Config | Command | Use Case |
|--------|---------|----------|
| **Medium** (recommended) | `--config configs/medium.yaml` | Balanced efficiency-quality |
| Vanilla (baseline) | `--config configs/vanilla.yaml` | Maximum quality, unlimited resources |
| Lowmem (aggressive) | `--config configs/lowmem.yaml` | Extreme resource constraints |

### Command-Line Arguments

Override config parameters on command line:

```bash
python scripts/train.py \
    --config configs/medium.yaml \
    --data_path /data/my_scene/sparse/0 \
    --output_path output/my_scene \
    --resolution 1024 \
    --grad_threshold 0.00028 \
    --max_gaussians 1800000
```

**Key arguments:**
- `--data_path` - Path to COLMAP sparse reconstruction (`sparse/0` directory)
- `--output_path` - Where to save checkpoints and logs
- `--resolution` - Training resolution (native or downscaled)
- `--grad_threshold` - Densification gradient threshold (0.00025 for Medium)
- `--max_gaussians` - Capacity limit (2M for Medium)

### Training from Scratch

**Step 1: Prepare data** (see [Data Preparation](#data-preparation))

**Step 2: Choose configuration**
```bash
# For balanced results (recommended)
CONFIG=configs/medium.yaml

# For baseline comparison
CONFIG=configs/vanilla.yaml

# For memory-constrained training
CONFIG=configs/lowmem.yaml
```

**Step 3: Start training**
```bash
python scripts/train.py \
    --config $CONFIG \
    --data_path /data/my_scene/sparse/0 \
    --output_path output/my_scene_$(basename $CONFIG .yaml)
```

**Step 4: Monitor training**
```bash
# Training prints progress every 100 iterations
# Check logs in output directory
tail -f output/my_scene_medium/train.log
```

### Training Output

Training creates the following in `output_path`:

```
output/my_scene_medium/
├── checkpoint_7000.pth      # Checkpoint at 7k iterations
├── checkpoint_15000.pth     # Checkpoint at 15k (densification end)
├── checkpoint_30000.pth     # Final checkpoint
├── train.log                # Training log
├── config.yaml              # Copy of configuration used
└── point_cloud/
    └── final.ply            # Final Gaussian point cloud (if save_ply=true)
```

### Resuming Training

Training saves checkpoints automatically. To resume:

```bash
python scripts/train.py \
    --config configs/medium.yaml \
    --resume output/my_scene_medium/checkpoint_15000.pth \
    --data_path /data/my_scene/sparse/0
```

## Evaluation

### Basic Evaluation

```bash
python scripts/eval.py \
    <checkpoint_path> \
    <data_path> \
    --resolution <resolution> \
    --json <output_json>
```

### Full Example

```bash
python scripts/eval.py \
    output/my_scene_medium/checkpoint_30000.pth \
    /data/my_scene/sparse/0 \
    --resolution 800 \
    --json output/my_scene_medium/eval.json \
    --n_views 0  # 0 = all test views
```

### Evaluation Output

The JSON file contains:
```json
{
  "ckpt": "path/to/checkpoint",
  "iteration": 30000,
  "n_gaussians": 1721000,
  "resolution": 800,
  "n_views": 54,
  "psnr": 29.463,
  "ssim": 0.9487,
  "lpips": 0.0689,
  "render_fps": 297.3,
  "per_view": [...]
}
```

**Metrics:**
- **PSNR** - Peak Signal-to-Noise Ratio (higher is better)
- **SSIM** - Structural Similarity Index (0-1, higher is better)
- **LPIPS** - Learned Perceptual Image Patch Similarity (lower is better)
- **FPS** - Rendering frames per second (higher is better)

### Comparing Configurations

Evaluate all three configs on the same scene:

```bash
# Train all configs
for config in vanilla medium lowmem; do
    python scripts/train.py \
        --config configs/${config}.yaml \
        --data_path /data/my_scene/sparse/0 \
        --output_path output/my_scene_${config}
done

# Evaluate all
for config in vanilla medium lowmem; do
    python scripts/eval.py \
        output/my_scene_${config}/checkpoint_30000.pth \
        /data/my_scene/sparse/0 \
        --resolution 800 \
        --json output/my_scene_${config}/eval.json
done

# Compare results
python scripts/compare_results.py \
    output/my_scene_vanilla/eval.json \
    output/my_scene_medium/eval.json \
    output/my_scene_lowmem/eval.json
```

## Rendering

### Render Test Views

```bash
python scripts/render.py \
    --model_path output/my_scene_medium/checkpoint_30000.pth \
    --source_path /data/my_scene \
    --resolution 800 \
    --output renders/my_scene_medium
```

This renders all test views and saves as images.

### Render Specific Views

```bash
python scripts/render.py \
    --model_path output/my_scene_medium/checkpoint_30000.pth \
    --source_path /data/my_scene \
    --views 0 5 10 15  # Specific view indices
    --output renders/selected_views
```

## Data Preparation

### Input Format

Resource-Efficient 3DGS requires COLMAP sparse reconstruction:

```
your_scene/
├── images/              # Input images
│   ├── IMG_0001.jpg
│   ├── IMG_0002.jpg
│   └── ...
└── sparse/
    └── 0/               # COLMAP reconstruction
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

### Creating COLMAP Reconstruction

If you have raw images:

```bash
# Install COLMAP first
# Ubuntu: sudo apt-get install colmap

# Run COLMAP reconstruction
colmap automatic_reconstructor \
    --workspace_path /data/my_scene \
    --image_path /data/my_scene/images \
    --quality high
```

See [data/README.md](../data/README.md) for detailed instructions.

### Splitting Train/Test

TowerGS uses COLMAP's train/test split:
- By default, every 8th image is a test view
- Customizable in data loading code

## Batch Experiments

### Run Multiple Experiments

Use the experiment runner:

```bash
python scripts/run_experiments.py run
```

This trains all configurations on all scenes defined in the script.

### Collect Results

```bash
python scripts/run_experiments.py collect
```

Aggregates all results into `results/all_results.json` and summary tables.

## Common Workflows

### Workflow 1: Quick Test on New Scene

```bash
# 1. Prepare data (COLMAP reconstruction)
# 2. Train with Medium config (balanced)
python scripts/train.py --config configs/medium.yaml \
    --data_path /data/new_scene/sparse/0 \
    --output_path output/new_scene_medium

# 3. Evaluate
python scripts/eval.py \
    output/new_scene_medium/checkpoint_30000.pth \
    /data/new_scene/sparse/0 \
    --resolution 800 \
    --json output/new_scene_medium/eval.json

# 4. Check results
cat output/new_scene_medium/eval.json
```

### Workflow 2: Baseline Comparison

```bash
# Train both Vanilla and Medium
python scripts/train.py --config configs/vanilla.yaml \
    --data_path /data/scene/sparse/0 \
    --output_path output/scene_vanilla

python scripts/train.py --config configs/medium.yaml \
    --data_path /data/scene/sparse/0 \
    --output_path output/scene_medium

# Evaluate both
python scripts/eval.py output/scene_vanilla/checkpoint_30000.pth \
    /data/scene/sparse/0 --json output/scene_vanilla/eval.json

python scripts/eval.py output/scene_medium/checkpoint_30000.pth \
    /data/scene/sparse/0 --json output/scene_medium/eval.json

# Compare
# Medium should show: -26% Gaussians, -20% memory, -0.3 dB PSNR
```

### Workflow 3: Parameter Tuning

```bash
# Test different gradient thresholds
for thresh in 0.00020 0.00025 0.00030; do
    python scripts/train.py --config configs/medium.yaml \
        --data_path /data/scene/sparse/0 \
        --output_path output/scene_thresh_${thresh} \
        --grad_threshold ${thresh}
done

# Evaluate all
for thresh in 0.00020 0.00025 0.00030; do
    python scripts/eval.py \
        output/scene_thresh_${thresh}/checkpoint_30000.pth \
        /data/scene/sparse/0 \
        --json output/scene_thresh_${thresh}/eval.json
done
```

## Tips and Best Practices

### 1. Start with Medium Config

Always start with `configs/medium.yaml`:
- Good balance of efficiency and quality
- 26% model size reduction with minimal quality loss
- Works for most scenes

### 2. Monitor GPU Memory

```bash
# Watch GPU usage during training
watch -n 1 nvidia-smi
```

If OOM:
- Increase `grad_threshold` (0.00025 → 0.0003)
- Decrease `max_gaussians` (2M → 1.5M)
- Use Lowmem config

### 3. Check Densification Progress

Training logs show Gaussian count at each checkpoint:
```
Iteration 7000: 1,234,567 Gaussians
Iteration 15000: 1,721,000 Gaussians (densification ended)
Iteration 30000: 1,718,432 Gaussians (after pruning)
```

If final count hits `max_gaussians` limit, increase threshold.

### 4. Quality vs Efficiency Trade-off

| Priority | Config | Threshold | Capacity |
|----------|--------|-----------|----------|
| **Maximum quality** | Vanilla | 0.0002 | 5M |
| **Balanced** ★ | Medium | 0.00025 | 2M |
| **Maximum efficiency** | Lowmem | 0.0003 | 1.5M |
| **Custom** | Edit YAML | 0.00022-0.0003 | 1.5M-3M |

### 5. Resolution Guidelines

Training resolution affects:
- Quality (higher = better)
- Memory (higher = more)
- Speed (higher = slower)

**Recommendations:**
- **Native resolution** if ≤800px and GPU memory allows
- **Downscale to 800px** for larger images
- **Test at multiple resolutions** to find optimal trade-off

## Troubleshooting

### Training Crashes

**Problem:** Out of memory during training.

**Solution:**
1. Use Medium config instead of Vanilla
2. Increase `grad_threshold` (makes training more conservative)
3. Decrease `max_gaussians` (hard limit on model size)
4. Reduce training resolution

### Poor Quality

**Problem:** PSNR much lower than expected.

**Solution:**
1. Check data quality (COLMAP reconstruction)
2. Use Vanilla config for comparison
3. Decrease `grad_threshold` (allow more Gaussians)
4. Check if hitting capacity limit (increase `max_gaussians`)

### Slow Training

**Problem:** Training takes too long.

**Solution:**
1. Use `sparse_adam` optimizer (Medium/Lowmem configs)
2. Check GPU utilization (`nvidia-smi`)
3. Reduce training resolution (affects quality)

## Advanced Usage

### Custom Densification Strategy

Edit configuration:
```yaml
densification:
  interval: 100          # Try 50 or 200
  start_iter: 500       # Earlier = more refinement
  end_iter: 15000       # Later = longer densification
  grad_threshold: 0.00025  # Core parameter
```

### Custom Opacity Reset

```yaml
opacity_reset:
  interval: 3000        # More frequent = more aggressive pruning
  value: 0.01           # Lower = more aggressive
  stop_reset_after_densify: false  # Continue reset after 15k
```

### Export PLY for Visualization

```bash
python towergs/export_ply.py \
    --checkpoint output/my_scene/checkpoint_30000.pth \
    --output my_scene.ply
```

View with:
- [CloudCompare](https://www.danielgm.net/cc/)
- [MeshLab](https://www.meshlab.net/)
- [Blender](https://www.blender.org/)

## See Also

- [Installation Guide](INSTALL.md)
- [Experiment Reproduction](EXPERIMENTS.md)
- [Configuration Guide](../configs/README.md)
- [Data Preparation](../data/README.md)
