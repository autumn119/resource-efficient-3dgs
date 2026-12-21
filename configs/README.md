# Configuration Files

This directory contains configuration files for training Resource-Efficient 3DGS.

## Quick Start

### Using Pre-defined Configurations

**Recommended (Medium config):**
```bash
python scripts/train.py --config configs/medium.yaml \
    --data_path /path/to/your/scene \
    --output_path output/your_scene_medium
```

**Baseline (Vanilla config):**
```bash
python scripts/train.py --config configs/vanilla.yaml \
    --data_path /path/to/your/scene \
    --output_path output/your_scene_vanilla
```

**Aggressive savings (Lowmem config):**
```bash
python scripts/train.py --config configs/lowmem.yaml \
    --data_path /path/to/your/scene \
    --output_path output/your_scene_lowmem
```

## Configuration Files

### Generic Templates

| File | Description | Use Case |
|------|-------------|----------|
| `vanilla.yaml` | Official 3DGS baseline parameters | Comparison baseline, maximum quality |
| `medium.yaml` | **Our method (recommended)** | Balanced efficiency-quality trade-off |
| `lowmem.yaml` | Aggressive resource savings | Resource-constrained environments |

### Scene-Specific Examples

The `scenes/` directory contains example configurations for specific datasets:
- `congjiang_*.yaml` - Heritage scene configurations (479×269 resolution)

These serve as templates showing how to adapt the generic configs to specific scenes.

## Key Parameters

### Core Training Parameters

| Parameter | Vanilla | Medium | Lowmem | Description |
|-----------|---------|--------|--------|-------------|
| `grad_threshold` | 0.0002 | **0.00025** | **0.0003** | Gradient threshold for densification |
| `max_gaussians` | 5000000 | **2000000** | **1500000** | Capacity limit (safety bound) |
| `optimizer_type` | default | **sparse_adam** | **sparse_adam** | Optimizer (sparse_adam saves memory) |
| `end_iter` | 15000 | 15000 | 15000 | Densification end iteration |
| `iterations` | 30000 | 30000 | 30000 | Total training iterations |

### What You Need to Modify

For your own scenes, adjust these parameters:

```yaml
scene_name: your_scene_name         # Scene identifier
data_path: /path/to/sparse/0        # COLMAP sparse reconstruction path
output_path: output/your_scene      # Output directory
render:
  resolution: 800                   # Training resolution (native or downscaled)
```

## Creating Custom Configurations

### Option 1: Modify Generic Template

1. Copy a generic template:
   ```bash
   cp configs/medium.yaml configs/my_scene.yaml
   ```

2. Edit scene-specific parameters:
   ```yaml
   scene_name: my_scene
   data_path: /data/my_scene/sparse/0
   render:
     resolution: 1024  # Your scene resolution
   ```

3. Train:
   ```bash
   python scripts/train.py --config configs/my_scene.yaml
   ```

### Option 2: Override Parameters

Override individual parameters without creating a new config:

```bash
python scripts/train.py --config configs/medium.yaml \
    --data_path /path/to/scene \
    --resolution 1024 \
    --grad_threshold 0.00028  # Custom threshold
```

## Parameter Tuning Guide

### Gradient Threshold

**What it does:** Controls when Gaussians are cloned or split during densification.

| Value | Effect | Use When |
|-------|--------|----------|
| 0.0002 | Aggressive (baseline) | Maximum quality, unlimited resources |
| 0.00025 | **Conservative (recommended)** | Balanced efficiency-quality |
| 0.0003 | Very conservative | Limited memory/time, acceptable quality loss |
| 0.00035+ | Too conservative | Likely under-reconstructed |

**Tuning advice:**
- Start with 0.00025 (Medium)
- If memory still insufficient: increase to 0.00028 or 0.0003
- If quality degradation too severe: decrease to 0.00022

### Capacity Limit

**What it does:** Hard upper bound on Gaussian count (safety mechanism).

| Value | Effect | Use When |
|-------|--------|----------|
| 5000000 | Effectively unlimited | Baseline comparison |
| 2000000 | **Medium constraint** | 10-12GB GPU memory |
| 1500000 | Strict constraint | 8-10GB GPU memory |

**Tuning advice:**
- Gradient threshold is the primary control
- Capacity limit rarely triggers if threshold is set appropriately
- Set capacity ~20-30% higher than expected final Gaussian count

### Optimizer Type

| Type | Memory | Speed | Use When |
|------|--------|-------|----------|
| `default` | Standard | Standard | Baseline, unlimited memory |
| `sparse_adam` | **Lower FP16 momentum** | Comparable | Memory-constrained training |

## Configuration Structure

Full configuration file structure:

```yaml
scene_name: string             # Scene identifier
data_path: string              # COLMAP sparse/0 directory
output_path: string            # Output directory

render:
  resolution: int              # Training resolution

optimization:
  iterations: int              # Total iterations (default: 30000)
  scale_position_lr_by_extent: bool  # LR scaling (default: true)
  optimizer_type: string       # "default" or "sparse_adam"

densification:
  interval: int                # Densification interval (default: 100)
  start_iter: int              # Start iteration (default: 500)
  end_iter: int                # End iteration (default: 15000)
  grad_threshold: float        # ★ KEY PARAMETER
  max_gaussians: int           # ★ Capacity limit
  densifier_type: string       # "vanilla" (default)

opacity_reset:
  interval: int                # Reset interval (default: 3000)
  value: float                 # Reset value (default: 0.01)
  zero_momentum_on_reset: bool # Zero momentum (default: true)
  stop_reset_after_densify: bool  # Stop after densification (default: true)

sdf:
  enabled: bool                # SDF initialization (default: false)

enable_initial_augment: bool   # Data augmentation (default: false)
vanilla_init: bool             # Initialization strategy (optional)
```

## Troubleshooting

**Out of memory during training:**
- Increase `grad_threshold` (e.g., 0.00025 → 0.0003)
- Decrease `max_gaussians` (e.g., 2M → 1.5M)
- Use `sparse_adam` optimizer

**Quality too low:**
- Decrease `grad_threshold` (e.g., 0.00025 → 0.00022)
- Increase `max_gaussians` if hitting capacity limit
- Check data quality and camera calibration

**Training too slow:**
- Use `sparse_adam` optimizer (FP16 momentum)
- Reduce training resolution (affects quality)
- Decrease densification window (may affect quality)

## See Also

- [Installation Guide](../docs/INSTALL.md)
- [Usage Guide](../docs/USAGE.md)
- [Experiment Reproduction](../docs/EXPERIMENTS.md)
