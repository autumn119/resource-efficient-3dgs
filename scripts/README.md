# Scripts Directory

Experiment and utility scripts for training, evaluation, and analysis.

## Core Scripts

### train.py

Training wrapper with time and memory tracking.

**Usage:**
```bash
python scripts/train.py \
    --config configs/medium.yaml \
    --data_path /path/to/scene/sparse/0 \
    --output_path output/my_scene
```

Wraps `towergs.train.main()` and adds:
- Wall-clock time measurement
- Peak GPU memory tracking
- Automatic checkpoint saving

### eval.py

Evaluation script for trained models.

**Usage:**
```bash
python scripts/eval.py \
    <checkpoint_path> \
    <data_path> \
    --resolution 800 \
    --json results.json
```

Computes:
- PSNR, SSIM, LPIPS (quality metrics)
- Rendering FPS (speed metric)
- Per-view statistics

### run_experiments.py

Batch experiment runner for reproducing paper results.

**Commands:**
```bash
# Check configuration
python scripts/run_experiments.py check

# Generate configs
python scripts/run_experiments.py configs

# Run all experiments
python scripts/run_experiments.py run

# Collect results
python scripts/run_experiments.py collect
```

Manages:
- 9 experiments (3 scenes × 3 configs)
- Sequential training (for fair timing)
- Result aggregation

### extract_gaussian_counts.py

Extract Gaussian count from checkpoints.

**Usage:**
```bash
python scripts/extract_gaussian_counts.py output/*/checkpoint_30000.pth
```

Useful for verifying model sizes.

## Paper Figures

Scripts for generating paper visualizations (in `paper_figures/`):

### generate_paper_tables.py

Generate LaTeX tables from results.

```bash
python scripts/paper_figures/generate_paper_tables.py \
    --results results/all_results.json \
    --output results/paper_tables/
```

### generate_fig1_training_curves.py

Training curves visualization.

### generate_fig2_memory.py

Memory consumption plots.

### generate_fig3_visual_comparison.py

Visual quality comparisons.

## Utility Scripts

### verify_dataset.py (Coming Soon)

Verify dataset integrity.

```bash
python scripts/verify_dataset.py --data_path /path/to/scene
```

### compare_results.py (Coming Soon)

Compare your results with paper results.

```bash
python scripts/compare_results.py \
    --your_results output/*/eval.json \
    --paper_results results/paper_results.json
```

## Adding Your Own Scripts

Place custom scripts here and document their usage:

```python
#!/usr/bin/env python3
"""
My custom script for analyzing X.
"""
import sys
from pathlib import Path

# Add towergs to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from towergs.core.gaussian import GaussianModel
# ... your code ...

if __name__ == "__main__":
    main()
```

## See Also

- [Usage Guide](../docs/USAGE.md)
- [Experiment Reproduction](../docs/EXPERIMENTS.md)
