# Resource-Efficient 3D Gaussian Splatting

[![Paper](https://img.shields.io/badge/Paper-DOI-red)](https://doi.org/10.1007/s00371-024-xxxxx-x)
[![Journal](https://img.shields.io/badge/Journal-TVC-blue)](https://www.springer.com/journal/371)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://autumn119.github.io/resource-efficient-3dgs)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Official implementation of "Resource-Efficient 3D Gaussian Splatting for Cultural Heritage Digitalization: A Training Strategy Based on Conservative Gradient Thresholds"**

*Published in [The Visual Computer](https://www.springer.com/journal/371), 2024*

**Authors:** Jiaxing Tao<sup>1</sup>, Yuhan Zhou<sup>2</sup>, Wantao Huang<sup>1,✉</sup>  
**Affiliations:** <sup>1</sup>Kaili University, <sup>2</sup>Guizhou Minzu University

---

## Overview

We present a resource-efficient training strategy for 3D Gaussian Splatting (3DGS) that achieves **26.4% model size reduction**, **20.6% memory savings**, and **21.3% faster training** while maintaining—and sometimes improving—reconstruction quality. Our approach is based on a simple yet effective principle: **conservative gradient threshold adjustment**.

### Key Results

- 📉 **26.4% fewer Gaussians** (Medium config) with only **0.265 dB PSNR loss**
- 💾 **20.6% peak GPU memory reduction** (from 4.90 GB to 3.89 GB average)
- ⚡ **21.3% training time reduction** (from 13.0 to 10.2 minutes average)
- 🚀 **25.3% FPS improvement** (from 237 to 297 FPS average)
- ✨ On Mip-NeRF 360: **23-56% size reduction with 0.29-0.38 dB PSNR improvement**

### Core Innovation

**Single-parameter adjustment:** Increase gradient threshold from baseline `0.0002` to:
- `0.00025` (**Medium** config, recommended): Balanced efficiency-quality trade-off
- `0.0003` (**Lowmem** config, aggressive): Maximum resource savings

This conservative threshold requires stronger gradient signals before triggering clone/split operations, reducing over-fitting and unnecessary Gaussian proliferation.

---

## Installation

### Prerequisites

- Linux or Windows with WSL2
- Python 3.8+
- CUDA 11.8+ (for GPU acceleration)
- Conda (recommended)

### Quick Start

```bash
# Clone repository
git clone https://github.com/autumn119/resource-efficient-3dgs.git
cd resource-efficient-3dgs

# Create conda environment
conda create -n re3dgs python=3.8
conda activate re3dgs

# Install PyTorch with CUDA 11.8
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install -r requirements.txt

# Install TowerGS (our 3DGS implementation)
pip install -e .
```

**Detailed installation instructions:** [docs/INSTALL.md](docs/INSTALL.md)

---

## Usage

### Training

#### Using Configuration Files (Recommended)

```bash
# Medium configuration (balanced efficiency-quality)
python -m towergs.train \
    --config configs/medium.yaml \
    --data_path <path_to_scene>/sparse/0 \
    --output_path output/my_scene_medium

# Lowmem configuration (aggressive resource saving)
python -m towergs.train \
    --config configs/lowmem.yaml \
    --data_path <path_to_scene>/sparse/0 \
    --output_path output/my_scene_lowmem

# Vanilla configuration (baseline)
python -m towergs.train \
    --config configs/vanilla.yaml \
    --data_path <path_to_scene>/sparse/0 \
    --output_path output/my_scene_vanilla
```

#### Direct Parameter Override

```bash
python -m towergs.train \
    --data_path <path_to_scene>/sparse/0 \
    --output_path output/my_scene \
    --grad_threshold 0.00025 \
    --max_gaussians 2000000 \
    --iterations 30000
```

### Evaluation

```bash
python scripts/eval.py \
    <checkpoint_path> \
    <data_path> \
    --resolution 800 \
    --json results.json
```

### Rendering

```bash
# Use the interactive viewer
python -m towergs.viewer --model_path <trained_model> --source_path <scene_data>
```

**Complete usage guide:** [docs/USAGE.md](docs/USAGE.md)

---

## Configuration Files

Pre-configured YAML files for all experiments:

```
configs/
├── vanilla.yaml          # Baseline (official 3DGS parameters)
├── medium.yaml           # Our method (recommended)
├── lowmem.yaml           # Aggressive resource saving
└── scenes/               # Scene-specific configs
    ├── congjiang.yaml
    ├── zeli.yaml
    └── chaoli.yaml
```

**Configuration documentation:** [configs/README.md](configs/README.md)

---

## Reproducing Paper Results

### Heritage Scenes

```bash
# Run all experiments (Vanilla, Medium, Lowmem × 3 scenes)
python scripts/run_experiments.py run

# Collect results
python scripts/run_experiments.py collect

# Results will be saved to results/all_results.json
```

### Mip-NeRF 360 Validation

```bash
# Download Mip-NeRF 360 dataset
bash data/download_mipnerf360.sh

# Run experiments
python scripts/run_mipnerf360.py

# Generate comparison figures
python scripts/generate_comparison_figures.py
```

**Detailed reproduction guide:** [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)

---

## Project Structure

```
resource-efficient-3dgs/
├── towergs/              # Core 3DGS implementation
│   ├── core/            # Gaussian primitives, rasterization
│   ├── training/        # Training loop, densification, pruning
│   ├── config/          # Configuration management
│   └── utils/           # Utilities (metrics, visualization)
├── scripts/             # Training, evaluation, experiments
├── configs/             # Configuration files
├── docs/                # Documentation
├── data/                # Dataset preparation scripts
└── results/             # Experiment outputs
```

---

## Key Features

### 1. Conservative Gradient Threshold
- **What**: Increase gradient threshold from 0.0002 to 0.00025/0.0003
- **Why**: Filters weak gradients, reduces over-fitting Gaussians
- **Result**: 26.4% size reduction with minimal quality loss

### 2. Capacity Limit (Safety Bound)
- **What**: Hard upper bound on Gaussian count (2M/1.5M)
- **Why**: Prevents memory overflow on complex scenes
- **When**: Rarely triggered; threshold control is primary

### 3. Extended Densification Window
- **What**: Densify until 25,000 iterations (vs 15,000 baseline)
- **Why**: Compensates for conservative threshold
- **Impact**: Maintains refinement capability

### 4. Continued Opacity Reset
- **What**: Reset opacity every 3000 iterations until iteration 15,000
- **Why**: Removes low-contribution Gaussians throughout training
- **Synergy**: Works with conservative threshold

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{tao2024resource,
  title   = {Resource-Efficient 3D Gaussian Splatting for Cultural Heritage
             Digitalization: A Training Strategy Based on Conservative
             Gradient Thresholds},
  author  = {Tao, Jiaxing and Zhou, Yuhan and Huang, Wantao},
  journal = {The Visual Computer},
  year    = {2024},
  doi     = {10.1007/s00371-024-xxxxx-x}
}
```

---

## Dataset

### Cultural Heritage Scenes

Three outdoor heritage sites from ethnic minority villages in China:
- **Congjiang (从江)**: Traditional drum tower, 90 views, 479×269 resolution
- **Zeli (则里)**: Stone-paved village streets, 65 views, 478×269 resolution
- **Chaoli (朝利)**: Wooden residential structures, 54 views, 478×269 resolution

**Dataset preparation:** [data/README.md](data/README.md)

### Mip-NeRF 360

We validate on Garden and Bicycle scenes at 800×800 resolution.

---

## Comparison with Baseline

| Metric | Vanilla | Medium | Lowmem |
|--------|---------|--------|--------|
| **Model Size** | 2.337M | 1.721M (−26.4%) | 1.237M (−47.1%) |
| **Peak Memory** | 4.90 GB | 3.89 GB (−20.6%) | 3.23 GB (−34.1%) |
| **Training Time** | 13.0 min | 10.2 min (−21.3%) | 9.3 min (−28.5%) |
| **PSNR** | 29.728 | 29.463 (−0.265) | 28.730 (−0.998) |
| **FPS** | 237 | 297 (+25.3%) | 313 (+32.1%) |

*Average across three heritage scenes (seed 42)*

---

## Acknowledgments

This work builds upon:
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) by Kerbl et al.
- [Mip-NeRF 360 Dataset](https://jonbarron.info/mipnerf360/) by Barron et al.

We thank the anonymous reviewers for their constructive feedback.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Contact

- **Wantao Huang** (Corresponding Author): [wantao.huang@kaili.edu.cn](mailto:wantao.huang@kaili.edu.cn)
- **Project Page**: [https://autumn119.github.io/resource-efficient-3dgs](https://autumn119.github.io/resource-efficient-3dgs)
- **Issues**: [GitHub Issues](https://github.com/autumn119/resource-efficient-3dgs/issues)

---

## Implementation Notes

**Core features (fully implemented):**
- Gradient threshold adjustment (main contribution)
- Sparse Adam optimizer with FP16
- Opacity reset with momentum zeroing
- Capacity limits for resource efficiency

**Note:** Some auxiliary features in the codebase (e.g., PixelSplat/Visual Hull augmentation in `towergs/initialization/`) are framework placeholders and disabled by default. The paper's results are based solely on the gradient threshold strategy. All experiments are fully reproducible with the provided configurations.

---

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=autumn119/resource-efficient-3dgs&type=Date)](https://star-history.com/#autumn119/resource-efficient-3dgs&Date)
