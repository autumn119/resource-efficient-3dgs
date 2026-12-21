# Installation Guide

Complete instructions for installing Resource-Efficient 3DGS.

## System Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA support (8GB+ VRAM recommended)
- **RAM**: 16GB+ system memory
- **Storage**: 10GB+ free disk space

### Software
- **OS**: Linux (Ubuntu 18.04+) or Windows with WSL2
- **CUDA**: 11.8 or higher
- **Python**: 3.8, 3.9, or 3.10
- **Git**: For cloning repository

## Installation Steps

### 1. Clone Repository

```bash
git clone https://github.com/autumn119/resource-efficient-3dgs.git
cd resource-efficient-3dgs
```

### 2. Create Conda Environment

```bash
# Create environment
conda create -n re3dgs python=3.8
conda activate re3dgs
```

### 3. Install PyTorch with CUDA

**For CUDA 11.8:**
```bash
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
```

**For CUDA 12.1:**
```bash
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
```

Verify PyTorch installation:
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

Expected output:
```
PyTorch: 2.x.x+cuXXX
CUDA available: True
```

### 4. Install Standard Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- numpy, Pillow, tqdm (utilities)
- plyfile, opencv-python (I/O)
- lpips, scikit-image (metrics)
- pyyaml, scipy, matplotlib (processing)

### 5. Install 3DGS-Specific Dependencies

These packages require compilation and are not on PyPI.

#### Option A: Install from Source (Recommended)

**diff-gaussian-rasterization:**
```bash
git clone https://github.com/graphdeco-inria/diff-gaussian-rasterization.git
cd diff-gaussian-rasterization
python setup.py install
cd ..
```

**simple-knn:**
```bash
git clone https://github.com/camenduru/simple-knn.git
cd simple-knn
python setup.py install
cd ..
```

#### Option B: Pre-built Wheels (If Available)

Check if community-built wheels are available for your PyTorch/CUDA version:
```bash
# Example (check for latest versions)
pip install diff-gaussian-rasterization --extra-index-url https://...
```

### 6. Install TowerGS Package

Install the project in development mode:
```bash
pip install -e .
```

This makes the `towergs` package available system-wide.

### 7. Verify Installation

Run the test script:
```bash
python -c "
import torch
import towergs
from towergs.core.gaussian import GaussianModel
from towergs.core.renderer import render_gaussian_splatting
print('✓ All imports successful')
print(f'✓ PyTorch {torch.__version__}')
print(f'✓ CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✓ CUDA device: {torch.cuda.get_device_name(0)}')
"
```

Expected output:
```
✓ All imports successful
✓ PyTorch 2.x.x
✓ CUDA available: True
✓ CUDA device: NVIDIA GeForce RTX ...
```

## Troubleshooting

### CUDA Version Mismatch

**Problem:** PyTorch CUDA version doesn't match system CUDA.

**Solution:** This is usually fine. PyTorch bundles its own CUDA runtime. Ensure:
```bash
# Check system CUDA
nvcc --version

# Check PyTorch CUDA
python -c "import torch; print(torch.version.cuda)"
```

They don't need to match exactly, but should be compatible (e.g., system CUDA 12.1 works with PyTorch CUDA 11.8).

### diff-gaussian-rasterization Build Errors

**Problem:** Compilation fails with CUDA errors.

**Solution:**
```bash
# Set CUDA_HOME environment variable
export CUDA_HOME=/usr/local/cuda-11.8  # Adjust to your CUDA path

# Ensure nvcc is in PATH
export PATH=$CUDA_HOME/bin:$PATH

# Try building again
cd diff-gaussian-rasterization
python setup.py install
```

**Problem:** `nvcc not found`

**Solution:** Install CUDA Toolkit:
```bash
# Ubuntu/Debian
sudo apt-get install nvidia-cuda-toolkit

# Or download from NVIDIA: https://developer.nvidia.com/cuda-downloads
```

### simple-knn Build Errors

**Problem:** Compilation fails.

**Solution:** Ensure C++ compiler is installed:
```bash
# Ubuntu/Debian
sudo apt-get install build-essential

# Check g++ version
g++ --version  # Should be 7.0+
```

### Out of Memory (OOM)

**Problem:** GPU OOM during training.

**Solution:**
1. Use Medium config (instead of Vanilla)
2. Reduce training resolution in config
3. Use smaller batch size (if applicable)
4. Try Lowmem config for extreme cases

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'towergs'`

**Solution:**
```bash
# Ensure you're in the project root
cd resource-efficient-3dgs

# Reinstall in development mode
pip install -e .

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/resource-efficient-3dgs"
```

## Alternative: Docker Installation

For reproducible environments, we provide a Docker setup:

```bash
# Build image
docker build -t re3dgs .

# Run container
docker run --gpus all -it re3dgs bash
```

**Note:** Dockerfile is in the repository root.

## Verifying Specific Components

### Test Rasterization

```bash
python -c "
from diff_gaussian_rasterization import GaussianRasterizer
print('✓ Rasterizer available')
"
```

### Test KNN

```bash
python -c "
from simple_knn import distCUDA2
print('✓ KNN available')
"
```

### Test LPIPS

```bash
python -c "
import lpips
loss_fn = lpips.LPIPS(net='vgg')
print('✓ LPIPS available')
"
```

## Development Installation

For contributing or modifying code:

```bash
# Install development dependencies
pip install -e .[dev]

# Install pre-commit hooks
pip install pre-commit
pre-commit install

# Run tests
pytest tests/
```

## Platform-Specific Notes

### Windows (WSL2)

Install WSL2 with Ubuntu, then follow Linux instructions above.

**Key points:**
- Use WSL2, not WSL1 (CUDA doesn't work in WSL1)
- Install CUDA toolkit in WSL, not Windows
- Access Windows files via `/mnt/c/...`

### macOS

**Note:** CUDA is not available on macOS. CPU-only training is possible but very slow.

For CPU-only installation:
```bash
# Install PyTorch without CUDA
conda install pytorch torchvision -c pytorch

# Skip diff-gaussian-rasterization and simple-knn
# (They require CUDA)
```

## Next Steps

After successful installation:
- [Usage Guide](USAGE.md) - Learn how to train and evaluate models
- [Experiment Reproduction](EXPERIMENTS.md) - Reproduce paper results
- [Configuration Guide](../configs/README.md) - Understand configuration files

## Support

If you encounter issues not covered here:
1. Check [GitHub Issues](https://github.com/autumn119/resource-efficient-3dgs/issues)
2. Open a new issue with:
   - Your system info (`python --version`, `nvcc --version`, `nvidia-smi`)
   - Full error message
   - Steps to reproduce
