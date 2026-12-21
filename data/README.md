# Data Preparation Guide

Guide for preparing datasets for Resource-Efficient 3DGS training.

## Dataset Format

Resource-Efficient 3DGS requires **COLMAP sparse reconstruction** in the following structure:

```
your_scene/
├── images/              # Input images (JPG/PNG)
│   ├── IMG_0001.jpg
│   ├── IMG_0002.jpg
│   └── ...
└── sparse/
    └── 0/               # COLMAP reconstruction
        ├── cameras.bin  # Camera intrinsics
        ├── images.bin   # Camera poses
        └── points3D.bin # Sparse point cloud
```

## Heritage Scenes Dataset

### Overview

Three outdoor heritage sites from ethnic minority villages in China:

| Scene | Chinese | Resolution | Train | Test | Download |
|-------|---------|------------|-------|------|----------|
| Congjiang | 从江 | 479×269 | 35 | 55 | [Link](#download-links) |
| Zeli | 则里 | 478×269 | 25 | 65 | [Link](#download-links) |
| Chaoli | 朝利 | 478×269 | 36 | 54 | [Link](#download-links) |

### Download Links

**Option 1: Direct Download**
```bash
# Coming soon - Contact authors for access
# Email: wantao.huang@whu.edu.cn
```

**Option 2: Academic Request**
Submit dataset request with:
- Your name and institution
- Research purpose
- Agreement to terms of use

**Dataset size:** ~2GB compressed, ~8GB extracted

### Expected Directory Structure

After downloading and extracting:
```
data/
├── congjiang/
│   ├── images/
│   │   ├── frame_000000.jpg
│   │   └── ...
│   └── sparse/
│       └── 0/
│           ├── cameras.bin
│           ├── images.bin
│           └── points3D.bin
├── zeli/
│   └── ...
└── chaoli/
    └── ...
```

### Verification

Verify dataset integrity:
```bash
python scripts/verify_dataset.py --data_path data/congjiang
```

Expected output:
```
✓ COLMAP reconstruction found
✓ 90 images total
✓ 35 training views
✓ 55 test views
✓ Resolution: 479×269
✓ Dataset ready for training
```

## Mip-NeRF 360 Dataset

### Download Script

```bash
# Download Garden and Bicycle scenes
bash data/download_mipnerf360.sh
```

This script downloads:
- Garden scene (800×800, ~500MB)
- Bicycle scene (800×800, ~400MB)

### Manual Download

**Source:** [Mip-NeRF 360 Official Dataset](https://jonbarron.info/mipnerf360/)

**Direct links:**
- Garden: `http://storage.googleapis.com/gresearch/refraw360/garden.zip`
- Bicycle: `http://storage.googleapis.com/gresearch/refraw360/bicycle.zip`

```bash
mkdir -p data/mipnerf360
cd data/mipnerf360

# Download
wget http://storage.googleapis.com/gresearch/refraw360/garden.zip
wget http://storage.googleapis.com/gresearch/refraw360/bicycle.zip

# Extract
unzip garden.zip
unzip bicycle.zip

# Run COLMAP (if not included)
# See "Creating COLMAP Reconstruction" below
```

## Preparing Your Own Dataset

### Requirements

- **Images:** 50-200 photos of your scene
- **Coverage:** Complete 360° coverage with overlap
- **Lighting:** Consistent lighting (avoid moving shadows)
- **Resolution:** Any resolution (native recommended)
- **Format:** JPG, PNG, or other common formats

### Step 1: Capture Images

**Best practices:**
- Use high-quality camera (phone camera is OK)
- Maintain consistent exposure
- Ensure 60-80% overlap between images
- Capture from multiple heights/angles
- Avoid motion blur
- Keep scene static (no moving objects)

**Example capture pattern:**
```
Circle 1: Ground level, 20-30 images
Circle 2: Elevated, 20-30 images
Circle 3: High angle, 10-20 images
```

### Step 2: Install COLMAP

**Ubuntu/Debian:**
```bash
sudo apt-get install colmap
```

**From source:**
```bash
git clone https://github.com/colmap/colmap.git
cd colmap
mkdir build && cd build
cmake ..
make -j
sudo make install
```

**Docker:**
```bash
docker pull colmap/colmap:latest
```

### Step 3: Run COLMAP Reconstruction

**Automatic reconstruction (easiest):**
```bash
colmap automatic_reconstructor \
    --workspace_path /path/to/your_scene \
    --image_path /path/to/your_scene/images \
    --quality high
```

**Manual reconstruction (more control):**
```bash
# 1. Feature extraction
colmap feature_extractor \
    --database_path /path/to/database.db \
    --image_path /path/to/images \
    --ImageReader.single_camera 1

# 2. Feature matching
colmap exhaustive_matcher \
    --database_path /path/to/database.db

# 3. Sparse reconstruction
colmap mapper \
    --database_path /path/to/database.db \
    --image_path /path/to/images \
    --output_path /path/to/sparse

# 4. Convert to TXT (optional, for inspection)
colmap model_converter \
    --input_path /path/to/sparse/0 \
    --output_path /path/to/sparse_txt/0 \
    --output_type TXT
```

### Step 4: Verify Reconstruction

**Check reconstruction quality:**
```bash
# View reconstruction in COLMAP GUI
colmap gui \
    --database_path /path/to/database.db \
    --image_path /path/to/images \
    --import_path /path/to/sparse/0
```

**Key metrics:**
- **Registered images:** Should be >80% of input images
- **Points3D:** Should have 10k-100k sparse points
- **Reprojection error:** Should be <1.0 pixels

### Step 5: Train Model

```bash
python scripts/train.py \
    --config configs/medium.yaml \
    --data_path /path/to/your_scene/sparse/0 \
    --output_path output/your_scene_medium
```

## Data Organization Best Practices

### Recommended Structure

```
data/
├── scene1/
│   ├── images/
│   │   └── *.jpg
│   └── sparse/
│       └── 0/
│           ├── cameras.bin
│           ├── images.bin
│           └── points3D.bin
├── scene2/
│   └── ...
└── README.txt  # Document scene details
```

### Scene Metadata

Create `README.txt` for each scene:
```
Scene: Outdoor Garden
Date: 2024-01-15
Camera: iPhone 13 Pro
Resolution: 4032×3024 (downscaled to 1024×768)
Images: 87 total, 70 train, 17 test
Lighting: Afternoon, overcast
Notes: Some occlusion by trees
```

## Train/Test Split

### Default Split

TowerGS uses COLMAP's ordering:
- **Training:** Every 1st, 2nd, 3rd, ..., 7th, 9th, 10th, ... image
- **Testing:** Every 8th image (1/8 of dataset)

### Custom Split

Modify split in `towergs/utils/colmap_loader.py`:
```python
# Example: Use every 10th image for testing
test_indices = list(range(0, len(images), 10))
```

Or create explicit split files:
```bash
# train.txt
image001.jpg
image002.jpg
...

# test.txt
image008.jpg
image016.jpg
...
```

## Troubleshooting

### COLMAP Reconstruction Failed

**Problem:** `colmap mapper` fails or registers too few images.

**Solutions:**
1. **Ensure sufficient overlap:** Recapture with more overlap
2. **Check image quality:** Remove blurry or dark images
3. **Try sequential matching:**
   ```bash
   colmap sequential_matcher --database_path database.db
   ```
4. **Lower quality threshold:**
   ```bash
   colmap automatic_reconstructor --quality medium
   ```

### Too Few Registered Images

**Problem:** COLMAP only registers 30% of images.

**Solutions:**
1. Check image naming (should be ordered)
2. Ensure images are from same scene
3. Remove duplicate/similar images
4. Try `--ImageReader.single_camera 0` if using multiple cameras

### Sparse Point Cloud Too Sparse

**Problem:** Only 1000-2000 sparse points.

**Solution:** This is usually OK for 3DGS. The sparse points are only for initialization. 3DGS will densify during training.

### Training Fails to Load Data

**Problem:** "Could not load COLMAP data"

**Solutions:**
1. Verify path points to `sparse/0` directory (not `sparse`)
2. Check binary files exist: `cameras.bin`, `images.bin`, `points3D.bin`
3. Try converting to TXT and back to BIN (sometimes fixes corruption)

## Advanced: Custom Data Formats

### From Other Formats

If you have data in other formats (NeRF transforms.json, etc.):

**Convert NeRF to COLMAP:**
```python
# Coming soon - conversion script
python scripts/convert_nerf_to_colmap.py \
    --nerf_path /path/to/transforms.json \
    --output_path /path/to/colmap_format
```

**Convert from video:**
```bash
# Extract frames
ffmpeg -i video.mp4 -vf fps=10 images/%04d.jpg

# Run COLMAP
colmap automatic_reconstructor \
    --workspace_path . \
    --image_path images \
    --quality high
```

## Dataset Statistics

### Heritage Scenes Details

**Congjiang (从江):**
- Capture date: 2023
- Scene type: Traditional drum tower
- Characteristics: Intricate wooden architecture, complex geometry
- Challenges: Fine details, repetitive patterns

**Zeli (则里):**
- Capture date: 2023
- Scene type: Stone-paved village streets
- Characteristics: Complex geometry, natural materials
- Challenges: Non-Lambertian surfaces, occlusions

**Chaoli (朝利):**
- Capture date: 2023
- Scene type: Wooden residential structures
- Characteristics: Fine details, weathered wood
- Challenges: High-frequency textures, thin structures

## Citing Datasets

If you use the heritage scenes dataset:

```bibtex
@article{tao2024resource,
  title   = {Resource-Efficient 3D Gaussian Splatting for Cultural Heritage
             Digitalization},
  author  = {Tao, Jiaxing and Zhou, Yuhan and Huang, Wantao},
  journal = {The Visual Computer},
  year    = {2024}
}
```

If you use Mip-NeRF 360:

```bibtex
@article{barron2022mipnerf360,
  title   = {Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields},
  author  = {Barron, Jonathan T and Mildenhall, Ben and Verbin, Dor and
             Srinivasan, Pratul P and Hedman, Peter},
  journal = {CVPR},
  year    = {2022}
}
```

## Support

For dataset issues:
- **Heritage scenes:** Contact wantao.huang@whu.edu.cn
- **COLMAP problems:** See [COLMAP docs](https://colmap.github.io/)
- **General issues:** [GitHub Issues](https://github.com/autumn119/resource-efficient-3dgs/issues)
