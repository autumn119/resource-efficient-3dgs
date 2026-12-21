# Resource-Efficient 3D Gaussian Splatting for Cultural Heritage Digitalization

**Jiaxing Tao, Yuhan Zhou, Wantao Huang**

This repository contains the project page for our paper on resource-efficient 3D Gaussian Splatting for cultural heritage digitalization.

## 🌐 Project Page

Visit our project page at: [https://[your-username].github.io/[repo-name]/](https://[your-username].github.io/[repo-name]/)

## 📄 Paper

[Paper PDF](link-to-paper) | [arXiv](link-to-arxiv) | [Supplementary](link-to-supplementary)

## 💻 Code

Code repository: [Link to implementation repository]

## 📝 Abstract

3D Gaussian Splatting (3DGS) has emerged as a powerful technique for novel view synthesis, offering real-time rendering with photorealistic quality. However, its high memory consumption and computational cost pose challenges for cultural heritage digitalization projects operating under resource constraints. We present a resource-efficient training strategy for 3DGS that reduces model complexity while preserving reconstruction quality through conservative gradient threshold adjustment.

**Key Results:**
- 26.4% average model size reduction with only 0.265 dB PSNR loss
- 20.6% peak GPU memory reduction
- 21.3% training time reduction
- 25.3% FPS improvement
- Real-time rendering at 213-313 FPS on consumer GPUs

## 🎯 Key Contributions

1. **Conservative gradient threshold strategy** achieving 26.4% model size reduction with minimal quality loss
2. **Comprehensive ablation studies** isolating the effects of gradient threshold, capacity limits, and training schedule
3. **Quality-efficiency trade-off characterization** through systematic parameter sweeps
4. **Practical resource measurements** validated across heritage and standard benchmark datasets

## 📊 Results

Our method is validated on:
- 3 cultural heritage sites (Congjiang, Zeli, Zhaoli) at native resolution
- 2 Mip-NeRF 360 benchmark scenes (Garden, Bicycle)
- All experiments with 2 random seeds for stability validation

## 🏛️ Cultural Heritage Scenes

The three heritage sites are outdoor scenes from ethnic minority villages in China, captured at 478-479×269 resolution with 55-90 training views.

## 📖 Citation

```bibtex
@article{tao2024resource,
  title={Resource-Efficient 3D Gaussian Splatting for Cultural Heritage Digitalization:
         A Training Strategy Based on Conservative Gradient Thresholds},
  author={Tao, Jiaxing and Zhou, Yuhan and Huang, Wantao},
  journal={The Visual Computer},
  year={2024}
}
```

## 🙏 Acknowledgments

We thank the anonymous reviewers for their constructive feedback. Heritage site data was collected with permission from local authorities.

## 📧 Contact

For questions or discussions, please contact: [wantao.huang@institution.edu](mailto:wantao.huang@institution.edu)

---

## 🚀 Deploying this Project Page

To deploy this project page to GitHub Pages:

1. Create a new repository on GitHub
2. Clone this directory to your local machine
3. Push to your repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/[your-username]/[repo-name].git
   git push -u origin main
   ```
4. Enable GitHub Pages in repository settings:
   - Go to Settings → Pages
   - Select "main" branch as source
   - Save
5. Your site will be live at `https://[your-username].github.io/[repo-name]/`

## 📁 Directory Structure

```
project_website/
├── index.html          # Main project page
├── style.css           # Styling
├── assets/
│   └── images/        # Figures and images
├── README.md          # This file
└── _config.yml        # Jekyll configuration (optional)
```
