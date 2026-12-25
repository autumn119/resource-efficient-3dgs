from setuptools import setup, find_packages

setup(
    name="resource-efficient-3dgs",
    version="1.0.0",
    author="Jiaxing Tao, Yuhan Zhou, Wantao Huang",
    author_email="wantao.huang@kaili.edu.cn",
    description="Resource-Efficient 3D Gaussian Splatting for Cultural Heritage Digitalization",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/autumn119/resource-efficient-3dgs",
    project_urls={
        "Paper": "https://doi.org/10.1007/s00371-024-xxxxx-x",
        "Project Page": "https://autumn119.github.io/resource-efficient-3dgs",
        "Bug Tracker": "https://github.com/autumn119/resource-efficient-3dgs/issues",
    },
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.23.0",
        "Pillow>=9.3.0",
        "tqdm>=4.65.0",
        "plyfile>=0.8.1",
        "opencv-python>=4.7.0",
        "lpips>=0.1.4",
        "scikit-image>=0.20.0",
        "imageio>=2.25.0",
        "pyyaml>=6.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=22.0",
            "flake8>=5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "re3dgs-train=towergs.train:main",
            "re3dgs-eval=scripts.eval:main",
        ],
    },
)
