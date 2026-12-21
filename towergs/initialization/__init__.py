"""
TowerGS Initialization Module

实现论文伪代码 Line 1-2:
1. InitializeGaussiansFromSfM
2. AugmentSparseRegionsUsingPixelSplat + VisualHull
"""

from .sparse_augmentation import SparseRegionAugmenter
from .pixelsplat_init import PixelSplatInitializer
from .visual_hull import VisualHullAugmenter

__all__ = [
    'SparseRegionAugmenter',
    'PixelSplatInitializer',
    'VisualHullAugmenter',
]
