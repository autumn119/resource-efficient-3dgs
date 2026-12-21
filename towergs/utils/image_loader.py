"""
图像加载与数据集管理
"""
import torch
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torchvision.transforms.functional as TF

from ..core.gaussian import Camera


class ImageLoader:
    """
    图像加载器

    从磁盘加载训练/测试图像，支持缓存和降采样
    """

    def __init__(
        self,
        image_dir: str,
        resolution: Optional[int] = None,
        cache: bool = True,
        cache_on_device: bool = False,
    ):
        """
        Args:
            image_dir: 图像目录（通常是 data/scene/images）
            resolution: 目标宽度，保持长宽比。None 表示原始分辨率
            cache: 是否缓存到内存（GPU显存允许时开启）
            cache_on_device: True 时缓存在 GPU（节省每步 CPU->GPU 拷贝，
                            但占显存；只在低分辨率 + 小数据集时建议开启）
        """
        self.image_dir = Path(image_dir)
        self.resolution = resolution
        self.cache = cache
        self.cache_on_device = cache_on_device

        self._cache_dict = {}

    def load_image(
        self,
        camera: Camera,
        device: str = "cuda",
    ) -> torch.Tensor:
        """
        加载相机对应的图像

        Args:
            camera: 相机对象（包含 image_name）
            device: 目标设备

        Returns:
            image: [3, H, W] 范围 [0, 1]
        """
        image_name = camera.image_name

        # 检查缓存
        cache_key = f"{image_name}_{self.resolution}" if self.resolution else image_name
        if self.cache and cache_key in self._cache_dict:
            cached = self._cache_dict[cache_key]
            # GPU 缓存直接返回，CPU 缓存需要拷贝
            if self.cache_on_device:
                return cached if cached.device.type == device else cached.to(device)
            else:
                return cached.to(device)

        # 从磁盘加载
        image_path = self.image_dir / image_name
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        # 降采样（如果指定）
        if self.resolution is not None:
            original_w, original_h = image.size
            if original_w != self.resolution:
                scale = self.resolution / original_w
                new_h = int(original_h * scale)
                image = image.resize((self.resolution, new_h), Image.LANCZOS)

        # 转 Tensor [3, H, W]
        image_tensor = TF.to_tensor(image)

        # 缓存
        if self.cache:
            if self.cache_on_device:
                # GPU 缓存：直接存 device 上的 tensor
                self._cache_dict[cache_key] = image_tensor if image_tensor.device.type == device else image_tensor.to(device)
            else:
                # CPU 缓存：存 CPU 副本，每步再拷
                self._cache_dict[cache_key] = image_tensor.cpu()

        return image_tensor.to(device)

    def preload_all(self, cameras: List[Camera], device: str = "cuda"):
        """预加载所有图像到缓存"""
        print(f"Preloading {len(cameras)} images to cache...")
        for cam in cameras:
            self.load_image(cam, device=device)
        print(f"  Cached {len(self._cache_dict)} images")

    def clear_cache(self):
        """清空缓存"""
        self._cache_dict.clear()


class DatasetSplitter:
    """
    数据集划分器

    支持多种划分策略（LLFF、随机、视频帧）
    """

    @staticmethod
    def split_llff(
        cameras: List[Camera],
        test_every: int = 8,
    ) -> Tuple[List[Camera], List[Camera]]:
        """
        LLFF 协议划分

        每隔 test_every 张留作测试集

        Args:
            cameras: 所有相机
            test_every: 间隔（8 表示 1/8 测试集）

        Returns:
            (train_cameras, test_cameras)
        """
        train_cams = [cam for i, cam in enumerate(cameras) if i % test_every != 0]
        test_cams = [cam for i, cam in enumerate(cameras) if i % test_every == 0]

        return train_cams, test_cams

    @staticmethod
    def split_random(
        cameras: List[Camera],
        test_ratio: float = 0.125,
        seed: int = 42,
    ) -> Tuple[List[Camera], List[Camera]]:
        """
        随机划分

        Args:
            cameras: 所有相机
            test_ratio: 测试集比例（0.125 = 1/8）
            seed: 随机种子

        Returns:
            (train_cameras, test_cameras)
        """
        import random
        random.seed(seed)

        n_test = int(len(cameras) * test_ratio)
        indices = list(range(len(cameras)))
        random.shuffle(indices)

        test_indices = set(indices[:n_test])
        train_cams = [cam for i, cam in enumerate(cameras) if i not in test_indices]
        test_cams = [cam for i, cam in enumerate(cameras) if i in test_indices]

        return train_cams, test_cams


class ImageDataset:
    """
    完整数据集包装

    整合相机、图像加载、划分策略
    """

    def __init__(
        self,
        cameras: List[Camera],
        image_dir: str,
        resolution: Optional[int] = None,
        split_mode: str = "llff",
        test_every: int = 8,
        cache_images: bool = True,
    ):
        """
        Args:
            cameras: 相机列表（从 COLMAP 加载）
            image_dir: 图像目录
            resolution: 目标分辨率
            split_mode: 划分模式 ('llff', 'random', 'none')
            test_every: LLFF 模式的间隔
            cache_images: 是否缓存图像
        """
        self.all_cameras = cameras
        # ★自动判断：分辨率 ≤800 且缓存开启时，缓存在 GPU 节省每步拷贝
        cache_on_device = cache_images and (resolution or 99999) <= 800
        self.image_loader = ImageLoader(image_dir, resolution, cache=cache_images,
                                        cache_on_device=cache_on_device)

        # 划分训练/测试集
        if split_mode == "llff":
            self.train_cameras, self.test_cameras = DatasetSplitter.split_llff(
                cameras, test_every
            )
        elif split_mode == "random":
            self.train_cameras, self.test_cameras = DatasetSplitter.split_random(
                cameras, test_ratio=1.0 / test_every
            )
        elif split_mode == "none":
            self.train_cameras = cameras
            self.test_cameras = []
        else:
            raise ValueError(f"Unknown split mode: {split_mode}")

        print(f"Dataset split: {len(self.train_cameras)} train, {len(self.test_cameras)} test")

    def load_train_image(self, camera: Camera, device: str = "cuda") -> torch.Tensor:
        """加载训练图像"""
        return self.image_loader.load_image(camera, device)

    def load_test_image(self, camera: Camera, device: str = "cuda") -> torch.Tensor:
        """加载测试图像"""
        return self.image_loader.load_image(camera, device)

    def preload_all(self, device: str = "cuda"):
        """预加载所有图像"""
        self.image_loader.preload_all(self.all_cameras, device)


def load_gt_image(
    camera: Camera,
    image_dir: str,
    resolution: Optional[int] = None,
    device: str = "cuda",
) -> torch.Tensor:
    """
    便捷函数：加载单张 GT 图像

    Args:
        camera: 相机
        image_dir: 图像目录
        resolution: 目标分辨率
        device: 设备

    Returns:
        image: [3, H, W]
    """
    loader = ImageLoader(image_dir, resolution, cache=False)
    return loader.load_image(camera, device)
