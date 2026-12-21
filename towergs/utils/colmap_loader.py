"""
工具函数：COLMAP 数据加载
"""
import numpy as np
import struct
from pathlib import Path
from typing import List, Tuple, Dict
import torch

from ..core.gaussian import Camera, Scene


def read_cameras_binary(path_to_model_file: str) -> Dict:
    """
    读取 COLMAP cameras.bin

    Returns:
        Dict[camera_id] -> {
            'model': str,
            'width': int,
            'height': int,
            'params': np.ndarray  # [fx, fy, cx, cy] 或其他
        }
    """
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = struct.unpack('Q', fid.read(8))[0]
        for _ in range(num_cameras):
            camera_id = struct.unpack('i', fid.read(4))[0]
            model_id = struct.unpack('i', fid.read(4))[0]
            width = struct.unpack('Q', fid.read(8))[0]
            height = struct.unpack('Q', fid.read(8))[0]

            # 模型类型（COLMAP 标准定义）
            # 0=SIMPLE_PINHOLE, 1=PINHOLE, 2=SIMPLE_RADIAL, 3=RADIAL, 4=OPENCV, ...
            model_name = {
                0: 'SIMPLE_PINHOLE',  # f, cx, cy
                1: 'PINHOLE',         # fx, fy, cx, cy
                2: 'SIMPLE_RADIAL',   # f, cx, cy, k
                3: 'RADIAL',          # f, cx, cy, k1, k2
                4: 'OPENCV',          # fx, fy, cx, cy, k1, k2, p1, p2
            }.get(model_id, 'UNKNOWN')

            # 读取参数个数（取决于模型）
            num_params = {
                0: 3,   # SIMPLE_PINHOLE
                1: 4,   # PINHOLE
                2: 4,   # SIMPLE_RADIAL
                3: 5,   # RADIAL
                4: 8,   # OPENCV
            }.get(model_id, 0)
            params = struct.unpack('d' * num_params, fid.read(8 * num_params))

            cameras[camera_id] = {
                'model': model_name,
                'width': int(width),
                'height': int(height),
                'params': np.array(params),
            }

    return cameras


def read_images_binary(path_to_model_file: str) -> Dict:
    """
    读取 COLMAP images.bin

    Returns:
        Dict[image_id] -> {
            'qvec': np.ndarray [4],  # 四元数 (qw, qx, qy, qz)
            'tvec': np.ndarray [3],  # 平移向量
            'camera_id': int,
            'name': str,
        }
    """
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = struct.unpack('Q', fid.read(8))[0]
        for _ in range(num_reg_images):
            image_id = struct.unpack('i', fid.read(4))[0]
            qvec = struct.unpack('dddd', fid.read(32))
            tvec = struct.unpack('ddd', fid.read(24))
            camera_id = struct.unpack('i', fid.read(4))[0]

            # 读取图像名称（以 \0 结尾）
            name_bytes = b''
            while True:
                char = fid.read(1)
                if char == b'\0':
                    break
                name_bytes += char
            name = name_bytes.decode('utf-8')

            # 跳过 2D 点（每个点 3 个 double）
            num_points2D = struct.unpack('Q', fid.read(8))[0]
            fid.read(24 * num_points2D)

            images[image_id] = {
                'qvec': np.array(qvec),
                'tvec': np.array(tvec),
                'camera_id': camera_id,
                'name': name,
            }

    return images


def read_points3D_binary(path_to_model_file: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    读取 COLMAP points3D.bin

    Returns:
        xyz: [N, 3] 点坐标
        rgb: [N, 3] 点颜色 [0-255]
    """
    xyzs = []
    rgbs = []

    with open(path_to_model_file, "rb") as fid:
        num_points = struct.unpack('Q', fid.read(8))[0]
        for _ in range(num_points):
            point3D_id = struct.unpack('Q', fid.read(8))[0]
            xyz = struct.unpack('ddd', fid.read(24))
            rgb = struct.unpack('BBB', fid.read(3))
            error = struct.unpack('d', fid.read(8))[0]

            # 跳过 track（每个元素 2 个 int）
            track_length = struct.unpack('Q', fid.read(8))[0]
            fid.read(8 * track_length)

            xyzs.append(xyz)
            rgbs.append(rgb)

    return np.array(xyzs), np.array(rgbs)


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """四元数 (qw, qx, qy, qz) 转旋转矩阵 [3,3]"""
    qw, qx, qy, qz = qvec
    return np.array([
        [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qw*qz, 2*qx*qz + 2*qw*qy],
        [2*qx*qy + 2*qw*qz, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qw*qx],
        [2*qx*qz - 2*qw*qy, 2*qy*qz + 2*qw*qx, 1 - 2*qx*qx - 2*qy*qy],
    ])


def load_colmap_scene(
    source_path: str,
    test_every: int = 8,  # LLFF 协议
) -> Scene:
    """
    从 COLMAP 输出加载场景

    Args:
        source_path: COLMAP sparse/0 目录
        test_every: 每隔 N 张留作测试集

    Returns:
        Scene 对象
    """
    source_path = Path(source_path)

    # 读取 COLMAP 二进制文件
    cameras_colmap = read_cameras_binary(str(source_path / "cameras.bin"))
    images_colmap = read_images_binary(str(source_path / "images.bin"))
    points_xyz, points_rgb = read_points3D_binary(str(source_path / "points3D.bin"))

    print(f"Loaded COLMAP scene:")
    print(f"  Cameras: {len(cameras_colmap)}")
    print(f"  Images: {len(images_colmap)}")
    print(f"  Points: {len(points_xyz):,}")

    # 构造 Camera 对象列表
    camera_list = []
    for img_id, img_data in sorted(images_colmap.items()):
        cam_id = img_data['camera_id']
        cam_data = cameras_colmap[cam_id]

        # 旋转和平移
        R = qvec2rotmat(img_data['qvec'])
        T = img_data['tvec']

        # 内参
        if cam_data['model'] == 'SIMPLE_PINHOLE':
            f, cx, cy = cam_data['params'][:3]
            fx = fy = f
        elif cam_data['model'] == 'PINHOLE':
            fx, fy, cx, cy = cam_data['params'][:4]
        elif cam_data['model'] == 'SIMPLE_RADIAL':
            # f, cx, cy, k
            f, cx, cy = cam_data['params'][:3]
            fx = fy = f
        elif cam_data['model'] == 'RADIAL':
            # f, cx, cy, k1, k2
            f, cx, cy = cam_data['params'][:3]
            fx = fy = f
        elif cam_data['model'] == 'OPENCV':
            # fx, fy, cx, cy, k1, k2, p1, p2
            fx, fy, cx, cy = cam_data['params'][:4]
        else:
            raise ValueError(f"Unsupported camera model: {cam_data['model']}")

        camera = Camera(
            R=R, T=T,
            fx=fx, fy=fy, cx=cx, cy=cy,
            width=cam_data['width'],
            height=cam_data['height'],
            image_name=img_data['name'],
        )
        camera_list.append(camera)

    # 划分训练/测试集
    test_budget_file = source_path / "test_budget.txt"
    if test_budget_file.exists():
        # 使用Budget实验的测试集
        test_names = set(line.strip() for line in open(test_budget_file) if line.strip())
        train_cameras = [cam for cam in camera_list if cam.image_name not in test_names]
        test_cameras = [cam for cam in camera_list if cam.image_name in test_names]
        print(f"  Using test_budget.txt: {len(test_cameras)} test images")
    else:
        # LLFF 协议
        train_cameras = [cam for i, cam in enumerate(camera_list) if i % test_every != 0]
        test_cameras = [cam for i, cam in enumerate(camera_list) if i % test_every == 0]

    # 构造 Scene
    scene = Scene(source_path=str(source_path))
    scene.train_cameras = train_cameras
    scene.test_cameras = test_cameras
    scene.point_cloud = points_xyz
    scene.point_colors = points_rgb

    print(f"  Train cameras: {len(train_cameras)}")
    print(f"  Test cameras: {len(test_cameras)}")

    return scene
