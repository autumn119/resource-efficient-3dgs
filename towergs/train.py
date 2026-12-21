"""
TowerGS 主入口
命令行接口和训练启动
"""
import argparse
import torch
from pathlib import Path

from towergs.config.config import TowerGSConfig, get_scene_config
from towergs.core.gaussian import GaussianModel
from towergs.sdf.sdf_network import SDFNetwork
from towergs.utils.colmap_loader import load_colmap_scene
from towergs.training.trainer import TowerGSTrainer


def main():
    parser = argparse.ArgumentParser(description="TowerGS Training")

    # 场景配置
    parser.add_argument('--config', type=str, help='Path to YAML config file')
    parser.add_argument('--scene', type=str, choices=['zengchong', 'congjiang', 'chaoli', 'zeli'],
                        help='Use predefined scene config')
    parser.add_argument('--data_path', type=str, help='Path to COLMAP sparse/0 directory')
    # ★default 必须是 None: 原来是 'output', 会无条件覆盖 YAML 里的 output_path,
    #   导致所有 --config 训练都写进同一个 tf-logs/output/ 互相覆盖。
    parser.add_argument('--output_path', type=str, default=None, help='Output directory')

    # 训练参数覆盖
    parser.add_argument('--iterations', type=int, help='Number of training iterations')
    parser.add_argument('--resolution', type=int, help='Image resolution (width)')
    parser.add_argument('--beta', type=float, help='Far-field quota ratio')
    parser.add_argument('--disable_sdf', action='store_true', help='Disable SDF branch')

    # 系统配置
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()

    # 加载配置
    if args.config:
        config = TowerGSConfig.from_yaml(args.config)
    elif args.scene:
        config = get_scene_config(args.scene)
        if args.data_path:
            config.data_path = args.data_path
    else:
        parser.error("Must specify either --config or --scene")

    # 命令行覆盖
    if args.output_path:
        config.output_path = args.output_path
    if args.iterations:
        config.optimization.iterations = args.iterations
    if args.resolution:
        config.render.resolution = args.resolution
    if args.beta is not None:
        config.densification.beta = args.beta
    if args.disable_sdf:
        config.sdf.enabled = False
    config.seed = args.seed

    # 验证配置
    config.validate()

    # 设置随机种子
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    # 加载场景
    print(f"\nLoading scene from: {config.data_path}")
    scene = load_colmap_scene(config.data_path)

    # 初始化 Gaussian 模型
    print("\nInitializing Gaussian model...")
    gaussians = GaussianModel(sh_degree=config.optimization.sh_degree)
    gaussians.initialize_from_points(
        scene.point_cloud, scene.point_colors,
        vanilla_init=getattr(config, 'vanilla_init', False))
    print(f"  Initialized {gaussians.num_gaussians:,} Gaussians")

    # ★★zc_seed(第十五轮)证伪: 添加远场种子点使 PSNR 降 0.69 dB
    #   (20.229 vs zc_oplr 20.914), 覆盖率也更差(0.8353 vs 0.8545),
    #   高斯数反而减少 43%(2.83M vs 4.98M)。
    #   根因: 随机撒点不在真实表面, 优化器无法拟合; 初始 opacity 0.01 太低
    #   且远场缺监督, 很快被 prune 删掉, 但已占用 densify 配额。
    #   => 默认关闭。
    if getattr(config, 'add_far_seeds', False):
        from towergs.utils.seed_utils import add_far_field_seeds
        n_added = add_far_field_seeds(
            gaussians,
            scene.train_cameras,
            depth_range=(20, 40),
            target_ratio=0.10,  # 让远场点占比从 0.02% 提升到 10%
        )
        print(f"  Added {n_added:,} far-field seed points")
        print(f"  Total Gaussians: {gaussians.num_gaussians:,}")

    # 初始化 SDF 网络
    sdf_net = None
    if config.sdf.enabled:
        print("\nInitializing SDF network...")
        sdf_net = SDFNetwork(config.sdf)
        print(f"  Hidden dim: {config.sdf.hidden_dim}, Layers: {config.sdf.num_layers}")

    # 创建训练器
    trainer = TowerGSTrainer(
        config=config,
        scene=scene,
        gaussians=gaussians,
        sdf_net=sdf_net,
        device=args.device,
    )

    # 开始训练
    trainer.train()

    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print(f"Outputs saved to: {config.output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
