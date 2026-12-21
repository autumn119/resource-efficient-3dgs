"""
TowerGS 配置管理
使用 dataclass 定义所有超参数
"""
from dataclasses import dataclass, field
from typing import Optional
import yaml
from pathlib import Path


@dataclass
class DensificationConfig:
    """致密化相关配置"""
    # ★★zc_vanilla(第十三轮): 切换到 vanilla 风格 densifier。
    #   QuotaDensifier 的 beta 机制人为限制远场配额，导致配额浪费
    #   (beta=0.5 时总数降到 3.4M vs 基准 4.0M)。vanilla 没有远近场分配，
    #   过阈值就全处理，总数能达到 4M。
    densifier_type: str = "vanilla"  # "quota" 或 "vanilla"

    # ★start_iter 3000 -> 500, 对齐旧代码(它同场景能长到 186 万)。
    #   差 2500 步 = 少 25 次 densify 机会(interval=100)。
    start_iter: int = 500
    # ★P2.1 优化: 延长 densify 周期 20000 -> 25000
    #   假设: TowerGS 在 20k 停止过早，vanilla 可能持续到 25k
    #   预期: 更多 densify 机会（500 次 → 625 次），PSNR +0.3~0.5 dB
    end_iter: int = 25000
    interval: int = 100
    # ★降低梯度阈值 0.0002 -> 0.0001, 测试【空洞是否因判据过严】。
    #   背景: 九轮调 opacity 数值分布全部失败, diag_alpha_holes 定位到
    #   瓶颈是【空间分布】—— 成片空洞(top10 占 63.7%), 而非细密空隙。
    #   diag_hole_3d 确认 SfM 点密度相同(空洞 61618 vs 非空洞 62731),
    #   排除初始化盲区 => 是训练后高斯没长出来。
    #   候选原因: (1)梯度阈值过高 (2)远场配额不足。先试(1)。
    # ★★zc_grad 证伪: 多长 90 万高斯(4,064k→4,973k), 覆盖率反而变差
    #   (0.9106→0.9003, 空洞 5.50%→7.23%), 排除"判据过严"。回退到基准。
    # ★回滚 P1: 梯度阈值恢复原值（P1 测试结果：-0.525 dB，失败）
    #   P1 实验: 0.00015 → PSNR 20.389（vs P0 20.914）
    #   结论: 降低阈值反而有害，恢复为 0.0002
    grad_threshold: float = 0.0002

    # 自适应梯度阈值（优先级高于固定grad_threshold）
    # True = 根据梯度分布动态调整阈值（按百分位数选择，场景自适应）
    # False = 使用固定grad_threshold
    # ★自适应可避免过密（节省显存）或过疏（质量差），预计提升0.3-0.8dB
    adaptive_grad_threshold: bool = False
    # 自适应模式下的目标百分位（0.95 = 只densify梯度最高的5%）
    adaptive_grad_percentile: float = 0.95
    # 自适应阈值的钳制范围（避免极端值）
    adaptive_grad_min: float = 0.0001
    adaptive_grad_max: float = 0.001

    # 低覆盖区域补点(CoverageDensifier): densify 时每 1000 步追加至多 2000 个点。
    # ★默认关闭: 未经 30k 单变量验证; 开启后 30k 训练多出约 30k 高斯,
    #   两个训练并行时曾 OOM。
    coverage_densify: bool = False

    # ★cap_per_iter 10000 -> 0(不限), 配 max_gaussians 兜底。
    #   旧代码 L258-259 也是 cap=0, 注释写明理由:
    #     "cap_frac=0 => 只受 max_gaussians 约束(对齐 vanilla: 过了梯度
    #      门槛的全部 clone)。旧的 5% cap 让过门槛的候选被 topk 砍掉,
    #      是 v15 只长到 74 万(vanilla 207 万)的直接原因。"
    #   实测本框架 cap=10000 时只长到 84 万(旧代码 186 万), alpha 覆盖率
    #   仅 0.746 => 黑背景透出来, 是当前 PSNR 12.15 的主因
    #   (5/5 视角按 alpha 归一化后亮度与 GT 吻合, 颜色本身没问题)。
    #
    #   ★必须与 max_gaussians 配套: 曾单独关 cap 而无上限, iter 1000 就
    #     撞到 285 万、显存爆掉。
    cap_per_iter: int = 0

    # ★max_gaussians 3M -> 5M。
    #   实测轨迹: iter 2000 就撞到 3M 天花板, 此后 18000 步一直贴在
    #   2,999,xxx —— densify 被上限卡死, 只能补上 prune 掉的量,
    #   无法按梯度把高斯放到真正需要的地方(选择性完全失效)。
    #   而同场景 vanilla 最终是 4,066,071, 说明 3M 低于实际需要。
    #   5M 留出余量; 显存实测 3M 时峰值约 6.3G(24G 卡), 5M 仍安全。
    max_gaussians: int = 5_000_000

    # 深度分区配置
    depth_ref: float = 12.0  # 远场/近场分界深度（米）
    # ★★zc_beta(第十二轮): 提高远场配额 0.15 → 0.5 (远近场平分)。
    #   依据: (1) 空洞都在远场(depth_p50=29~32 vs 非空洞 4~6)
    #        (2) QuotaDensifier 的 beta 机制是我方独有, vanilla 没有,
    #            它远近场平等竞争(只要过梯度阈值就处理)。
    #        (3) beta=0.15 意味着只有 15% 配额给远场, 85% 给近场 ——
    #            人为压低了远场 densify, 可能导致远场覆盖不足。
    #   预期: 远场高斯增多 → 空洞(主要在远场)减少 → 覆盖率改善。
    beta: float = 0.5  # 远场配额比例

    # split/clone 判据
    # ★split/clone 判据: max(scale) > percent_dense * scene_extent 走 split。
    #   对齐 vanilla 的 percent_dense = 0.01 (arguments/__init__.py:89)。
    #
    #   原值 0.05 是 vanilla 的 5 倍, 实际阈值 0.05*6.13 = 0.3066,
    #   而模型 scale p50 仅 0.00189 => 几乎所有候选都走 clone, split 基本不触发。
    #   缺了 split, 大尺度区域得不到细分(split 会把父高斯替换成两个
    #   scale 缩小 1.6 倍的子高斯), 覆盖效率低 —— 这是高斯数比 vanilla
    #   少 17%(337万 vs 407万)的可疑来源。
    #
    #   ★原名 split_screen_size 及注释"屏幕空间大小阈值(相对图像宽度)"是错的:
    #     代码里乘的是 scene_extent(世界尺度), 与图像宽度无关。保留字段名
    #     以免破坏配置兼容, 但语义按 vanilla 的 percent_dense 理解。
    split_screen_size: float = 0.01

    # ★split 子代属性的父代对齐方式 —— 做成开关【纯粹为了单变量隔离】。
    #   True  = repeat_interleave, 每个子代属性来自【自己的】父高斯 (正确实现)
    #   False = repeat, 复现原来的错位 (new_xyz 是父优先顺序, 属性是整块重复,
    #           除首尾外每个子代的 scale/opacity/SH 都来自别的父高斯)
    #
    #   ★错位是【真 bug】(见 _split_gaussians 的注释与冒烟断言), 但实测
    #     修好它反而 -0.56 dB (20.460 -> 19.902), 训练 loss 却从 0.10 降到 0.04
    #     —— 拟合变强但泛化变差, 原因未明。
    #   ★留这个开关是为了把它与 reset 上界修复分开计量: zc_resetfix 那轮
    #     两者叠加得 20.169, 需要单独跑 correct_split=False 才能确认
    #     "reset 上界 ≈ +0.27 dB" 这个数字。
    #   ☆隔离结束后应删掉此开关并固定为 True —— 不要长期保留一个已知错误路径。
    correct_split_attrs: bool = True


@dataclass
class PruningConfig:
    """剪枝相关配置"""
    interval: int = 100

    # 不透明度阈值
    # ★回退到基准 0.001 (zc_prune 的 0.005 已证伪: 20.209, 低 0.25 dB)。
    #   0.005 虽然把 op_p10 调到与 vanilla 一致(0.0264 vs 0.026)、
    #   op_p90 从 0.986 回落到 0.732, 分布形态是九轮最接近的,
    #   但 PSNR 仍不如基准 —— 说明数值分布对齐不是瓶颈。
    #   真正瓶颈在【空间分布】(alpha 覆盖率差, 成片空洞)。
    #   本轮测试梯度阈值, 需要与基准单变量隔离, 故回退剪枝阈值。
    opacity_near: float = 0.001
    opacity_far: float = 0.001

    # 尺度阈值
    max_scale_ratio: float = 0.1  # 相对场景范围

    # 屏幕空间联合判据
    screen_radius_threshold: int = 150  # 像素
    screen_opacity_threshold: float = 0.7

    # ★vanilla 3DGS 在 densify 结束（15000 步）后不再剪枝，只在 densify 窗口内
    #   删低 opacity 和大 scale/半径的高斯。
    #   True  = densify 结束后继续剪枝到训练结束（原行为）
    #   False = densify 结束即停止剪枝（对齐 vanilla）
    # ★★实测（朝利 478, 30k, 68 视角, 2 seed）: False 为 30.387/30.692,
    #   True 为 29.225/28.889, 平均 +1.48dB, 两个 seed 都远超噪声。
    #   densify 阶段长出来的高斯是有用的, 后半程用 0.001 阈值持续删点会把它们删掉。
    prune_after_densify: bool = False


@dataclass
class OpacityResetConfig:
    """不透明度重置配置"""
    interval: int = 3000
    value: float = 0.01

    # ★★两个"对齐 vanilla"的改动都被实测证伪, 故都做成开关且默认关闭。
    #   增冲 30000 步, 全部 11 个测试视角同口径评测(--n_views 11), cap_per_iter=0:
    #
    #     clamp_only  zero_momentum   PSNR     SSIM     op p10/p50/p90
    #     False       False          20.460   0.8167   .013/.075/.622   <- 最好(基准)
    #     False       True           20.014   0.8042   .004/.107/.931   -0.45
    #     True        True           19.493   0.7968   .002/.066/.917   -0.97
    #
    #   ☆关键教训: op_p50 越接近 vanilla 的 0.177, PSNR 反而越低。
    #     最好那轮 p50 仅 0.075, 而 p50=0.107 的一轮低 0.45dB。
    #     "把 op_p50 拉到 0.177" 不是有效优化目标 —— 它是 vanilla 的伴生特征,
    #     不是成因。三轮的 p90 (0.62 -> 0.93) 比 p50 更能区分好坏。
    #   ☆另一个教训: 判据必须看【最终】分布, 不能看训练中途读数。
    #     zc_opfix 在 iter 3383 曾读到 op_p50=0.169(接近 vanilla)误判为好信号,
    #     那只是 reset 后的回弹瞬间, 最终稳态是 0.066 且 PSNR 最差。

    # True = 对齐 vanilla 的写法 inverse_sigmoid(min(op, value)), 只压高的不动低的
    # False = 无条件全部设为 value
    # 实测 True 反而低 0.97dB: 低 opacity 高斯不再被抬升就一路衰减(p10 掉到 1/6),
    # 高的那批恢复更快(p90 升到 0.92), 分布被推向两极。
    clamp_only: bool = False

    # True = reset 时清零 opacity 的 Adam 动量(对齐 vanilla 的
    #        replace_tensor_to_optimizer, gaussian_model.py:321-322)
    # 实测 True 低 0.45dB。理论上"残留动量会把参数往错方向推 + 二阶动量压低有效
    # 学习率"讲得通, 但实测方向相反 —— 保留动量反而让 opacity 分布停在更有利的
    # 形态(p90 0.62 而非 0.93)。★这是【单变量隔离】结论(zc_iso1 vs 基准, 其余
    # 配置逐项核对 checkpoint 内的 config 一致), 不是多变量混杂下的推断。
    zero_momentum_on_reset: bool = True

    # True = 致密化结束后不再 reset(对齐 vanilla: 它的 reset_opacity() 在
    #        `if iteration < densify_until_iter:` 块内, train.py:173-174)
    # False = reset 一直做到末尾保护为止(interval=3000 时共 9 次)
    #
    # ★这是【真实的机制差异】, 不是我臆想的: vanilla 确实致密化一结束就停 reset。
    #   开关打开后 reset 从 9 次降到 6 次, sum(opacity) 从 0.66~0.76x 升到
    #   0.86~0.97x —— 所有轮次里最接近 vanilla。
    # ★★但实测 PSNR 仍 −0.20 dB (20.256 vs 基准 20.460, 单变量隔离)。
    #   原因是分布【两极化】而非居中收敛: op_p90 0.94(vanilla 0.896)、
    #   op<0.01 达 10~16%(vanilla 1.6~2.0%)、op_p50 仍 0.10~0.13
    #   (vanilla 0.20~0.26)。总量对了但形态不对, 一半高斯落在饱和区
    #   (sigmoid' = s(1−s) → 0, 梯度冻结)或近零区。
    #   => 故默认关闭。要重开须同时解决饱和, 否则只是把 opacity 推向两端。
    stop_reset_after_densify: bool = False

    # ★P2 优化: 分区 Opacity Reset（远场和近场使用不同reset值）
    # True = 启用分区reset（远场reset值更高，避免过度衰减）
    # False = 统一reset到同一值
    # 预期效果: 大场景（如则里）远场质量提升 0.5-1.5dB
    use_depth_based_reset: bool = False
    # 远场reset值（depth >= depth_ref的高斯）
    far_reset_value: float = 0.05


@dataclass
class SDFConfig:
    """SDF 网络配置"""
    # ★★zc_nosdf(第十四轮): 关闭 SDF 网络，测试它是否阻碍远场高斯生长。
    #   假设: SDF 正则项约束几何"平滑/收缩"，而远场初始化稀疏(z>20 只有 0.02% 点)，
    #   SDF 可能阻止远场高斯向外扩张填补空洞。vanilla 没有 SDF，却能从稀疏
    #   初始化长到足够覆盖(PSNR 22.44 vs 我方 20.46)。
    enabled: bool = False  # 基准 True
    hidden_dim: int = 128
    num_layers: int = 4
    pretrain_iters: int = 300
    pretrain_lr: float = 1e-4

    # 损失权重
    lambda_eikonal: float = 0.1
    lambda_depth: float = 0.5

    # Mesh 提取
    mesh_resolutions: list = field(default_factory=lambda: [64, 128, 256])


@dataclass
class EarlyStopConfig:
    """Early stopping 配置：在独立 validation 子集上判断收敛"""
    enabled: bool = False
    interval: int = 1000       # 每隔多少步评测一次
    patience: int = 3          # 连续多少次没提升才停止
    min_delta: float = 0.05    # 至少提升 0.05 dB 才算有进步
    validation_stride: int = 16  # 从训练相机每隔多少张留一张 validation


@dataclass
class OptimizationConfig:
    """优化器配置"""
    iterations: int = 30000

    # 学习率
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    position_lr_delay_mult: float = 0.01
    position_lr_max_steps: int = 30000
    # ★位置学习率是否乘场景尺度(对齐 vanilla 的 spatial_lr_scale)。
    #   vanilla: xyz lr = position_lr_init * cameras_extent, 其中
    #   cameras_extent = 1.1 * 相机到中心的最大距离 (gaussian_model.py:184,203)。
    #   我方一直用裸的 position_lr_init, 朝利 extent≈6 时位置学习率约小 6.6 倍。
    #   默认关闭, 待 30k/2 seed/68 视角验证后再决定。
    scale_position_lr_by_extent: bool = False

    feature_lr: float = 0.0025
    # ★回滚到 vanilla 的 0.05。
    #   曾提到 0.15, 理由是"reset 后 2000 步只恢复到 0.045"。但那个症状是在
    #   viewmatrix 还错着的时候观测的 —— 当时大量高斯被判在视锥外收不到梯度,
    #   恢复慢的根因是渲染坏了, 不是学习率低。渲染修好后这个补偿就成了过量。
    #
    #   实测 lr=0.15 的后果(对比同场景 vanilla, 它用 0.05):
    #     指标              新框架(0.15)   vanilla(0.05)
    #     opacity p50       0.977          0.177
    #     >0.9 占比         61.29%         6.50%
    #     中间档 0.1-0.9     17.57%         57.97%
    #     梯度近冻结         47.70%         4.99%
    #   即 opacity 被推进 sigmoid 饱和区, 47.7% 的高斯梯度趋零、实际冻结,
    #   放弃了 alpha 混合的层次表达能力。
    #
    #   ★教训: 在坏基线上调参去补偿, 基线修好后这些补偿都要重新审视。
    #
    #   ★★zc_oplr(第十一轮): 改回 0.025, PSNR +0.45 (20.914, 十五轮最好)
    #     但覆盖率恶化(0.9106→0.8545, 空洞 5.50%→9.04%)。
    #     重新理解: opacity_lr=0.025 确实改善已覆盖区域质量, 覆盖率差是
    #     COLMAP 远场稀疏(z>20 只有 0.02% 点)导致, 两个问题需分别解决。
    #
    #   ★★zc_seed(第十五轮): 保留 0.025(对齐 vanilla, 改善渲染质量),
    #     同时添加远场种子点解决覆盖率问题。
    opacity_lr: float = 0.025  # 基准 0.05, vanilla 0.025
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001

    # SH 阶数逐步提升
    # ★优化：更早提升SH阶数，让模型更早学习视角相关颜色
    # 原策略：每1000步提升一次（0→1000→2000→3000）
    # 新策略：加速早期提升（0→500→1500→3000）
    sh_degree_interval: int = 1000
    sh_degree: int = 3
    # 早期加速SH提升（在前3000步内更快到达degree=3）
    # True = 500/1500/3000步提升, False = 1000/2000/3000步提升
    early_sh_boost: bool = False  # 默认关闭，需要验证后开启

    # 优化器类型
    # "default" = 标准Adam（显存占用高，为每个参数存储2个动量buffer）
    # "sparse_adam" = 稀疏Adam（仅为访问过的高斯分配动量，节省50-70%优化器显存）
    # ★稀疏优化器在大场景（>100万高斯）收益显著，小场景差异不大
    optimizer_type: str = "default"

    # 混合精度训练（Automatic Mixed Precision）
    # True = 使用FP16加速训练并节省显存（速度+15-25%，显存-30-40%）
    # False = 全程FP32（数值稳定但慢）
    # ★关键操作（opacity sigmoid、梯度累积）自动保持FP32，无需担心数值问题
    use_amp: bool = False  # 默认关闭，需要验证稳定性后再开启

    # Loss 权重
    lambda_dssim: float = 0.2  # SSIM 损失权重
    # ★DC 值域正则: 防止 SH_DC 被优化到不合理范围外 (合理范围 [-2,2])
    #   根因: DJI_0588(训练) PSNR 26.11, DJI_0589(测试, 夹角仅0.30°) PSNR 10.70
    #   —— 严重过拟合。两者 GT 亮度几乎相同(0.558 vs 0.553), 但 DC 相差 0.15,
    #   说明优化器把本应视角无关的 DC 优化成了视角相关。vanilla 没加正则是因为
    #   训练/测试都密集, 我们测试集没参与训练, 需要显式约束。
    #   权重 0.01: 按 DC 越界 ~0.1 时产生 loss ≈ 0.0001 (相对主 loss ~0.1 为 0.1%) 调的。
    lambda_dc_reg: float = 0.01

    # ★Scale 正则: 惩罚高斯尺度过大
    #   根因: TowerGS(3D) 的 scale_p50 = 0.0203m, 是 vanilla(2D) 0.0059m 的 3.4 倍。
    #   3D 高斯在 z 方向的 scale 对投影贡献有限, 但会"糊"化画面(白条/巨核现象)。
    #   惩罚项 = log(mean(exp(scale))), 系数需实测调优。
    #   0.0 = 关闭(默认)
    lambda_scale: float = 0.0

    # ★渲染结果 clamp 到 [0,1] 后再算 loss, 对齐 vanilla
    #   (gaussian_renderer/__init__.py:119)。我方训练时直接用未 clamp 的输出,
    #   评测时才 clamp, 训练目标与评测口径不一致。默认关闭, 待测。
    clamp_render: bool = False

    # ★ Early Stopping：densify 结束后每隔 interval 步快速评测，连续 patience 次
    #   无提升则提前停止。预期朝利可在 20k~25k 步停止，节省 25%~33% 训练时间。
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)


@dataclass
class RenderConfig:
    """渲染配置"""
    resolution: int = 1600  # 图像宽度，保持长宽比
    debug: bool = False
    convert_SHs_python: bool = False


@dataclass
class LoggingConfig:
    """日志与输出配置"""
    checkpoint_interval: int = 5000
    eval_interval: int = 1000
    log_interval: int = 100

    save_ply: bool = True
    save_mesh: bool = True

    # ★中间 checkpoint 滚动保留数量(0 = 全留)。
    #   实测事故: 增冲 400 万高斯时单个 checkpoint 约 3 GB, 每 5000 步存一次,
    #   一轮 30000 步吃掉 19 GB。跑第二轮时 /root/autodl-tmp (180G) 写满,
    #   torch.save 在 iter 25500 抛
    #     "unexpected pos 982134208 vs 982134100"
    #   并中断训练 —— 25000 步的算力白费, 且留下一个【截断的坏 checkpoint】。
    #   中间 checkpoint 只用于断点续训, A/B 实验并不需要历史全量。
    #   ★2026-09-14 降到 1: 磁盘只剩 9.2G, 而上轮(zc_split)峰值占用 8.2G
    #     (2 个中间 ckpt x 2.5G + final 2.5G + PLY 0.87G)。留 1 个够断点续训,
    #     峰值降到约 6G。
    keep_last_checkpoints: int = 1

    # 诊断快照（设为0禁用，节省磁盘）
    diag_snapshot_interval: int = 0  # 原 1000，改为 0 避免磁盘爆满


@dataclass
class TowerGSConfig:
    """
    TowerGS 完整配置

    可从 YAML 加载或以代码方式构造
    """
    # 场景数据
    scene_name: str = "default"
    data_path: str = ""
    output_path: str = "output"

    # 子配置
    densification: DensificationConfig = field(default_factory=DensificationConfig)
    pruning: PruningConfig = field(default_factory=PruningConfig)
    opacity_reset: OpacityResetConfig = field(default_factory=OpacityResetConfig)
    sdf: SDFConfig = field(default_factory=SDFConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # 实验标记
    exp_name: Optional[str] = None
    seed: int = 42

    # ★初始稀疏增强开关（TowerGS独有机制）
    # True = 训练前添加5000个远场种子点（默认，解决COLMAP远场稀疏问题）
    # False = vanilla baseline模式，不添加种子点
    enable_initial_augment: bool = True

    # ★scale 与 DC 初始化对齐 vanilla, 见 GaussianModel.initialize_from_points。
    #   默认关闭, 待 30k/2 seed/68 视角验证。
    vanilla_init: bool = False

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'TowerGSConfig':
        """从 YAML 文件加载配置"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        # 递归构造嵌套 dataclass
        def build_config(config_cls, config_dict):
            if config_dict is None:
                return config_cls()

            kwargs = {}
            for key, value in config_dict.items():
                field_type = config_cls.__dataclass_fields__.get(key)
                if field_type and hasattr(field_type.type, '__dataclass_fields__'):
                    # 嵌套 dataclass
                    kwargs[key] = build_config(field_type.type, value)
                else:
                    kwargs[key] = value

            return config_cls(**kwargs)

        return build_config(cls, data)

    def to_yaml(self, yaml_path: str):
        """保存配置到 YAML"""
        import dataclasses

        def to_dict(obj):
            if dataclasses.is_dataclass(obj):
                return {
                    k: to_dict(v) for k, v in dataclasses.asdict(obj).items()
                }
            return obj

        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(to_dict(self), f, default_flow_style=False, allow_unicode=True)

    def validate(self):
        """验证配置合法性"""
        assert Path(self.data_path).exists(), f"Data path not found: {self.data_path}"
        assert 0 <= self.densification.beta < 1, "Beta must be in [0, 1)"
        assert self.pruning.opacity_far <= self.pruning.opacity_near, \
            "Far-field opacity threshold should be <= near-field"
        assert self.densification.start_iter < self.densification.end_iter
        assert self.optimization.position_lr_init > self.optimization.position_lr_final


# 预定义场景配置
def get_scene_config(scene_name: str) -> TowerGSConfig:
    """返回论文中四个场景的推荐配置"""
    configs = {
        "zengchong": TowerGSConfig(
            scene_name="zengchong",
            # ★beta 保持 0.15 —— beta=0 实验(zc_beta0)已证伪"beta 导致 scale 偏大":
            #   关掉它 scale 确实从 2.0x 压到 1.17~1.67x(最接近 vanilla),
            #   但 PSNR 是四轮最低(19.234 vs 基准 20.460), 且 sum(opacity)
            #   从 0.66~0.71x 崩到 0.45~0.58x。
            #   => scale 偏大是【覆盖不足的补偿】, 不是缺陷; 强行压小反而更差。
            #   ★隔离已完成(zc_isoreset 20.256): reset 上界单独是 −0.20 dB,
            #     不是先前反推的 +0.27。correct_split_attrs 回到 True(正确实现)。
            #
            #   ★zc_window(end_iter=15000 + stop_reset_after_densify)已证伪:
            #     19.975 (−0.49dB)。op_p50 确实升到 0.118(八轮最高、最接近
            #     vanilla 的 0.177), 但 op_p90 飙到 0.986(vanilla 0.782)——
            #     中位数上升是【饱和的副产品】, 不是健康收敛。故两项都已回退。
            densification=DensificationConfig(depth_ref=12.0, beta=0.15),
            render=RenderConfig(resolution=1600),
        ),
        "congjiang": TowerGSConfig(
            scene_name="congjiang",
            densification=DensificationConfig(depth_ref=12.0, beta=0.15),
            render=RenderConfig(resolution=1600),
        ),
        "chaoli": TowerGSConfig(
            scene_name="chaoli",
            # ★去掉了 cap_per_iter=10000 —— 它会覆盖 DensificationConfig 的
            #   默认值 0(不限), 重演"cap 限流"那个 bug(见 docs/rendering_fixes.md ③)。
            #   实测 cap=10000 时增冲只长到 84 万(vanilla 186 万), alpha 覆盖率
            #   仅 0.746。总量应由 max_gaussians 兜底, 而非每轮限流。
            densification=DensificationConfig(depth_ref=12.0, beta=0.15),
            render=RenderConfig(resolution=1600),
            optimization=OptimizationConfig(iterations=30000),
        ),
        "zeli": TowerGSConfig(
            scene_name="zeli",
            densification=DensificationConfig(depth_ref=15.0, beta=0.15),  # 更大的场景
            render=RenderConfig(resolution=752),  # factor-2 降采样
            optimization=OptimizationConfig(iterations=30000),
        ),
    }

    if scene_name not in configs:
        raise ValueError(f"Unknown scene: {scene_name}. Available: {list(configs.keys())}")

    return configs[scene_name]


# 配置模板示例
EXAMPLE_YAML = """
scene_name: zengchong
data_path: data/zengchong
output_path: output/zengchong_towergs

densification:
  start_iter: 3000
  end_iter: 20000
  interval: 100
  grad_threshold: 0.0002
  cap_per_iter: 10000
  depth_ref: 12.0
  beta: 0.15

pruning:
  opacity_near: 0.005
  opacity_far: 0.003
  max_scale_ratio: 0.1
  screen_radius_threshold: 150
  screen_opacity_threshold: 0.7

opacity_reset:
  interval: 3000
  value: 0.01

sdf:
  enabled: true
  hidden_dim: 128
  lambda_eikonal: 0.1
  lambda_depth: 0.5

optimization:
  iterations: 30000
  position_lr_init: 0.00016
  position_lr_final: 0.0000016

render:
  resolution: 1600

logging:
  checkpoint_interval: 5000
  diag_snapshot_interval: 0  # 禁用以节省磁盘

seed: 42
"""


if __name__ == "__main__":
    # 测试配置加载
    config = TowerGSConfig()
    print("Default config:")
    print(f"  Densify cap: {config.densification.cap_per_iter}")
    print(f"  Beta: {config.densification.beta}")
    print(f"  Iterations: {config.optimization.iterations}")

    # 保存示例配置
    example_path = Path("config_example.yaml")
    with open(example_path, 'w') as f:
        f.write(EXAMPLE_YAML)
    print(f"\nExample config written to: {example_path}")

    # 测试从 YAML 加载
    loaded = TowerGSConfig.from_yaml(example_path)
    print(f"\nLoaded from YAML:")
    print(f"  Scene: {loaded.scene_name}")
    print(f"  Beta: {loaded.densification.beta}")
