"""
渲染模块 - 接入 diff_gaussian_rasterization
"""
import torch
from typing import Tuple, Optional
from dataclasses import dataclass

try:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    RASTERIZER_AVAILABLE = True
except ImportError:
    RASTERIZER_AVAILABLE = False
    print("Warning: diff_gaussian_rasterization not available")

from ..core.gaussian import GaussianModel, Camera


@dataclass
class RenderOutput:
    """渲染输出"""
    image: torch.Tensor          # [3, H, W] RGB
    depth: torch.Tensor          # [H, W] 深度图
    alpha: torch.Tensor          # [H, W] 累积不透明度
    radii: torch.Tensor          # [N] 每个高斯的屏幕半径
    visibility_filter: torch.Tensor  # [N] 是否可见
    # ★屏幕空间位置张量: backward 后 .grad 即 densify 判据 (对齐 vanilla)
    viewspace_points: torch.Tensor = None  # [N, 3], requires_grad


def render_gaussian_splatting(
    gaussians: GaussianModel,
    camera: Camera,
    bg_color: torch.Tensor = None,
    scaling_modifier: float = 1.0,
) -> RenderOutput:
    """
    渲染高斯场景

    Args:
        gaussians: 高斯模型
        camera: 相机
        bg_color: 背景颜色 [3]，默认黑色(与 COLMAP 数据集 white_background=False 一致)
        scaling_modifier: 尺度缩放因子（调试用）

    Returns:
        RenderOutput 包含图像、深度、可见性等
    """
    if not RASTERIZER_AVAILABLE:
        raise RuntimeError("diff_gaussian_rasterization not installed")

    if bg_color is None:
        # ★默认黑色: 数据集 cfg_args 里 white_background=False。
        #   之前硬编码白色, 导致未被高斯覆盖的像素全是 1.0 —— 实测渲染均值
        #   0.945~1.000 而 GT 只有 0.478~0.558, 就是白底透出来的。
        bg_color = torch.zeros(3, device=gaussians.get_xyz().device)

    # 提取高斯参数
    # ★混合精度训练：确保关键参数为FP32（rasterizer CUDA kernel不支持FP16）
    means3D = gaussians.get_xyz().float()
    opacity = gaussians.get_opacity().float()
    scales = gaussians.get_scaling().float()
    rotations = gaussians.get_rotation().float()
    # ★必须传【全部 16 个】SH 系数, 不能按 active_sh_degree 截断。
    #   实际用几阶由 raster_settings.sh_degree 控制; 截断会让反向传播回来的
    #   梯度形状与参数不符 (degree=1 时报 "invalid gradient at index 2")。
    shs = gaussians.get_all_features().float()

    # ★means2D 必须 requires_grad + retain_grad: 它承载屏幕空间梯度,
    #   是 densify 的判据来源 (对齐 vanilla 的 viewspace_point_tensor)。
    means2D = torch.zeros_like(means3D, requires_grad=True, dtype=torch.float32)
    try:
        means2D.retain_grad()
    except Exception:
        pass

    # 构造光栅化设置
    raster_settings = GaussianRasterizationSettings(
        image_height=camera.height,
        image_width=camera.width,
        tanfovx=camera.width / (2 * camera.fx),
        tanfovy=camera.height / (2 * camera.fy),
        bg=bg_color,
        scale_modifier=scaling_modifier,
        # ★不要再 .T —— 这两个 helper 内部已按光栅器要求转置过。
        #   之前外面又转置一次, 等于抵消了, 是 radii 全 0 的第二个原因。
        viewmatrix=_get_world_to_view_transform(camera),
        projmatrix=_get_full_projection_transform(camera),
        sh_degree=gaussians.active_sh_degree,
        # ★相机中心按 vanilla cameras.py:89 从 world_view_transform 反推,
        #   与 viewmatrix 严格自洽; 自己算 -R^T·T 容易与上面的约定错位。
        campos=_get_camera_center(camera),
        prefiltered=False,
        debug=False,
        antialiasing=False,  # 新版光栅器需要此参数
    )

    # 创建光栅化器
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # ★SH 布局: 官方光栅器要 [N, K, 3], 不要转置。
    #   之前 transpose(1,2) 成 [N, 3, K] 是错的 —— degree=0 时 K=1 碰巧不崩,
    #   degree≥1 就会在 backward 时形状不符。
    # ★colors_precomp / cov3D_precomp 必须传 None, 不能传空张量。
    #   包装层用 `is None` 判断"提供了哪一种颜色来源", 传空张量会被当成
    #   "同时提供了 shs 和 colors_precomp" 而直接抛异常。
    #   (曾误以为 None 会变成 CPU 空张量导致 numel 溢出 —— A/B 实测证伪:
    #    None/None 正常渲出 500/500, 空张量反而报错。)
    rendered_output = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=None,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )

    # 处理不同版本的光栅器返回值
    if isinstance(rendered_output, tuple):
        if len(rendered_output) == 2:
            rendered_image, radii = rendered_output
        elif len(rendered_output) == 3:
            # 新版可能返回 (image, radii, depth) 或其他
            rendered_image, radii, _ = rendered_output
        else:
            rendered_image = rendered_output[0]
            radii = rendered_output[1]
    else:
        rendered_image = rendered_output
        radii = torch.zeros(means3D.shape[0], device=means3D.device)

    # ★depth 和 alpha 是占位实现，训练循环不用，删掉节省每步分配 + 范数计算
    depth = None
    alpha = None

    # 可见性过滤：半径 > 0 表示在视锥内
    visibility_filter = radii > 0

    return RenderOutput(
        image=rendered_image,
        depth=depth,
        alpha=alpha,
        radii=radii,
        visibility_filter=visibility_filter,
        viewspace_points=means2D,
    )


def _get_world_to_view_transform(camera: Camera) -> torch.Tensor:
    """世界->相机变换矩阵, 已按光栅器要求转置 [4, 4]

    ★★不要在这里再对 camera.R 做转置 —— 会比 vanilla 多转一次。

    vanilla 的链条是两层, 各自都有一次转置:
      1) dataset_readers 里存的 R 已经是 qvec2rotmat(qvec).transpose()
      2) getWorld2View 里 Rt[:3,:3] = R.transpose()  (把上面那次转回来)
      3) cameras.py:86 再 .transpose(0,1) 给光栅器
    而我们的 colmap_loader 里 Camera.R 直接存 qvec2rotmat(qvec),
    【没有第 1 层】。所以照抄 2)+3) 两次转置就等于多转一次。

    实测指纹(diag_raster_diff): 与 vanilla 的 world_view_transform 比,
    索引 [6]=[1,2] 与 [9]=[2,1] 这对转置位置上的值互换且变号
    (DJI_0571: [6] -0.708062 <-> [9] 0.708195), 正是多转一次的特征。
    后果: 高斯被变换到错误位置 => 大量判在视锥外
    (vanilla 可见 491,346, 我们 0)。

    ★campos 不受影响: Camera.position = -R.T @ T 用的是未转置的 R,
      自成一体, 所以那一项一直是对的(实测 maxdiff 2.4e-07)。
    """
    Rt = torch.zeros(4, 4, device=camera.R.device, dtype=torch.float32)
    Rt[:3, :3] = camera.R                    # ★不转置
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0
    # 光栅器内部按行主序+右乘使用矩阵
    return Rt.transpose(0, 1)


def _get_camera_center(camera: Camera) -> torch.Tensor:
    """相机中心(世界坐标) [3]

    ★直接用 Camera.position (= -R^T·T), 它已被独立验证过:
      diag_camera_pairing 用它把 COLMAP 记录的每图观测点投影回去,
      落图率 100%、重投影中位误差 0.53px。

    ★不要改成 world_view_transform.inverse()[3,:3]。
      我曾照抄 vanilla cameras.py:89 那么写, 实测反推值与真实相机位置
      差 7.0 个单位(场景 extent 仅 6.13), z 分量符号都反了。
      vanilla 那行成立的前提是它的 world_view_transform 由 getWorld2View2
      生成并按其特定约定转置, 索引 [3,:3] 才对应平移部分; 我们的矩阵
      行列约定不同, 取出来的不是相机中心。
      后果: 光栅器用 campos 算 SH 视角方向, campos 错 => 所有视角相关
      颜色全错, 且训练与评测走同一路径, 监督信号从一开始就是错的。
    """
    return camera.position


def _get_projection_matrix(camera: Camera) -> torch.Tensor:
    """OpenGL 风格 NDC 投影矩阵, 已转置 [4, 4]

    ★对齐 vanilla getProjectionMatrix(znear, zfar, fovX, fovY)。
      之前我用 K @ [R|T] 构造的是【像素坐标】投影, 与光栅器要的
      【NDC 投影】完全不是一回事。
    """
    dev = camera.R.device
    znear, zfar = 0.01, 100.0

    tan_half_x = camera.width / (2.0 * camera.fx)
    tan_half_y = camera.height / (2.0 * camera.fy)

    top = tan_half_y * znear
    bottom = -top
    right = tan_half_x * znear
    left = -right

    P = torch.zeros(4, 4, device=dev, dtype=torch.float32)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)

    return P.transpose(0, 1)


def _get_full_projection_transform(camera: Camera) -> torch.Tensor:
    """full_proj = world_view_transform @ projection_matrix

    ★对齐 vanilla cameras.py:88 的 bmm 顺序。两者都是【已转置】的矩阵,
      相乘顺序不能颠倒。
    """
    wv = _get_world_to_view_transform(camera)
    pm = _get_projection_matrix(camera)
    return wv.unsqueeze(0).bmm(pm.unsqueeze(0)).squeeze(0)


def _render_depth(
    means3D: torch.Tensor,
    opacity: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    camera: Camera,
    raster_settings,
) -> torch.Tensor:
    """
    渲染深度图（简化实现）

    完整实现需要修改光栅化器或用单独的depth rasterizer
    """
    # 占位：返回相机坐标系Z值的加权平均
    # TODO: 实际应该用 alpha 混合的深度
    depths_cam = torch.norm(means3D - camera.position, dim=1, keepdim=True)
    depth_map = torch.zeros(
        raster_settings.image_height,
        raster_settings.image_width,
        device=means3D.device
    )

    # 简化版：直接投影到图像平面（不准确，待改进）
    return depth_map


def _render_alpha(
    means3D: torch.Tensor,
    opacity: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    camera: Camera,
    raster_settings,
) -> torch.Tensor:
    """
    渲染累积不透明度图（简化实现）
    """
    alpha_map = torch.zeros(
        raster_settings.image_height,
        raster_settings.image_width,
        device=means3D.device
    )

    # TODO: 实际应该用光栅化器渲染 alpha 通道
    return alpha_map


def update_gaussian_statistics(
    gaussians: GaussianModel,
    camera: Camera,
    render_output: RenderOutput,
):
    """
    更新高斯统计量（梯度累加、访问次数、最小深度）

    在反向传播后调用
    """
    # 屏幕空间梯度（需要在 loss.backward() 之后）
    if gaussians.get_xyz().grad is not None:
        # 简化：用3D位置梯度的2D投影范数
        grad_norm = torch.norm(gaussians.get_xyz().grad, dim=1)

        # 只累加可见的高斯
        visible_mask = render_output.visibility_filter
        gaussians.grad_accum_2d[visible_mask] += grad_norm[visible_mask]
        gaussians.visit_count[visible_mask] += 1

        # 更新最小深度
        depths = torch.norm(gaussians.get_xyz() - camera.position, dim=1)
        gaussians.min_depth = torch.minimum(gaussians.min_depth, depths)
