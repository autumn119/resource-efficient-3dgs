"""
优化器状态维护 —— densify/prune 后重建优化器。

★为什么必须有这个模块:
  GaussianModel 的 add_gaussians / prune_gaussians 用
  `self._xyz = nn.Parameter(torch.cat([...]))` 重建参数, 这会产生【全新的
  Python 对象】。而 Adam 在训练开始时就构造好了, 它的 param_groups 和
  state 字典里存的是【最初那批张量的引用】。参数一被替换, 优化器就在更新
  已经没人使用的旧张量 —— 模型参数从此不再被优化。

  实测症状(增冲 30k): iter 5000 时 opacity 分布健康(p50=0.90), densify
  开始后彻底退化成恒等于 reset 值 0.01, 此后 20000 步一动不动;
  最终 PSNR 7.2 dB(旧代码 22.2)。位置/scale 同样失去优化, 所以 densify
  也找不到该长的地方, 高斯数只有旧代码的 40%。

★vanilla 3DGS 用 optimizer.state 的 in-place 替换来解决同一问题
  (scene/gaussian_model.py 的 cat_tensors_to_optimizer / _prune_optimizer)。
  这里实现等价逻辑, 并保留 Adam 动量: 存活的高斯搬运其 exp_avg/exp_avg_sq,
  新增的补零 —— 丢掉动量会让 densify 后 loss 明显抖动。
"""
from typing import Dict, List, Optional

import torch


# 与 _setup_optimizers 中的 param_groups 顺序/命名保持一致
GAUSSIAN_PARAM_NAMES = ["xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"]

_NAME_TO_ATTR = {
    "xyz": "_xyz",
    "f_dc": "_features_dc",
    "f_rest": "_features_rest",
    "opacity": "_opacity",
    "scaling": "_scaling",
    "rotation": "_rotation",
}


def capture_optimizer_state(
    optimizer: torch.optim.Optimizer,
) -> Dict[str, dict]:
    """按 param_group 的 name 抓取当前 Adam 状态。

    Returns:
        {group_name: {"exp_avg": Tensor, "exp_avg_sq": Tensor, "step": ...}}
        没有状态的 group(还没 step 过)不会出现在结果里。
    """
    captured = {}
    for group in optimizer.param_groups:
        name = group.get("name")
        if name not in _NAME_TO_ATTR:
            continue
        p = group["params"][0]
        st = optimizer.state.get(p)
        if st is None:
            continue
        captured[name] = {
            "exp_avg": st.get("exp_avg"),
            "exp_avg_sq": st.get("exp_avg_sq"),
            "step": st.get("step"),
            "use_fp16_momentum": st.get("use_fp16_momentum", False),
        }
    return captured


def rebind_optimizer(
    optimizer: torch.optim.Optimizer,
    gaussians,
    captured: Dict[str, dict],
    keep_mask: Optional[torch.Tensor] = None,
    n_new: int = 0,
    append_first: bool = False,
) -> None:
    """把优化器重新绑定到 densify/prune 之后的新参数张量, 并迁移动量。

    Args:
        optimizer: 高斯参数的 Adam
        gaussians: GaussianModel(参数已被替换为新张量)
        captured: capture_optimizer_state() 在【操作之前】抓取的状态
        keep_mask: 针对操作【前】那批高斯的保留掩码 [N_old]; 纯追加时传 None
        n_new: 新追加的高斯数; 纯剪枝时为 0
        append_first: 形状变化的顺序。
            False (默认, 纯 prune): 只做 mask
            True  (densify+删父):   先在尾部追加 n_new 个零动量,
                                    再对【前 N_old 段】应用 keep_mask
            ★这个顺序必须与 densify 的实际操作一致 —— split 是
              "先 add_gaussians 追加子代, 再 prune 掉父代", 若顺序搞反,
              Adam 动量会与参数错位, 静默地优化错误的高斯。

    ★调用顺序要求: 必须在 densify/prune 修改 gaussians 之后调用,
      且 captured 必须是操作【之前】抓的 —— 否则动量长度对不上。
    """
    for group in optimizer.param_groups:
        name = group.get("name")
        if name not in _NAME_TO_ATTR:
            continue

        old_param = group["params"][0]
        new_param = getattr(gaussians, _NAME_TO_ATTR[name])

        # 丢弃旧张量在 optimizer.state 里的条目, 避免内存泄漏
        optimizer.state.pop(old_param, None)

        # 把 group 指向新的参数对象 —— 这一步是修复的核心
        group["params"] = [new_param]

        st = captured.get(name)
        if st is None or st["exp_avg"] is None:
            continue

        new_state = _migrate_state(st, new_param, keep_mask, n_new, append_first)
        if new_state is not None:
            optimizer.state[new_param] = new_state


def _migrate_state(
    st: dict,
    new_param: torch.Tensor,
    keep_mask: Optional[torch.Tensor],
    n_new: int,
    append_first: bool = False,
) -> Optional[dict]:
    """迁移单个参数的 Adam 动量: 存活的搬运, 新增的补零。

    两种形状变化顺序:
      append_first=False: 只 mask (纯 prune)
      append_first=True : 先尾部追加 n_new 个零, 再对前 N_old 段 mask
                          (densify: 先加子代, 再删被 split 的父代)

    ★支持 FP16 动量：如果动量是 float16 而参数是 float32，自动转换并保持 FP16 存储
    """
    out = {}
    # 检测是否使用 FP16 动量
    use_fp16 = st.get('use_fp16_momentum', False)

    for key in ("exp_avg", "exp_avg_sq"):
        old = st[key]
        if old is None:
            return None

        n_old = old.shape[0]
        # 记录原始 dtype（FP16 动量需要保持）
        original_dtype = old.dtype

        if append_first:
            # 1) 尾部追加子代(零动量)
            if n_new > 0:
                pad_shape = (n_new,) + tuple(old.shape[1:])
                old = torch.cat(
                    [old, torch.zeros(pad_shape, dtype=old.dtype, device=old.device)],
                    dim=0,
                )
            # 2) 对【前 n_old 段】应用父代保留掩码, 子代全保留
            if keep_mask is not None:
                if keep_mask.shape[0] != n_old:
                    return None
                full = torch.ones(old.shape[0], dtype=torch.bool, device=old.device)
                full[:n_old] = keep_mask
                old = old[full]
        else:
            if keep_mask is not None:
                if keep_mask.shape[0] != n_old:
                    # 长度不符说明 captured 不是操作前抓的, 安全起见放弃动量
                    return None
                old = old[keep_mask]
            if n_new > 0:
                pad_shape = (n_new,) + tuple(old.shape[1:])
                old = torch.cat(
                    [old, torch.zeros(pad_shape, dtype=old.dtype, device=old.device)],
                    dim=0,
                )

        # ★修正：只检查形状，不检查 dtype（FP16 动量与 FP32 参数兼容）
        if old.shape != new_param.shape:
            # 形状仍不符 => 不冒险迁移, 让 Adam 从零动量重新起步
            return None

        # ★保持原始 dtype（FP16 动量继续用 FP16 存储）
        out[key] = old.to(original_dtype)

    if st.get("step") is not None:
        out["step"] = st["step"]

    # ★传递 FP16 标记到新状态
    if use_fp16:
        out['use_fp16_momentum'] = True

    return out


def assert_optimizer_bound(optimizer: torch.optim.Optimizer, gaussians) -> None:
    """自检: 优化器持有的张量必须与模型当前参数是【同一对象】。

    ★这是防回归的关键断言。参数被 nn.Parameter 重建后若忘记 rebind,
      训练不会报错, 只会静默地不再优化 —— 只能靠这种恒等性检查抓出来。
    """
    for group in optimizer.param_groups:
        name = group.get("name")
        if name not in _NAME_TO_ATTR:
            continue
        held = group["params"][0]
        actual = getattr(gaussians, _NAME_TO_ATTR[name])
        if held is not actual:
            raise RuntimeError(
                f"优化器与模型参数解绑: group '{name}' 持有的张量不是 "
                f"gaussians.{_NAME_TO_ATTR[name]} —— densify/prune 后漏了 "
                f"rebind_optimizer(), 该参数将不再被优化。"
            )
