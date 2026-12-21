# 分区Opacity Reset的补丁代码
import torch

def patch_opacity_resetter():
    """
    为OpacityResetter添加分区reset支持
    """
    from towergs.training.pruning import OpacityResetter
    from towergs.core.gaussian import inverse_sigmoid
    
    original_init = OpacityResetter.__init__
    original_reset = OpacityResetter.reset
    
    def new_init(self, config):
        original_init(self, config)
        self.use_depth_based_reset = getattr(config, "use_depth_based_reset", False)
        self.far_reset_value = getattr(config, "far_reset_value", 0.05)
    
    def new_reset(self, gaussians, optimizer=None, depth_ref=None):
        if self.use_depth_based_reset and depth_ref is not None:
            print(f"[OpacityReset] Executing depth-based reset: near={self.value}, far={self.far_reset_value}, depth_ref={depth_ref}")
            
            min_depths = gaussians.min_depth
            far_mask = min_depths >= depth_ref
            near_mask = ~far_mask
            
            if self.clamp_only:
                current_opacity = gaussians.get_opacity()
                new_opacity = current_opacity.clone()
                new_opacity[near_mask] = torch.min(
                    current_opacity[near_mask],
                    torch.full_like(current_opacity[near_mask], self.value)
                )
                new_opacity[far_mask] = torch.min(
                    current_opacity[far_mask],
                    torch.full_like(current_opacity[far_mask], self.far_reset_value)
                )
                gaussians.set_opacity(new_opacity)
            else:
                reset_values = torch.full_like(gaussians.get_opacity(), self.value)
                reset_values[far_mask] = self.far_reset_value
                reset_values_clamped = torch.clamp(reset_values, min=0.001, max=0.999)
                new_opacity_logits = inverse_sigmoid(reset_values_clamped)
                gaussians._opacity.data = new_opacity_logits
            
            print(f"  Near: {near_mask.sum().item():,} gaussians reset to {self.value}")
            print(f"  Far:  {far_mask.sum().item():,} gaussians reset to {self.far_reset_value}")
        else:
            print(f"[OpacityReset] Executing reset to {self.value}, zero_momentum={self.zero_momentum}, clamp_only={self.clamp_only}")
            gaussians.reset_opacity(self.value, clamp_only=self.clamp_only)
        
        if optimizer is not None and self.zero_momentum:
            for group in optimizer.param_groups:
                if group.get("name") != "opacity":
                    continue
                p = group["params"][0]
                st = optimizer.state.get(p)
                if st is not None:
                    if "exp_avg" in st:
                        st["exp_avg"].zero_()
                    if "exp_avg_sq" in st:
                        st["exp_avg_sq"].zero_()
    
    OpacityResetter.__init__ = new_init
    OpacityResetter.reset = new_reset
