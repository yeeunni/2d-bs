"""2D-DBS-plane-hybrid: per-pixel depth ratio for --hybrid_depth.
2D-DBS-window-hybrid: with --window_surfaces the masks are the window id maps (palette index > 0), not eroded.

surf_depth = (1 - r) x expected depth + r x median depth with r = 1 inside the view's mirror mask (<source>/<plane_mask_dir>/<name>.png,
the masks of the plane prior) and r = depth_ratio (0) outside. A view without a nonempty mask uses depth_ratio everywhere. The same map
is used in training (normal consistency, plane depth term, SfM depth gate), for the mesh (TSDF of the train views) and for the depth maps
of render.py; RGB, alpha and the rendered normal do not depend on it.
"""
import torch
from utils.mask_losses import load_plane_masks
from utils.window_surfaces import load_window_masks


def ratio_map(mask, outside=0.0):
    """(H, W) bool mask -> (1, H, W) float ratio map on the GPU (1 inside, outside elsewhere)."""
    m = mask.to("cuda", non_blocking=True)
    return torch.where(m, torch.ones((), device="cuda"), torch.full((), float(outside), device="cuda"))[None]


class HybridDepth:
    """Masks of a list of cameras (train or test) for rendering a hybrid-depth run."""

    def __init__(self, cams, cfg):
        self.outside = float(getattr(cfg, "depth_ratio", 0.0))
        if getattr(cfg, "window_surfaces", ""):     # 2D-DBS-window-hybrid: palette id maps, any window id, not eroded (as train.py)
            self.masks, _ = load_window_masks(cams, cfg.source_path, cfg.plane_mask_dir, 0)
        else:
            self.masks = load_plane_masks(cams, cfg.source_path, getattr(cfg, "images", "images"), cfg.plane_mask_dir)

    def __call__(self, cam):
        m = self.masks.get(cam.image_name)
        return None if m is None else ratio_map(m, self.outside)


def hybrid_on(cfg_or_pipe):
    return bool(getattr(cfg_or_pipe, "hybrid_depth", False))
