"""Fixed-plane geometry of a view for the 2D-DBS-plane terms (plane JSON: n.X = offset, colmap_world).

Pixel rays follow the plane depth loss (utils/mask_losses.py): K from the projection with ndc2pix (W/2, H/2), integer pixel
coordinates, rays with camera z = 1, so a rendered camera depth z meets the point C + z r and n.X - offset = z (r.n) - (offset - n.C).
  band_map     : per-pixel plane band (2, H, W) for the rasterizer: camera depths z_lo, z_hi of the plane -/+ delta (perpendicular)
                 at the masked pixels whose ray meets the plane at |cos| >= min_cos; -1 elsewhere (no band)
  plane_depth  : plane camera depth z_p, ray . n and the valid map of a view (evaluation)
  virtual_keep : per primitive 0 / 1: 0 for a primitive this view sees through the mirror, i.e. its centre lies more than margin
                 behind the plane (away from the cameras) and projects inside the view's (dilated) mask; 1 otherwise. Real geometry
                 behind the plane outside the mirror projects outside the mask and is kept.
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_plane(path):
    p = json.load(open(path))
    if p.get("coordinate_system") != "colmap_world":
        raise ValueError(f"{path}: plane must declare coordinate_system=colmap_world")
    n = np.asarray(p["normal"], np.float64)
    length = float(np.linalg.norm(n))
    return torch.tensor(n / length, dtype=torch.float32), float(p["offset"]) / length


def camera_side(cameras, n, offset):
    """+1 / -1: the side of the plane all cameras are on (n.C - offset); raises if they are not on one side."""
    s = torch.stack([(c.camera_center.detach().cpu().float() @ n) - offset for c in cameras])
    if not ((s > 0).all() or (s < 0).all()):
        raise ValueError(f"cameras on both sides of the plane ({int((s > 0).sum())} / {int((s < 0).sum())})")
    return 1.0 if s[0] > 0 else -1.0


def _rays(view, device):
    """World rays (H, W, 3) with camera z = 1 for integer pixel coordinates, and the camera centre."""
    c2w = view.world_view_transform.detach().to(device).T.inverse()
    W, H = view.image_width, view.image_height
    ndc2pix = torch.tensor([[W / 2, 0, 0, W / 2], [0, H / 2, 0, H / 2], [0, 0, 0, 1]], dtype=torch.float32, device=device).T
    K = ((c2w.T @ view.full_proj_transform.detach().to(device)) @ ndc2pix)[:3, :3].T
    y, x = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32), torch.arange(W, device=device, dtype=torch.float32),
                          indexing="ij")
    pix = torch.stack([x, y, torch.ones_like(x)], -1).reshape(-1, 3)
    return (pix @ K.inverse().T @ c2w[:3, :3].T).reshape(H, W, 3), c2w[:3, 3]


@torch.no_grad()
def plane_depth(view, n, offset, device="cuda"):
    """z_p (H, W) plane camera depth, dn (H, W) = r . n, cos (H, W) = |r . n| / |r|."""
    rays, C = _rays(view, device)
    n = n.to(device)
    dn = rays @ n
    numer = offset - C @ n
    zp = numer / torch.where(dn.abs() > 1e-8, dn, torch.full_like(dn, 1e-8))
    cos = dn.abs() / rays.norm(dim=-1).clamp_min(1e-8)
    return zp, dn, cos


@torch.no_grad()
def band_map(view, mask, n, offset, delta, min_cos=0.05, device="cuda"):
    """(2, H, W) float32 z_lo, z_hi around the plane (perpendicular half-width delta, scene units) at valid masked pixels, -1 else;
    and the valid map."""
    zp, dn, cos = plane_depth(view, n, offset, device)
    mask = mask.to(device)
    valid = mask & torch.isfinite(zp) & (zp > 0) & (cos >= min_cos)
    dz = delta / dn.abs().clamp_min(1e-8)
    band = torch.stack([zp - dz, zp + dz]).float()
    band = torch.where(valid[None], band, torch.full_like(band, -1.0))
    return band.contiguous(), valid


def dilate(mask, px):
    if px <= 0:
        return mask
    m = mask.float()[None, None]
    return (F.max_pool2d(m, 2 * px + 1, stride=1, padding=px)[0, 0] > 0)


@torch.no_grad()
def virtual_keep(xyz, view, mask_dil, n, offset, side, margin):
    """(N,) float 0 / 1, see the module docstring. mask_dil: bool (H, W) on xyz's device."""
    n = n.to(xyz.device)
    behind = ((xyz @ n) - offset) * side < -margin
    ph = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)
    pv = ph @ view.world_view_transform.to(xyz.device)
    pp = ph @ view.full_proj_transform.to(xyz.device)
    W, H = view.image_width, view.image_height
    w = pp[:, 3:4].clamp_min(1e-8)
    px = ((pp[:, 0:1] / w + 1.0) * W - 1.0) * 0.5
    py = ((pp[:, 1:2] / w + 1.0) * H - 1.0) * 0.5
    xi, yi = px[:, 0].round().long(), py[:, 0].round().long()
    inimg = (pv[:, 2] > 0) & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    inmask = torch.zeros_like(behind)
    inmask[inimg] = mask_dil[yi[inimg], xi[inimg]]
    return (~(behind & inmask)).float()


def load_view_mask(source_path, mask_dir, view):
    """bool (H, W) CPU mask of a view at its render size, or None."""
    root = mask_dir if os.path.isabs(mask_dir) else os.path.join(source_path, mask_dir)
    p = os.path.join(root, view.image_name + ".png")
    if not os.path.exists(p):
        return None
    m = np.asarray(Image.open(p).convert("L").resize((view.image_width, view.image_height), Image.NEAREST))
    return torch.from_numpy(m > (127 if m.max() > 1 else 0))


class GeomRender:
    """Second (geometry) render of 2D-DBS-plane (--geom_render): the primitives each view sees through the mirror are left out.
    Built from a run's cfg for rendering / evaluation (masks of any split), or by train.py with its train masks."""

    def __init__(self, n, offset, side, margin, dilate_px, scene_scale):
        self.n, self.offset, self.side = n, offset, side
        self.margin = margin * scene_scale
        self.dilate_px = dilate_px
        self.cache = {}
        self.source = self.mask_dir = None      # from_cfg: masks read from the dataset for views not given one

    @classmethod
    def from_cfg(cls, cfg, scene):
        n, offset = load_plane(cfg.plane_fixed_normal_path)
        cams = scene.getTrainCameras() + scene.getTestCameras()
        g = cls(n, offset, camera_side(cams, n, offset), cfg.virtual_margin, cfg.virtual_mask_dilate, scene.cameras_extent)
        g.source, g.mask_dir = cfg.source_path, cfg.plane_mask_dir
        return g

    def mask(self, view, given=None):
        if view.image_name not in self.cache:
            m = given if given is not None else (load_view_mask(self.source, self.mask_dir, view) if self.source else None)
            self.cache[view.image_name] = None if m is None or not bool(m.any()) else dilate(m.cuda(), self.dilate_px)
        return self.cache[view.image_name]

    def keep(self, xyz, view, given=None):
        """(N,) keep weights for view, or None when the view has no mask (nothing seen through a mirror)."""
        m = self.mask(view, given)
        if m is None:
            return None
        return virtual_keep(xyz.detach(), view, m, self.n, self.offset, self.side, self.margin)
