"""2D-DBS-window: one fitted surface per window id instead of one fixed plane.

surfaces.json (window_20261111/scripts/fit_windows.py): per id an origin o, rows of R = local axes u v w and a height field
w = a u^2 + b uv + c v^2 + d u + e v + f (a plane when a = b = c = 0), all in colmap_world.

Each masked pixel of id k follows the tangent plane of S_k where its ray meets S_k: unit normal n*(p) and offset n*(p).X*(p). The
plane terms then keep their form per pixel (utils/mask_losses.py):
  plane normal : 1 - (n_rendered . n*(p))^2
  plane depth  : z (r . n*) - (offset - n*.C) = n*.(X(z) - X*), the first-order perpendicular distance to S_k
  hinge band   : z* -/+ delta / |r . n*| (perpendicular half-width delta), the rasterizer band channels as before
Rays follow utils/plane_geom._rays (camera z = 1, integer pixel coordinates), so the ray parameter of the hit is the camera depth z*.
"""
import json

import numpy as np
import torch
from PIL import Image

from utils.plane_geom import _rays


class WindowSurfaces:
    def __init__(self, path, domain_margin=0.10):
        p = json.load(open(path))
        if p.get("coordinate_system") != "colmap_world":
            raise ValueError(f"{path}: surfaces must declare coordinate_system=colmap_world")
        self.path = path
        self.surf = {}
        for k, s in p["windows"].items():
            u0, u1, v0, v1 = s["domain"]
            mu, mv = domain_margin * (u1 - u0), domain_margin * (v1 - v0)
            self.surf[int(k)] = dict(o=torch.tensor(s["origin"], dtype=torch.float64), R=torch.tensor(s["R"], dtype=torch.float64),
                                     coef=[float(c) for c in s["coef"]], dom=(u0 - mu, u1 + mu, v0 - mv, v1 + mv),
                                     name=s.get("name", str(k)), model=s.get("stats", {}).get("model", "?"))

    def metadata(self):
        return {"window_surfaces": self.path, "window_ids": {k: f"{s['name']} ({s['model']})" for k, s in self.surf.items()}}

    @torch.no_grad()
    def targets(self, view, idmap, device="cuda", min_cos=0.05):
        """n (3, H, W) unit normal of S_id at the hit, offset (H, W) = n.X*, z (H, W) camera depth of the hit, valid (H, W)."""
        rays, C = _rays(view, device)
        H, W = idmap.shape
        idm = idmap.to(device)
        n_map = torch.zeros(3, H, W, device=device)
        off = torch.zeros(H, W, device=device)
        zmap = torch.zeros(H, W, device=device)
        valid = torch.zeros(H, W, dtype=torch.bool, device=device)
        Cd = C.double()
        for k in torch.unique(idm).tolist():
            if k == 0 or k not in self.surf:
                continue
            S = self.surf[k]
            m = idm == k
            r = rays[m].double()
            o, R = S["o"].to(device), S["R"].to(device)
            a, b, c, d, e, f = S["coef"]
            q = R @ (Cd - o)
            s = r @ R.T
            A2 = a * s[:, 0] ** 2 + b * s[:, 0] * s[:, 1] + c * s[:, 1] ** 2
            B = (2 * a * q[0] * s[:, 0] + b * (q[0] * s[:, 1] + q[1] * s[:, 0]) + 2 * c * q[1] * s[:, 1]
                 + d * s[:, 0] + e * s[:, 1] - s[:, 2])
            C0 = a * q[0] ** 2 + b * q[0] * q[1] + c * q[1] ** 2 + d * q[0] + e * q[1] + f - q[2]
            inf = torch.full_like(B, float("inf"))
            lin = A2.abs() < 1e-12 * (B.abs() + 1e-30)
            tl = -C0 / torch.where(B.abs() > 0, B, torch.ones_like(B))
            t = torch.where(lin & (tl > 0), tl, inf)
            disc = B * B - 4 * A2 * C0
            sq = torch.sqrt(disc.clamp_min(0))
            qq = -0.5 * (B + torch.where(B >= 0, sq, -sq))
            r1 = qq / torch.where(A2.abs() > 0, A2, torch.ones_like(A2))
            r2 = C0 / torch.where(qq.abs() > 0, qq, torch.ones_like(qq))
            r1 = torch.where(r1 > 0, r1, inf)
            r2 = torch.where(r2 > 0, r2, inf)
            t = torch.where(~lin & (disc >= 0), torch.minimum(r1, r2), t)
            u = q[0] + t * s[:, 0]
            v = q[1] + t * s[:, 1]
            u0, u1, v0, v1 = S["dom"]
            ok = torch.isfinite(t) & (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
            nl = torch.stack([-(2 * a * u + b * v + d), -(b * u + 2 * c * v + e), torch.ones_like(u)], -1)
            nl = nl / nl.norm(dim=-1, keepdim=True)
            nw = nl @ R
            X = Cd + t[:, None] * r
            cos = (r * nw).sum(-1).abs() / r.norm(dim=-1).clamp_min(1e-12)
            ok &= cos >= min_cos
            tt = torch.where(ok, t, torch.zeros_like(t))
            n_map[:, m] = torch.where(ok[:, None], nw, torch.zeros_like(nw)).T.float()
            off[m] = torch.where(ok, (nw * X).sum(-1), torch.zeros_like(t)).float()
            zmap[m] = tt.float()
            valid[m] = ok
        return n_map, off, zmap, valid


def load_window_masks(cameras, source_path, mask_dir, erode_px=2):
    """Palette / index masks (0 = no window, k = window id) at each camera's render size, each id eroded by erode_px.
    Returns (bool masks, uint8 id maps) as CPU tensors, only views with a window."""
    import os
    root = mask_dir if os.path.isabs(mask_dir) else os.path.join(source_path, mask_dir)
    masks, ids = {}, {}
    for cam in cameras:
        p = os.path.join(root, cam.image_name + ".png")
        if not os.path.exists(p):
            continue
        with Image.open(p) as im:
            raw = np.asarray(im)                       # palette index, never luminance (ids 1 / 2 would fall under 127)
        if raw.ndim != 2:
            raise ValueError(f"{p}: expected a single-channel index mask")
        idm = torch.from_numpy(np.array(Image.fromarray(raw.astype(np.uint8)).resize((cam.image_width, cam.image_height), Image.NEAREST)))
        if erode_px > 0:
            out = torch.zeros_like(idm)
            for k in torch.unique(idm).tolist():
                if k == 0:
                    continue
                notk = (idm != k).float()[None, None]
                grown = torch.nn.functional.max_pool2d(notk, 2 * erode_px + 1, stride=1, padding=erode_px)[0, 0] > 0
                out[(idm == k) & ~grown] = k
            idm = out
        if (idm > 0).any():
            masks[cam.image_name] = idm > 0
            ids[cam.image_name] = idm
    if not masks:
        raise ValueError(f"no window masks in {root}")
    print(f"[window masks] {len(masks)}/{len(cameras)} views with windows from {root} (ids eroded by {erode_px} px)")
    return masks, ids
