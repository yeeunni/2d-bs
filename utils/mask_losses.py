"""2D-DBS-plane-ramp: plane normal / plane depth / hinge each have their own linear ramp (pn_*, pd_*, hinge_* start / ramp;
-1 = the shared plane_prior_start / plane_prior_ramp, i.e. the 2D-DBS-plane behaviour).

Mask inputs and the masked losses of 2dbeta_mcmc (utils/plane_prior.py, utils/distortion_loss.py, utils/loss_utils.py).

Masks mark the planar reflector (mirror / glossy table) in each train view: <source>/<plane_mask_dir>/<image_name>.png, binary 0/1 or
0/255, at the RGB image size. Losses (weights ramp in together from plane_prior_start over plane_prior_ramp iterations):
  plane normal  : alpha-weighted mean over valid mask pixels of 1 - (n_rendered . n_plane)^2; n_plane from a fixed JSON (normal,
                  offset in colmap_world, n.X = offset) or, without one, the dominant axis of the cached per-view normal scatter
  plane depth   : alpha-weighted Huber of the signed distance of the rendered surface point to the fixed plane / scene radius
  mask distortion: 2DGS depth distortion averaged separately inside (lambda_mask_dist) and outside (lambda_dist) the mask
  normal consistency inside the mask: kept (default), rendered normal detached (stop_grad_mask_consistency), or excluded
                  (plane_exclude_consistency); outside the mask it is the 2DGS term
The capacity-neutral boundary split of 2dbeta_mcmc (utils/boundary_geometry.py) is not part of this code.
2D-DBS-window (--window_surfaces, utils/window_surfaces.py): masks are id maps (0 = none, k = window k) and every masked pixel
  follows the tangent plane of its own window surface S_k where its ray meets it (n*(p), offset n*(p).X*(p)), so the plane normal,
  plane depth and hinge keep their form per pixel; with window_id_balance each window id gets the same total weight in each term.
2D-DBS-plane (utils/plane_geom.py; weights ramp with the plane terms):
  plane hinge   : mean over the band pixels (valid masked pixels) of relu(A_front - hinge_front)^2 + relu(hinge_plane - A_plane)^2,
                  A_front / A_plane = accumulated alpha in front of the plane -/+ band delta (rasterizer band channels): the 0.5
                  crossing of the median depth then lies inside the band
  geometry floor: with --geom_render, mean over the masked pixels of relu(geom_alpha_floor - alpha)^2 of the geometry render
"""

from pathlib import Path
import math
import json
import hashlib

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from utils.plane_geom import band_map, _rays
from utils.window_surfaces import WindowSurfaces


def uses_masks(opt):
    return (opt.lambda_plane_prior > 0 or opt.lambda_plane_depth > 0 or opt.plane_exclude_consistency
            or opt.stop_grad_mask_consistency or opt.mask_distort
            or getattr(opt, "lambda_plane_hinge", 0.0) > 0 or getattr(opt, "geom_render", False))


def plane_losses_on(opt):
    """True when the plane terms (or the excluded consistency) run: the masked distortion then follows their ramp."""
    return opt.lambda_plane_prior > 0 or opt.lambda_plane_depth > 0 or opt.plane_exclude_consistency


def validate_mask_options(opt):
    depth_weight = getattr(opt, "lambda_plane_depth", 0.0)
    if not math.isfinite(depth_weight) or depth_weight < 0:
        raise ValueError("lambda_plane_depth must be finite and nonnegative")
    window = bool(getattr(opt, "window_surfaces", ""))
    if window and (getattr(opt, "drop_virtual_points", False) or getattr(opt, "geom_render", False)):
        raise ValueError("--window_surfaces: --drop_virtual_points and --geom_render are not implemented for window surfaces")
    if depth_weight > 0 and not (getattr(opt, "plane_fixed_normal_path", "") or window):
        raise ValueError("Plane depth requires a fixed normal/offset JSON")
    delta = getattr(opt, "plane_depth_huber_delta", 0.01)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("plane_depth_huber_delta must be finite and positive")
    if not 0 < getattr(opt, "plane_depth_min_cos", 0.05) <= 1:
        raise ValueError("plane_depth_min_cos must be in (0, 1]")
    if not math.isfinite(opt.lambda_plane_prior) or opt.lambda_plane_prior < 0:
        raise ValueError("lambda_plane_prior must be finite and nonnegative")
    if opt.plane_prior_start < 0 or opt.plane_prior_ramp < 0:
        raise ValueError("plane prior start/ramp must be nonnegative")
    if not 0 <= opt.plane_prior_min_alpha <= 1:
        raise ValueError("plane_prior_min_alpha must be in [0, 1]")
    if opt.plane_prior_min_pixels < 1:
        raise ValueError("plane_prior_min_pixels must be positive")
    if not 0 < opt.plane_prior_min_eigengap <= 1:
        raise ValueError("plane_prior_min_eigengap must be in (0, 1]")
    for name in ("lambda_dist", "lambda_mask_dist"):
        value = getattr(opt, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if opt.lambda_mask_dist > 0 and not opt.mask_distort:
        raise ValueError("lambda_mask_dist requires --mask_distort")
    if opt.stop_grad_mask_consistency and opt.plane_exclude_consistency:
        raise ValueError("--stop_grad_mask_consistency requires masked consistency; remove --plane_exclude_consistency")
    if getattr(opt, "drop_virtual_points", False) and not (opt.plane_mask_dir and opt.plane_fixed_normal_path):
        raise ValueError("--drop_virtual_points needs --plane_mask_dir and --plane_fixed_normal_path")
    if getattr(opt, "plane_depth_on", "surf") not in ("surf", "both"):
        raise ValueError("plane_depth_on must be surf or both")
    hinge = getattr(opt, "lambda_plane_hinge", 0.0)
    if not math.isfinite(hinge) or hinge < 0:
        raise ValueError("lambda_plane_hinge must be finite and nonnegative")
    if (hinge > 0 or getattr(opt, "geom_render", False)) and not (opt.plane_fixed_normal_path or window):
        raise ValueError("the plane hinge and --geom_render need --plane_fixed_normal_path")
    if hinge > 0 and opt.lambda_plane_prior <= 0 and opt.lambda_plane_depth <= 0:
        raise ValueError("the plane hinge ramps with the plane terms: give --lambda_plane_prior or --lambda_plane_depth")
    if not (0 <= getattr(opt, "plane_hinge_front", 0.4) < getattr(opt, "plane_hinge_plane", 0.6) <= 1):
        raise ValueError("need 0 <= plane_hinge_front < plane_hinge_plane <= 1")
    if getattr(opt, "mask_dist_from", -1) >= 0 and not opt.mask_distort:
        raise ValueError("--mask_dist_from requires --mask_distort")
    if getattr(opt, "geom_render", False) and opt.lambda_plane_prior <= 0 and opt.lambda_plane_depth <= 0:
        raise ValueError("--geom_render ramps with the plane terms: give --lambda_plane_prior or --lambda_plane_depth")


def load_plane_masks(cameras, source_path, images_dir, mask_dir, require_complete=False):
    """Load only train masks as CPU bool tensors; do not erode final masks again."""
    source = Path(source_path)
    directory = Path(mask_dir)
    if not directory.is_absolute():
        directory = source / directory
    if not directory.is_dir():
        raise FileNotFoundError(f"Plane mask directory not found: {directory}")
    images = {}
    for path in (source / images_dir).iterdir():
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
            continue
        if path.stem in images:
            raise ValueError(f"Ambiguous RGB image stem: {path.stem}")
        images[path.stem] = path
    masks = {}
    missing = []
    seen = set()
    for camera in cameras:
        name = camera.image_name
        if name in seen:
            raise ValueError(f"Duplicate train camera image name: {name}")
        seen.add(name)
        path = directory / f"{name}.png"
        if not path.is_file():
            missing.append(name)
            continue
        with Image.open(path) as mask_image, Image.open(images[name]) as rgb:
            if mask_image.size != rgb.size:
                raise ValueError(f"Mask/RGB size mismatch: {path}")
            raw = np.asarray(mask_image)
            if raw.ndim != 2 or not np.isin(raw, [0, 1, 255]).all():
                raise ValueError(f"Expected single-channel binary 0/1 or 0/255 mask: {path}")
            binary = Image.fromarray((raw > 0).astype(np.uint8))
            resized = binary.resize(
                (camera.image_width, camera.image_height), Image.Resampling.NEAREST
            )
            mask = torch.from_numpy(np.array(resized, dtype=bool, copy=True))
        if mask.any() or require_complete:
            masks[name] = mask
    if require_complete and missing:
        raise FileNotFoundError(f"Masks required for every train view; missing: {', '.join(missing)}")
    if not masks:
        raise ValueError(f"No nonempty training masks found in {directory}")
    print(f"[plane prior] {len(masks)}/{len(cameras)} train masks loaded from {directory}")
    if missing:
        print(f"[plane prior] missing masks (prior skipped): {', '.join(missing)}")
    return masks


class PlaneNormalPrior:
    def __init__(self, masks, train_view_count, opt, resume_iteration=0, scene_scale=1.0, idmaps=None):
        validate_mask_options(opt)
        self.masks = masks
        self.window = WindowSurfaces(opt.window_surfaces) if getattr(opt, "window_surfaces", "") else None
        self.idmaps = idmaps
        self.id_balance = bool(getattr(opt, "window_id_balance", 1))
        self._tcache = (None, None)
        self._hinge_w = None
        if self.window is not None and idmaps is None:
            raise ValueError("window surfaces need the id maps (utils/window_surfaces.load_window_masks)")
        self.max_age = 2 * train_view_count
        self.start = max(opt.plane_prior_start, resume_iteration)
        self.ramp = opt.plane_prior_ramp
        # 2D-DBS-plane-ramp: per-term ramps, -1 -> the shared one
        per = lambda v, d: d if v is None or v < 0 else v
        self.pn_start = max(per(getattr(opt, "pn_start", -1), opt.plane_prior_start), resume_iteration)
        self.pn_ramp = per(getattr(opt, "pn_ramp", -1), opt.plane_prior_ramp)
        self.pd_start = max(per(getattr(opt, "pd_start", -1), opt.plane_prior_start), resume_iteration)
        self.pd_ramp = per(getattr(opt, "pd_ramp", -1), opt.plane_prior_ramp)
        self.hinge_start = max(per(getattr(opt, "hinge_start", -1), opt.plane_prior_start), resume_iteration)
        self.hinge_ramp = per(getattr(opt, "hinge_ramp", -1), opt.plane_prior_ramp)
        self.max_weight = opt.lambda_plane_prior
        self.min_alpha = opt.plane_prior_min_alpha
        self.min_pixels = opt.plane_prior_min_pixels
        self.min_eigengap = opt.plane_prior_min_eigengap
        self.cache = {}
        self.fixed_normal = None
        self.fixed_offset = None
        self.depth_max_weight = getattr(opt, "lambda_plane_depth", 0.0)
        self.exclude_consistency = getattr(opt, "plane_exclude_consistency", False)
        self.depth_delta = getattr(opt, "plane_depth_huber_delta", 0.01)
        self.depth_min_cos = getattr(opt, "plane_depth_min_cos", 0.05)
        self.scene_scale = float(scene_scale)
        self.hinge_weight = getattr(opt, "lambda_plane_hinge", 0.0)
        self.hinge_front = getattr(opt, "plane_hinge_front", 0.4)
        self.hinge_plane = getattr(opt, "plane_hinge_plane", 0.6)
        self.band_delta = getattr(opt, "plane_band_delta", 0.012)
        self.floor = getattr(opt, "geom_alpha_floor", 0.2)
        self.floor_weight = getattr(opt, "lambda_geom_floor", 1.0) if getattr(opt, "geom_render", False) else 0.0
        need_offset = self.hinge_weight > 0 or getattr(opt, "geom_render", False)
        if not math.isfinite(self.scene_scale) or self.scene_scale <= 0:
            raise ValueError("scene_scale must be finite and positive")
        self.target_metadata = {"target_mode": "dynamic_consensus"}
        target_path = getattr(opt, "plane_fixed_normal_path", "")
        if self.window is not None:
            self.target_metadata = dict(target_mode="window_surfaces", id_balance=self.id_balance, depth_distance_scale=self.scene_scale,
                                        **self.window.metadata())
            target_path = ""
        if target_path:
            path = Path(target_path).expanduser().resolve()
            raw = path.read_bytes()
            payload = json.loads(raw)
            if payload.get("coordinate_system") != "colmap_world":
                raise ValueError("Fixed normal must declare coordinate_system=colmap_world")
            axis = np.asarray(payload.get("normal"), dtype=np.float64)
            if (axis.shape != (3,) or not np.isfinite(axis).all()
                    or not math.isfinite(float(np.linalg.norm(axis)))
                    or np.linalg.norm(axis) < 1e-8):
                raise ValueError("Fixed normal must be a finite nonzero 3-vector")
            axis_length = float(np.linalg.norm(axis))
            axis = axis / axis_length
            self.fixed_normal = torch.tensor(axis, dtype=torch.float32)
            self.target_metadata = dict(target_mode="fixed_external",
                                        fixed_normal=axis.tolist(),
                                        fixed_normal_path=str(path),
                                        fixed_normal_sha256=hashlib.sha256(raw).hexdigest())
            if self.depth_max_weight > 0 or need_offset:
                offset = payload.get("offset")
                if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset):
                    raise ValueError("Plane depth requires a finite numeric offset in n.X=b convention")
                self.fixed_offset = float(offset) / axis_length
                self.target_metadata.update(fixed_offset=self.fixed_offset,
                                            depth_distance_scale=self.scene_scale,
                                            plane_equation="normal.dot(X)=offset")

    def weight(self, iteration):
        return self.max_weight * self._ramp(iteration, self.pn_start, self.pn_ramp)

    @staticmethod
    def _ramp(iteration, start, ramp):
        if iteration <= start:
            return 0.0
        return min((iteration - start) / ramp, 1.0) if ramp else 1.0

    def ramp_factor(self, iteration):
        """The shared ramp (plane_prior_start / plane_prior_ramp): masked distortion and geometry floor."""
        return self._ramp(iteration, self.start, self.ramp)

    def depth_weight(self, iteration):
        return self.depth_max_weight * self._ramp(iteration, self.pd_start, self.pd_ramp)

    def hinge_factor(self, iteration):
        """2D-DBS-plane-ramp: the hinge ramp (hinge_start / hinge_ramp, default the shared one)."""
        return self._ramp(iteration, self.hinge_start, self.hinge_ramp)

    def targets(self, image_name, view, device="cuda"):
        """2D-DBS-window: (n (3, H, W), offset (H, W), z* (H, W), valid (H, W)) of a view, cached for the current view."""
        if self._tcache[0] != image_name:
            self._tcache = (image_name, self.window.targets(view, self.idmaps[image_name], device, self.depth_min_cos))
        return self._tcache[1]

    def id_weights(self, image_name, sel):
        """Per-pixel weight 1 / (pixels of its id among sel) for the selected pixels (bool (H, W)); ones without balancing."""
        ids = self.idmaps[image_name].to(sel.device)[sel].long()
        if not self.id_balance:
            return torch.ones(ids.shape[0], device=sel.device)
        counts = torch.bincount(ids, minlength=256).float()
        return 1.0 / counts[ids].clamp_min(1)

    def band(self, image_name, view):
        """(band (2, H, W), valid (H, W)) of a masked train view, or (None, None)."""
        if self.window is not None and image_name in self.masks:
            n, off, z, tvalid = self.targets(image_name, view)
            valid = tvalid & self.masks[image_name].to(tvalid.device)
            if int(valid.sum()) < self.min_pixels:
                return None, None
            rays, _ = _rays(view, valid.device)
            dn = (rays * n.permute(1, 2, 0)).sum(-1)
            dz = self.band_delta * self.scene_scale / dn.abs().clamp_min(1e-8)
            band = torch.stack([z - dz, z + dz]).float()
            band = torch.where(valid[None], band, torch.full_like(band, -1.0))
            self._hinge_w = (valid, self.id_weights(image_name, valid))
            return band.contiguous(), valid
        if self.fixed_offset is None or image_name not in self.masks:
            return None, None
        band, valid = band_map(view, self.masks[image_name], self.fixed_normal, self.fixed_offset,
                               self.band_delta * self.scene_scale, self.depth_min_cos)
        if int(valid.sum()) < self.min_pixels:
            return None, None
        return band, valid

    def hinge_loss(self, band_alpha, valid, diagnostics=False):
        """Unweighted plane hinge from the rasterizer band channels (2, H, W) at the valid band pixels."""
        a_front, a_plane = band_alpha[0][valid], band_alpha[1][valid]
        per = F.relu(a_front - self.hinge_front).square() + F.relu(self.hinge_plane - a_plane).square()
        if self.window is not None and self._hinge_w is not None and self._hinge_w[0] is valid:
            wid = self._hinge_w[1]
            loss = (wid * per).sum() / wid.sum()
        else:
            loss = per.mean()
        stats = {}
        if diagnostics:
            with torch.no_grad():
                stats = {"hinge_A_front": float(a_front.mean()), "hinge_A_plane": float(a_plane.mean()),
                         "hinge_median_in_band": float(((a_front < 0.5) & (a_plane >= 0.5)).float().mean()),
                         "hinge_loss": float(loss)}
        return loss, stats

    def floor_loss(self, image_name, alpha, diagnostics=False):
        """Unweighted geometry-render alpha floor inside the mask (keeps a plane layer for the geometry terms)."""
        mask = self.masks[image_name].to(alpha.device)
        a = alpha[0][mask]
        loss = F.relu(self.floor - a).square().mean()
        stats = {"geom_alpha_mean": float(a.detach().mean()), "floor_loss": float(loss.detach())} if diagnostics else {}
        return loss, stats

    def consistency_mean(self, image_name, error):
        """Exclude direct masked terms; retain original full-image denominator."""
        if not self.exclude_consistency or image_name not in self.masks:
            return error.mean()
        mask = self.masks[image_name].to(error.device)
        if error.shape != (1, *mask.shape):
            raise ValueError("Consistency/mask shape mismatch")
        return error.masked_fill(mask.unsqueeze(0), 0).mean()

    def depth_loss(self, image_name, depth, alpha, view, iteration, diagnostics=False):
        stats = {"depth_active": 0.0, "depth_valid_fraction": 0.0}
        zero = depth.new_zeros(())
        if self.depth_weight(iteration) == 0 or image_name not in self.masks:
            return zero, stats
        mask = self.masks[image_name].to(depth.device)
        if depth.shape != (1, *mask.shape) or alpha.shape != depth.shape:
            raise ValueError("Depth/alpha/mask shape mismatch")
        with torch.no_grad():
            # Identical intrinsics/pixel convention to depths_to_points, without
            # its hardcoded CUDA allocation. Rays have camera z=1, not unit length.
            c2w = view.world_view_transform.detach().to(depth).T.inverse()
            W, H = view.image_width, view.image_height
            if mask.shape != (H, W):
                raise ValueError("Camera/depth size mismatch")
            ndc2pix = depth.new_tensor([[W/2, 0, 0, W/2],
                                       [0, H/2, 0, H/2], [0, 0, 0, 1]]).T
            projection = c2w.T @ view.full_proj_transform.detach().to(depth)
            K = (projection @ ndc2pix)[:3, :3].T
            y, x = mask.nonzero(as_tuple=True)
            pixels = torch.stack([x.to(depth.dtype), y.to(depth.dtype), torch.ones_like(x, dtype=depth.dtype)], dim=1)
            rays = pixels @ K.inverse().T @ c2w[:3, :3].T
            if self.window is not None:          # 2D-DBS-window: the tangent plane of the pixel's own window surface
                tn, toff, tz, tvalid = self.targets(image_name, view, depth.device)
                n_px = tn[:, y, x].T.to(depth)
                denom = (rays * n_px).sum(1)
                numer = toff[y, x].to(depth) - n_px @ c2w[:3, 3]
                denom = torch.where(tvalid[y, x], denom, torch.zeros_like(denom))
            else:
                n = self.fixed_normal.to(depth)
                denom = rays @ n
                numer = self.fixed_offset - c2w[:3, 3] @ n
            cosine = denom.abs() / rays.norm(dim=1).clamp_min(1e-8)
            target_depth = numer / torch.where(denom.abs() > 1e-8, denom, torch.ones_like(denom))
            a = alpha.detach()[0, y, x]
            d = depth.detach()[0, y, x]
            valid = (torch.isfinite(d) & (d > 0) & torch.isfinite(a)
                     & (a > self.min_alpha) & torch.isfinite(target_depth)
                     & (target_depth > 0) & (cosine >= self.depth_min_cos))
            count = int(valid.sum())
            stats["depth_valid_fraction"] = count / max(int(mask.sum()), 1)
        if count < self.min_pixels:
            return zero, stats
        # Signed perpendicular distance, normalized by a fixed scene radius.
        residual = (depth[0, y[valid], x[valid]] * denom[valid] - numer[valid] if self.window is not None
                    else depth[0, y[valid], x[valid]] * denom[valid] - numer) / self.scene_scale
        w = a[valid].clamp(0, 1)
        if self.window is not None:
            sel = torch.zeros_like(mask)
            sel[y[valid], x[valid]] = True
            order = torch.argsort(y[valid] * mask.shape[1] + x[valid])
            wid = torch.empty_like(w)
            wid[order] = self.id_weights(image_name, sel).to(w)       # sel[...] is row-major: match by sorted pixel index
            w = w * wid
        penalty = F.smooth_l1_loss(residual, torch.zeros_like(residual),
                                 reduction="none", beta=self.depth_delta)
        loss = (w * penalty).sum() / w.sum()
        stats["depth_active"] = 1.0
        if diagnostics:
            stats["depth_plane_abs"] = float(residual.detach().abs().mean())
            stats["depth_target_abs"] = float((depth.detach()[0, y[valid], x[valid]] - target_depth[valid]).abs().mean())
        return loss, stats

    def loss(self, image_name, normal, alpha, iteration, diagnostics=False, view=None):
        """Return unweighted loss; only current rendered normals receive gradients."""
        zero = normal.new_zeros(())
        stats = {"active": 0.0, "valid_fraction": 0.0, "cached_views": 0}
        if self.weight(iteration) == 0 or image_name not in self.masks:
            return zero, stats
        mask = self.masks[image_name].to(device=normal.device)
        if normal.shape != (3, *mask.shape) or alpha.shape != (1, *mask.shape):
            raise ValueError("Plane mask and renderer output shapes do not match")
        # Filter before differentiable normalization: NaN * zero is not safe.
        with torch.no_grad():
            a = alpha[0].detach()
            length = torch.linalg.vector_norm(normal.detach(), dim=0)
            valid = (mask & torch.isfinite(normal).all(dim=0)
                     & torch.isfinite(length) & (length > 1e-6)
                     & torch.isfinite(a) & (a > self.min_alpha))
            count = int(valid.sum())
            self.cache = {k: (t, s) for k, (t, s) in self.cache.items()
                          if iteration - t <= self.max_age}
            if diagnostics:
                stats["valid_fraction"] = count / max(int(mask.sum()), 1)
                finite_alpha = a[mask & torch.isfinite(a)]
                stats["alpha_mean"] = float(finite_alpha.mean()) if finite_alpha.numel() else 0.0
        if count < self.min_pixels:
            self.cache.pop(image_name, None)
            stats["cached_views"] = len(self.cache)
            return zero, stats
        if self.window is not None:              # 2D-DBS-window: per-pixel target normal of the pixel's window surface
            with torch.no_grad():
                tn, _, _, tvalid = self.targets(image_name, view, normal.device)
                valid = valid & tvalid
                count = int(valid.sum())
            if count < self.min_pixels:
                return zero, stats
            n = F.normalize(normal[:, valid].T, dim=1, eps=1e-6)
            w = a[valid].clamp(0, 1) * self.id_weights(image_name, valid).to(a)
            dot = (n * tn[:, valid].T.to(n)).sum(1).clamp(-1, 1)
            result = (w * (1 - dot.square())).sum() / w.sum()
            stats["active"] = 1.0
            if diagnostics:
                stats["angle_deg"] = float(torch.rad2deg(torch.acos(dot.detach().abs())).mean())
            return result, stats
        n = F.normalize(normal[:, valid].T, dim=1, eps=1e-6)
        w = a[valid].clamp(0, 1)
        with torch.no_grad():
            if self.fixed_normal is not None:
                target = self.fixed_normal.to(device=n.device, dtype=n.dtype)
            else:
                scatter = (n.detach().T @ (w[:, None] * n.detach())) / w.sum()
                self.cache[image_name] = (iteration, scatter)
                shared = torch.stack([s for _, s in self.cache.values()]).mean(dim=0)
                eigenvalues, eigenvectors = torch.linalg.eigh(shared)
                gap = eigenvalues[-1] - eigenvalues[-2]
                stats["cached_views"] = len(self.cache)
                if diagnostics:
                    stats["eigengap"] = float(gap)
                if not torch.isfinite(eigenvalues).all() or gap < self.min_eigengap:
                    return zero, stats
                target = eigenvectors[:, -1]
        dot = (n @ target).clamp(-1, 1)
        result = (w * (1 - dot.square())).sum() / w.sum()
        stats["active"] = 1.0
        if diagnostics:
            stats["angle_deg"] = float(torch.rad2deg(torch.acos(dot.detach().abs())).mean())
        return result, stats


def normal_consistency_error(rend_normal, surf_normal, stop_grad_mask=None):
    """2DGS per-pixel 1 - n_rendered . n_depth; inside stop_grad_mask the value is kept but the rendered normal is detached, so only
    the depth-derived normal (the surface position) is pulled towards the rendered one there."""
    if stop_grad_mask is not None:
        if stop_grad_mask.shape != rend_normal.shape[1:]:
            raise ValueError("Consistency/mask shape mismatch")
        mask = stop_grad_mask.to(device=rend_normal.device, dtype=torch.bool)
        rend_normal = torch.where(mask.unsqueeze(0), rend_normal.detach(), rend_normal)
    return (1 - (rend_normal * surf_normal).sum(dim=0))[None]


def distortion_loss(distortion, outside_weight, inside_weight=0.0, mask=None):
    """Use full-image mean without a mask, otherwise separate region means.

    Empty regions contribute zero. All accepted contributors at selected pixels
    receive gradients, including primitives whose support crosses the boundary.
    """
    if mask is None:
        return outside_weight * distortion.mean()
    if distortion.shape != (1, *mask.shape):
        raise ValueError("Distortion/mask shape mismatch")
    mask = mask.to(device=distortion.device, dtype=torch.bool)
    values = distortion[0]
    inside = values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)
    outside = values.masked_fill(mask, 0).sum() / (~mask).sum().clamp_min(1)
    return inside_weight * inside + outside_weight * outside
