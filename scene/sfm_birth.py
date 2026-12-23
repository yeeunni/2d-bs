"""Train-view-only evidence accumulator for conservative SfM point births (2dbeta_mcmc).

This module deliberately separates proposal evidence from mutation. A proposal
is returned only after the caller has supplied independent train-view checks;
test cameras and depth from low-alpha rays must never be passed here.
In train.py the evidence is the per-pixel squared error of the view rendered at
each densification step, sampled at the projections of trusted COLMAP points
(reprojection error <= 1 px, track >= 3 images) that are not hidden behind a
confident rendered surface; points seen with residual in >= 2 views of the
current epoch are born into dead rows, highest mean residual first.
"""
import os
import json
import struct
from dataclasses import dataclass
import numpy as np
import torch
from PIL import Image
from scene.colmap_loader import read_points3D_binary, read_points3D_text, read_extrinsics_binary, read_intrinsics_binary


def virtual_point_flags(source_path, mask_dir, plane_path, train_names):
    """Per point of sparse/0/points3D.bin, in file order: True for a reflection triangulated behind the mirror, i.e. at least half
    of its train-view observations fall inside the plane masks and at least half come from cameras on the other side of the
    plane (plane JSON: n.X = offset, colmap_world). Only the train views listed in train_names (image names without extension)
    count; points without a train observation are kept."""
    sparse = os.path.join(source_path, "sparse", "0")
    plane = json.load(open(plane_path))
    n = np.asarray(plane["normal"], np.float64)
    offset, n = plane["offset"] / np.linalg.norm(n), n / np.linalg.norm(n)
    ids, xyz = [], []
    with open(os.path.join(sparse, "points3D.bin"), "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            rec = struct.unpack("<QdddBBBd", f.read(43))
            ids.append(rec[0]); xyz.append(rec[1:4])
            f.read(8 * struct.unpack("<Q", f.read(8))[0])
    row = {pid: i for i, pid in enumerate(ids)}
    xyz = np.asarray(xyz)
    side = np.sign(xyz @ n - offset)
    n_obs, n_in, n_far = (np.zeros(len(ids), np.int32) for _ in range(3))
    cams, train = read_intrinsics_binary(os.path.join(sparse, "cameras.bin")), set(train_names)
    mroot = mask_dir if os.path.isabs(mask_dir) else os.path.join(source_path, mask_dir)
    for im in read_extrinsics_binary(os.path.join(sparse, "images.bin")).values():
        stem = os.path.splitext(im.name)[0]
        mpath = os.path.join(mroot, stem + ".png")
        if stem not in train or not os.path.exists(mpath):
            continue
        m = np.asarray(Image.open(mpath).convert("L")) > 0
        cam = cams[im.camera_id]
        seen = im.point3D_ids >= 0
        rows = np.asarray([row[int(p)] for p in im.point3D_ids[seen]], np.int64)
        px = np.floor(im.xys[seen] * [m.shape[1] / cam.width, m.shape[0] / cam.height]).astype(np.int64)
        ok = (px[:, 0] >= 0) & (px[:, 0] < m.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < m.shape[0])
        inside = np.zeros(rows.size, bool)
        inside[ok] = m[px[ok, 1], px[ok, 0]]
        centre = -im.qvec2rotmat().T @ im.tvec
        np.add.at(n_obs, rows, 1); np.add.at(n_in, rows, inside.astype(np.int32))
        np.add.at(n_far, rows, (side[rows] != np.sign(centre @ n - offset)).astype(np.int32))
    return (n_obs > 0) & (2 * n_in >= n_obs) & (2 * n_far >= n_obs)


def load_sfm_candidates(source_path, max_error=1.0, min_track=3, max_count=100_000, seed=0, exclude=None):
    """Trusted COLMAP points straight from sparse/0/points3D.{bin,txt}: (xyz, rgb in [0, 1], error, track length) on the GPU, or
    None without a COLMAP model. Read from the COLMAP file itself, so no row alignment with points3D.ply is assumed.
    exclude: optional bool per point in file order (virtual_point_flags) of points left out."""
    sparse = os.path.join(source_path, "sparse", "0")
    if os.path.exists(os.path.join(sparse, "points3D.bin")):
        xyz, rgb, err, track = read_points3D_binary(os.path.join(sparse, "points3D.bin"), return_track_lengths=True)
    elif os.path.exists(os.path.join(sparse, "points3D.txt")):
        xyz, rgb, err, track = read_points3D_text(os.path.join(sparse, "points3D.txt"), return_track_lengths=True)
    else:
        return None
    trusted = (err[:, 0] <= max_error) & (track >= min_track)
    ids = np.nonzero(trusted & ~exclude if exclude is not None else trusted)[0]
    if ids.size > max_count:
        ids = ids[np.random.default_rng(seed).permutation(ids.size)[:max_count]]
    if ids.size == 0:
        raise ValueError(f"No COLMAP points pass reprojection error <= {max_error} and track length >= {min_track}")
    cuda = lambda a, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device="cuda")
    return cuda(xyz[ids]), cuda(rgb[ids] / 255.0), cuda(err[ids, 0]), cuda(track[ids], torch.int32)


@dataclass
class BirthProposal:
    point_indices: torch.Tensor
    score: torch.Tensor
    support_views: torch.Tensor


class SfmBirthAccumulator:
    def __init__(self, point_count, device, max_error=1.0, min_track_length=3, min_views=2):
        self.device = torch.device(device)
        self.max_error = float(max_error)
        self.min_track_length = int(min_track_length)
        self.min_views = int(min_views)
        self.support = torch.zeros(point_count, dtype=torch.int16, device=device)
        self.score = torch.zeros(point_count, dtype=torch.float32, device=device)
        self.used = torch.zeros(point_count, dtype=torch.bool, device=device)
        self.seen_views = set()

    def state_dict(self):
        return {
            "support": self.support.detach().cpu(),
            "score": self.score.detach().cpu(),
            "used": self.used.detach().cpu(),
            "seen_views": sorted(self.seen_views),
        }

    def load_state_dict(self, state):
        for name in ("support", "score", "used"):
            value = state[name].to(device=self.device, dtype=getattr(self, name).dtype)
            if value.shape != getattr(self, name).shape:
                raise ValueError(f"SfM accumulator shape mismatch for {name}")
            setattr(self, name, value)
        self.seen_views = set(int(value) for value in state.get("seen_views", []))

    @torch.no_grad()
    def reset_window(self):
        self.support.zero_()
        self.score.zero_()
        self.seen_views.clear()

    @torch.no_grad()
    def mark_used(self, point_indices):
        self.used[point_indices.long()] = True

    @torch.no_grad()
    def add_view(self, view_id, point_indices, residual, depth_consistent,
                 point_error, track_length):
        """Record one train view's evidence for projected COLMAP point indices.

        `residual` is sampled at each point projection. `depth_consistent` must
        be false for occluded/low-confidence projections. Caller supplies only
        train views, and calls at most once per view ID.
        """
        if view_id in self.seen_views:
            raise ValueError(f"duplicate view evidence: {view_id}")
        self.seen_views.add(view_id)
        ids = point_indices.long().to(self.device)
        residual = residual.detach().reshape(-1).to(self.device).float()
        valid = depth_consistent.to(self.device).bool()
        error = point_error.reshape(-1).to(self.device).float()
        tracks = track_length.reshape(-1).to(self.device)
        valid &= torch.isfinite(residual) & (residual > 0)
        valid &= torch.isfinite(error) & (error <= self.max_error)
        valid &= tracks >= self.min_track_length
        ids, residual = ids[valid], residual[valid]
        if ids.numel():
            self.support[ids] += 1
            self.score[ids] += residual

    @torch.no_grad()
    def proposals(self, max_count, min_mean_residual=1e-3):
        if max_count <= 0:
            empty = torch.empty(0, dtype=torch.long, device=self.device)
            return BirthProposal(empty, self.score[:0], self.support[:0])
        support = self.support
        mean = self.score / support.clamp_min(1)
        valid = (support >= self.min_views) & (mean >= min_mean_residual) & ~self.used
        ids = torch.where(valid)[0]
        if ids.numel() > max_count:
            ids = ids[torch.topk(mean[ids], max_count, sorted=True).indices]
        return BirthProposal(ids, mean[ids], support[ids])


@torch.no_grad()
def project_sfm_points(points, camera, residual_map, rendered_alpha, rendered_depth):
    """Sample train-view residual at valid SfM projections with depth gating.

    `points` must already be filtered to COLMAP tracks with adequate length
    and reprojection error. The depth gate rejects occluded points when the
    rendered surface is confident; low-alpha rendered depth is never trusted.
    """
    points = points.to(device=camera.full_proj_transform.device, dtype=torch.float32)
    ones = torch.ones((points.shape[0], 1), device=points.device)
    homogeneous = torch.cat((points, ones), dim=1)
    clip = homogeneous @ camera.full_proj_transform
    w = clip[:, 3]
    safe_w = torch.where(w.abs() > 1e-8, w, torch.ones_like(w))
    ndc = clip[:, :3] / safe_w[:, None]
    width, height = camera.image_width, camera.image_height
    px = ((ndc[:, 0] + 1.0) * width * 0.5 - 0.5).round().long()
    py = ((1.0 - ndc[:, 1]) * height * 0.5 - 0.5).round().long()
    view = homogeneous @ camera.world_view_transform
    z = view[:, 2]
    valid = (w > 1e-6) & (z > camera.znear) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
    ids = torch.where(valid)[0]
    if ids.numel() == 0:
        empty = torch.empty(0, device=points.device)
        return ids, empty, torch.empty(0, dtype=torch.bool, device=points.device)
    x, y = px[ids], py[ids]
    alpha = rendered_alpha.reshape(height, width)[y, x]
    depth = rendered_depth.reshape(height, width)[y, x]
    tolerance = torch.maximum(0.05 * z[ids], torch.full_like(z[ids], 0.05))
    depth_ok = (alpha < 0.2) | ((depth > 0) & ((depth - z[ids]).abs() <= tolerance))
    residual = residual_map.reshape(height, width)[y, x]
    return ids, residual, depth_ok
