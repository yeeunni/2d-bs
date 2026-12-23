#
# How well the rendered depth of a run lies on the fixed mirror plane (2D-DBS-plane), on the test views whose mask covers at least
# --min_cov. Per depth (expected, median; with --geom_render runs also the geometry render's expected / median, the run's surface),
# over the valid masked pixels (ray meets the plane at |cos| >= 0.05): signed perpendicular distance d / R of the rendered point to the
# plane (+ = behind it, away from the cameras), R = scene radius (cameras_extent, as the plane depth loss):
#   on     |d| <= --tol (1.2 % R, ~ the TSDF sdf_trunc of extract_mesh)      behind  d > --far (2 % R)
#   front  d < -far                                                          none    depth <= 0 (no surface)
# and the weight split along the ray from the rasterizer band (plane -/+ tol): front = alpha in front of the band, on = inside it,
# behind = rest. Criterion (mesh-ready median depth): on >= 0.90 and behind < 0.02 for the run's mesh depth (median when depth_ratio is
# 1, expected otherwise; geometry render with --geom_render).
# Writes <model>/plane_eval.json and, for --views (default: the most covered test view), <model>/plane_viz/<view>_<map>.png: d / R maps
# (blue = in front, red = behind, +/- 5 % R) of the expected and median depth, the rendered normal, the render and the gt.
# Runs trained without plane options (e.g. no prior) take --plane <plane JSON> --mask <mask dir>; --out <dir> writes there instead.
# usage: python scripts/plane_eval.py -m <model> [--min_cov 0.02] [--views <name> ...] [--plane <json> --mask <dir>] [--out <dir>]
#
import os, sys, json, argparse
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model_io import load_run
from renderer import render
from utils.plane_geom import load_plane, camera_side, band_map, plane_depth, load_view_mask, GeomRender

TOL, FAR, VIZ = 0.012, 0.02, 0.05


def split(d, depth, tol, far):
    none = depth <= 0
    ok = ~none
    return {"on": float(((d.abs() <= tol) & ok).float().mean()), "behind": float(((d > far) & ok).float().mean()),
            "front": float(((d < -far) & ok).float().mean()), "none": float(none.float().mean())}


def colour(d, valid):
    """d / R map -> RGB: blue (in front) .. white .. red (behind), +/- VIZ; grey outside valid."""
    t = (d / VIZ).clamp(-1, 1)
    r = torch.where(t > 0, torch.ones_like(t), 1 + t)
    b = torch.where(t < 0, torch.ones_like(t), 1 - t)
    g = 1 - t.abs()
    img = torch.stack([r, g, b])
    return torch.where(valid[None], img, torch.full_like(img, 0.35))


def save(t, path):
    Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--min_cov", type=float, default=0.02)
    ap.add_argument("--views", nargs="*", default=None)
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--far", type=float, default=FAR)
    ap.add_argument("--plane", default="")
    ap.add_argument("--mask", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cfg, pipe, g, scene, it = load_run(a.model_path)
    if a.plane:
        cfg.plane_fixed_normal_path = a.plane
    if a.mask:
        cfg.plane_mask_dir = a.mask
    out = a.out or a.model_path
    os.makedirs(out, exist_ok=True)
    R = float(scene.cameras_extent)
    n, off = load_plane(cfg.plane_fixed_normal_path)
    side = camera_side(scene.getTrainCameras() + scene.getTestCameras(), n, off)
    geom = GeomRender.from_cfg(cfg, scene) if getattr(cfg, "geom_render", False) else None
    bg = torch.tensor([1, 1, 1] if cfg.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    kinds = ["expected", "median"] + (["geom_expected", "geom_median"] if geom is not None else [])
    acc = {k: [] for k in kinds}
    wsplit, views, kept = [], [], {}
    masks = {c.image_name: load_view_mask(cfg.source_path, cfg.plane_mask_dir, c) for c in scene.getTestCameras()}
    covs = {k: float(m.float().mean()) for k, m in masks.items() if m is not None and float(m.float().mean()) >= a.min_cov}
    chosen = a.views or ([max(covs, key=covs.get)] if covs else [])
    for cam in scene.getTestCameras():
        if cam.image_name not in covs:
            continue
        m = masks[cam.image_name]
        band, valid = band_map(cam, m, n, off, a.tol * R)
        zp, dn, _ = plane_depth(cam, n, off)
        o = render(cam, g, pipe, bg, band=band)
        outs = {"expected": o["depth_expected"][0], "median": o["depth_median"][0]}
        go = None
        if geom is not None:
            keep = geom.keep(g.get_xyz, cam, given=m)
            go = render(cam, g, pipe, bg, opacity_keep=keep) if keep is not None else o
            outs.update(geom_expected=go["depth_expected"][0], geom_median=go["depth_median"][0])
        rec = {"view": cam.image_name, "pixels": int(valid.sum())}
        maps = {}
        for k, z in outs.items():
            d = (z - zp) * dn * (-side) / R           # + = behind the plane: n.X - offset has the sign opposite to the cameras'
            dv, zv = d[valid], z[valid]
            acc[k].append(torch.stack([dv, zv]).cpu())
            rec[k] = split(dv, zv, a.tol, a.far)
            maps[k] = d
        A = o["band_alpha"][:, valid]
        tot = o["rend_alpha"][0][valid]
        wsplit.append(torch.stack([A[0], A[1] - A[0], tot - A[1]]).cpu())
        rec["weight"] = {"front": float(A[0].mean()), "on": float((A[1] - A[0]).mean()), "behind": float((tot - A[1]).mean())}
        views.append(rec)
        if cam.image_name in chosen:
            maps["_cam"], maps["_o"], maps["_go"], maps["_valid"] = cam, o, go, valid
            kept[cam.image_name] = maps
    res = {"model": a.model_path, "iteration": it, "R": R, "tol": a.tol, "far": a.far, "depth_ratio": pipe.depth_ratio,
           "geom_render": geom is not None, "n_views": len(views)}
    for k, v in acc.items():
        v = torch.cat(v, 1)
        res[k] = {**split(v[0], v[1], a.tol, a.far), "median_abs": float(v[0][v[1] > 0].abs().median()),
                  "p95_abs": float(v[0][v[1] > 0].abs().quantile(0.95)) if v.shape[1] < 16_000_000 else None}
    W = torch.cat(wsplit, 1)
    res["weight"] = {"front": float(W[0].mean()), "on": float(W[1].mean()), "behind": float(W[2].mean())}
    mesh = ("geom_" if geom is not None else "") + ("median" if pipe.depth_ratio >= 0.5 else "expected")
    res["mesh_depth"] = mesh
    res["criterion"] = {"on_min": 0.90, "behind_max": 0.02, "on": res[mesh]["on"], "behind": res[mesh]["behind"],
                        "pass": bool(res[mesh]["on"] >= 0.90 and res[mesh]["behind"] < 0.02)}
    res["per_view"] = views
    # visualisation of the chosen view(s): default the most covered one
    vdir = os.path.join(out, "plane_viz")
    os.makedirs(vdir, exist_ok=True)
    for name, maps in kept.items():
        cam, o, go, valid = maps["_cam"], maps["_o"], maps["_go"], maps["_valid"]
        save(o["render"], os.path.join(vdir, f"{name}_render.png"))
        save(cam.original_image[:3], os.path.join(vdir, f"{name}_gt.png"))
        nrm = torch.nn.functional.normalize(o["rend_normal"], dim=0) * 0.5 + 0.5
        save(nrm, os.path.join(vdir, f"{name}_normal.png"))
        for k in kinds:
            save(colour(maps[k], valid), os.path.join(vdir, f"{name}_{k}.png"))
        if go is not None:
            save(torch.nn.functional.normalize(go["rend_normal"], dim=0) * 0.5 + 0.5, os.path.join(vdir, f"{name}_geom_normal.png"))
    res["viz_views"] = chosen
    json.dump(res, open(os.path.join(out, "plane_eval.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_view"}), flush=True)


if __name__ == "__main__":
    main()
