#
# Representative test views of a run, for reports: the test view whose mask covers the most pixels (or --views). For each view, under
# <model>/views/: <name>_render.png, <name>_gt.png, <name>_mask.png (the mask at render size), <name>_normal.png (rendered normal in
# camera space, n * 0.5 + 0.5, grey where alpha < 0.05), <name>_depth.npy and <name>_alpha.npy (rendered surface depth / alpha, float32,
# so that depth colour maps can share one range across runs), and views.json.
# usage: python scripts/export_views.py -m <model> [--mask <dir>] [--views <name> ...] [--out <dir>]
#
import os, sys, json, argparse
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model_io import load_run
from renderer import render


def mask_of(cam, mroot):
    p = os.path.join(mroot, cam.image_name + ".png")
    if not os.path.exists(p):
        return None
    m = np.asarray(Image.open(p).convert("L").resize((cam.image_width, cam.image_height), Image.NEAREST))
    return m > (127 if m.max() > 1 else 0)


def save_rgb(t, path):
    Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--mask", default="")            # default: the run's training mask dir (<source>/<plane_mask_dir>, else masks)
    ap.add_argument("--views", nargs="*", default=[])
    ap.add_argument("--out", default="")             # default: <model>/views
    a = ap.parse_args()
    cfg, pipe, g, scene, it = load_run(a.model_path, a.iteration)
    spec = a.mask or getattr(cfg, "plane_mask_dir", "") or "masks"
    mroot = spec if os.path.isabs(spec) else os.path.join(cfg.source_path, spec)
    cams = scene.getTestCameras()
    if a.views:
        cams = [c for c in cams if c.image_name in a.views]
    else:   # the test view with the largest mask
        cov = [(m.mean() if m is not None else -1.0) for m in (mask_of(c, mroot) for c in cams)]
        cams = [cams[int(np.argmax(cov))]]
    out = a.out or os.path.join(a.model_path, "views")
    os.makedirs(out, exist_ok=True)
    bg = torch.tensor([1, 1, 1] if cfg.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    info = []
    for cam in cams:
        o = render(cam, g, pipe, bg)
        n = cam.image_name
        save_rgb(o["render"], os.path.join(out, f"{n}_render.png"))
        save_rgb(cam.original_image[:3], os.path.join(out, f"{n}_gt.png"))
        alpha = o["rend_alpha"][0]
        nw = torch.nn.functional.normalize(o["rend_normal"], dim=0)                 # world space (renderer)
        nv = (nw.permute(1, 2, 0) @ cam.world_view_transform[:3, :3]).permute(2, 0, 1)   # camera space
        nimg = torch.where((alpha > 0.05)[None], nv * 0.5 + 0.5, torch.full_like(nv, 0.5))
        save_rgb(nimg, os.path.join(out, f"{n}_normal.png"))
        np.save(os.path.join(out, f"{n}_depth.npy"), o["surf_depth"][0].cpu().numpy().astype(np.float32))
        np.save(os.path.join(out, f"{n}_alpha.npy"), alpha.cpu().numpy().astype(np.float32))
        m = mask_of(cam, mroot)
        if m is not None:
            Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(out, f"{n}_mask.png"))
        info.append({"image_name": n, "width": cam.image_width, "height": cam.image_height,
                     "mask_coverage": float(m.mean()) if m is not None else None})
    json.dump({"model": a.model_path, "iteration": it, "mask_dir": mroot, "views": info}, open(os.path.join(out, "views.json"), "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
