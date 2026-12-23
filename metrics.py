#
# Image metrics of rendered views (render.py layout), identical for every method (KMT metrics.py): PSNR, SSIM, LPIPS-Alex, LPIPS-VGG over
# all views; PSNR inside the reflector mask (eroded by 4 px) and outside it (outside the mask dilated by 4 px) on views whose mask covers
# at least --min_cov (2 %; garden table: 0.002).
# Masks: the run's training masks (<source>/<plane_mask_dir>, default <source>/masks), or --mask <dir of <name>.png> (absolute, or
# relative to the source / --mask_root). Binary 0/1 or 0/255 PNGs.
# usage: python metrics.py -m <model> [--split test] [--mask <dir>] [--min_cov 0.02]  -> <model>/metrics[_<split>].json
#
import os, json, glob, argparse
from argparse import Namespace
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion, binary_dilation
from utils.loss_utils import ssim
from utils.image_utils import psnr
from lpipsPyTorch import lpips


def load(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None].contiguous().cuda()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--mask", default="")            # <dir of <name>.png>; default: the run's training masks
    ap.add_argument("--mask_root", default="")       # root of a relative --mask instead of the run's source path
    ap.add_argument("--min_cov", type=float, default=0.02)
    a = ap.parse_args()
    d = sorted(glob.glob(os.path.join(a.model_path, a.split, "ours_*")), key=lambda x: int(x.split("_")[-1]))[-1]
    pngs = sorted(os.listdir(os.path.join(d, "renders")))
    names = [l.strip() for l in open(os.path.join(d, "names.txt")) if l.strip()]
    assert len(names) == len(pngs), (len(names), len(pngs))
    cfg = eval(open(os.path.join(a.model_path, "cfg_args")).read())
    spec = a.mask or getattr(cfg, "plane_mask_dir", "") or "masks"
    mroot = spec if os.path.isabs(spec) else os.path.join(a.mask_root or cfg.source_path, spec)
    if not os.path.isdir(mroot):
        print(f"no mask directory {mroot}: no in / out PSNR", flush=True)
    r = {"psnr": [], "ssim": [], "lpips_alex": [], "lpips_vgg": []}
    pin, pout = [], []
    for p, n in zip(pngs, names):
        x, y = load(os.path.join(d, "renders", p)), load(os.path.join(d, "gt", p))
        r["psnr"].append(psnr(x, y).mean().item()); r["ssim"].append(ssim(x, y).item())
        r["lpips_alex"].append(lpips(x, y, net_type="alex").item()); r["lpips_vgg"].append(lpips(x, y, net_type="vgg").item())
        mp = os.path.join(mroot, n + ".png")
        if os.path.exists(mp):
            xn, yn = x[0].permute(1, 2, 0).cpu().numpy(), y[0].permute(1, 2, 0).cpu().numpy()
            mk = np.asarray(Image.open(mp).convert("L").resize(xn.shape[1::-1], Image.NEAREST))
            mk = mk > (127 if mk.max() > 1 else 0)
            if mk.mean() >= a.min_cov:
                se = ((xn - yn) ** 2).mean(-1)
                pin.append(-10 * np.log10(se[binary_erosion(mk, iterations=4)].mean()))
                pout.append(-10 * np.log10(se[~binary_dilation(mk, iterations=4)].mean()))
    res = {"model": a.model_path, "dir": d, "n_views": len(pngs), "mask_dir": mroot, "min_cov": a.min_cov}
    res.update({k: float(np.mean(v)) for k, v in r.items()})
    if pin:
        res["mirror"] = {"n_views": len(pin), "psnr_in": float(np.mean(pin)), "psnr_out": float(np.mean(pout))}
    res["per_view_psnr"] = dict(zip(names, r["psnr"]))
    json.dump(res, open(os.path.join(a.model_path, "metrics.json" if a.split == "test" else f"metrics_{a.split}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_view_psnr"}), flush=True)


if __name__ == "__main__":
    main()
