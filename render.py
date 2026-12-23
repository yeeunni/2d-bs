#
# Render the test (or train) views of a run to 8-bit PNGs in the layout of 3DGS render.py, <model>/<split>/ours_<it>/{renders,gt}/00000.png,
# with the view names in names.txt, so that metrics.py scores every method the same way.
# --depth: also the rendered surface depth (16-bit PNG, millimetres) of every view under depth/.
# 2DGS form (--skip_train / --skip_test / --skip_mesh, as 2DGS render.py): renders the splits not skipped and, as 2DGS export_image,
#   vis/depth_<idx>.tiff (float32 surf_depth) plus vis/normal_<idx>.png (the line 2DGS leaves commented out: normalised world-space
#   rendered normal x 0.5 + 0.5) and vis/depth_normal_<idx>.png (normal of surf_depth, same encoding).
#   2D-DBS-plane-hybrid: then, unless --skip_mesh, the TSDF mesh of the train views as 2DGS render.py does (extract_mesh.extract(), its
#   options: --depth_range render (default, 1.05 x the 98th percentile of the rendered depth) | radius (2DGS: 2 x camera radius),
#   --depth_trunc, --voxel_size, --sdf_trunc, --num_cluster 50, --mesh_res 1024, --out_name mesh) -> <model>/<out_name>/.
#   With --skip_train --skip_test only the mesh is made.
# 2D-DBS-plane: for a --geom_render run the depth and normal outputs come from its geometry render (utils/plane_geom.py GeomRender:
#   the primitives a view sees through the mirror left out), the images from the full render.
# 2D-DBS-plane-hybrid: for a --hybrid_depth run surf_depth (depth/, vis/depth, vis/depth_normal, mesh) is the median depth inside the
#   view's mirror mask and the expected depth outside (masks of that split's views; utils/hybrid_depth.py).
# usage: python render.py -m <model> [--iteration <it>] [--split test|train] [--depth]
#        python render.py -m <model> --skip_train                         (test views + vis/ + mesh, the 2DGS command)
#        python render.py -m <model> --skip_train --skip_mesh             (test views + vis/)
#
import os, argparse
import numpy as np
import torch
from PIL import Image
from model_io import load_run
from renderer import render
from utils.plane_geom import GeomRender
from utils.hybrid_depth import HybridDepth
from extract_mesh import add_mesh_args, extract


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--iteration", type=int, default=0)       # 0: the last saved iteration
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--skip_test", action="store_true")
    ap.add_argument("--skip_mesh", action="store_true")
    ap.add_argument("--data_device", default="cpu")
    add_mesh_args(ap)
    a = ap.parse_args()
    vis = a.skip_train or a.skip_test or a.skip_mesh
    splits = [s for s, skip in (("train", a.skip_train), ("test", a.skip_test)) if not skip] if vis else [a.split]
    cfg, pipe, g, scene, it = load_run(a.model_path, a.iteration, a.data_device)
    geom = GeomRender.from_cfg(cfg, scene) if getattr(cfg, "geom_render", False) else None
    bg = torch.tensor([1, 1, 1] if cfg.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    u8 = lambda t: Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8))
    for split in splits:
        cams = scene.getTestCameras() if split == "test" else scene.getTrainCameras()
        hyb = HybridDepth(cams, cfg) if pipe.hybrid_depth and (a.depth or vis) else None
        out = os.path.join(a.model_path, split, f"ours_{it}")
        for sub in ("renders", "gt") + (("depth",) if a.depth else ()) + (("vis",) if vis else ()):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        for i, cam in enumerate(cams):
            rmap = hyb(cam) if hyb is not None else None
            o = render(cam, g, pipe, bg, depth_ratio_map=rmap)
            keep = geom.keep(g.get_xyz, cam) if geom is not None and (a.depth or vis) else None
            go = render(cam, g, pipe, bg, opacity_keep=keep, depth_ratio_map=rmap) if keep is not None else o
            u8(o["render"]).save(os.path.join(out, "renders", f"{i:05d}.png"))
            u8(cam.original_image[:3]).save(os.path.join(out, "gt", f"{i:05d}.png"))
            if a.depth:
                Image.fromarray((go["surf_depth"][0].clamp(0, 65.535) * 1000).round().cpu().numpy().astype(np.uint16)).save(os.path.join(out, "depth", f"{i:05d}.png"))
            if vis:
                Image.fromarray(np.nan_to_num(go["surf_depth"][0].cpu().numpy()).astype(np.float32)).save(os.path.join(out, "vis", f"depth_{i:05d}.tiff"))
                u8(torch.nn.functional.normalize(go["rend_normal"], dim=0) * 0.5 + 0.5).save(os.path.join(out, "vis", f"normal_{i:05d}.png"))
                u8(torch.nn.functional.normalize(go["surf_normal"], dim=0) * 0.5 + 0.5).save(os.path.join(out, "vis", f"depth_normal_{i:05d}.png"))
        with open(os.path.join(out, "names.txt"), "w") as f:
            f.write("\n".join(c.image_name for c in cams) + "\n")
        print(out, len(cams), "views", flush=True)
    if vis and not a.skip_mesh:
        extract(a.model_path, cfg, pipe, g, scene, it, a)


if __name__ == "__main__":
    main()
