#
# Loading a trained run for rendering / evaluation: cfg_args, scene cameras (sorted by name) and the model.
# The rasterizer's near cut is fixed at build time; a run trained with another cut is rendered with a warning (rebuild with
# NEAR_PLANE=<cut> bash scripts/build_ext.sh to match it).
#
import os
from argparse import Namespace
from renderer import near_plane
from scene import Scene
from scene.dbs_model import model_from_cfg


def last_iteration(model_path):
    return max(int(d.split("_")[-1]) for d in os.listdir(os.path.join(model_path, "point_cloud")))


def load_run(model_path, iteration=0, data_device="cpu"):
    """Returns cfg, pipe, model, scene, iteration."""
    cfg = eval(open(os.path.join(model_path, "cfg_args")).read())
    if abs(float(getattr(cfg, "near", near_plane())) - near_plane()) > 1e-6:
        print(f"warning: trained with near cut {cfg.near}, this rasterizer build uses {near_plane()}")
    it = iteration or last_iteration(model_path)
    ds = Namespace(sh_degree=cfg.sh_degree, source_path=cfg.source_path, model_path=model_path, images=getattr(cfg, "images", "images"),
                   resolution=cfg.resolution, white_background=cfg.white_background, data_device=data_device, eval=True)
    pipe = Namespace(depth_ratio=getattr(cfg, "depth_ratio", 0.0), debug=False, hybrid_depth=bool(getattr(cfg, "hybrid_depth", False)))
    g = model_from_cfg(cfg)
    scene = Scene(ds, g, load_iteration=it, shuffle=False)
    return cfg, pipe, g, scene, it
