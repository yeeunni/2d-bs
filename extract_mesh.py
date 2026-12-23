#
# TSDF mesh over the training views (2DGS bounded fusion). Default range: depth_trunc = 1.05 x the 98th percentile of the rendered
# depth (> 0) over the training views (2DGS's 2 x camera-to-centre radius is 0.32 on the Mirror-NeRF rooms, which cuts the mirror
# at ~0.8), voxel = depth_trunc / mesh_res, sdf_trunc = 5 voxels.
# --depth_range radius: 2 x the camera-to-focus radius instead (2DGS's rule) for centred unbounded captures: on Mip-NeRF 360 garden the
# 98th percentile is the far background (16.7) and the TSDF of that noisy far range took > 29 GB of RAM (garden radius rule: 6.56).
# 2D-DBS-plane: a --geom_render run fuses the depth of its geometry render (the primitives a view sees through the mirror left out)
# with the colours of the full render.
# 2D-DBS-plane-hybrid: a --hybrid_depth run fuses its hybrid depth (median inside each train view's mirror mask, expected outside;
# utils/hybrid_depth.py). The work is in extract(), which render.py also calls (2DGS form: render.py writes the mesh unless --skip_mesh).
# usage: python extract_mesh.py -m <model> [--depth_ratio 0|1] [--mesh_res 1024] [--depth_range render|radius] [--out_name mesh]
#        -> <model>/<out_name>/fuse.ply, fuse_post.ply, mesh_info.json
#
import os, json, argparse
import torch
import open3d as o3d
from model_io import load_run
from renderer import render
from utils.mesh_utils import GaussianExtractor, post_process_mesh
from utils.plane_geom import GeomRender
from utils.hybrid_depth import HybridDepth


def add_mesh_args(ap):
    ap.add_argument("--mesh_res", type=int, default=1024)
    ap.add_argument("--depth_trunc", type=float, default=-1.0)
    ap.add_argument("--depth_range", default="render", choices=["render", "radius"])   # without --depth_trunc: rooms | centred captures
    ap.add_argument("--voxel_size", type=float, default=-1.0)
    ap.add_argument("--sdf_trunc", type=float, default=-1.0)
    ap.add_argument("--num_cluster", type=int, default=50)
    ap.add_argument("--out_name", default="mesh")


def mesh_render_fn(cfg, pipe, scene):
    """render() for the train views of the mesh: geometry render (--geom_render) and / or hybrid depth (--hybrid_depth)."""
    geom = GeomRender.from_cfg(cfg, scene) if getattr(cfg, "geom_render", False) else None
    hyb = HybridDepth(scene.getTrainCameras(), cfg) if getattr(pipe, "hybrid_depth", False) else None

    def rfn(cam, pc, pipe, bg_color):
        rmap = hyb(cam) if hyb is not None else None
        o = render(cam, pc, pipe, bg_color, depth_ratio_map=rmap)
        keep = geom.keep(pc.get_xyz, cam) if geom is not None else None
        if keep is None:
            return o
        go = render(cam, pc, pipe, bg_color, opacity_keep=keep, depth_ratio_map=rmap)
        go["render"] = o["render"]
        return go
    return rfn


@torch.no_grad()
def extract(model_path, cfg, pipe, g, scene, it, a, ex=None):
    """TSDF mesh of the train views -> <model>/<a.out_name>/; returns (mesh_info, extractor) so a second range can reuse the depth maps."""
    bg = [1, 1, 1] if cfg.white_background else [0, 0, 0]
    if ex is None:
        ex = GaussianExtractor(g, mesh_render_fn(cfg, pipe, scene), pipe, bg_color=bg)
        ex.reconstruction(scene.getTrainCameras())          # also estimates the bounding sphere
    if a.depth_trunc >= 0:
        depth_trunc = a.depth_trunc
    elif a.depth_range == "radius":                      # 2DGS: twice the camera-to-focus radius
        depth_trunc = 2.0 * float(ex.radius)
    else:                                                # rendered depth range of the scene (empty pixels have depth 0)
        dd = torch.cat([d_.flatten()[::97] for d_ in ex.depthmaps]); dd = dd[dd > 0]
        sub = torch.randperm(dd.numel(), generator=torch.Generator().manual_seed(0))[:1000000].to(dd.device)
        depth_trunc = 1.05 * float(torch.quantile(dd[sub], 0.98))
    voxel = depth_trunc / a.mesh_res if a.voxel_size < 0 else a.voxel_size
    sdf_trunc = 5.0 * voxel if a.sdf_trunc < 0 else a.sdf_trunc
    mesh = ex.extract_mesh_bounded(voxel_size=voxel, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc)
    out = os.path.join(model_path, a.out_name)
    os.makedirs(out, exist_ok=True)
    o3d.io.write_triangle_mesh(os.path.join(out, "fuse.ply"), mesh)
    post = post_process_mesh(mesh, cluster_to_keep=a.num_cluster)
    o3d.io.write_triangle_mesh(os.path.join(out, "fuse_post.ply"), post)
    info = {"depth_range": "given" if a.depth_trunc >= 0 else a.depth_range, "iteration": it, "depth_ratio": pipe.depth_ratio,
            "hybrid_depth": bool(getattr(pipe, "hybrid_depth", False)), "depth_trunc": depth_trunc, "voxel_size": voxel,
            "sdf_trunc": sdf_trunc, "radius": float(ex.radius), "n_vertices": len(mesh.vertices), "n_triangles": len(mesh.triangles),
            "n_triangles_post": len(post.triangles), "num_cluster": a.num_cluster}
    json.dump(info, open(os.path.join(out, "mesh_info.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)
    return info, ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--depth_ratio", type=float, default=None)    # default: the run's value (0 = expected depth)
    ap.add_argument("--data_device", default="cpu")
    add_mesh_args(ap)
    a = ap.parse_args()
    cfg, pipe, g, scene, it = load_run(a.model_path, a.iteration, a.data_device)
    if a.depth_ratio is not None:
        pipe.depth_ratio = a.depth_ratio
    extract(a.model_path, cfg, pipe, g, scene, it, a)


if __name__ == "__main__":
    main()
