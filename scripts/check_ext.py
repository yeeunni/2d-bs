#
# Smoke test of the in-place builds under submodules/ (scripts/build_ext.sh): simple_knn on random points, then one Beta-kernel
# rasterization (forward with track_stats, then backward) of random surfels 2-4 m in front of a camera, plus a few edge-on surfels
# (their low-pass fragments take the centre depth, so the rendered depth must stay finite and inside the surfel depth range).
# A build compiled for another GPU fails here ("no kernel image is available for execution on the device").
# usage: python scripts/check_ext.py
#
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cuda_ext  # noqa: F401  (in-place builds first on sys.path)
import torch
import simple_knn._C
from simple_knn._C import distCUDA2
import dbs_surfel_rasterization as m


def _origin(mod):
    """Fail unless the module was loaded from this folder's submodules/ (not an installed copy of the same name)."""
    f = os.path.realpath(mod.__file__)
    if not f.startswith(os.path.realpath(cuda_ext.ROOT) + os.sep):
        sys.exit(f"{mod.__name__} was loaded from {f}, not from {cuda_ext.ROOT}: run scripts/build_ext.sh")
    return os.path.relpath(f, os.path.dirname(cuda_ext.ROOT))


print(f"{'simple_knn':26s} from {_origin(simple_knn._C)}")
print(f"{'dbs_surfel_rasterization':26s} from {_origin(m._C)}  near cut {m.near_plane():g} m")

dev, N, R = "cuda", 4000, 128                       # surfels, image size (square, so fovx = fovy)
g = torch.Generator().manual_seed(0)
xyz = torch.cat([torch.rand(N, 2, generator=g) * 2 - 1, torch.rand(N, 1, generator=g) * 2 + 2], 1).to(dev)
q = torch.randn(N, 4, generator=g)
q[:50] = torch.tensor([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])   # edge-on: normal perpendicular to the view axis
q = q.to(dev)
col = torch.rand(N, 3, generator=g).to(dev)
print(f"{'simple_knn':26s} mean dist2 {distCUDA2(xyz).mean().item():.6e}")

fov, zn, zf = math.radians(60), 0.01, 100.0
t = math.tan(fov / 2)
P = torch.zeros(4, 4)                               # 2DGS getProjectionMatrix, stored transposed like the cameras
P[0, 0] = P[1, 1] = 1 / t; P[3, 2] = 1.0; P[2, 2] = zf / (zf - zn); P[2, 3] = -zf * zn / (zf - zn)
view, proj = torch.eye(4, device=dev), P.T.contiguous().to(dev)   # camera at the origin looking along +z

for kernel in (1, 0):
    s = m.GaussianRasterizationSettings(image_height=R, image_width=R, tanfovx=t, tanfovy=t, bg=torch.zeros(3, device=dev),
                                        scale_modifier=1.0, viewmatrix=view, projmatrix=proj, sh_degree=0,
                                        campos=torch.zeros(3, device=dev), prefiltered=False, debug=False,
                                        kernel_type=kernel, track_stats=True)
    means2D = torch.zeros(N, 3, device=dev, requires_grad=True)
    colors = col.clone().requires_grad_(True)
    betas = torch.full((N, 1), 4.0, device=dev, requires_grad=True)
    img, radii, allmap, wmax = m.GaussianRasterizer(s)(
        means3D=xyz, means2D=means2D, opacities=torch.full((N, 1), 0.5, device=dev), colors_precomp=colors,
        scales=torch.full((N, 2), 0.04, device=dev), rotations=q / q.norm(dim=1, keepdim=True),
        betas=betas if kernel == 1 else None)
    (img.sum() + allmap[0].sum()).backward()
    alpha = allmap[1]
    depth = allmap[0][alpha > 0.05] / alpha[alpha > 0.05]
    ok = bool(torch.isfinite(img).all() and torch.isfinite(allmap).all() and (radii > 0).any() and (wmax > 0).any()
              and means2D.grad.abs().sum() > 0 and depth.min() > 1.5 and depth.max() < 4.5)
    if kernel == 1:
        ok = ok and bool(torch.isfinite(betas.grad).all() and betas.grad.abs().sum() > 0)
    print(f"{'kernel ' + ('beta' if kernel else 'gauss'):26s} image sum {img.sum().item():.6f}  visible {(radii > 0).sum().item()}"
          f"  wmax>0 {(wmax > 0).sum().item()}  depth [{depth.min().item():.3f}, {depth.max().item():.3f}]"
          f"  |dL/dmeans2D| {means2D.grad.abs().sum().item():.4e}  {'OK' if ok else 'FAIL'}")
    if not ok:
        sys.exit(1)
