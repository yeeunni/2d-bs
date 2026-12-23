#
# GPU checks of the 2D-DBS-plane rasterizer band (submodules/diff-surfel-rasterization, channels 8 / 9 of the auxiliary map):
#   1. the module is this folder's in-place build
#   2. no band: channels 8 / 9 are zero and the other outputs equal those of a render with a band
#   3. band (z_lo, z_hi) = (-1, 1e6) at every pixel: A_lo = 0, A_hi = accumulated alpha
#   4. band at mid depth: autograd d/d opacity of sum(w_lo A_lo + w_hi A_hi) against central finite differences
# usage: python scripts/check_band.py
#
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cuda_ext  # noqa: F401
import torch
import dbs_surfel_rasterization as m

f = os.path.realpath(m._C.__file__)
assert f.startswith(os.path.realpath(cuda_ext.ROOT) + os.sep), f"loaded {f}, not this folder's build"
print("module", os.path.relpath(f, os.path.dirname(cuda_ext.ROOT)), "near", m.near_plane())

dev, N, R = "cuda", 300, 64
g = torch.Generator().manual_seed(0)
xyz = torch.cat([torch.rand(N, 2, generator=g) * 1.2 - 0.6, torch.rand(N, 1, generator=g) * 2 + 2], 1).to(dev)
q = torch.randn(N, 4, generator=g).to(dev)
q = q / q.norm(dim=1, keepdim=True)
col = torch.rand(N, 3, generator=g).to(dev)
fov, zn, zf = math.radians(60), 0.01, 100.0
t = math.tan(fov / 2)
P = torch.zeros(4, 4)
P[0, 0] = P[1, 1] = 1 / t; P[3, 2] = 1.0; P[2, 2] = zf / (zf - zn); P[2, 3] = -zf * zn / (zf - zn)
view, proj = torch.eye(4, device=dev), P.T.contiguous().to(dev)


def run(opac, band):
    s = m.GaussianRasterizationSettings(image_height=R, image_width=R, tanfovx=t, tanfovy=t, bg=torch.zeros(3, device=dev),
                                        scale_modifier=1.0, viewmatrix=view, projmatrix=proj, sh_degree=0,
                                        campos=torch.zeros(3, device=dev), prefiltered=False, debug=False,
                                        kernel_type=1, track_stats=False, band=band)
    return m.GaussianRasterizer(s)(means3D=xyz, means2D=torch.zeros(N, 3, device=dev, requires_grad=True), opacities=opac,
                                   colors_precomp=col, scales=torch.full((N, 2), 0.12, device=dev), rotations=q,
                                   betas=torch.full((N, 1), 2.0, device=dev))


ok = True
o0 = torch.full((N, 1), 0.5, device=dev)
img0, _, am0, _ = run(o0, None)
far = torch.stack([torch.full((R, R), -1.0), torch.full((R, R), 1e6)]).to(dev)
img1, _, am1, _ = run(o0, far)
c2 = bool(am0[8:10].abs().max() == 0 and torch.equal(img0, img1) and torch.equal(am0[:8], am1[:8]))
c3 = bool(am1[8].abs().max() < 1e-7 and (am1[9] - am1[1]).abs().max() < 1e-5)
print(f"2 no band: zero band channels, same outputs as with a band   {'OK' if c2 else 'FAIL'}")
print(f"3 far band: A_lo = 0, A_hi = alpha (max |diff| {(am1[9] - am1[1]).abs().max().item():.2e})   {'OK' if c3 else 'FAIL'}")
ok = ok and c2 and c3

mid = torch.stack([torch.full((R, R), 2.7), torch.full((R, R), 3.2)]).to(dev)
wl, wh = torch.rand(R, R, generator=g).to(dev), torch.rand(R, R, generator=g).to(dev)
loss = lambda am: (wl * am[8]).sum() - (wh * am[9]).sum()
o = o0.clone().requires_grad_(True)
_, _, am, _ = run(o, mid)
loss(am).backward()
print(f"  band alphas: A_lo mean {am[8].mean().item():.3f}, A_hi mean {am[9].mean().item():.3f}, alpha mean {am[1].mean().item():.3f}")
gr = o.grad[:, 0]
idx = torch.argsort(gr.abs(), descending=True)[:24]
num = []
eps = 2e-3
with torch.no_grad():
    for k in idx.tolist():
        op, om = o0.clone(), o0.clone()
        op[k] += eps; om[k] -= eps
        num.append(((loss(run(op, mid)[2]) - loss(run(om, mid)[2])) / (2 * eps)).item())
num = torch.tensor(num, device=dev)
ana = gr[idx]
rel = ((ana - num).abs() / num.abs().clamp_min(1e-3)).median().item()
corr = torch.corrcoef(torch.stack([ana, num]))[0, 1].item()
c4 = bool(rel < 0.05 and corr > 0.995)
print(f"4 d/d opacity vs finite differences: median rel err {rel:.3e}, corr {corr:.5f}   {'OK' if c4 else 'FAIL'}")
for a_, n_ in list(zip(ana.tolist(), num.tolist()))[:6]:
    print(f"    autograd {a_: .5e}   numeric {n_: .5e}")
ok = ok and c4
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
