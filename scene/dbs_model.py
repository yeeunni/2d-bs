#
# 2D-DBS primitive model: 2D Beta surfels with spherical-beta colour, densified by MCMC.
# Merged from mintae/2D-DBS_KMT (scene/opaque_model.py) and yeeun/2dbeta_mcmc (scene/beta_model.py); both implement the same
# representation, so the parameters below are common to the two. What each one contributes:
#   KMT          : visible lobe init, beta clamp b in [-3, 3], error-guided MCMC sources (train.py), covariance-scaled SGLD noise
#                  (the 3DGS-MCMC / DBS form), the PLY layout (readable by the KMT evaluation tools)
#   2dbeta_mcmc  : SfM birth (birth_from_sfm), Adam moments reset on every rewritten row (dead and source), not only on the sources
#   kernel = "beta" : (1 - rho/9)^beta, beta = 4 e^b  (b = 0 ~ Gaussian, b < 0 flat-top); "gauss": 2DGS exp(-rho/2)
#   colour = "sb"   : c(v) = max(SH + 0.5, 0) + sum_m c_m max(0, a_m . v)^(4 e^{b_m}), world-frame lobe axes a_m (DBS), evaluated in
#                     Python and passed to the rasterizer as precomputed colours
# Every row is one 2D Beta surfel (position 3, rotation 4, in-plane scales 2, opacity 1, shape b 1, SH 3 x (deg+1)^2, lobes M x 6).
# Densification (train.py) relocates dead rows onto sampled live ones, grows by 5 % up to the cap and adds SGLD noise; a relocation
# splits the source's opacity over its copies and keeps scale and b (as KMT and 2dbeta_mcmc; no capacity-neutral scale split).
#
import os
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from plyfile import PlyData, PlyElement
import cuda_ext  # noqa: F401  (in-place builds first on sys.path)
from simple_knn._C import distCUDA2
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, build_scaling_rotation
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import RGB2SH, eval_sh
from utils.system_utils import mkdir_p

B_MIN, B_MAX = -3.0, 3.0
C0 = 0.28209479177387814
SB_SOFTPLUS_BETA = math.log(2) * 10     # DBS: softplus(0) = 0.1 initial lobe colour


class DBSModel:

    def __init__(self, sh_degree: int = 0, kernel: str = "beta", init_opacity: float = 0.1, color: str = "sb", sb_number: int = 2,
                 lobe_init: str = "visible", beta_bmax: float = B_MAX):
        assert kernel in ("gauss", "beta") and color in ("sh", "sb") and lobe_init in ("sphere", "visible")
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self.kernel = kernel
        self.init_opacity = init_opacity
        self.color, self.lobe_init = color, lobe_init
        self.beta_bmax = beta_bmax
        self.sb_number = sb_number if color == "sb" else 0
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._beta = torch.empty(0)
        self._sb_params = torch.empty(0)      # (N, M, 6): colour (softplus) r g b, theta, phi, lobe sharpness b_m
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.spatial_lr_scale = 0

    # ------------------------------------------------------------------ parameters
    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return F.normalize(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def get_beta(self):
        """Kernel exponent beta = 4 e^b with b clamped to [B_MIN, beta_bmax]."""
        return 4.0 * torch.exp(self._beta.clamp(B_MIN, self.beta_bmax))

    @property
    def get_sb_params(self):
        p = self._sb_params
        return torch.cat([F.softplus(p[..., :3], beta=SB_SOFTPLUS_BETA), p[..., 3:]], dim=-1)

    @property
    def get_normal(self):
        """Surfel normal = third column of R(q) (sign is arbitrary: surfels are double-sided)."""
        return build_rotation(self._rotation)[:, :, 2]

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def lobe_axes(self):
        """Unit lobe axes (N, M, 3) from (theta, phi), world frame."""
        th, ph = self._sb_params[..., 3], self._sb_params[..., 4]
        return torch.stack([torch.sin(th) * torch.cos(ph), torch.sin(th) * torch.sin(ph), torch.cos(th)], -1)

    def sb_colors(self, campos, part="all"):
        """DBS colour for camera centre campos: part = all | diffuse (SH term) | spec (lobe term only)."""
        v = self.get_xyz - campos
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
        if self.active_sh_degree == 0:
            base = C0 * self._features_dc[:, 0, :]
        else:
            shs = self.get_features.transpose(1, 2).view(-1, 3, (self.max_sh_degree + 1) ** 2)
            base = eval_sh(self.active_sh_degree, shs, v)
        base = torch.clamp_min(base + 0.5, 0.0)
        if part == "diffuse" or self.sb_number == 0:
            return base
        sb = self.get_sb_params
        x = (self.lobe_axes() * v[:, None]).sum(-1)
        term = torch.where(x > 0, x.clamp_min(1e-6) ** (4.0 * torch.exp(sb[..., 5])), torch.zeros_like(x))
        spec = (term.unsqueeze(-1) * sb[..., :3]).sum(1)
        return spec if part == "spec" else torch.clamp_min(base + spec, 0.0)

    # ------------------------------------------------------------------ initialisation
    @torch.no_grad()
    def _visible_axes(self, xyz, centers):
        """(theta, phi) of the ray from a random camera centre to each point, one per lobe: the lobe faces a training view."""
        m = self._sb_params.shape[1]
        v = xyz[:, None] - centers[torch.randint(0, centers.shape[0], (xyz.shape[0], m), device="cuda")]
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.acos(v[..., 2].clamp(-1, 1)), torch.atan2(v[..., 1], v[..., 0]) % (2 * math.pi)

    @torch.no_grad()
    def init_lobes_visible(self, cams):
        """Point every lobe along a random training view ray: no lobe starts dead (DBS draws them uniformly on the sphere)."""
        self.cam_centers = torch.stack([c.camera_center for c in cams]).cuda()
        if self.sb_number == 0:
            return
        self._sb_params[..., 3], self._sb_params[..., 4] = self._visible_axes(self._xyz, self.cam_centers)

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        xyz = torch.tensor(np.asarray(pcd.points)).float().cuda()
        n = xyz.shape[0]
        features = torch.zeros((n, 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        print("Number of points at initialisation : ", n)
        dist2 = torch.clamp_min(distCUDA2(xyz), 0.0000001)
        sb = torch.zeros((n, self.sb_number, 6), device="cuda")
        sb[..., 3] = math.pi * torch.rand(n, self.sb_number, device="cuda")              # DBS init (lobe_init = sphere)
        sb[..., 4] = 2 * math.pi * torch.rand(n, self.sb_number, device="cuda")
        self._xyz = nn.Parameter(xyz.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(torch.log(torch.sqrt(dist2))[..., None].repeat(1, 2).requires_grad_(True))
        self._rotation = nn.Parameter(torch.rand((n, 4), device="cuda").requires_grad_(True))
        self._opacity = nn.Parameter(inverse_sigmoid(self.init_opacity * torch.ones((n, 1), device="cuda")).requires_grad_(True))
        self._beta = nn.Parameter(torch.zeros((n, 1), device="cuda").requires_grad_(True))
        self._sb_params = nn.Parameter(sb.requires_grad_(True))

    def training_setup(self, training_args):
        n = self._xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((n, 1), device="cuda")
        self.denom = torch.zeros((n, 1), device="cuda")
        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': [self._beta], 'lr': training_args.beta_lr if self.kernel == "beta" else 0.0, "name": "beta"},
            {'params': [self._sb_params], 'lr': training_args.sb_params_lr if self.sb_number > 0 else 0.0, "name": "sb_params"},
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final * self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def _assign(self, t):
        self._xyz, self._features_dc, self._features_rest = t["xyz"], t["f_dc"], t["f_rest"]
        self._opacity, self._scaling, self._rotation, self._beta = t["opacity"], t["scaling"], t["rotation"], t["beta"]
        self._sb_params = t["sb_params"]

    # ------------------------------------------------------------------ ply I/O (3DGS layout + 'beta' and 'sb_*', as KMT)
    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        l += [f'f_dc_{i}' for i in range(self._features_dc.shape[1] * self._features_dc.shape[2])]
        l += [f'f_rest_{i}' for i in range(self._features_rest.shape[1] * self._features_rest.shape[2])]
        l += ['opacity'] + [f'scale_{i}' for i in range(self._scaling.shape[1])] + [f'rot_{i}' for i in range(self._rotation.shape[1])]
        return l + ['beta'] + [f'sb_{i}' for i in range(self._sb_params.shape[1] * 6)]

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))
        xyz = self._xyz.detach().cpu().numpy()
        normals = self.get_normal.detach().cpu().numpy()          # the surfel normal, for inspection only (not read back)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        attrs = np.concatenate((xyz, normals, f_dc, f_rest, self._opacity.detach().cpu().numpy(),
                                self._scaling.detach().cpu().numpy(), self._rotation.detach().cpu().numpy(),
                                self._beta.detach().cpu().numpy(),
                                self._sb_params.detach().flatten(start_dim=1).cpu().numpy()), axis=1)
        elements = np.empty(xyz.shape[0], dtype=[(a, 'f4') for a in self.construct_list_of_attributes()])
        elements[:] = list(map(tuple, attrs))
        PlyData([PlyElement.describe(elements, 'vertex')]).write(path)

    def load_ply(self, path):
        v = PlyData.read(path).elements[0]
        names = [p.name for p in v.properties]
        col = lambda keys: np.stack([np.asarray(v[k]) for k in keys], axis=1) if keys else np.zeros((len(v['x']), 0))
        by_index = lambda prefix: sorted([k for k in names if k.startswith(prefix)], key=lambda k: int(k.split('_')[-1]))
        n = len(v['x'])
        f_rest = col(by_index("f_rest_"))
        assert f_rest.shape[1] == 3 * (self.max_sh_degree + 1) ** 2 - 3
        sb = col(by_index("sb_")).reshape(n, -1, 6)
        self.sb_number = sb.shape[1]
        t = lambda a: nn.Parameter(torch.tensor(a, dtype=torch.float, device="cuda").requires_grad_(True))
        self._xyz = t(col(['x', 'y', 'z']))
        self._features_dc = t(col(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None, :])
        self._features_rest = t(np.ascontiguousarray(f_rest.reshape(n, 3, -1).transpose(0, 2, 1)))
        self._opacity = t(np.asarray(v['opacity'])[:, None])
        self._scaling = t(col(by_index("scale_")))
        self._rotation = t(col(by_index("rot")))
        self._beta = t(np.asarray(v['beta'])[:, None] if 'beta' in names else np.zeros((n, 1)))
        self._sb_params = t(sb)
        self.active_sh_degree = self.max_sh_degree

    # ------------------------------------------------------------------ optimizer rows
    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            ext = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(ext)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(ext)), dim=0)
                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], ext), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], ext), dim=0).requires_grad_(True))
            optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_beta, new_sb):
        d = {"xyz": new_xyz, "f_dc": new_features_dc, "f_rest": new_features_rest, "opacity": new_opacities, "scaling": new_scaling,
             "rotation": new_rotation, "beta": new_beta, "sb_params": new_sb}
        self._assign(self.cat_tensors_to_optimizer(d))
        n = self._xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((n, 1), device="cuda")
        self.denom = torch.zeros((n, 1), device="cuda")

    def _reset_moments(self, inds):
        """Zero the Adam moments of rewritten rows (dead slots and sources alike; 2dbeta_mcmc). KMT reset the sources only."""
        for group in self.optimizer.param_groups:
            st = self.optimizer.state.get(group['params'][0], None)
            if st is not None and st["exp_avg"].shape[0] == self._xyz.shape[0]:
                st["exp_avg"][inds] = 0
                st["exp_avg_sq"][inds] = 0

    # ------------------------------------------------------------------ MCMC densification
    @staticmethod
    def _sample(probs, num, pool=None):
        probs = probs / (probs.sum() + torch.finfo(torch.float32).eps)
        idx = torch.multinomial(probs, num, replacement=True)
        if pool is not None:
            idx = pool[idx]
        ratio = torch.bincount(idx)[idx]          # how many copies are taken from this source
        return idx, ratio

    def _split_params(self, src, ratio):
        """Opacity / log-scale / b for a source split into N = ratio + 1 co-located copies (DBS: opacity only)."""
        o = self.get_opacity[src, 0]
        N = (ratio + 1).float()
        o_new = (1.0 - torch.pow(1.0 - o, 1.0 / N)).clamp(min=0.005, max=1.0 - 1e-6)
        return inverse_sigmoid(o_new).unsqueeze(-1), torch.log(self.get_scaling[src]), self._beta[src, 0].clone().unsqueeze(-1)

    @torch.no_grad()
    def relocate(self, dead_mask, probs=None):
        """Dead rows become copies of live rows sampled by probs (default opacity). Returns (number relocated, source indices)."""
        dead = dead_mask.nonzero(as_tuple=True)[0]
        alive = (~dead_mask).nonzero(as_tuple=True)[0]
        if dead.numel() == 0 or alive.numel() == 0:
            return 0, None
        p = (probs if probs is not None else self.get_opacity[:, 0])[alive]
        if not bool(p.sum() > 0):
            return 0, None
        src, ratio = self._sample(p, dead.numel(), alive)
        o_l, log_s, b = self._split_params(src, ratio)
        for name in ("_xyz", "_features_dc", "_features_rest", "_rotation", "_sb_params"):
            t = getattr(self, name); t[dead] = t[src]
        self._opacity[dead] = o_l; self._scaling[dead] = log_s; self._beta[dead] = b
        self._opacity[src] = o_l; self._scaling[src] = log_s; self._beta[src] = b
        self._reset_moments(torch.cat((dead, src)))
        return dead.numel(), src

    @torch.no_grad()
    def add_new(self, cap_max, probs=None, growth=1.05):
        """Grow by 5 % (up to cap_max) with copies of rows sampled by probs. Returns (number added, source indices)."""
        n = self._xyz.shape[0]
        num = max(0, min(cap_max, int(growth * n)) - n)
        if num <= 0:
            return 0, None
        p = probs if probs is not None else self.get_opacity[:, 0]
        if not bool(p.sum() > 0):
            return 0, None
        src, ratio = self._sample(p, num)
        o_l, log_s, b = self._split_params(src, ratio)
        self._opacity[src] = o_l; self._scaling[src] = log_s; self._beta[src] = b
        self.densification_postfix(self._xyz[src], self._features_dc[src], self._features_rest[src], o_l, log_s,
                                   self._rotation[src], b, self._sb_params[src])
        self._reset_moments(src)
        return num, src

    @torch.no_grad()
    def birth_from_sfm(self, slots, xyz, rgb):
        """Rewrite the given (dead) rows as new surfels at COLMAP points (2dbeta_mcmc SfM birth): colour from the point, scale half
        and rotation of the nearest current surfel, the initial opacity, b = 0 and freshly initialised lobes (as at initialisation;
        2dbeta_mcmc switched them off with a softplus input of -10, where their gradient vanishes)."""
        if slots.numel() == 0:
            return
        xyz = xyz.to(self._xyz)
        keep = torch.ones(self._xyz.shape[0], dtype=torch.bool, device="cuda")
        keep[slots] = False                                        # templates: live rows only
        pool = keep.nonzero(as_tuple=True)[0]
        pool = pool[::max(1, pool.numel() // 100_000)]             # a bounded template pool keeps the nearest-neighbour cost fixed
        nearest = torch.cat([pool[torch.cdist(xyz[i:i + 128], self._xyz[pool]).argmin(dim=1)] for i in range(0, xyz.shape[0], 128)])
        self._xyz[slots] = xyz
        self._features_dc[slots] = RGB2SH(rgb.to(self._xyz).clamp(0, 1)).unsqueeze(1)
        self._features_rest[slots] = 0
        self._scaling[slots] = self._scaling[nearest] - math.log(2.0)
        self._rotation[slots] = self._rotation[nearest]
        self._opacity[slots] = inverse_sigmoid(torch.full((slots.numel(), 1), self.init_opacity, device="cuda"))
        self._beta[slots] = 0
        self._sb_params[slots] = 0
        if self.sb_number > 0:
            if self.lobe_init == "visible" and hasattr(self, "cam_centers"):
                th, ph = self._visible_axes(xyz, self.cam_centers)
            else:
                th = math.pi * torch.rand(slots.numel(), self.sb_number, device="cuda")
                ph = 2 * math.pi * torch.rand(slots.numel(), self.sb_number, device="cuda")
            self._sb_params[slots, :, 3], self._sb_params[slots, :, 4] = th, ph
        self._reset_moments(slots)

    @torch.no_grad()
    def add_noise(self, noise_lr, xyz_lr):
        """DBS / 3DGS-MCMC SGLD noise Sigma z scaled by (1-o)^100; a surfel's covariance has zero normal extent -> tangent plane.
        (2dbeta_mcmc used the standard deviation instead of Sigma, i.e. 1/scale times larger steps.)"""
        s = self.get_scaling
        L = build_scaling_rotation(torch.cat([s, torch.zeros_like(s[:, :1])], dim=-1), self.get_rotation)
        cov = L @ L.transpose(1, 2)
        noise = torch.randn_like(self._xyz) * torch.pow(1.0 - self.get_opacity, 100) * noise_lr * xyz_lr
        self._xyz.add_(torch.bmm(cov, noise.unsqueeze(-1)).squeeze(-1))

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter], dim=-1, keepdim=True)
        self.denom[update_filter] += 1


def model_from_cfg(cfg, **overrides):
    """Build an (empty) DBSModel with the settings stored in a run's cfg_args Namespace."""
    kw = dict(kernel=getattr(cfg, "kernel", "beta"), color=getattr(cfg, "color", "sb"), sb_number=getattr(cfg, "sb_number", 2),
              lobe_init=getattr(cfg, "lobe_init", "visible"), beta_bmax=getattr(cfg, "beta_bmax", B_MAX))
    kw.update(overrides)
    return DBSModel(getattr(cfg, "sh_degree", 0), **kw)
