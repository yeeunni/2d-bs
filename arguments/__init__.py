#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# 2D-DBS defaults: Beta kernel, SB colour with 2 lobes, error-guided MCMC up to 25k (KMT), SfM birth (2dbeta_mcmc), and the mask /
# plane options of 2dbeta_mcmc under their original names (all off unless given; see utils/mask_losses.py and README.md).
#

from argparse import ArgumentParser, Namespace, SUPPRESS
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 0
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.kernel = "beta"                # gauss | beta: (1 - rho/9)^beta, beta = 4 e^b
        self.color = "sb"                   # sb: SH0 + spherical-beta lobes (DBS) | sh
        self.sb_number = 2
        self.lobe_init = "visible"          # sphere: DBS theta~U[0,pi], phi~U[0,2pi] | visible: along a random training view ray
        self.beta_bmax = 3.0                # upper clamp on the kernel shape b
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.depth_ratio = 0.0              # surface depth: 0 = expected depth, 1 = median depth
        self.debug = False
        self.hybrid_depth = False           # 2D-DBS-window-hybrid: median depth inside the window masks (un-eroded), depth_ratio (0) outside
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.beta_lr = 0.001
        self.sb_params_lr = 0.0025          # DBS default for all six lobe parameters
        self.lambda_dssim = 0.2
        self.lambda_dist = 0.0              # 2DGS depth distortion (from 3000); outside the masks with --mask_distort
        self.lambda_normal = 0.05
        self.normal_from = 7000             # first iteration of the normal-consistency loss
        # MCMC (DBS-style relocation + growth), densify_from_iter < it < densify_until_iter, every densification_interval
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 25_000
        self.cap_max = 1_000_000
        self.mcmc_order = "after_step"      # after_step: optimizer step, then relocation (2dbeta_mcmc) | before_step (3DGS-MCMC, KMT)
        self.death = "contrib"              # opacity: o <= death_opacity | contrib: also max blending weight < death_contrib
        self.death_opacity = 0.005
        self.death_contrib = 0.004
        self.init_opacity = 0.1
        self.sample_by = "opacity_grad"     # opacity (DBS) | opacity_grad: opacity x normalised view-space gradient
        self.grad_clip = 10.0
        self.noise_lr = 5e4
        self.opacity_reg = 0.0              # DBS L1 on opacity (densify window)
        self.scale_reg = 0.01               # DBS L1 on scale (densify window)
        self.random_background = False
        # SfM birth (2dbeta_mcmc): per densification step up to 0.1 % x sfm_birth_fraction of the rows; 0 turns it off
        self.sfm_birth_fraction = 0.1
        self.sfm_observe_interval = 10      # residual evidence every N iterations in the window (2dbeta_mcmc: 100, at mutations only)
        self.sfm_max_error = 1.0            # trusted COLMAP points: reprojection error (px) ...
        self.sfm_min_track = 3              # ... and track length (images)
        # Masks and masked losses (2dbeta_mcmc); masks: <source>/<plane_mask_dir>/<image_name>.png
        self.plane_mask_dir = "masks"
        self.plane_fixed_normal_path = ""   # JSON {coordinate_system: colmap_world, normal, offset}: n.X = offset
        self.lambda_plane_prior = 0.0       # masked rendered normal || plane normal
        self.lambda_plane_depth = 0.0       # masked rendered surface on the plane (needs the JSON)
        self.plane_prior_start = 7000
        self.plane_prior_ramp = 2000
        self.plane_prior_min_alpha = 0.5
        self.plane_prior_min_pixels = 64
        self.plane_prior_min_eigengap = 0.05
        self.plane_depth_huber_delta = 0.01
        self.plane_depth_min_cos = 0.05
        self.plane_exclude_consistency = False    # drop the normal consistency inside the masks
        self.stop_grad_mask_consistency = False   # keep it there, but detach the rendered normal
        self.mask_distort = False                 # distortion: separate means inside / outside the masks
        self.lambda_mask_dist = 0.0               # inside weight (ramped with the plane terms)
        self.drop_virtual_points = False          # COLMAP points seen through the masks behind the plane: not in the init / SfM birth
        # 2D-DBS-plane (all off by default; utils/plane_geom.py). The band is the plane +/- plane_band_delta x scene radius.
        self.plane_depth_on = "surf"              # plane depth on: surf (surf_depth, i.e. depth_ratio) | both (expected and median)
        self.lambda_plane_hinge = 0.0             # transmittance hinge: relu(A_front - hinge_front)^2 + relu(hinge_plane - A_plane)^2
        self.plane_hinge_front = 0.4              #   A_front: accumulated alpha in front of the band, A_plane: up to its back
        self.plane_hinge_plane = 0.6
        self.plane_band_delta = 0.012
        self.mask_dist_from = -1                  # >= 0: the masked distortion (inside) ramps in from here over mask_dist_ramp
        self.mask_dist_ramp = 2000
        self.geom_render = False                  # geometry terms of masked views on a second render without the mirror-seen primitives
        self.virtual_margin = 0.02                #   behind the plane by more than this x scene radius ...
        self.virtual_mask_dilate = 4              #   ... and inside the view's mask dilated by this many pixels
        self.geom_alpha_floor = 0.2               #   relu(floor - alpha of the geometry render)^2 inside the mask keeps a plane layer
        self.lambda_geom_floor = 1.0
        # 2D-DBS-window (utils/window_surfaces.py): one fitted surface per window id instead of the fixed plane; masks are id maps
        # (palette index 0 = none, k = window k), each id eroded by window_mask_erode px; window_id_balance 1 = every id the same
        # total weight in the plane normal / depth / hinge terms
        self.window_surfaces = ""
        self.window_mask_erode = 2
        self.window_id_balance = 1
        # 2D-DBS-plane-ramp: a ramp per plane term (linear 0 -> 1 from start over ramp iterations); -1 = the shared
        # plane_prior_start / plane_prior_ramp (the 2D-DBS-plane behaviour)
        self.pn_start = -1                        # plane normal (lambda_plane_prior)
        self.pn_ramp = -1
        self.pd_start = -1                        # plane depth (lambda_plane_depth)
        self.pd_ramp = -1
        self.hinge_start = -1                     # plane hinge (lambda_plane_hinge)
        self.hinge_ramp = -1
        super().__init__(parser, "Optimization Parameters")
        parser.add_argument("--lambda_distort", dest="lambda_dist", type=float, default=SUPPRESS)          # 2dbeta_mcmc spelling
        parser.add_argument("--lambda_mask_distort", dest="lambda_mask_dist", type=float, default=SUPPRESS)

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
