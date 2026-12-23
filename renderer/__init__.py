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
# 2D-DBS surfel renderer (KMT gaussian_renderer): colours are evaluated in Python (DBS spherical beta, scene/dbs_model.py) and
# rasterized as precomputed colours. The rasterizer build is in this folder (submodules/, built in place by scripts/build_ext.sh;
# see cuda_ext.py); its near cut is fixed at build time (near_plane()).
# 2D-DBS-plane: band = (2, H, W) plane band (z_lo, z_hi; utils/plane_geom.py) -> 'band_alpha' (accumulated alpha in front of z_lo /
# z_hi); opacity_keep = (N,) weights multiplying the opacities (the geometry render of --geom_render leaves primitives out with 0).
# 2D-DBS-plane-hybrid: depth_ratio_map = (1, H, W) per-pixel depth ratio replacing pipe.depth_ratio in surf_depth (--hybrid_depth: 1 inside
# the view's mirror mask = median depth, 0 outside = expected depth; utils/hybrid_depth.py). surf_normal follows that depth.
#

import math
import torch
import cuda_ext  # noqa: F401  (in-place builds first on sys.path)
from dbs_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer, near_plane
from utils.point_utils import depth_to_normal


def render(viewpoint_camera, pc, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, track_stats = False,
           band = None, opacity_keep = None, depth_ratio_map = None):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
        kernel_type=1 if getattr(pc, "kernel", "gauss") == "beta" else 0,
        track_stats=track_stats,
        band=band,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    shs = None
    colors_precomp = None
    if override_color is not None:
        colors_precomp = override_color
    elif getattr(pc, "color", "sh") == "sb":
        colors_precomp = pc.sb_colors(viewpoint_camera.camera_center)
    else:
        shs = pc.get_features

    rendered_image, radii, allmap, wmax = rasterizer(
        means3D = pc.get_xyz,
        means2D = screenspace_points,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = pc.get_opacity if opacity_keep is None else pc.get_opacity * opacity_keep[:, None],
        scales = pc.get_scaling,
        rotations = pc.get_rotation,
        cov3D_precomp = None,
        betas = pc.get_beta if raster_settings.kernel_type == 1 else None,
    )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rets =  {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "wmax": wmax,                   # per-primitive max blending weight (zeros unless track_stats)
            "frag_count": allmap[7:8],      # per-pixel number of blended fragments
    }

    # additional regularizations
    render_alpha = allmap[1:2]

    # get normal map
    # transform normal from view space to world space
    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)

    # get median depth map
    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # get expected depth map
    render_depth_expected = allmap[0:1]
    render_depth_expected = (render_depth_expected / render_alpha)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)

    # get depth distortion map
    render_dist = allmap[6:7]

    # psedo surface attributes
    # surf depth is either median or expected by setting depth_ratio to 1 or 0
    # for bounded scene, use median depth, i.e., depth_ratio = 1;
    # for unbounded scene, use expected depth, i.e., depth_ration = 0, to reduce disk anliasing.
    ratio = pipe.depth_ratio if depth_ratio_map is None else depth_ratio_map
    surf_depth = render_depth_expected * (1-ratio) + ratio * render_depth_median

    # assume the depth points form the 'surface' and generate psudo surface normal for regularizations.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    # remember to multiply with accum_alpha since render_normal is unnormalized.
    surf_normal = surf_normal * (render_alpha).detach()


    rets.update({
            'rend_alpha': render_alpha,
            'rend_normal': render_normal,
            'rend_dist': render_dist,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
            'depth_median': render_depth_median,
            'depth_expected': render_depth_expected,
            'band_alpha': allmap[8:10],     # zeros without a band
    })

    return rets
