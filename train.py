#
# 2D-DBS trainer, merged from mintae/2D-DBS_KMT (WORK1-B train.py, "KMT") and yeeun/2dbeta_mcmc (train.py).
# Representation: 2D Beta surfels with SB colour, 2 lobes (scene/dbs_model.py). One random training view per iteration.
# Loss:
#   0.8 L1 + 0.2 (1 - SSIM)
#   + scale_reg mean|s| (+ opacity_reg mean|o|) inside the densification window (DBS)
#   + lambda_normal x 2DGS normal consistency (from normal_from; inside the masks kept / rendered normal detached / excluded)
#   + lambda_dist x 2DGS depth distortion (from 3000; with --mask_distort the mask inside gets lambda_mask_dist, ramped)
#   + lambda_plane_prior x masked plane normal + lambda_plane_depth x masked plane depth (ramped from plane_prior_start)
#   The mask terms are those of 2dbeta_mcmc (utils/mask_losses.py); all are off without mask options.
# 2D-DBS-plane-ramp: --pn_start/--pn_ramp, --pd_start/--pd_ramp, --hinge_start/--hinge_ramp give the plane normal, plane depth and
#   hinge their own linear ramps (default -1: the shared plane_prior_start / plane_prior_ramp, i.e. the 2D-DBS-plane behaviour).
# 2D-DBS-plane additions (off by default; utils/plane_geom.py, utils/mask_losses.py):
#   + lambda_plane_hinge x transmittance hinge at the plane band (rasterizer band channels; ramped with the plane terms)
#   --plane_depth_on both: the plane depth term on the expected and on the median depth
#   --mask_dist_from: the masked distortion (inside) ramps in from that iteration over mask_dist_ramp
#   --geom_render: on masked views the image loss uses the full render and the geometry terms (normal consistency, distortion,
#     plane normal / depth / hinge, alpha floor) a second render without the primitives seen through the mirror (two backwards)
# 2D-DBS-window: --window_surfaces <surfaces.json>: the plane normal / plane depth / hinge follow, per masked pixel, the tangent plane of
#   its own window surface (one quadric or plane per window id; masks = id maps, utils/window_surfaces.py)
# 2D-DBS-window-hybrid (hybrid_20261117, van): --hybrid_depth: surf_depth = median depth inside the view's window masks (all ids,
#   NOT eroded) and expected depth (depth_ratio, must be 0) outside (utils/hybrid_depth.py, from 2D-DBS-plane-hybrid without
#   --sfm_through_mask = "hybrid2"); normal consistency, plane depth term and the SfM depth gate act on it. The plane prior terms
#   keep their eroded masks.
# MCMC densification (densify_from_iter < it < densify_until_iter, every densification_interval; after the optimizer step):
#   dead     : opacity <= death_opacity, or (death = contrib, KMT) max blending weight < death_contrib in the last 3 windows
#   SfM birth: up to 0.1 % x sfm_birth_fraction of the rows: dead rows become trusted COLMAP points with high residual (2dbeta_mcmc;
#              residual evidence every sfm_observe_interval iterations instead of only at mutations, see SfmBirth)
#              --drop_virtual_points leaves the COLMAP points seen through the masks behind the plane out of it and of the init
#   relocate : the other dead rows copy live rows sampled by opacity x (0.05 + normalised view-space gradient) (KMT)
#   grow     : +5 % up to cap_max with the same sampling, then SGLD noise in the tangent plane
# Not included from 2dbeta_mcmc: the capacity-neutral boundary split (utils/boundary_geometry.py), and the experimental ADC warm-up,
# G2 allocation policy, SB lobe-hemisphere constraints, MSE fine-tuning and diagnostics (none is used by its final recipe).
# Outputs: point_cloud/iteration_<it>/point_cloud.ply, cfg_args, train_stats.jsonl, mask_losses.jsonl (with masks),
#          mask_config.json (with masks), train_summary.json
# usage: python train.py -s <scene> -m <out> [-r 2] --eval --cap_max <N> [--data_device cpu] [mask options: README.md]
#
import os, sys, json, time
import torch
from random import randint
from argparse import ArgumentParser, Namespace
from tqdm import tqdm
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from utils.mask_losses import (uses_masks, plane_losses_on, validate_mask_options, load_plane_masks, PlaneNormalPrior,
                               normal_consistency_error, distortion_loss)
from renderer import render, near_plane
from scene import Scene
from scene.dbs_model import model_from_cfg
from scene.sfm_birth import SfmBirthAccumulator, load_sfm_candidates, project_sfm_points, virtual_point_flags
from scene.dataset_readers import fetchPly
from scene.colmap_loader import read_points3D_binary
from utils.graphics_utils import BasicPointCloud
import numpy as np
from utils.general_utils import safe_state
from utils.plane_geom import GeomRender, load_plane, camera_side
from utils.window_surfaces import load_window_masks
from utils.hybrid_depth import ratio_map
from arguments import ModelParams, PipelineParams, OptimizationParams


class ContribTracker:
    """Max blending weight per primitive over the last `memory` densification windows.
    Newly created / relocated primitives get +inf in the stored windows (grace period)."""

    def __init__(self, n, memory=3):
        self.memory = memory
        self.cur = torch.zeros(n, device="cuda")
        self.hist = []

    def update(self, wmax):
        torch.maximum(self.cur, wmax, out=self.cur)

    def recent_max(self):
        m = self.cur.clone()
        for h in self.hist:
            m = torch.maximum(m, h)
        return m

    def rotate(self, n_new_total, reborn=None):
        """Close the current window. reborn: indices whose identity changed (relocated); new ones are appended."""
        self.hist.append(self.cur)
        self.hist = self.hist[-self.memory:]
        for i, h in enumerate(self.hist):
            if h.shape[0] < n_new_total:
                h = torch.cat([h, torch.full((n_new_total - h.shape[0],), float("inf"), device="cuda")])
            if reborn is not None:
                h[reborn] = float("inf")
            self.hist[i] = h
        self.cur = torch.zeros(n_new_total, device="cuda")


class SfmBirth:
    """Trusted COLMAP points, their train-view residual evidence (reset every epoch, as 2dbeta_mcmc) and the pending proposals.
    2dbeta_mcmc observed one view per densification step (every 100 iterations); a point needs residual in >= 2 views of the same
    epoch, so on a 121-view scene (discussion_room) no point ever qualified. Evidence now comes every sfm_observe_interval
    iterations (default 10; 100 reproduces 2dbeta_mcmc)."""

    def __init__(self, cand, opt):
        self.points, self.colors, self.errors, self.tracks = cand
        self.acc = SfmBirthAccumulator(self.points.shape[0], "cuda", opt.sfm_max_error, opt.sfm_min_track)
        self.fraction = opt.sfm_birth_fraction
        self.pending = torch.empty(0, dtype=torch.long, device="cuda")
        self.total = 0

    def budget(self, n):
        return max(1, int(n * 0.001 * self.fraction))

    @torch.no_grad()
    def observe(self, cam, image, gt, pkg, n):
        residual = (image.detach() - gt).square().mean(dim=0)
        ids, res, depth_ok = project_sfm_points(self.points, cam, residual, pkg["rend_alpha"].detach(), pkg["surf_depth"].detach())
        self.acc.add_view(cam.uid, ids, res, depth_ok, self.errors[ids], self.tracks[ids])
        self.pending = self.acc.proposals(self.budget(n)).point_indices


def opacity_stats(o):
    return {"N": int(o.shape[0]), "o_mean": o.mean().item(), "frac_o_gt05": (o > 0.5).float().mean().item(),
            "frac_o_gt09": (o > 0.9).float().mean().item(), "frac_o_lt001": (o < 0.01).float().mean().item()}


@torch.no_grad()
def test_psnr(scene, gaussians, pipe, bg):
    cams = scene.getTestCameras()
    if not cams:
        return None
    return sum(psnr(render(c, gaussians, pipe, bg)["render"].clamp(0, 1), c.original_image.cuda()).mean().item() for c in cams) / len(cams)


def training(dataset, opt, pipe, args):
    validate_mask_options(opt)
    assert opt.mcmc_order in ("after_step", "before_step"), opt.mcmc_order
    os.makedirs(dataset.model_path, exist_ok=True)
    args.near = round(near_plane(), 6)                # the rasterizer build's near cut, read back by model_io / the KMT tools
    with open(os.path.join(dataset.model_path, "cfg_args"), 'w') as f:
        f.write(str(Namespace(**vars(args))))
    gaussians = model_from_cfg(dataset, init_opacity=opt.init_opacity)
    scene = Scene(dataset, gaussians)
    train_cams = scene.getTrainCameras()
    virtual = None
    if opt.drop_virtual_points:     # reflections triangulated behind the mirror: re-initialise without them (SfM birth below too)
        virtual = virtual_point_flags(dataset.source_path, opt.plane_mask_dir, opt.plane_fixed_normal_path,
                                      [c.image_name for c in train_cams])
        pcd = fetchPly(os.path.join(dataset.source_path, "sparse/0/points3D.ply"))
        if len(pcd.points) != virtual.size or not np.allclose(pcd.points, read_points3D_binary(
                os.path.join(dataset.source_path, "sparse/0/points3D.bin"))[0], atol=1e-4):
            raise ValueError("points3D.ply rows do not follow points3D.bin: cannot drop the virtual points")
        keep = ~virtual
        gaussians.create_from_pcd(BasicPointCloud(pcd.points[keep], pcd.colors[keep], pcd.normals[keep]), scene.cameras_extent)
        print(f"[virtual points] {int(virtual.sum())} of {virtual.size} COLMAP points left out (seen through the masks behind the plane)")
    if gaussians.lobe_init == "visible":
        gaussians.init_lobes_visible(train_cams)
    gaussians.training_setup(opt)
    if opt.cap_max < gaussians.get_xyz.shape[0]:
        print(f"cap_max {opt.cap_max} is below the initial {gaussians.get_xyz.shape[0]} points: raised to that")
        opt.cap_max = gaussians.get_xyz.shape[0]

    # ---------------------------------------------------------------------------------------------- hybrid depth (window-hybrid)
    hyb_masks = None
    if pipe.hybrid_depth:
        if not uses_masks(opt) or pipe.depth_ratio != 0:
            raise ValueError("--hybrid_depth needs the mask options (window prior) and --depth_ratio 0 (expected depth outside the masks)")
        if opt.window_surfaces:
            hyb_masks, _ = load_window_masks(train_cams, dataset.source_path, opt.plane_mask_dir, 0)
        else:
            hyb_masks = load_plane_masks(train_cams, dataset.source_path, dataset.images, opt.plane_mask_dir)
        print(f"[hybrid depth] median depth inside the masks of {len(hyb_masks)}/{len(train_cams)} train views, expected outside")

    # ---------------------------------------------------------------------------------------------- masks (2dbeta_mcmc)
    masks = prior = None
    if uses_masks(opt):
        idmaps = None
        if opt.window_surfaces:
            masks, idmaps = load_window_masks(train_cams, dataset.source_path, opt.plane_mask_dir, opt.window_mask_erode)
        else:
            masks = load_plane_masks(train_cams, dataset.source_path, dataset.images, opt.plane_mask_dir,
                                     require_complete=(opt.mask_distort or opt.stop_grad_mask_consistency))
        prior = PlaneNormalPrior(masks, len(train_cams), opt, scene_scale=scene.cameras_extent, idmaps=idmaps)
        cfg = {k: v for k, v in vars(opt).items() if k.startswith("plane_") or k.startswith("window_") or "mask" in k
               or k in ("lambda_plane_prior", "lambda_plane_depth", "lambda_plane_hinge", "lambda_dist")}
        cfg.update(n_masks=len(masks), n_train=len(train_cams), **prior.target_metadata)
        with open(os.path.join(dataset.model_path, "mask_config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"[masks] {len(masks)} train masks; plane normal {prior.max_weight} from {prior.pn_start} over {prior.pn_ramp}, "
              f"depth {prior.depth_max_weight} from {prior.pd_start} over {prior.pd_ramp}, "
              f"hinge {prior.hinge_weight} from {prior.hinge_start} over {prior.hinge_ramp}; consistency inside: "
              f"{'detached' if opt.stop_grad_mask_consistency else 'excluded' if opt.plane_exclude_consistency else 'kept'}; "
              f"distortion inside {opt.lambda_mask_dist if opt.mask_distort else '-'}, outside {opt.lambda_dist}")
    mask_dist_ramped = plane_losses_on(opt)
    geom = None
    if opt.geom_render:
        pn, poff = load_plane(opt.plane_fixed_normal_path)
        geom = GeomRender(pn, poff, camera_side(train_cams, pn, poff), opt.virtual_margin, opt.virtual_mask_dilate, scene.cameras_extent)
        print(f"[geom render] primitives > {opt.virtual_margin} R behind the plane inside a view's mask (+{opt.virtual_mask_dilate} px) "
              f"are left out of its geometry render; alpha floor {opt.geom_alpha_floor} x {opt.lambda_geom_floor}")

    # ---------------------------------------------------------------------------------------------- SfM birth (2dbeta_mcmc)
    sfm = None
    if opt.sfm_birth_fraction > 0:
        cand = load_sfm_candidates(dataset.source_path, opt.sfm_max_error, opt.sfm_min_track, exclude=virtual)
        if cand is None:
            print("[sfm birth] no COLMAP sparse/0/points3D: off")
        else:
            sfm = SfmBirth(cand, opt)
            print(f"[sfm birth] {cand[0].shape[0]} trusted COLMAP points (error <= {opt.sfm_max_error}, track >= {opt.sfm_min_track})")

    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    tracker = ContribTracker(gaussians.get_xyz.shape[0])
    log_f = open(os.path.join(dataset.model_path, "train_stats.jsonl"), "w")
    open(os.path.join(dataset.model_path, "train_progress.jsonl"), "w").close()     # 2D-DBS-plane-ramp: fresh progress log
    log = lambda rec: (log_f.write(json.dumps(rec) + "\n"), log_f.flush())
    mlog_f = open(os.path.join(dataset.model_path, "mask_losses.jsonl"), "w") if prior is not None else None

    @torch.no_grad()
    def densify(iteration, xyz_lr):
        o = gaussians.get_opacity[:, 0]
        rec = {"it": iteration, **opacity_stats(o), "loss": ema_loss}
        dead = o <= opt.death_opacity
        rec["dead_opacity"] = int(dead.sum().item())
        if opt.death == "contrib":
            dead = dead | (tracker.recent_max() < opt.death_contrib)
        rec["dead_used"] = int(dead.sum().item())
        gfac = None
        if opt.sample_by == "opacity_grad":
            g = gaussians.xyz_gradient_accum[:, 0] / gaussians.denom[:, 0].clamp_min(1.0)
            gfac = (g / g[g > 0].mean().clamp_min(1e-12)).clamp(max=opt.grad_clip) if (g > 0).any() else torch.ones_like(g)
            probs = o * (0.05 + gfac)
        else:
            probs = o.clone()
        # SfM birth takes the first dead rows; they are neither relocated nor relocation sources
        born = torch.empty(0, dtype=torch.long, device="cuda")
        if sfm is not None and sfm.pending.numel():
            dead_idx = dead.nonzero(as_tuple=True)[0]
            k = min(dead_idx.numel(), sfm.pending.numel(), sfm.budget(o.shape[0]))
            if k > 0:
                born = dead_idx[:k]
                gaussians.birth_from_sfm(born, sfm.points[sfm.pending[:k]], sfm.colors[sfm.pending[:k]])
                sfm.acc.mark_used(sfm.pending[:k])
                sfm.pending = sfm.pending[k:]
                sfm.total += k
                probs[born] = 0
                if gfac is not None:
                    gfac[born] = 0
        reloc = dead.clone()
        reloc[born] = False
        n_reloc, src = gaussians.relocate(reloc, probs=probs)
        if src is not None and gfac is not None:
            gfac[reloc.nonzero(as_tuple=True)[0]] = gfac[src]
        o2 = gaussians.get_opacity[:, 0].clone()
        pa = o2 if gfac is None else o2 * (0.05 + gfac)
        n_add, _ = gaussians.add_new(opt.cap_max, probs=pa)
        gaussians.xyz_gradient_accum.zero_(); gaussians.denom.zero_()
        if opt.noise_lr > 0:
            gaussians.add_noise(opt.noise_lr, xyz_lr)
        rec.update({"relocated": n_reloc, "added": n_add, "sfm_born": int(born.numel()),
                    "sfm_pending": int(sfm.pending.numel()) if sfm is not None else 0})
        changed = n_reloc > 0 or born.numel() > 0
        tracker.rotate(gaussians.get_xyz.shape[0], reborn=dead.nonzero(as_tuple=True)[0] if changed else None)
        log(rec)

    viewpoint_stack = None
    ema_loss = 0.0
    t0 = time.time()
    progress = tqdm(range(1, opt.iterations + 1), desc="Training", disable=args.quiet)
    for iteration in range(1, opt.iterations + 1):
        xyz_lr = gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        if not viewpoint_stack:
            viewpoint_stack = train_cams.copy()
            if sfm is not None:
                sfm.acc.reset_window()
        cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        in_window = opt.densify_from_iter < iteration < opt.densify_until_iter
        mutate = in_window and iteration % opt.densification_interval == 0

        # ---------------------------------------------------------------------------------------------- render + loss
        bg_it, gt = bg, cam.original_image.cuda()
        if opt.random_background and cam.gt_alpha_mask is not None:
            bg_it = torch.rand(3, device="cuda")
            gt = gt + (bg_it - bg)[:, None, None] * (1.0 - cam.gt_alpha_mask.cuda())
        mask = masks.get(cam.image_name) if masks is not None else None
        mask = mask.cuda() if mask is not None else None
        ramp_on = prior is not None and prior.ramp_factor(iteration) > 0
        band = valid_band = None
        if prior is not None and prior.hinge_weight > 0 and prior.hinge_factor(iteration) > 0:   # plane band for the hinge (own ramp)
            band, valid_band = prior.band(cam.image_name, cam)
        keep = (geom.keep(gaussians.get_xyz, cam, given=masks[cam.image_name])
                if geom is not None and ramp_on and cam.image_name in masks else None)
        rmap = (ratio_map(hyb_masks[cam.image_name], pipe.depth_ratio)
                if hyb_masks is not None and cam.image_name in hyb_masks else None)
        pkg = render(cam, gaussians, pipe, bg_it, track_stats=True, band=None if keep is not None else band, depth_ratio_map=rmap)
        image = pkg["render"]
        Ll1 = l1_loss(image, gt)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt))
        total = loss
        if in_window:   # DBS regularisers act only while densifying
            if opt.opacity_reg > 0:
                total = total + opt.opacity_reg * gaussians.get_opacity.abs().mean()
            if opt.scale_reg > 0:
                total = total + opt.scale_reg * gaussians.get_scaling.abs().mean()
        gpkg = pkg
        if keep is not None:    # --geom_render: the image terms on this render, the geometry terms on one without the mirror-seen rows
            total.backward()
            gpkg = render(cam, gaussians, pipe, bg_it, band=band, opacity_keep=keep, depth_ratio_map=rmap)
            total = torch.zeros((), device="cuda")

        lambda_normal = opt.lambda_normal if iteration > opt.normal_from else 0.0
        normal_error = normal_consistency_error(gpkg["rend_normal"], gpkg["surf_normal"],
                                                stop_grad_mask=mask if opt.stop_grad_mask_consistency else None)
        normal_term = prior.consistency_mean(cam.image_name, normal_error) if prior is not None else normal_error.mean()
        total = total + lambda_normal * normal_term
        lambda_dist = opt.lambda_dist if iteration > 3000 else 0.0
        if opt.mask_distort:
            if opt.mask_dist_from >= 0:                         # 2D-DBS-plane: the inside term from mask_dist_from
                ramp = min(max((iteration - opt.mask_dist_from) / max(opt.mask_dist_ramp, 1), 0.0), 1.0)
            else:
                ramp = prior.ramp_factor(iteration) if mask_dist_ramped else float(iteration > 3000)
            dist_term = distortion_loss(gpkg["rend_dist"], lambda_dist, opt.lambda_mask_dist * ramp, mask)
        else:
            dist_term = lambda_dist * gpkg["rend_dist"].mean()
        total = total + dist_term
        if prior is not None:
            diag = iteration % 100 == 0
            plane_loss, mrec = prior.loss(cam.image_name, gpkg["rend_normal"], gpkg["rend_alpha"], iteration, diagnostics=diag, view=cam)
            total = total + prior.weight(iteration) * plane_loss
            if prior.depth_max_weight > 0:
                if opt.plane_depth_on == "both":                # 2D-DBS-plane: on the expected and on the median depth
                    dl_e, drec = prior.depth_loss(cam.image_name, gpkg["depth_expected"], gpkg["rend_alpha"], cam, iteration, diagnostics=diag)
                    dl_m, drec_m = prior.depth_loss(cam.image_name, gpkg["depth_median"], gpkg["rend_alpha"], cam, iteration, diagnostics=diag)
                    depth_loss = dl_e + dl_m
                    if "depth_plane_abs" in drec_m:
                        drec["depth_plane_abs_median"] = drec_m["depth_plane_abs"]
                else:
                    depth_loss, drec = prior.depth_loss(cam.image_name, gpkg["surf_depth"], gpkg["rend_alpha"], cam, iteration, diagnostics=diag)
                total = total + prior.depth_weight(iteration) * depth_loss
                mrec.update(drec, depth_weight=prior.depth_weight(iteration), depth_loss=float(depth_loss.detach()))
            if band is not None:
                hinge, hrec = prior.hinge_loss(gpkg["band_alpha"], valid_band, diagnostics=diag)
                total = total + prior.hinge_weight * prior.hinge_factor(iteration) * hinge
                mrec.update(hrec, hinge_weight=prior.hinge_weight * prior.hinge_factor(iteration))
            if keep is not None and prior.floor_weight > 0:
                floor, frec = prior.floor_loss(cam.image_name, gpkg["rend_alpha"], diagnostics=diag)
                total = total + prior.floor_weight * prior.ramp_factor(iteration) * floor
                mrec.update(frec)
            if diag:
                mrec.update(it=iteration, image=cam.image_name, weight=prior.weight(iteration), loss=float(plane_loss.detach()),
                            normal_term=float(normal_term.detach()), dist_term=float(dist_term.detach()))
                if keep is not None:
                    mrec["geom_left_out"] = int((keep == 0).sum())
                mlog_f.write(json.dumps(mrec) + "\n"); mlog_f.flush()
        if total.requires_grad:
            total.backward()

        # ---------------------------------------------------------------------------------------------- optimizer + MCMC
        with torch.no_grad():
            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            tracker.update(pkg["wmax"])
            if in_window and opt.sample_by == "opacity_grad":   # ADC's view-space gradient statistics between MCMC steps
                gaussians.add_densification_stats(pkg["viewspace_points"], pkg["visibility_filter"])
            if in_window and sfm is not None and iteration % opt.sfm_observe_interval == 0:
                sfm.observe(cam, image, gt, pkg, gaussians.get_xyz.shape[0])
            pkg = gpkg = image = None                           # free the rasterizer buffers before rows change

            if mutate and opt.mcmc_order == "before_step":
                densify(iteration, xyz_lr)
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            if mutate and opt.mcmc_order == "after_step":
                densify(iteration, xyz_lr)
            elif iteration > opt.densify_until_iter and iteration % 1000 == 0:
                o = gaussians.get_opacity[:, 0]
                log({"it": iteration, **opacity_stats(o), "loss": ema_loss, "phase": "post"})
                tracker.rotate(o.shape[0])

            if iteration % 10 == 0:
                progress.set_postfix({"Loss": f"{ema_loss:.5f}", "N": f"{gaussians.get_xyz.shape[0]}"})
                progress.update(10)
            if iteration % 500 == 0:    # 2D-DBS-plane-ramp: wall-clock progress (no effect on training)
                with open(os.path.join(dataset.model_path, "train_progress.jsonl"), "a") as pf:
                    pf.write(json.dumps({"it": iteration, "sec": round(time.time() - t0, 1), "N": gaussians.get_xyz.shape[0]}) + "\n")
            if iteration in args.test_iterations:
                p = test_psnr(scene, gaussians, pipe, bg)
                print(f"\n[ITER {iteration}] test PSNR {p}")
                log({"it": iteration, "test_psnr": p})
            if iteration in args.save_iterations:
                scene.save(iteration)

    progress.close()
    summary = {"train_seconds": time.time() - t0, "N_final": gaussians.get_xyz.shape[0], "near": args.near,
               "sfm_born": sfm.total if sfm is not None else 0, "hybrid_depth": bool(pipe.hybrid_depth)}
    with open(os.path.join(dataset.model_path, "train_summary.json"), "w") as f:
        json.dump(summary, f)
    print("done", summary)


if __name__ == "__main__":
    parser = ArgumentParser(description="2D-DBS trainer")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_iterations", nargs="*", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="*", type=int, default=[])
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations = sorted(set(args.save_iterations + [args.iterations]))
    safe_state(args.quiet)
    torch.manual_seed(args.seed)
    import random, numpy as np
    random.seed(args.seed); np.random.seed(args.seed)
    training(lp.extract(args), op.extract(args), pp.extract(args), args)
