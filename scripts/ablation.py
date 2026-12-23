#
# SfM-birth / mask-prior ablation on garden, discussion_room and market (2D Beta kernel, --eval, seed 0, KMT defaults otherwise):
#   nosfm : SfM birth off, no mask prior, mutation after the optimizer step
#   sfm   : the same with SfM birth (sfm_birth_fraction 0.1, evidence every 10 iterations)
#   <best>_prior : per scene, the better of nosfm / sfm + plane normal 0.01 and plane depth 0.1 (from 7000 over 2000 iterations);
#                  the normal consistency stays on inside the masks and there is no masked distortion
# Better (fixed before the runs): test PSNR higher by >= 0.05 dB; a smaller gap is single-seed noise, then the shorter training
# time wins. The choice and its reason go to <out>/decision_<scene>.json.
# Each job: train.py -> render.py (test views) -> metrics.py (PSNR / SSIM / LPIPS, PSNR inside / outside the masks) ->
# scripts/export_views.py (the test view with the largest mask). One job per GPU; nosfm / sfm of a scene start together so that
# their training times compare; a finished stage is skipped on restart. Events: <out>/status.jsonl, logs: <out>/logs/<run>.log.
# --runs <scene>_<variant> ... launches just those runs, one per GPU, without the nosfm / sfm decision (lounge: sfm, sfm_prior).
#   sfm_prior_early: the plane terms from 1000 (over 2000); sfm_prior_early_novirt: also --drop_virtual_points.
# usage: python scripts/ablation.py [--gpus 0 1 2 3] [--out output/ablation] [--runs lounge_sfm lounge_sfm_prior] [--smoke]
#
import os, sys, json, time, shlex, argparse, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = "/mnt/data/2/yeeun/2dbeta_mcmc/dataset"
SCENES = {   # resolution, kernel cap, masks, plane JSON, minimum mask coverage of a view for the inside / outside PSNR
    "market":          dict(res=2, cap=4447719, mask="masks_binary",     plane="market_plane_estimate_pp/plane.json", min_cov=0.02),
    "discussion_room": dict(res=2, cap=3097343, mask="masks_binary",     plane="mirror_plane_estimate/plane.json",    min_cov=0.02),
    "garden":          dict(res=4, cap=2175270, mask="masks_reflection", plane="reflection_plane_estimate/plane.json", min_cov=0.002),
    "lounge":          dict(res=2, cap=1502017, mask="masks_binary",     plane="mirror_plane_estimate/plane.json",    min_cov=0.02),
}
STUDY = ("market", "discussion_room", "garden")     # the scenes of the nosfm / sfm / <best>_prior queue (lounge: --runs, KMT p2 cap)
PSNR_GAP = 0.05


def train_args(scene, variant, smoke):
    c = SCENES[scene]
    a = ["-s", f"{DATA}/{scene}", "-r", str(8 if smoke else c["res"]), "--eval", "--cap_max", str(200_000 if smoke else c["cap"]),
         "--data_device", "cpu", "--seed", "0", "--kernel", "beta", "--mcmc_order", "after_step",
         "--sfm_birth_fraction", "0.1" if variant.startswith("sfm") else "0"]
    if "_prior" in variant:     # _prior_early: the plane terms from 1000; _novirt: --drop_virtual_points
        a += ["--plane_mask_dir", c["mask"], "--plane_fixed_normal_path", f"{DATA}/{scene}/{c['plane']}",
              "--lambda_plane_prior", "0.01", "--lambda_plane_depth", "0.1",
              "--plane_prior_start", "150" if smoke else ("1000" if "_early" in variant else "7000"),
              "--plane_prior_ramp", "100" if smoke else "2000"]
        if variant.endswith("_novirt"):
            a += ["--drop_virtual_points"]
    if smoke:
        a += ["--iterations", "400", "--densify_from_iter", "100", "--normal_from", "150"]
    return a


def job_script(scene, variant, out, smoke):
    c, run = SCENES[scene], f"{scene}_{variant}"
    m, log = os.path.join(out, run), os.path.join(out, "logs", run + ".log")
    q = lambda xs: " ".join(shlex.quote(x) for x in xs)
    py = shlex.quote(sys.executable)          # the driver's interpreter (env 2dbeta) for every stage
    return "\n".join([
        "set -e", f"cd {shlex.quote(ROOT)}",
        f"[ -f {m}/train_summary.json ] || {py} train.py -m {m} {q(train_args(scene, variant, smoke))} > {log} 2>&1",
        f"[ -f {m}/metrics.json ] || {{ {py} render.py -m {m} && {py} metrics.py -m {m} --mask {c['mask']} --min_cov {c['min_cov']}; }} >> {log} 2>&1",
        f"[ -f {m}/views/views.json ] || {py} scripts/export_views.py -m {m} --mask {c['mask']} >> {log} 2>&1",
    ])


def decide(scene, out):
    """nosfm vs sfm of a scene by the rule above; writes decision_<scene>.json and returns the winner."""
    r = {}
    for v in ("nosfm", "sfm"):
        m = os.path.join(out, f"{scene}_{v}")
        r[v] = {"psnr": json.load(open(os.path.join(m, "metrics.json")))["psnr"],
                "train_seconds": json.load(open(os.path.join(m, "train_summary.json")))["train_seconds"]}
    gap = r["sfm"]["psnr"] - r["nosfm"]["psnr"]
    if abs(gap) >= PSNR_GAP:
        win = "sfm" if gap > 0 else "nosfm"
        why = f"test PSNR {'+' if gap > 0 else '-'}{abs(gap):.3f} dB for sfm (>= {PSNR_GAP} dB)"
    else:
        win = "sfm" if r["sfm"]["train_seconds"] < r["nosfm"]["train_seconds"] else "nosfm"
        why = (f"PSNR gap {gap:+.3f} dB < {PSNR_GAP} dB (single-seed noise): shorter training time "
               f"({r['nosfm']['train_seconds']:.0f} s nosfm, {r['sfm']['train_seconds']:.0f} s sfm)")
    json.dump({"scene": scene, "winner": win, "reason": why, "psnr_gap_sfm_minus_nosfm": gap, **r},
              open(os.path.join(out, f"decision_{scene}.json"), "w"), indent=1)
    return win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"])
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "ablation"))
    ap.add_argument("--smoke", action="store_true")      # 400 iterations at -r 8, cap 200k: checks the whole pipeline
    ap.add_argument("--runs", nargs="+", default=[])     # <scene>_<variant> runs launched as given, e.g. lounge_sfm lounge_sfm_prior
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    status = open(os.path.join(out, "status.jsonl"), "a")
    event = lambda **kw: (status.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}) + "\n"), status.flush())

    # Queue order: nosfm / sfm pairs by scene size (longest first), then each scene's prior run once its pair is done.
    queue = [(s, v) for s in STUDY for v in ("nosfm", "sfm")]
    priors = list(STUDY)
    if a.runs:
        queue, priors = [next((s, r[len(s) + 1:]) for s in SCENES if r.startswith(s + "_")) for r in a.runs], []
    done, failed, running = set(), set(), {}
    event(msg="start", gpus=a.gpus, smoke=a.smoke, runs=a.runs)
    while queue or priors or running:
        for gpu, (key, p, t0) in list(running.items()):
            if p.poll() is not None:
                (done if p.returncode == 0 else failed).add(key)
                event(msg="end", run=f"{key[0]}_{key[1]}", gpu=gpu, rc=p.returncode, minutes=round((time.time() - t0) / 60, 1))
                del running[gpu]
        for s in list(priors):    # a prior run needs both runs of its scene
            if (s, "nosfm") in failed or (s, "sfm") in failed:
                priors.remove(s); event(msg="skip", run=f"{s}_prior", why="nosfm or sfm failed")
            elif (s, "nosfm") in done and (s, "sfm") in done:
                priors.remove(s); queue.append((s, decide(s, out) + "_prior"))
        def launch(key, gpu):
            queue.remove(key)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
            p = subprocess.Popen(["bash", "-c", job_script(key[0], key[1], out, a.smoke)], env=env)
            running[gpu] = (key, p, time.time())
            event(msg="launch", run=f"{key[0]}_{key[1]}", gpu=gpu)

        free = [g for g in a.gpus if g not in running]
        while free and queue:
            head = queue[0]
            pair = [k for k in queue if k[0] == head[0] and k[1] in ("nosfm", "sfm")] if head[1] in ("nosfm", "sfm") else [head]
            if len(pair) <= len(free):      # a nosfm / sfm pair starts together
                for k in pair:
                    launch(k, free.pop(0))
                continue
            prior = next((k for k in queue if k[1].endswith("_prior")), None)
            if prior is None:
                break                       # wait for a second free GPU
            launch(prior, free.pop(0))
        time.sleep(5 if a.smoke else 30)
    event(msg="finish", done=sorted("_".join(k) for k in done), failed=sorted("_".join(k) for k in failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
