#!/bin/bash
# 2D-DBS on garden / market / discussion_room: train -> render test views -> image metrics (all views; inside / outside the masks)
# [-> TSDF mesh with MESH=1].
#   mode mask  : 2D-DBS with the masks and masked losses (2dbeta_mcmc final recipe: plane normal 0.01 + plane depth 0.1 from 7000 over
#                2000, rendered normal detached inside the masks, masked distortion 0.01)
#   mode plain : the same 2D-DBS without masks (baseline)
# Protocols (KMT run.sh): Mirror-NeRF rooms at half resolution (-r 2), Mip-NeRF 360 garden at -r 4 (1297 x 840 from 5187 x 3361);
# every 8th image is a test view. Masks / planes are those of 2dbeta_mcmc's runs.
# usage: bash scripts/run.sh [mask|plain] [seed]   (SCENES="market", OUT=<dir>, ENV=<conda env dir>, CUDA_VISIBLE_DEVICES=<gpu>,
#        RES="-r 2" / CAP=<N> to override a scene's resolution / kernel cap, MESH=1 for meshes, EXTRA="<more train.py options>")
# The CUDA extensions must be built first: bash scripts/build_ext.sh
ENV=${ENV:-/home/ipsl/yeeun/2dbeta_mcmc/.conda/envs/2dbeta}
source /home/ipsl/anaconda3/etc/profile.d/conda.sh && conda activate $ENV || exit 1
MODE=${1:-mask}; SEED=${2:-0}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ls $ROOT/submodules/diff-surfel-rasterization/dbs_surfel_rasterization/_C*.so > /dev/null 2>&1 \
  || { echo "CUDA extensions not built: bash scripts/build_ext.sh"; exit 1; }
# Less fragmentation at the kernel cap; torch 2.0 (env 2dbeta) rejects the option, so only from torch 2.1
python -c "import sys, torch; sys.exit(tuple(map(int, torch.__version__.split('.')[:2])) < (2, 1))" \
  && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=${DATA:-/mnt/data/2/yeeun/2dbeta_mcmc/dataset}
OUT=${OUT:-$ROOT/output}   # output -> /mnt/data/2/yeeun/2dbeta_yt (symlink; the system disk is nearly full)
case $MODE in mask|plain) ;; *) echo "unknown mode $MODE"; exit 1 ;; esac
mkdir -p $OUT/logs

run() {   # scene
  local S=$1 R C MD PL EV="" ME=""
  case $S in
    garden)          R="-r 4"; C=2175270; MD=masks_reflection; PL=reflection_plane_estimate/plane.json
                     EV="--min_cov 0.002"; ME="--depth_range radius" ;;   # the reflection masks cover 0.3-1.6 % of a view
    market)          R="-r 2"; C=2000000; MD=masks_binary;     PL=market_plane_estimate_pp/plane.json ;;
    discussion_room) R="-r 2"; C=2000000; MD=masks_binary;     PL=mirror_plane_estimate/plane.json ;;
    *) echo "unknown scene $S"; return ;;
  esac
  R=${RES:-$R}; C=${CAP:-$C}
  local M=$OUT/${MODE}_${S}_s$SEED L=$OUT/logs/${MODE}_${S}_s$SEED.log
  local MASK=""
  [ $MODE = mask ] && MASK="--plane_mask_dir $MD --plane_fixed_normal_path $D/$S/$PL \
    --lambda_plane_prior 0.01 --lambda_plane_depth 0.1 --plane_prior_start 7000 --plane_prior_ramp 2000 \
    --stop_grad_mask_consistency --mask_distort --lambda_mask_distort 0.01"
  [ -f $M/metrics.json ] && [ -z "$MESH" -o -f $M/mesh/mesh_info.json ] && return
  cd $ROOT
  [ -f $M/train_summary.json ] || python train.py -s $D/$S $R -m $M --eval --cap_max $C --seed $SEED --data_device cpu --quiet \
    $MASK $EXTRA > $L 2>&1
  [ -f $M/train_summary.json ] || { echo "training failed: $L"; return; }
  [ -f $M/metrics.json ] || { python render.py -m $M >> $L 2>&1 && python metrics.py -m $M --mask $MD $EV >> $L 2>&1; }
  [ -n "$MESH" ] && python extract_mesh.py -m $M $ME >> $L 2>&1
  echo "$S: $(python -c "import json; r = json.load(open('$M/metrics.json')); print({k: round(v, 4) for k, v in r.items() if k in ('psnr', 'ssim', 'lpips_vgg')}, r.get('mirror'))")"
}
date
for s in ${SCENES:-garden market discussion_room}; do run $s; done
echo "2D-DBS $MODE s$SEED done $(date)"
