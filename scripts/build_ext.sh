#!/bin/bash
# Build the CUDA extensions in place under submodules/ (see cuda_ext.py), then run scripts/check_ext.py.
# Nothing is installed into the Python environment. Rebuild after changing a .cu file or the environment's torch.
# The rasterizer's near cut is fixed at build time: NEAR_PLANE=0.2 bash scripts/build_ext.sh for the 2DGS value (default 0.01).
# The builds target the GPUs of this machine; TORCH_CUDA_ARCH_LIST (e.g. "8.6;8.9") builds for others.
# usage: bash scripts/build_ext.sh            (from anywhere; ENV=<conda env dir> to use another environment)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV=${ENV:-/home/ipsl/yeeun/2dbeta_mcmc/.conda/envs/2dbeta}
PY=$ENV/bin/python
CU=$($PY -c "import torch; assert torch.cuda.is_available(), 'torch sees no CUDA device'; print(torch.version.cuda)")
if [ -z "$CUDA_HOME" ]; then
  for c in /usr/local/cuda-$CU /usr/local/cuda; do [ -x $c/bin/nvcc ] && { export CUDA_HOME=$c; break; }; done
fi
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "nvcc not found: set CUDA_HOME to a CUDA $CU toolkit"; exit 1; }
NV=$("$CUDA_HOME/bin/nvcc" --version | grep -oP 'release \K[0-9]+\.[0-9]+')
echo "python $PY, torch $($PY -c 'import torch; print(torch.__version__)') (CUDA $CU), nvcc $NV ($CUDA_HOME), NEAR_PLANE ${NEAR_PLANE:-0.01}"
[ "${NV%%.*}" = "${CU%%.*}" ] || { echo "nvcc $NV and torch CUDA $CU differ in the major version"; exit 1; }
export PATH=$CUDA_HOME/bin:$PATH
rm -rf "$ROOT/submodules/diff-surfel-rasterization/build"   # the near cut is a macro: never reuse objects of another value
for p in diff-surfel-rasterization simple-knn; do
  echo "== $p"
  (cd "$ROOT/submodules/$p" && $PY setup.py build_ext --inplace)
done
$PY "$ROOT/scripts/check_ext.py"
