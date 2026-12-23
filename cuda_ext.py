#
# The CUDA extensions are part of this folder: submodules/ holds their sources, and scripts/build_ext.sh builds them in place
# (nothing is installed into the Python environment). Importing this module puts the in-place builds first on sys.path, so they
# win over any installed package of the same name (the shared env 2dbeta has its own simple_knn).
#   submodules/diff-surfel-rasterization -> dbs_surfel_rasterization (2D Beta / Gaussian surfels, near cut fixed at build time)
#   submodules/simple-knn                -> simple_knn               (initial surfel scales)
#
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submodules")
DIRS = ("diff-surfel-rasterization", "simple-knn")

for _d in DIRS:
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
