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
# 2D-DBS surfel rasterizer (Beta / Gaussian kernel). The near cut is a compile-time constant: NEAR_PLANE=<metres> in the
# environment (default 0.01; the 2DGS value is 0.2). The built module reports it as _C.near_plane().
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
NEAR = "-DNEAR_PLANE={}f".format(float(os.environ.get("NEAR_PLANE", "0.01")))

setup(
    name="dbs_surfel_rasterization",
    packages=['dbs_surfel_rasterization'],
    version='0.0.1',
    ext_modules=[
        CUDAExtension(
            name="dbs_surfel_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            extra_compile_args={"nvcc": ["-I" + os.path.join(ROOT, "third_party/glm/"), NEAR], "cxx": [NEAR]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
