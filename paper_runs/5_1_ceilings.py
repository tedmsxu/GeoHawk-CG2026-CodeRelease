# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of GeoHawk.
#
# GeoHawk is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# GeoHawk is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU Affero General Public License for
# more details.  You should have received a copy of the GNU Affero General
# Public License along with GeoHawk.  If not, see
# <https://www.gnu.org/licenses/>.
#
# Copyright (C) 2025-2026 Linan Xu

"""Sect. 5.1 hardware ceilings of one GPU (Table B.1), with CuPy.

Per precision (fp32, fp64), each timed as the best of 5 runs after a warm-up:
  triad          STREAM triad a = b + s*c in ONE fused kernel (2 reads + 1 write per element, 2 GiB arrays);
  gemm_default   CuPy x @ y, 8192^2 (cuBLAS default math mode; fp32 without TF32);
  gemm_pedantic  the same GEMM with cublasSetMathMode(CUBLAS_PEDANTIC_MATH);
  fma            a CUDA-core fused multiply-add throughput kernel (8 independent chains per thread).
Run it under `nsys profile --stats=true -t cuda`: the kernel names in the summary show which GEMM kernels ran on
Tensor Cores. The table reports, per precision, the larger of (i) the GEMM, only if all its kernels are CUDA-core
kernels, and (ii) the FMA kernel -- the field updates cannot use Tensor Cores.

    python 5_1_ceilings.py --tag a100 --out <dir>          ->  <dir>/ceilings_<tag>.json
"""
import argparse
import json
import time

import cupy as cp
from cupy_backends.cuda.libs import cublas

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--triad-mb", type=int, default=2048)
ap.add_argument("--n", type=int, default=8192)
args = ap.parse_args()
dev = cp.cuda.Device()
props = cp.cuda.runtime.getDeviceProperties(dev.id)
res = {"gpu": props["name"].decode(), "sm_count": props["multiProcessorCount"],
       "memory_GB": cp.cuda.runtime.memGetInfo()[1] / 1e9}


def best(f, reps=5):
    f(); dev.synchronize()
    t = []
    for _ in range(reps):
        s = time.perf_counter(); f(); dev.synchronize(); t.append(time.perf_counter() - s)
    return min(t)


triad = cp.ElementwiseKernel("T b, T c, T s", "T a", "a = b + s*c", "triad")
FMA = r'''
extern "C" __global__ void fma_T(T* out, T a, T b, int iters) {
    T x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
    for (int i = 0; i < iters; ++i) {
        x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b);
        x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}'''
for dt, name, ctype in ((cp.float32, "fp32", "float"), (cp.float64, "fp64", "double")):
    nb = cp.dtype(dt).itemsize
    ne = args.triad_mb * 1024 * 1024 // nb
    b, c, a = cp.ones(ne, dt), cp.full(ne, 2.0, dt), cp.zeros(ne, dt)
    s = dt(3.0)                                   # a TYPED scalar: a literal 3.0 would drag fp32 through fp64
    res[f"triad_GB_s_{name}"] = 3 * ne * nb / best(lambda: triad(b, c, s, a)) / 1e9
    del a, b, c
    n = args.n
    x = cp.random.default_rng(0).random((n, n), cp.float64).astype(dt)
    y = cp.random.default_rng(1).random((n, n), cp.float64).astype(dt)
    h = cp.cuda.device.get_cublas_handle()
    cublas.setMathMode(h, 0)                      # CUBLAS_DEFAULT_MATH
    res[f"gemm_default_GFlops_s_{name}"] = 2 * n ** 3 / best(lambda: x @ y) / 1e9
    cublas.setMathMode(h, 2)                      # CUBLAS_PEDANTIC_MATH
    res[f"gemm_pedantic_GFlops_s_{name}"] = 2 * n ** 3 / best(lambda: x @ y) / 1e9
    cublas.setMathMode(h, 0)
    del x, y
    cp.get_default_memory_pool().free_all_blocks()
    k = cp.RawKernel(FMA.replace("fma_T", f"fma_{name}").replace("T", ctype), f"fma_{name}")
    blocks, threads, iters = props["multiProcessorCount"] * 32, 256, 4096
    out = cp.empty(blocks * threads, dt)
    t = best(lambda: k((blocks,), (threads,), (out, dt(0.999999), dt(1e-7), cp.int32(iters))))
    res[f"fma_GFlops_s_{name}"] = 2 * 8 * iters * blocks * threads / t / 1e9
    print(name, {kk: round(v) for kk, v in res.items() if kk.endswith(name)}, flush=True)
with open(f"{args.out}/ceilings_{args.tag}.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
