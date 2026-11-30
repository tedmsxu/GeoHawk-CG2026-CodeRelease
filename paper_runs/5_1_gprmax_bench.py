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

"""Sect. 5.1 gprMax 4.0.0 GPU benchmark of the roofline workload (512^3 interior + gprMax's 10-cell PML inside the
domain = 532^3 cells, dx = 0.05 m, 30 ns window = 313 steps, order 2), on the first visible GPU.

--medium random --levels M: every cell an independent uniform pick of M permittivity levels in 3..12 (seed 20261021),
read through #geometry_objects_read with one #material per level (interface averaging off). The paper uses M = 1600
in fp32 and M = 800 in fp64, the most gprMax's 64-KB constant-memory coefficient tables hold. Run it under
`nsys profile --stats=true -t cuda`: the update_electric / update_magnetic kernel times give the roofline points.

Ported from the CG2026 material-cost bench (bench_gprmax_material.py 8638bfa9 + material_model.py 3f532a7b);
the material model is inlined below unchanged.
"""

import pathlib, re, numpy as np
import importlib.metadata, argparse
import gprMax
__version__ = importlib.metadata.version("gprMax")
# a silently imported v3 (source tree on PYTHONPATH) would be recorded as v4
assert __version__.startswith("4."), (__version__, gprMax.__file__)
ap = argparse.ArgumentParser()
ap.add_argument("--precision", choices=("single", "double"), default="single")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--outdir", default=None)
ap.add_argument("--medium", choices=("vacuum", "smooth", "random"), default="vacuum")
ap.add_argument("--levels", type=int, default=1)
args = ap.parse_args()
print("gprMax version:", __version__, gprMax.__file__, "precision:", args.precision, flush=True)

DX, NTOT = 0.05, args.n + 20
EXTENT = NTOT * DX; CENTRE = EXTENT / 2.0
F0, TIME_WINDOW = 100e6, 30e-9
HERE = pathlib.Path(__file__).parent
# v4 inputs/outputs beside, not over, the v3.1.6 ones in out/
OUT = pathlib.Path(args.outdir) if args.outdir else HERE / "out_v4"; OUT.mkdir(parents=True, exist_ok=True)

def blackman_harris(f0, dt, n):
    t = np.arange(n) * dt
    a = np.array([0.35322222, -0.488, 0.145, -0.010222222])
    period = 1.14 / f0
    k = np.arange(4).reshape(4, 1)
    w = np.sum(a.reshape(4, 1) * np.cos(2 * k * np.pi * t.reshape(1, -1) / period), axis=0)
    w[t >= period] = 0.0
    p = np.diff(w, append=0.0)
    return p / np.max(np.abs(p))

exc = OUT / "bh_excitation.txt"
dtf = 20e-12
n = int(np.ceil((TIME_WINDOW + 1e-9) / dtf)) + 2
np.savetxt(exc, np.column_stack([np.arange(n) * dtf, blackman_harris(F0, dtf, n)]),
           header="time w_bh", comments="", fmt="%.9e")

# ---- material model (CG2026 material_model.py 3f532a7b, unchanged) ----
def levels(m):
    return np.array([1.0]) if m == 1 else np.linspace(3.0, 12.0, m)


def index_field(ntot, m, kind, seed=20261021):
    if kind == "vacuum" or m == 1:
        return np.zeros((ntot,) * 3, np.int32)
    rng = np.random.default_rng(seed)
    if kind == "random":
        return rng.integers(0, m, size=(ntot,) * 3, dtype=np.int32)
    if kind == "smooth":
        k = np.fft.fftfreq(ntot).astype(np.float32)
        kr = np.fft.rfftfreq(ntot).astype(np.float32)
        ell = 8.0                                   # correlation length in cells
        g = (np.exp(-0.5 * (2 * np.pi * ell * k[:, None, None]) ** 2)
             * np.exp(-0.5 * (2 * np.pi * ell * k[None, :, None]) ** 2)
             * np.exp(-0.5 * (2 * np.pi * ell * kr[None, None, :]) ** 2)).astype(np.float32)
        w = np.fft.rfftn(rng.standard_normal((ntot,) * 3, dtype=np.float32))
        f = np.fft.irfftn(w * g, s=(ntot,) * 3).astype(np.float32)
        del w, g
        # equal-probability bins, so every level is used
        sub = f[::4, ::4, ::4].ravel()
        if m <= 4096:
            q = np.quantile(sub, np.linspace(0, 1, m + 1)[1:-1])
        else:   # np.quantile with ~1e6 cut points partitions once per cut (~50 min); rank cuts are O(n log n)
            sub = np.sort(sub)
            q = sub[(np.arange(1, m, dtype=np.int64) * sub.size) // m]
        return np.searchsorted(q, f).astype(np.int32)
    raise ValueError(kind)


GEOM = ""
if args.medium != "vacuum":
    import sys, subprocess, h5py
    idx = index_field(NTOT, args.levels, args.medium)
    lv = levels(args.levels)
    print(f"medium {args.medium} levels={args.levels} distinct={len(np.unique(idx))}", flush=True)
    geo = OUT / "geo.h5"
    with h5py.File(geo, "w") as f:
        f.attrs["dx_dy_dz"] = (DX, DX, DX)
        f.create_dataset("data", data=idx.astype(np.int16 if args.levels < 32000 else np.int32))
    del idx
    (OUT / "materials.txt").write_text("".join(f"#material: {e:.6f} 0 1 0 m{i}\n" for i, e in enumerate(lv)))
    cv = subprocess.run([sys.executable, "-m", "gprMax.toolboxes.MaterialDatabase", "convert-geometry",
                         str(geo), str(OUT / "materials.txt")], capture_output=True, text=True, check=True)
    print(cv.stdout, flush=True)
    db = re.search(r"Use database name: (\S+)", cv.stdout).group(1)
    GEOM = f"#geometry_objects_read: 0 0 0 {OUT / 'geo_converted.h5'} {db}\n"
# per-precision name so fp32 and fp64 outputs do not overwrite each other
inp = OUT / f"bench_gpu_{args.precision}.in"
inp.write_text(
    f"#title: gpu bench (order 2)\n#domain: {EXTENT} {EXTENT} {EXTENT}\n"
    f"#dx_dy_dz: {DX} {DX} {DX}\n#time_window: {TIME_WINDOW}\n"
    f"#excitation_file: {exc}\n"
    f"#hertzian_dipole: z {CENTRE} {CENTRE} {CENTRE} w_bh\n"
    f"#rx: {CENTRE + 1.0} {CENTRE} {CENTRE}\n" + GEOM)
for rep in range(args.reps):
    print(f"=== gprMax GPU rep {rep} ({args.precision}) ===", flush=True)
    gprMax.run(inputfile=str(inp), n=1, gpu=[0], gpu_precision=args.precision)
