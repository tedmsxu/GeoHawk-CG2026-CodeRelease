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

"""CG2026 Section 5.2, gprMax arm (copy of the legacy bench_gprmax_material.py; only the material-model import changed).

gprMax v4.0.0 GPU bench: same 320^3 scene, CUDA on the first visible device.

v4 port (2026-09-22): the v3.1.6 run used a DELL-local source tree (hard-coded
sys.path entry) on an RTX 3090 as device 1; v4 is the installed wheel, run on
whatever device SLURM exposes (device 0). v4 selects the GPU precision at run
time, so --precision single|double is added (v3.1.6 fixed fp32 at build time).
Usage: python bench_gprmax_gpu.py [--precision single|double] [--reps N]

SIZE-SWEEP COPY (2026-10-19, CG2026 model-size sweep): the only changes are --n (interior cells per
axis; total = n + 2*10 with gprMax's default 10-cell PML inside the domain; n=300 -> 320^3)
and --outdir (per-run directory). Scene, dx, time window, source, receiver are unchanged.

MATERIAL-COST COPY (2026-10-21): --medium vacuum|smooth|random and --levels M. For smooth/random the
whole (n+20)^3 domain is read from an HDF5 cell array (material_model.py, one #material per level,
converted with gprMax.toolboxes.MaterialDatabase, averaging 'n' = gprMax's default for this command)."""
import pathlib, re, numpy as np
import importlib.metadata, argparse
import gprMax
__version__ = importlib.metadata.version("gprMax")
# a silently imported v3 (source tree on PYTHONPATH) would be recorded as v4
assert __version__.startswith("4."), (__version__, gprMax.__file__)
ap = argparse.ArgumentParser()
ap.add_argument("--precision", choices=("single", "double"), default="single")
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--n", type=int, default=300)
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
GEOM = ""
if args.medium != "vacuum":
    import sys, subprocess, h5py
    import importlib.util
    _spec = importlib.util.spec_from_file_location("material_model", HERE / "5_2_material_model.py")
    material_model = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(material_model)
    idx = material_model.index_field(NTOT, args.levels, args.medium)
    lv = material_model.levels(args.levels)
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
