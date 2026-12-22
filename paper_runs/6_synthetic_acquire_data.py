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

"""Forward modelling of the 0.5 m synthetic survey of CG2026 Section 6 (shipped, NOT run by the notebook).

This program generated the common-offset traces in data/ of the Zenodo dataset that 6_synthetic_rtm migrates
(2026-10 acquisition: GeoHawk 0abe292, curnagl array job 65224459). A full run is expensive:
115 x 115 = 13,225 forward simulations of a 676 x 676 x 260-cell model, about 60 s per shot on one
GPU, several GPU-days in all. Re-running it with a later library version gives traces that may differ
slightly from the shipped ones (later changes to the CPML damping profile and to the station
coordinates); the paper's images are made from the shipped traces.

Survey: sources on a 0.5 m lattice (cells 50..620 step 5, z = 3 m, i.e. 2 m above the ground
surface), one receiver per shot at a fixed +0.5 m offset in x, treated as zero-offset for migration;
100 MHz Blackman-Harris wavelet; 380 ns record; order 4, fp32, 20-cell CFS-CPML on every face.
Row n of a trace holds the field at time step n.

  <out>/shot_<idx>.npz    trace, src, rec, idx (idx = iy * 115 + ix), dx, dt, nt, f0

Usage:    python 6_synthetic_acquire_data.py --max 2                 # two shots, to compare with the shipped ones
          python 6_synthetic_acquire_data.py --start 0 --count 500   # one task of a cluster array
"""
import os
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_ARCH", "nvc")

import argparse
import pathlib
import time

import numpy as np
from scipy.constants import epsilon_0, mu_0, c as C0

from GeoHawk.containers import Grid, PMLParams, Acquisition_MultiComponent_physical_space as Acq
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

DATA = pathlib.Path(os.environ.get("CG2026_DATA_DIR", "cavity_gpr_data"))
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--max", type=int, default=0, help="run only the first N shots")
parser.add_argument("--start", type=int, default=0, help="index of the first shot to run")
parser.add_argument("--count", type=int, default=0, help="how many shots from --start (0 = to the end)")
parser.add_argument("--model", default=str(DATA / "model" / "eps_r.npz"))
parser.add_argument("--out", default="shots_reacquired", help="output folder for shot files")
args = parser.parse_args()

DX, ORDER, F0, W_PML = 0.1, 4, 100e6, 20
DT = 0.5 * DX / (C0 * np.sqrt(3.0))
ZR = 30                                        # acquisition plane z cell (3 m)
OFFSET_CELLS = 5                               # fixed offset +0.5 m in x
SX = np.arange(50, 621, 5)                     # 115 source cells per axis
NSX = len(SX)

eps_r = np.load(args.model)["eps_r"].astype(np.float32)
shape = eps_r.shape
NT = int(380e-9 / DT)
grid = Grid(shape=shape, spacing=(DX,) * 3, nt=NT, dt=DT)
materials = MaterialGrid((eps_r * epsilon_0).astype(np.float32), np.full(shape, mu_0, np.float32),
                         np.zeros(shape, np.float32), spacing=(DX,) * 3)
pml = PMLParams(width=W_PML, R_0=1e-5, power=2.5, kappa_max=7.0, kappa_power=2.5, a_max=1e9, n=1.0,
                faces=("x-", "x+", "y-", "y+", "z-", "z+"))
solver = MaxwellDevito(grid, materials, pde_type="cpml_type3", space_order=ORDER,
                       boundary_condition=[pml], dtype="float32")
wav = np.asarray(create_blackman_harris_pulse(F0, DT, NT))[:, None].astype(np.float32)

out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
shots = [(ix, iy) for iy in range(NSX) for ix in range(NSX)]   # idx = iy * NSX + ix
if args.count:
    shots = shots[args.start:args.start + args.count]
elif args.start:
    shots = shots[args.start:]
elif args.max:
    shots = shots[:args.max]

t0 = time.time()
for k, (ix, iy) in enumerate(shots):
    idx = iy * NSX + ix
    fid = out / f"shot_{idx:05d}.npz"          # 5-digit padding (13224 needs 5)
    if fid.exists():
        continue
    sx, sy = int(SX[ix]), int(SX[iy])
    src = Acq(locations=[[sx * DX, sy * DX, ZR * DX]], waveforms={"Ey": wav}, dt=DT)
    rec = Acq(locations=[[(sx + OFFSET_CELLS) * DX, sy * DX, ZR * DX]],
              waveforms={"Ey": np.zeros((NT, 1), np.float32)}, dt=DT)
    trace = np.asarray(solver.fwd(sparse_injections=[src], sparse_extractions=[rec])
                       .sparse_extractions[0].waveforms["Ey"], np.float32)[:, 0]
    np.savez(fid, trace=trace, src=np.array([sx * DX, sy * DX, ZR * DX]),
             rec=np.array([(sx + OFFSET_CELLS) * DX, sy * DX, ZR * DX]), idx=idx, dx=DX, dt=DT, nt=NT, f0=F0)
    print(f"shot {idx:05d} ({k + 1}/{len(shots)}) |max| = {np.abs(trace).max():.3e}  "
          f"[{(time.time() - t0) / (k + 1):.0f} s/shot]", flush=True)
