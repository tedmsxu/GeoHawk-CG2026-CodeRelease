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

"""Sect. 5.1 GeoHawk benchmark: one forward run of the 512^3 roofline workload, timed by Devito.

Workload: 512^3 interior + 10-cell CPML on every face (532^3 cells), 600 steps, dx = 0.05 m, dt = 40 ps,
one 100 MHz Blackman-Harris source at the centre (dense Gaussian footprint), production solver
pde_type='cpml'. Medium 'random': relative permittivity drawn independently in each cell from U(3, 12)
(seed 20261024); 'vacuum' for a control. Devito's performance log (DEVITO_LOGGING=PERF,
DEVITO_PROFILING=advanced) gives the operator time and the per-section times, GFlops/s and GPts/s that
the roofline reads.

    python 5_1_solver.py --order 2 --dtype float32 --medium random --tag a100 --out-dir <dir>

Writes <out-dir>/<tag>_<medium>_o<order>_<dtype>.json.
"""
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ["DEVITO_LOGGING"] = "PERF"
os.environ["DEVITO_PROFILING"] = "advanced"

import argparse
import hashlib
import json
import logging
import pathlib
import re
import socket
import subprocess

import numpy as np
from scipy.constants import epsilon_0, mu_0

from GeoHawk.containers import Grid, PMLParams, Footprint, Acquisition_MultiComponent_physical_space
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

DX, DT, F0 = 0.05, 4.0e-11, 100e6

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--nt", type=int, default=600)
ap.add_argument("--order", type=int, default=2)
ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
ap.add_argument("--medium", choices=("vacuum", "random"), default="random")
ap.add_argument("--seed", type=int, default=20261024)
ap.add_argument("--pml-width", type=int, default=10)
ap.add_argument("--tag", required=True)
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()

perf_lines = []


class _Capture(logging.Handler):
    def emit(self, record):
        perf_lines.append(record.getMessage())


logging.getLogger("Devito").addHandler(_Capture())

shape = (args.n,) * 3
grid = Grid(shape=shape, spacing=(DX,) * 3, nt=args.nt, dt=DT)
if args.medium == "random":
    eps_r = np.random.default_rng(args.seed).uniform(3.0, 12.0, size=shape)
    medium = {"medium": "random", "seed": args.seed, "eps_r_min": float(eps_r.min()), "eps_r_max": float(eps_r.max()),
              "eps_r_sample_md5": hashlib.md5(np.ascontiguousarray(eps_r[::7, ::7, ::7]).tobytes()).hexdigest()}
    eps = eps_r * epsilon_0
    del eps_r
else:
    eps = np.full(shape, epsilon_0)
    medium = {"medium": "vacuum"}
materials = MaterialGrid(epsilon=eps, mu=np.full(shape, mu_0), sigma=np.zeros(shape), spacing=(DX,) * 3)
wav = create_blackman_harris_pulse(F0, DT, args.nt)
loc = [(s // 2) * DX for s in shape]
src = Acquisition_MultiComponent_physical_space(
    locations=[loc], waveforms={"Ez": np.asarray(wav)[:, None]}, dt=DT,
    footprint=Footprint("gaussian", 3 * DX, method="dense"))
pml = PMLParams(width=args.pml_width, R_0=1e-4, power=2.5, kappa_max=7.0, kappa_power=2.5, a_max=1e9, n=1.0,
                faces=("x-", "x+", "y-", "y+", "z-", "z+"))
solver = MaxwellDevito(grid, materials, pde_type="cpml", space_order=args.order,
                       boundary_condition=[pml], dtype=args.dtype)
res = solver.fwd(sparse_injections=[src])

op_times = [float(m.group(1)) for line in perf_lines
            for m in [re.search(r"Operator `\w+` ran in ([\d.]+) s", line)] if m]
op_time = max(op_times) if op_times else None
sections = [line.strip() for line in perf_lines if line.strip().startswith("* section")]
padded = [s + 2 * args.pml_width for s in shape]
cells = int(np.prod(padded))


def _cmd(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


import devito
record = {"args": vars(args), "medium": medium, "padded_shape": padded, "cells_padded": cells,
          "op_time_s": op_time, "devito_sections": sections,
          "own_Gpts_s": cells * args.nt / op_time / 1e9 if op_time else None,
          "host": socket.gethostname(),
          "gpu": _cmd("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
          "devito_version": devito.__version__,
          "env": {k: v for k, v in os.environ.items() if k.startswith(("DEVITO_", "OMP_", "SLURM_JOB", "CUDA_VISIBLE"))}}
out = pathlib.Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
name = f"{args.tag}_{args.medium}_o{args.order}_{args.dtype}.json"
(out / name).write_text(json.dumps(record, indent=2))
print(f"[5_1_solver] {name}: op {op_time} s, {record['own_Gpts_s']} Gpts/s, {len(sections)} sections")
