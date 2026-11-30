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

"""Section 6 -- one parameterised performance run of the Maxwell solver.

This is the single measurement primitive of the whole performance chapter:
every number in Sections 6.3-6.6 is produced by this script, called with
different (hardware level, precision, stencil order, CPML variant) arguments
by the sbatch scripts in sbatch/.  The model is ALWAYS the same physical
problem -- a homogeneous vacuum cube with one Hertzian dipole at the centre
and a 10-cell CPML on all six faces -- so that every configuration measures
the identical workload and the results compose into throughput tables,
roofline points, and speed-up curves without re-running anything.

The parallel backend is NOT chosen here.  The calling job sets the Devito
environment (DEVITO_ARCH / DEVITO_LANGUAGE / DEVITO_PLATFORM / OMP_NUM_THREADS
/ DEVITO_MPI) and this script simply records what it found, so the JSON is a
self-contained provenance record.

Timing: the library's SimulationResult.wall_time includes Devito code
generation and JIT compilation (a one-off cost of ~minutes that would poison
throughput numbers).  The headline metric is therefore the OPERATOR runtime
reported by Devito itself ("Operator `...` ran in X s", profiling=advanced),
captured in-process from the Devito logger together with the global
[OI, GFlops/s, GPts/s] summary and the per-section breakdown.  The script
also computes its own grid-points-per-second from the padded grid size and
the step count as an independent cross-check of Devito's GPts/s.

Output:   <out-dir>/<tag>_<pde>_o<order>_<dtype>.json
Usage:    python run_solver.py --n 512 --nt 600 --order 8 --dtype float32 \
              --pde cpml_type1 --tag a100_1gpu --out-dir out_curnagl
"""
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ["DEVITO_LOGGING"] = "PERF"
os.environ["DEVITO_PROFILING"] = "advanced"

import argparse
import json
import logging
import pathlib
import re
import socket
import subprocess

import numpy as np
from scipy.constants import epsilon_0, mu_0

from GeoHawk.containers import (Grid, PMLParams, Footprint,
                                   AcquisitionPhysicalSpace)
from GeoHawk.simulations.maxwell.forward import MaxwellDevito, MaterialGrid, get_mpi_rank
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

DX, DT, F0 = 0.05, 4.0e-11, 100e6            # Courant number 0.42: stable at all orders

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--n", type=int, default=512, help="interior cube size (cells)")
parser.add_argument("--shape", type=str, default=None,
                    help="non-cubic interior 'NX,NY,NZ' (overrides --n); used by"
                         " the weak-scaling jobs, which grow the domain with the"
                         " rank count to keep cells-per-GPU constant")
parser.add_argument("--nt", type=int, default=600, help="number of time steps")
parser.add_argument("--order", type=int, default=8, help="spatial FD order")
parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
parser.add_argument("--pde", choices=("cpml_type0", "cpml_type1", "cpml_type2", "cpml_type3", "cpml"),
                    default="cpml_type1")
parser.add_argument("--pml-width", type=int, default=10)
parser.add_argument("--tag", required=True, help="hardware-level tag, e.g. a100_1gpu")
parser.add_argument("--out-dir", default="out")
parser.add_argument("--point-source", action="store_true",
                    help="O125 control: inject at a single grid point (no footprint) instead of the pinned dense"
                         " Gaussian; isolates the footprint's normalisation from the MPI decomposition")
parser.add_argument("--fingerprint", action="store_true",
                    help="O125: record Ez at 13 receivers (centre, +-1 m and +-3 m on each axis) for a"
                         " bitwise comparison across MPI topologies; traces and their md5 go in the JSON"
                         " and in <tag>_<pde>_o<order>_<dtype>_traces.npy")
args = parser.parse_args()

# ---- capture Devito's own performance log lines ------------------------------
perf_lines = []


class _Capture(logging.Handler):
    def emit(self, record):
        perf_lines.append(record.getMessage())


logging.getLogger("Devito").addHandler(_Capture())

# ---- the fixed workload -------------------------------------------------------
if args.shape:
    shape = tuple(int(s) for s in args.shape.split(","))
else:
    shape = (args.n, args.n, args.n)
grid = Grid(shape=shape, spacing=(DX, DX, DX), nt=args.nt, dt=DT)
materials = MaterialGrid(epsilon=np.full(shape, epsilon_0),
                         mu=np.full(shape, mu_0),
                         sigma=np.zeros(shape), spacing=(DX, DX, DX))
wav = create_blackman_harris_pulse(F0, DT, args.nt)
loc = [(s // 2) * DX for s in shape]
src = AcquisitionPhysicalSpace(
    locations=[loc], waveforms={"Ez": np.asarray(wav)[:, None]}, dt=DT,
    footprint=(None if args.point_source else
               Footprint('gaussian', 3 * DX, method='dense')))   # O107: the paper's dense whole-grid Gaussian, pinned (bitwise vs pre-O107)
pml = PMLParams(width=args.pml_width, R_0=1e-4, power=2.5,
                kappa_max=7.0, kappa_power=2.5, a_max=1e9, n=1.0,
                faces=("x-", "x+", "y-", "y+", "z-", "z+"))

solver = MaxwellDevito(grid, materials, pde_type=args.pde,
                       space_order=args.order, pml=pml, dtype=args.dtype)
_ext = []
if args.fingerprint:
    _c = np.array(loc)
    _offs = [np.zeros(3)] + [s * d * np.eye(3)[a] for a in range(3) for d in (1.0, 3.0) for s in (-1, 1)]
    _rl = [list(_c + o) for o in _offs]
    _ext = [AcquisitionPhysicalSpace(locations=_rl, waveforms={"Ez": np.zeros((args.nt, len(_rl)))}, dt=DT)]
res = solver.fwd(sparse_injections=[src], sparse_extractions=_ext)

# ---- parse the captured operator timing --------------------------------------
# several operators may run (setup/injection helpers besides the main solve);
# the MAIN one is the longest -- taking the last match once picked up a 0.01 s
# helper on the CPU type0 path and fabricated a 1500 Gpts/s entry
op_times = [float(m.group(1)) for line in perf_lines
            for m in [re.search(r"Operator `\w+` ran in ([\d.]+) s", line)] if m]
op_time = max(op_times) if op_times else None
glob = {}
for line in perf_lines:
    m = re.search(r"Global performance: \[OI=([\d.]+), ([\d.]+) GFlops/s"
                  r"(?:, ([\d.]+) GPts/s)?\]", line)
    if m:
        glob = {"OI": float(m.group(1)), "GFlops_s": float(m.group(2)),
                "GPts_s": float(m.group(3)) if m.group(3) else None}
sections = [line.strip() for line in perf_lines if line.strip().startswith("* section")]

padded = [s + 2 * args.pml_width for s in shape]   # CPML pads every face
cells = int(np.prod(padded))
own_gpts = cells * args.nt / op_time / 1e9 if op_time else None


def _cmd(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:
        return None


import devito
# devito picks the decomposition from (global shape, number of ranks, configuration['topology']) only,
# so a Grid of the engine's padded shape built here, on the same communicator, gets the same distributor.
_topology = [int(t) for t in devito.Grid(shape=tuple(s + 2 * args.pml_width for s in shape)).distributor.topology]
_devito_topology_setting = devito.configuration['topology']
_fp = None
if args.fingerprint and get_mpi_rank() == 0:      # the library gathers receiver traces on rank 0
    _tr = np.asarray(res.sparse_extractions[0].waveforms["Ez"])
    import hashlib
    _fp = {"n_receivers": int(_tr.shape[1]), "shape": list(_tr.shape),
           "md5": hashlib.md5(np.ascontiguousarray(_tr).tobytes()).hexdigest(),
           "max_abs": float(np.abs(_tr).max())}
    if True:
        pathlib.Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        np.save(pathlib.Path(args.out_dir) / f"{args.tag}_{args.pde}_o{args.order}_{args.dtype}_traces.npy", _tr)

if get_mpi_rank() == 0:
    print(f"[run_solver] MPI topology read back from devito: {_topology} (DEVITO_TOPOLOGY={_devito_topology_setting})", flush=True)
    record = {
        "args": vars(args),
        "padded_shape": padded,
        "cells_padded": cells,
        "op_time_s": op_time,
        "devito_global": glob,
        "devito_sections": sections,
        # O125: the decomposition the distributor ACTUALLY chose, read back from devito
        "mpi_topology": _topology,
        "devito_topology_setting": str(_devito_topology_setting),
        "fingerprint": _fp,
        "own_Gpts_s": own_gpts,
        "wall_time_total_s": res.wall_time,   # includes codegen + JIT
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("DEVITO_", "OMP_", "SLURM_JOB", "SLURM_NTASKS",
                                 "CUDA_VISIBLE"))},
        "host": socket.gethostname(),
        "gpu": _cmd("nvidia-smi --query-gpu=name,memory.total"
                    " --format=csv,noheader"),
        "devito_version": devito.__version__,
        "compiler": (_cmd("nvc --version 2>/dev/null | head -2 | tail -1")
                     if os.environ.get("DEVITO_ARCH") == "nvc"
                     else _cmd("gcc --version | head -1")),
    }
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.tag}_{args.pde}_o{args.order}_{args.dtype}.json"
    with open(out / name, "w") as f:
        json.dump(record, f, indent=2)
    print(f"[run_solver] {name}: op {op_time} s, "
          f"{own_gpts and f'{own_gpts:.3f}'} Gpts/s (own), devito {glob}")
