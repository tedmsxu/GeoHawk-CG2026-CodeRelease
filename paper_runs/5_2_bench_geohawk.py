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

"""CG2026 Section 5.2, GeoHawk arm: time-stepping loop of one GPU run.

Scene (the same as the gprMax arm, 5_2_bench_gprmax.py): an (N+20)^3 model of 0.05 m cells (N interior cells per
axis plus a 10-cell CPML on every face), a z-directed 100 MHz Blackman-Harris dipole at the centre, one receiver
1 m away, 30 ns (313 steps), spatial order 2, CPML R0 1e-4, kappa_max 7, a_max 1e9, cpml_type3. The medium:

  vac_array      vacuum given as full eps, mu, sigma arrays
  smooth/random  5_2_material_model.py with --levels M: eps = levels[index] as an array (mu0, sigma 0)

The loop time is Devito's "Global performance <w/o setup>" line (the device setup excluded, as gprMax's
"Time taken" excludes its own), printed as operator_wo_setup. Port of the legacy bench_geohawk_material.py to
the split library (imports only); scene, PML, steps and timing are unchanged.

Usage: python 5_2_bench_geohawk.py --n 400 --medium smooth --levels 1600 [--dtype float32] [--reps 1]
"""
import argparse
import importlib.util
import logging
import os
import re
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_ARCH", "nvc")
os.environ.setdefault("DEVITO_LOGGING", "PERF")

ap = argparse.ArgumentParser()
ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--medium", choices=("vac_array", "smooth", "random"), default="vac_array")
ap.add_argument("--levels", type=int, default=1)
args = ap.parse_args()

import numpy as np
from scipy.constants import epsilon_0, mu_0, c as C0

import GeoHawk.containers as _gc
from GeoHawk.containers import Grid, PMLParams, Acquisition_MultiComponent_physical_space
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

print("GeoHawk.containers", _gc.__file__, "dtype:", args.dtype, flush=True)
RDT = np.dtype(args.dtype)
perf = []


class _Cap(logging.Handler):
    def emit(self, record):
        perf.append(record.getMessage())


logging.getLogger("Devito").addHandler(_Cap())

DX, N, W_PML = 0.05, args.n, 10
DT = DX / (C0 * np.sqrt(3.0)) * 0.9999999
NT = int(np.ceil(30e-9 / DT)) + 1
shape = (N, N, N)
grid = Grid(shape=shape, spacing=(DX,) * 3, nt=NT, dt=DT)
if args.medium == "vac_array":
    mats = MaterialGrid(epsilon=np.full(shape, epsilon_0, RDT), mu=np.full(shape, mu_0, RDT),
                        sigma=np.zeros(shape, RDT), spacing=(DX,) * 3)
else:
    _spec = importlib.util.spec_from_file_location(
        "material_model", os.path.join(os.path.dirname(os.path.abspath(__file__)), "5_2_material_model.py"))
    material_model = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(material_model)
    idx = material_model.index_field(N + 2 * W_PML, args.levels, args.medium)[W_PML:-W_PML, W_PML:-W_PML, W_PML:-W_PML]
    eps = (material_model.levels(args.levels)[idx] * epsilon_0).astype(RDT)
    print(f"medium {args.medium} levels={args.levels} distinct eps_r={len(np.unique(idx))} "
          f"min/max eps_r={eps.min() / epsilon_0:.3f}/{eps.max() / epsilon_0:.3f}", flush=True)
    del idx
    mats = MaterialGrid(epsilon=eps, mu=np.full(shape, mu_0, RDT), sigma=np.zeros(shape, RDT), spacing=(DX,) * 3)
print(f"medium={args.medium} uniform_fields={mats.uniform_fields}", flush=True)
wav = np.asarray(create_blackman_harris_pulse(100e6, DT, NT))[:, None].astype(RDT)
c = N // 2 * DX
src = Acquisition_MultiComponent_physical_space(locations=[[c, c, c]], waveforms={"Ez": wav}, dt=DT)
rec = Acquisition_MultiComponent_physical_space(locations=[[c + 1.0, c, c]],
                                                waveforms={"Ez": np.zeros((NT, 1), RDT)}, dt=DT)
pml = PMLParams(width=W_PML, R_0=1e-4, power=2.5, kappa_max=7.0, kappa_power=2.5, a_max=1e9, n=1.0,
                faces=("x-", "x+", "y-", "y+", "z-", "z+"))
for rep in range(args.reps):
    perf.clear()
    print(f"=== GeoHawk GPU rep {rep} ===", flush=True)
    solver = MaxwellDevito(grid, mats, pde_type="cpml_type3", space_order=2, boundary_condition=[pml],
                           dtype=args.dtype)
    t0 = time.time()
    solver.fwd(sparse_injections=[src], sparse_extractions=[rec])
    wall = time.time() - t0
    ops = [float(m.group(1)) for line in perf for m in [re.search(r"Operator `\w+` ran in ([\d.]+) s", line)] if m]
    wo = [float(m.group(1)) for line in perf for m in [re.search(r"<w/o setup>: \[([\d.]+) s", line)] if m]
    op = max(ops) if ops else float("nan")
    op_wo = min(wo) if wo else float("nan")
    cells = (N + 2 * W_PML) ** 3
    print(f"[geohawk gpu rep {rep} {args.dtype}] operator_wo_setup={op_wo:.2f} s operator_ran_in={op:.2f} s "
          f"total_wall={wall:.2f} s steps={NT} throughput={cells * NT / op_wo / 1e9:.2f} Gcells/s", flush=True)
