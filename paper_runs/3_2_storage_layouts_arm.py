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

"""One cold-process run of the Table 2 workload with one CPML storage layout (used by 3_2_storage_layouts).

The workload is the performance benchmark of Section 5: a vacuum cube of N^3 interior cells with a
10-cell CPML on all six faces, one centred Ez dipole with the dense Gaussian footprint, fp32, 600 steps,
dx = 0.05 m, dt = 40 ps. Devito's PERF log lines (operator time, "Global performance <w/o setup>")
go to stderr, where the notebook reads them.

    python 3_2_storage_layouts_arm.py --pde cpml_type1 --n 512 --order 4
"""
import argparse
import os

os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")
os.environ["DEVITO_LOGGING"] = "PERF"
os.environ["DEVITO_PROFILING"] = "advanced"

import numpy as np
from scipy.constants import epsilon_0, mu_0

from GeoHawk.containers import Grid, PMLParams, Footprint, Acquisition_MultiComponent_physical_space
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

ap = argparse.ArgumentParser()
ap.add_argument("--pde", required=True, choices=("cpml_type1", "cpml_type2", "cpml_type3"))
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--pml-width", type=int, default=10)
ap.add_argument("--order", type=int, default=4)
ap.add_argument("--nt", type=int, default=600)
args = ap.parse_args()

DX, DT, F0 = 0.05, 4.0e-11, 100e6
shape = (args.n,) * 3
grid = Grid(shape=shape, spacing=(DX,) * 3, nt=args.nt, dt=DT)
materials = MaterialGrid(epsilon=np.full(shape, epsilon_0), mu=np.full(shape, mu_0),
                         sigma=np.zeros(shape), spacing=(DX,) * 3)
wav = create_blackman_harris_pulse(F0, DT, args.nt)
src = Acquisition_MultiComponent_physical_space(
    locations=[[(s // 2) * DX for s in shape]], waveforms={"Ez": np.asarray(wav)[:, None]}, dt=DT,
    footprint=Footprint("gaussian", 3 * DX, method="dense"))
pml = PMLParams(width=args.pml_width, R_0=1e-4, power=2.5, kappa_max=7.0, kappa_power=2.5, a_max=1e9, n=1.0,
                faces=("x-", "x+", "y-", "y+", "z-", "z+"))
solver = MaxwellDevito(grid, materials, pde_type=args.pde, space_order=args.order,
                       boundary_condition=[pml], dtype="float32")
solver.fwd(sparse_injections=[src])
print("ARM_DONE", args.pde, flush=True)
