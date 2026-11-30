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

"""Timing of the Section 6 migration (selected configuration), one run per process.

Prints one JSON line `TIMING {...}` with
    operator_s       Devito's "Operator `MaxwellPoststackRTM` ran in X s" (the time march only)
    poststack_s      wall time of the poststack_rtm call (adds code generation, compilation, data set-up)
    process_s        wall time of this process from its first line (adds reading and preparing the data)
Run it twice in one job with the same Devito cache folder: the first run compiles (cold cache), the
second finds the compiled operator (warm cache). Used by cluster/6_synthetic_timing_h100.sbatch.

Usage:    python 6_synthetic_timing.py --tag run1
"""
import time
T_START = time.time()

import argparse
import importlib
import json
import os
import subprocess

os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--tag", required=True)
args = ap.parse_args()

g = importlib.import_module("6_synthetic_common")
g.check_inputs()
eps_r, n_air = g.load_model()
eps_mig = g.migration_background(eps_r, n_air)
wf, rec, dt = g.load_zero_offset_cube()
wf, T0, residual = g.remove_direct_wave_and_shift(wf, dt)
t_prep = time.time() - T_START
img, poststack_s = g.migrate(wf, rec, dt, eps_mig, g.CONFIGS["best"])
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
out = {"tag": args.tag, "config": "best", "operator_s": g.LAST_OPERATOR_S, "poststack_s": poststack_s,
       "process_s": time.time() - T_START, "prepare_s": t_prep, "gpu": gpu, "T0_ns": T0 * 1e9,
       "image_abs_max": float(abs(img).max()), "devito_cache": os.environ.get("TMPDIR", "")}
print("TIMING " + json.dumps(out), flush=True)
