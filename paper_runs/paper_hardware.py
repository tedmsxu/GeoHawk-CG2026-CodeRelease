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

"""Hardware check shared by every CG2026 reproduction notebook.

Each notebook states its requirements in a dictionary ``REQUIREMENTS`` and calls
``require_hardware(REQUIREMENTS)`` as the one line of its first code cell. When this machine does
not meet them, the call raises ``HardwareMismatch``: the message lists what was found, what the
notebook needs, and how to run it anyway. Raising (instead of printing) is what stops Jupyter's
"Run all" before any computation starts.

Keys of ``REQUIREMENTS`` (all optional):

    gpu_models   list of GPU model names, any one of which is accepted, matched as a
                 case-insensitive substring of the name nvidia-smi reports (e.g. "A100", "H100",
                 "Quadro RTX 8000"). Timing notebooks name the paper's exact models, because a
                 timing belongs to one GPU model.
    n_gpus       number of NVIDIA GPUs this job must see (default: 1 if gpu_models or
                 gpu_mem_gb is given, else 0)
    gpu_mem_gb   minimum memory of each of those GPUs, in GB (1 GB = 1e9 bytes)
    cpu_cores    minimum number of CPU cores this process may run on
    ram_gb       minimum total RAM of this node, in GB
    nodes        number of nodes of the SLURM allocation (read from SLURM_JOB_NUM_NODES)
    programs     command-line programs that must be on PATH (e.g. "nvc", "nsys", "sbatch", "mpirun")
    python       Python distributions that must be importable, as "name" or "name==version"
                 (e.g. "gprMax==4.0.0")
    free_disk_gb minimum free space in the notebook's folder, in GB
"""
import importlib.metadata
import os
import shutil
import subprocess

GB = 1e9


class HardwareMismatch(RuntimeError):
    """This machine does not meet the notebook's stated hardware requirements."""


def _gpus():
    """List of (name, memory in bytes) of the NVIDIA GPUs this process can see."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    rows = []
    for line in out.strip().splitlines():
        index, uuid, name, mib = [s.strip() for s in line.split(",")]
        rows.append((index, uuid, name, float(mib) * 2 ** 20))
    # CUDA_VISIBLE_DEVICES restricts this process to some of the GPUs nvidia-smi lists; it may name them by
    # index ("0,1") or by UUID ("GPU-714c..."), and a UUID may be given as a prefix.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip():
        keys = [k.strip() for k in visible.split(",") if k.strip()]
        rows = [r for r in rows if any(r[0] == k or (k.startswith("GPU-") and r[1].startswith(k)) for k in keys)]
    return [(name, mem) for _, _, name, mem in rows]


def _ram_bytes():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return float(line.split()[1]) * 1024
    return 0.0


def machine():
    """What this machine offers, in the units of REQUIREMENTS."""
    gpus = _gpus()
    return {
        "gpus": [(n, round(m / GB, 1)) for n, m in gpus],
        "cpu_cores": len(os.sched_getaffinity(0)),
        "ram_gb": round(_ram_bytes() / GB, 1),
        "nodes": int(os.environ.get("SLURM_JOB_NUM_NODES", "1")),
        "free_disk_gb": round(shutil.disk_usage(os.getcwd()).free / GB, 1),
    }


def _python_ok(spec):
    name, _, version = spec.partition("==")
    try:
        found = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False, "not installed"
    return (not version or found == version), found


def require_hardware(req):
    """Raise HardwareMismatch unless this machine meets ``req``; return what was found otherwise."""
    have = machine()
    problems = []
    models = [m.lower() for m in req.get("gpu_models", [])]
    n_gpus = req.get("n_gpus", 1 if (models or req.get("gpu_mem_gb")) else 0)
    usable = [(n, m) for n, m in have["gpus"]
              if (not models or any(k in n.lower() for k in models)) and m >= req.get("gpu_mem_gb", 0)]
    if len(usable) < n_gpus:
        want = f"{n_gpus} x " + (" or ".join(req["gpu_models"]) if models else "NVIDIA GPU")
        if req.get("gpu_mem_gb"):
            want += f" with >= {req['gpu_mem_gb']} GB each"
        problems.append(f"GPU: need {want}; found {have['gpus'] or 'no NVIDIA GPU'}")
    for key, unit in (("cpu_cores", "cores"), ("ram_gb", "GB RAM"), ("nodes", "nodes"), ("free_disk_gb", "GB free disk")):
        if key in req and have[key] < req[key]:
            problems.append(f"{key}: need >= {req[key]} {unit}; found {have[key]}")
    for prog in req.get("programs", []):
        if shutil.which(prog) is None:
            problems.append(f"program: need `{prog}` on PATH; not found")
    for spec in req.get("python", []):
        ok, found = _python_ok(spec)
        if not ok:
            problems.append(f"python: need {spec}; found {found}")
    if problems:
        raise HardwareMismatch(
            "This machine does not meet the requirements of this notebook:\n  - "
            + "\n  - ".join(problems)
            + "\nRequired: " + ", ".join(f"{k}={v}" for k, v in req.items())
            + "\nTo run this notebook anyway on this machine, comment out the line "
              "`require_hardware(REQUIREMENTS)` in the first code cell; the results may then differ "
              "from the paper.")
    print("hardware OK:", have)
    return have
