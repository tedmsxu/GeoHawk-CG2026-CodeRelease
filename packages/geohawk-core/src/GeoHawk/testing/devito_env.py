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

"""Choose the devito backend for a pytest session. Driven by tests/conftest.py.

WHERE IT LIVES (toolbox plan section 7, addendum F.2 (c); P2-prep-4, 2026-10-24). This file was
tests/_devito_env.py, reachable only because tests/conftest.py puts tests/ on sys.path; a distribution
that ships its tests without that folder could not import it. It is now one of the shared test helpers
installed with the library (GeoHawk.testing), and tests import it as ``GeoHawk.testing.devito_env``.
tests/_devito_env.py stays as a one-line forward to this module, only for the frozen paper scripts
(paper_runs/6_x_cost_accuracy/run_c5*.py), which import it by its old name and are never edited.

PyTorch and devito-on-GPU cannot share a process. Torch ships its own libgomp
(torch/lib/libgomp-*.so); once it is bound in, an nvc-compiled devito kernel resolves its
OpenMP/OpenACC symbols against it, finds no offload support, and the process dies with
`libgomp: no device found` -- a hard abort, no traceback, no test report. Merely importing torch is
enough; it never has to touch CUDA. And torch is not avoidable on the data side: GeoHawk.data_processing.agc
is itself a torch module, so collecting its test imports torch no matter how the test is written.

Hence the rule below: the GPU is used only when the session collects nothing but devito tests. The
devito library code (the Maxwell engine, the acoustic engine, maxwell/benchmark.py) is deliberately torch-free
-- if that ever changes, the GPU path dies, so keep it that way.
"""
import os
import shutil
import tempfile
import subprocess
import sys


def gpu_usable():
    """An NVIDIA device is visible, nvc is on PATH, and torch has not been imported."""
    if "torch" in sys.modules:
        return False
    if shutil.which("nvidia-smi") is None or shutil.which("nvc") is None:
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and "GPU" in out.stdout
    except Exception:
        return False


def configure(want_gpu):
    """Set the DEVITO_* environment. Must run before devito is imported. Returns the backend."""
    os.environ.setdefault("DEVITO_LOGGING", "ERROR")
    if "DEVITO_LANGUAGE" not in os.environ:
        if want_gpu and gpu_usable():
            os.environ["DEVITO_LANGUAGE"] = "openacc"
            os.environ["DEVITO_PLATFORM"] = "nvidiaX"
            os.environ["DEVITO_ARCH"] = "nvc"
            os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            # GPU choice must be a visible decision, not a buried default (the old
            # hardcoded "1" said "per current policy" -- and the policy had already
            # changed several times). Unset -> default to device 0, but say so LOUDLY
            # and show what was available, so a silent wrong-card run cannot happen.
            if "CUDA_VISIBLE_DEVICES" not in os.environ:
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                try:
                    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                          text=True, timeout=10).stdout.strip()
                except Exception:
                    gpus = "(nvidia-smi -L failed)"
                print("=" * 78, flush=True)
                print("WARNING: CUDA_VISIBLE_DEVICES was not set -- defaulting to device 0\n"
                      "(PCI_BUS_ID order). Visible devices were:\n" + gpus + "\n"
                      "Set CUDA_VISIBLE_DEVICES explicitly to choose a different card.",
                      flush=True)
                print("=" * 78, flush=True)
        else:
            os.environ["DEVITO_LANGUAGE"] = "openmp"
    return os.environ["DEVITO_LANGUAGE"]

# --------------------------------------------------------------------------------------------
# CARD IDENTITY SELF-CHECK (O31, user order 2026-09-03)
#
# "Which card did I actually get?" must be answered BY THE PROCESS, not by the variable it was
# launched with. On this machine the physical numbering and CUDA's enumeration have already
# disagreed once: `CUDA_VISIBLE_DEVICES=1` landed on the A4500 rather than the 3090, because CUDA
# defaults to FASTEST_FIRST unless CUDA_DEVICE_ORDER=PCI_BUS_ID is pinned. Sampling memory during
# the run caught it; that evidence stays, and this is the cheaper assertion in front.
#
# THE ONLY INDEPENDENT IDENTITY is the one the driver reports for THIS PID: a compute-apps query
# maps our pid to a GPU UUID, and the UUID maps to a name.
#
# WHAT THE EXPECTATION MAY BE, in decreasing order of strength:
#   GEOHAWK_EXPECTED_CARD="RTX 3090"  -- the dispatcher writes the CARD NAME. This is the only
#       form that verifies WHICH CARD; everything else only verifies that enumeration is
#       self-consistent, which is exactly the assumption that failed before.
#   CUDA_VISIBLE_DEVICES=<i>          -- an INDEX, resolved through nvidia-smi's table. Weaker:
#       it re-reads the same ordering whose trustworthiness is the question.
#
# EVERY UNRESOLVABLE STATE IS A REFUSAL, NOT A PASS. The first version of this file swallowed
# nvidia-smi failures into "" and then reported "no CUDA_VISIBLE_DEVICES -- nothing was
# dispatched" while CUDA_VISIBLE_DEVICES=0 was set, and PASSED -- a check that reports agreement
# precisely when it cannot produce a positive. Second read caught it. `_smi` now returns None on
# failure and every caller distinguishes "empty answer" from "could not ask".


def _smi(args, timeout=15):
    """stdout on success, None when the query could not be made. Never "" for a failure --
    that is what let a failed query read as an empty-but-valid answer."""
    try:
        out = subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True,
                             timeout=timeout)
        return out.stdout if out.returncode == 0 else None
    except Exception:
        return None


def expected_card():
    """(kind, value) -- the card we were DISPATCHED to.

    kind is one of:
      'none'         nothing was dispatched (no CUDA_VISIBLE_DEVICES)   -> nothing to verify
      'name'         GEOHAWK_EXPECTED_CARD, a card-name substring       -> the strong form
      'index'        resolved from CUDA_VISIBLE_DEVICES via nvidia-smi  -> the weak form
      'unresolved'   a card WAS dispatched but we could not name it     -> must not pass
    """
    want_name = os.environ.get("GEOHAWK_EXPECTED_CARD", "").strip()
    if want_name:
        return "name", want_name
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None or cvd.strip() == "":
        return "none", None
    first = cvd.split(",")[0].strip()
    table = _smi(["--query-gpu=index,name", "--format=csv,noheader"])
    if table is None:
        return "unresolved", f"CUDA_VISIBLE_DEVICES={cvd!r} but nvidia-smi could not be queried"
    for r in table.splitlines():
        idx, _, name = r.partition(",")
        if idx.strip() == first:
            return "index", name.strip()
    return "unresolved", (f"CUDA_VISIBLE_DEVICES={cvd!r} names index {first!r}, which is not in "
                          f"nvidia-smi's table")


def actual_card():
    """(kind, value) -- the card THIS PROCESS holds a context on.

    'name'        resolved via pid -> uuid -> name
    'no_context'  the driver lists no compute app for this pid (no kernel has run yet)
    'unresolved'  nvidia-smi could not be queried, or the uuid did not resolve
    """
    pid = str(os.getpid())
    apps = _smi(["--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"])
    if apps is None:
        return "unresolved", "nvidia-smi compute-apps query failed"
    uuids = [ln.split(",")[1].strip() for ln in apps.splitlines()
             if ln.split(",")[0].strip() == pid]
    if not uuids:
        return "no_context", None
    table = _smi(["--query-gpu=uuid,name", "--format=csv,noheader"])
    if table is None:
        return "unresolved", "nvidia-smi uuid->name query failed"
    names = {}
    for r in table.splitlines():
        u, _, n = r.partition(",")
        names[u.strip()] = n.strip()
    got = sorted({names.get(u, u) for u in uuids})
    return "name", (got[0] if len(got) == 1 else ", ".join(got))


def card_identity_report():
    """(ok, message). ok is False on a demonstrated mismatch AND on any state where a card was
    dispatched but could not be verified. Only two states pass: nothing was dispatched, or the
    card was named and matches."""
    if os.environ.get("DEVITO_LANGUAGE") != "openacc":
        return True, "card identity: CPU session (DEVITO_LANGUAGE != openacc) -- no card claimed"
    ekind, ev = expected_card()
    if ekind == "none":
        return True, "card identity: no card dispatched (CUDA_VISIBLE_DEVICES unset/empty)"
    if ekind == "unresolved":
        return False, f"card identity UNRESOLVED, refusing: {ev}"
    akind, av = actual_card()
    if akind == "unresolved":
        return False, (f"card identity UNRESOLVED, refusing: dispatched to {ev!r} but {av}. "
                       f"An unaskable question is not agreement.")
    if akind == "no_context":
        return True, (f"card identity: dispatched to {ev!r}; NO CUDA CONTEXT YET, so this is "
                      f"UNVERIFIED (not agreement) -- check again after the first kernel")
    match = (ev.lower() in av.lower()) if ekind == "name" else (ev == av)
    if not match:
        how = "GEOHAWK_EXPECTED_CARD" if ekind == "name" else "CUDA_VISIBLE_DEVICES index"
        return False, (f"CARD MISMATCH -- dispatched to {ev!r} (via {how}) but this PID holds a "
                       f"context on {av!r}. CUDA_VISIBLE_DEVICES="
                       f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}, CUDA_DEVICE_ORDER="
                       f"{os.environ.get('CUDA_DEVICE_ORDER')!r}. Refusing: readings would be "
                       f"attributed to the wrong card.")
    how = "by name" if ekind == "name" else "by CUDA_VISIBLE_DEVICES index (weak: enumeration " \
                                           "self-consistency only)"
    return True, (f"card identity: {av!r} (asked for {ev!r} {how}) -- CONFIRMED for pid "
                  f"{os.getpid()}")


def write_card_identity(message, where=None):
    """Persist the line to a file as well as printing it.

    pytest-xdist swallows worker stdout: measured, the fixture's print appears twice under -n 0
    and ZERO times under -n 2, and the runner uses -n 6. The user's order is that the line be
    printed AND quoted in the report, so it has to survive to a file the runner can collect."""
    d = where or os.environ.get("GEOHAWK_CARD_LOG_DIR") or tempfile.gettempdir()
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"card_identity_{os.getpid()}.txt")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(message.rstrip() + "\n")
        return path
    except Exception:
        return None
