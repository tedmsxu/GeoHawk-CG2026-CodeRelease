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

"""Figure 16 of CG2026 Section 6: co-located B-scans and post-stack RTM slices (2 x 2).

(a, b) common-offset B-scans (0.5 m offset) along the survey row y = 33.5 m and the survey column x = 34.0 m, after
direct-wave removal and the source-delay advance (the same preprocessing as the migration,
6_synthetic_common.remove_direct_wave_and_shift); (c, d) the x-z and y-z slices of the migrated
image at the same coordinates, with the true cavity boundary (dashed) and the acquisition plane
(dotted). Arrows mark the strongest envelope sample of four events in fixed depth windows; their
depths are printed and written to out/6_synthetic_fig17/results.json.

Inputs:
  --data   the Zenodo dataset folder (default: CG2026_DATA_DIR, else cavity_gpr_data/):
           data/shot_*.npz, model/eps_r.npz, direct_wave_air.npy
  --image  the migrated image written by the notebook 6_synthetic_rtm (.npy), or an archived image
           (.npz with key "image"); default: CG2026_IMAGE_DIR/image_best.npy, else
           out/6_synthetic_rtm/image_best.npy

Runs on a CPU in about a minute (it reads 230 traces, the model and the 475 MB image).

Usage:  python 6_synthetic_fig17.py [--data DIR] [--image FILE] [--out DIR]
"""
import argparse
import importlib
import json
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.signal import hilbert

g = importlib.import_module("6_synthetic_common")

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", default=str(g.data_dir()))
ap.add_argument("--image", default=str(pathlib.Path(os.environ.get(
    "CG2026_IMAGE_DIR", str(HERE / "out" / "6_synthetic_rtm"))) / "image_best.npy"))
ap.add_argument("--out", default=str(HERE / "out" / "6_synthetic_fig17"))
args = ap.parse_args()

DATA, OUT = pathlib.Path(args.data), pathlib.Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DX = g.DX
NSX = g.NSX
FIXED_Y, FIXED_X = 33.5, 34.0            # m: survey row 57 and survey column 57
IY, IX = int(round(FIXED_Y / DX)), int(round(FIXED_X / DX))
PAPER_DATA_CLIP = 1.788345874318698      # 98th percentile of |data| in panels (a, b) of the paper figure

# Migrated image: muted above 4.7 m for display (cosine ramp to 4.85 m), clipped at the 96th percentile
# of the whole 3-D image below z = 4.7 m; the same clip for both slices.
if args.image.endswith(".npz"):           # an archived image: the array is stored under the key "image"
    with np.load(args.image) as z:
        img = z["image"].astype(np.float32)
else:
    img = np.load(args.image).astype(np.float32)
assert img.shape == (676, 676, 260), f"{args.image}: shape {img.shape}, expected (676, 676, 260)"
zcoord = np.arange(img.shape[2]) * DX
ramp = np.clip((zcoord - g.Z_TAPER_TOP) / (g.Z_TAPER_BOTTOM - g.Z_TAPER_TOP), 0.0, 1.0)
img *= (0.5 * (1 - np.cos(np.pi * ramp))).astype(np.float32)[None, None, :]
image_clip = float(np.percentile(np.abs(img[:, :, 47:]), 96))
slices = [img[:, IY, :].T.copy(), img[IX, :, :].T.copy()]
del img

# True cavity (eps_r < 1.5 below the air layer) on the same two slices.
eps_r, n_air = g.load_model(DATA)
masks = [(eps_r[:, IY, :].T < 1.5), (eps_r[IX, :, :].T < 1.5)]
for mask in masks:
    mask[:n_air] = False
del eps_r

# B-scans: the 115 traces of survey row 57 (fixed y) and survey column 57 (fixed x).
profiles = []
for direction, ids in [("x", [57 * NSX + i for i in range(NSX)]), ("y", [i * NSX + 57 for i in range(NSX)])]:
    traces, receivers = [], []
    for idx in ids:
        with np.load(DATA / "data" / f"shot_{idx:05d}.npz") as z:
            assert int(z["idx"]) == idx
            dt = float(z["dt"])
            traces.append(z["trace"])
            receivers.append(z["rec"])
    rec = np.stack(receivers)
    fixed = rec[:, 1] if direction == "x" else rec[:, 0]
    assert np.allclose(fixed, FIXED_Y if direction == "x" else FIXED_X, atol=1e-12)
    wf, T0, residual = g.remove_direct_wave_and_shift(np.stack(traces, axis=1), dt, DATA)
    profiles.append(dict(direction=direction, rec=rec, data=wf.astype(np.float64), residual=residual))
nt = profiles[0]["data"].shape[0]
data_clip = float(np.percentile(np.abs(np.concatenate([p["data"].ravel() for p in profiles])), 98))

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(11.3, 9.5), constrained_layout=True)
fig.get_layout_engine().set(hspace=0.07, wspace=0.035)
WINDOWS = {"ground surface": (4.5, 6.0), "cavity roof": (10.0, 12.5),
           "cavity floor": (14.5, 17.0), "deep reflector": (21.5, 24.0)}
ANNOTATIONS = [
    [("ground surface", 55, (43, 1.6)), ("cavity roof", 38, (18, 8.3)),
     ("cavity floor", 40, (19, 19.8)), ("deep reflector", 55, (43, 19.4))],
    [("ground surface", 55, (42, 1.6)), ("cavity roof", 28, (10, 7.5)),
     ("cavity floor", 30, (13, 20.8)), ("deep reflector", 55, (43, 19.4))],
]
measured = []
for col, p in enumerate(profiles):
    lateral = p["rec"][:, col]
    xlim = (float(lateral.min()), float(lateral.max()))
    fixed = "y = 33.5 m" if col == 0 else "x = 34.0 m"
    top, bottom = axes[:, col]
    top_image = top.imshow(p["data"] / data_clip, cmap="gray", vmin=-1, vmax=1, aspect="auto",
                           interpolation="none", origin="upper",
                           extent=[xlim[0] - 0.25, xlim[1] + 0.25, (nt - 0.5) * dt * 1e9, -0.5 * dt * 1e9])
    top.set_title(f"({chr(97 + col)}) B-scan, {fixed}", loc="center")
    top.set_ylabel("Time after source-delay correction (ns)" if col == 0 else "")
    top.set_ylim(380, 0)
    top.set_yticks(np.arange(0, 381, 50))
    top.set_xlabel(f"{p['direction']} (m)")
    sl = slices[col]
    # Half-cell image edges place pixel centres on the same coordinates as the contours.
    bottom_image = bottom.imshow(sl / image_clip, cmap="gray", vmin=-1, vmax=1, aspect="auto",
                                 interpolation="none", origin="upper",
                                 extent=[-DX / 2, (sl.shape[1] - 0.5) * DX, (sl.shape[0] - 0.5) * DX, -DX / 2])
    bottom.contour(np.arange(sl.shape[1]) * DX, zcoord, masks[col].astype(float),
                   levels=[0.5], colors=["#56B4E9"], linewidths=1.05, linestyles="--")
    bottom.axhline(g.ZR * DX, color="#D55E00", ls=":", lw=1.15)
    bottom.set_title(f"({chr(99 + col)}) Post-stack RTM, {fixed}", loc="center")
    bottom.set_xlabel(f"{p['direction']} (m)")
    bottom.set_ylabel("Depth coordinate z (m)" if col == 0 else "")
    bottom.set_ylim(26, 0)
    bottom.set_yticks(np.arange(0, 26, 5))
    for ax in (top, bottom):
        ax.set_xlim(*xlim)
        ax.set_xticks(np.arange(10, 61, 10))
    for event, lat, textpos in ANNOTATIONS[col]:
        envelope = np.abs(hilbert(sl[:, int(round(lat / DX))]))
        lo, hi = WINDOWS[event]
        candidates = np.where((zcoord >= lo) & (zcoord <= hi))[0]
        depth = float(zcoord[int(candidates[np.argmax(envelope[candidates])])])
        bottom.annotate(event, xy=(lat, depth), xytext=textpos, color="white", fontsize=8,
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="white"))
        measured.append(dict(panel=chr(99 + col), event=event, lateral_m=lat, z_m=depth))

fig.colorbar(top_image, ax=list(axes[0]), fraction=0.028, pad=0.02,
             label="Data amplitude / clip level", ticks=[-1, -0.5, 0, 0.5, 1])
fig.colorbar(bottom_image, ax=list(axes[1]), fraction=0.028, pad=0.02,
             label="Image amplitude / clip level", ticks=[-1, -0.5, 0, 0.5, 1])
handles = [Line2D([0], [0], color="#56B4E9", ls="--", lw=1.05, label="True cavity boundary"),
           Line2D([0], [0], color="#D55E00", ls=":", lw=1.15, label="Acquisition plane")]
fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
fig.savefig(OUT / "fig17_data_and_rtm.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / "fig17_data_and_rtm.pdf", bbox_inches="tight")
plt.close(fig)

results = {"data_clip": data_clip, "paper_data_clip": PAPER_DATA_CLIP, "image_clip": image_clip,
           "direct_wave_residual": max(p["residual"] for p in profiles), "event_depths": measured}
(OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
for m in measured:
    print(f"({m['panel']}) {m['event']:15s} at {m['lateral_m']:2d} m: z = {m['z_m']:.1f} m")
print(f"CHECK data clip {data_clip:.6f} (paper {PAPER_DATA_CLIP:.6f}; tolerance 1e-4 relative)")
assert abs(data_clip / PAPER_DATA_CLIP - 1) < 1e-4
