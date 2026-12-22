"""Diagnostic for the near-source errors in Figure 5 (historical run a6f8f0d).

Question: why order 22 has a LARGER error than order 2 between 0.15 and 0.8 m, and why both near-source maxima
rose from 40/34 % (traces of 2026-08-23) to 68.7/65.1 % after MX-STAGGER (win24, c2d6a9f, 2026-10-14).

Fact used (devito_utils.build_source_terms / stagger_coordinate_shift): a point source or receiver is a Devito
SparseTimeFunction with Devito's default LINEAR interpolation (2 nodes per axis), and since MX-STAGGER its
coordinate is shifted by the half-cell stagger so that it acts at the coordinate given. Ez is staggered along z
(sample k at (k+1/2) dx); in the earlier setup, the source and receivers were at z = 150 dx.
The current comparison uses B_on_sample at z = 150.5 dx. A_paper is the historical output key for case A.

Probe 0 (footprint): one step of a single-sample source on a small grid; count the Ez samples it fills, per order.
Probe 1-2 (placement): the Fig. 5 scene (lossless, 300^3, dx 0.05, dt 0.04 ns, 750 steps, fp32), orders 2 and 22,
  A original   source z = 150 dx (split over 2 Ez samples), receivers z = 150 dx (each the mean of 2 samples)
  B on_sample  source and receivers at z = 150.5 dx (on an Ez sample: interpolation = identity)
  C src_split  source z = 150 dx, receivers z = 150.5 dx
  D rec_split  source z = 150.5 dx, receivers z = 150 dx
Probe 4 (reference): each error against (i) the ideal point dipole at the coordinates given (the notebook's metric)
  and (ii) the discrete placement: the linear-weight sum of point dipoles at the source's Ez samples, sampled with
  the receivers' linear weights.
Every trace is advanced by dt/2 (Section 4.1). Writes /scratch-free: out/4_2_probe_fig6/probe.json.
Usage: python paper_runs/4_2_probe_fig6.py  (GPU via OpenACC; card chosen by the caller)
"""
import os
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")
os.environ.setdefault("DEVITO_LOGGING", "ERROR")
import json
import pathlib
import time

import numpy as np
from scipy.constants import epsilon_0, mu_0

from GeoHawk.containers import Grid, Acquisition_MultiComponent_physical_space as Acq, Wavefield_MultiComponent_Params
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.simulations.maxwell.benchmark import HertzianDipole3D
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

OUT = pathlib.Path(__file__).parent / "out" / "4_2_probe_fig6"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
res_all = {}

# ---------------- probe 0: injection footprint versus order ----------------
n0, dx0 = 41, 0.05
for order in (2, 22):
    sh = (n0, n0, n0)
    g = Grid(shape=sh, spacing=(dx0,) * 3, nt=3, dt=4e-11)
    m = MaterialGrid(epsilon=np.full(sh, epsilon_0), mu=np.full(sh, mu_0), sigma=np.zeros(sh), spacing=(dx0,) * 3)
    s = MaxwellDevito(g, m, pde_type="cpml", space_order=order, pml=None)
    for zname, zc in (("z_node", 20 * dx0), ("z_sample", 20.5 * dx0)):
        src = Acq(locations=[[20 * dx0, 20 * dx0, zc]], waveforms={"Ez": np.array([[1.0], [0.0], [0.0]])}, dt=4e-11)
        r = s.fwd(sparse_injections=[src], wavefield_extractions=[Wavefield_MultiComponent_Params(
            components=["Ez"], time_snapshot_indexes=[1], spatial_step_interval=(1, 1, 1), storage="memory")])
        ez = np.asarray(r.wavefield_extractions[0]["Ez"][-1], np.float64)
        nz = np.argwhere(np.abs(ez) > 1e-6 * np.abs(ez).max())
        w = np.abs(ez[tuple(nz.T)]); w = w / w.sum()
        res_all[f"footprint_o{order}_{zname}"] = {"n_samples": int(len(nz)), "indices": nz.tolist(),
                                                  "weights": [round(float(v), 4) for v in w]}
        print(f"[footprint] order {order:2d} source at {zname}: {len(nz)} Ez samples {nz.tolist()} weights "
              f"{[round(float(v), 3) for v in w]}", flush=True)

# ---------------- probes 1, 2, 4: placement and reference ----------------
DX, SH, DT, NT, F0, NPAD = 0.05, (300, 300, 300), 4.0e-11, 750, 100e6, 2048
R = np.round(np.concatenate([np.arange(0.05, 0.51, 0.05), np.arange(0.75, 5.01, 0.25)]), 2)
c = 150 * DX
wav = create_blackman_harris_pulse(F0, DT, NT)
gpad = Grid(shape=SH, spacing=(DX,) * 3, nt=NPAD, dt=DT)
wpad = np.zeros(NPAD); wpad[:NT] = wav
exact = HertzianDipole3D(epsilon=epsilon_0, mu=mu_0)


def ana(src_z, rec_z):
    """Ideal point dipole at (c, c, src_z), Ez at (c + r, c, rec_z) -> [NT, nrec]."""
    a = exact.evaluate_Ez(gpad, Acq(locations=[[c, c, src_z]], waveforms={"Ez": wpad[:, None]}, dt=DT),
                          Acq(locations=[[c + r, c, rec_z] for r in R], waveforms={"Ez": np.zeros((NPAD, len(R)))}, dt=DT),
                          update_receivers=False)["waveforms"]
    return np.asarray(a, np.float64)[:NT]


def samples(z):
    """The Ez samples (z positions) and linear weights a station at height z is spread over."""
    k = z / DX - 0.5                      # in Ez-sample units
    k0 = int(np.floor(k + 1e-9)); f = k - k0
    return [((k0 + 0.5) * DX, 1 - f)] + ([((k0 + 1.5) * DX, f)] if f > 1e-9 else [])


def ana_discrete(src_z, rec_z):
    return sum(ws * wr * ana(zs, zr) for zs, ws in samples(src_z) for zr, wr in samples(rec_z))


def shift(x, frac):
    f = np.fft.rfftfreq(x.shape[0], d=1.0)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * np.exp(2j * np.pi * f * frac)[:, None], n=x.shape[0], axis=0)


def err(a, b):
    return (np.linalg.norm(a - b, axis=0) / np.linalg.norm(b, axis=0)).tolist()


CONFIGS = {"A_paper": (150 * DX, 150 * DX), "B_on_sample": (150.5 * DX, 150.5 * DX),
           "C_src_split": (150 * DX, 150.5 * DX), "D_rec_split": (150.5 * DX, 150 * DX)}
res_all["r_m"] = R.tolist()
for name, (zs, zr) in CONFIGS.items():
    a_ideal, a_disc = ana(zs, zr), ana_discrete(zs, zr)
    for order in (2, 22):
        g = Grid(shape=SH, spacing=(DX,) * 3, nt=NT, dt=DT)
        m = MaterialGrid(epsilon=np.full(SH, epsilon_0), mu=np.full(SH, mu_0), sigma=np.zeros(SH), spacing=(DX,) * 3)
        s = MaxwellDevito(g, m, pde_type="cpml", space_order=order, pml=None)
        r = s.fwd(sparse_injections=[Acq(locations=[[c, c, zs]], waveforms={"Ez": wav[:, None]}, dt=DT)],
                  sparse_extractions=[Acq(locations=[[c + x, c, zr] for x in R], waveforms={"Ez": np.zeros((NT, len(R)))}, dt=DT)])
        ez = shift(np.asarray(r.sparse_extractions[0].waveforms["Ez"], np.float64), +0.5)
        e_i, e_d = err(ez, a_ideal), err(ez, a_disc)
        res_all[f"{name}_o{order}"] = {"vs_ideal_point": e_i, "vs_discrete_placement": e_d}
        sel = [i for i, x in enumerate(R) if x in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 5.0)]
        print(f"[{name:12s} order {order:2d}] vs ideal  " + " ".join(f"{R[i]:.2f}:{e_i[i] * 100:5.2f}" for i in sel), flush=True)
        print(f"[{name:12s} order {order:2d}] vs discr. " + " ".join(f"{R[i]:.2f}:{e_d[i] * 100:5.2f}" for i in sel)
              + f"   ({time.time() - T0:.0f} s)", flush=True)
(OUT / "probe.json").write_text(json.dumps(res_all, indent=1))
print("wrote", OUT / "probe.json")
