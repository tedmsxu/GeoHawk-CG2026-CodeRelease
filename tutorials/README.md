# GeoHawk tutorials

Each tutorial is one Python file in [Jupytext "percent" format](https://jupytext.readthedocs.io/en/latest/formats-scripts.html)
(`# %%` marks a code cell, `# %% [markdown]` a text cell) and, next to it, the same tutorial as an
executed Jupyter notebook (`.ipynb`) with its printed output and figures. The `.py` file is the source;
the notebook is generated from it by `tutorials/tools/py_to_ipynb.py`.

Run a tutorial from the repository root, for example

    python packages/geohawk-telegrapher/tutorials/telegrapher/forward.py

Each tutorial folder sits inside the part of the library it teaches, `packages/<part>/tutorials/<engine>/`
(the telegrapher tutorials, for example, in the part `geohawk-telegrapher`), both in the GeoHawk
development repository and in an exported release; the links on this page go there. Python must be able
to find GeoHawk first: in a release the README installs it; in the development repository nothing is
installed, and the environment variable `PYTHONPATH` (the list of folders Python searches) names the
library folders, as the repository's README explains under "Installation".

The printed output stored in the notebooks comes from their last run, which may be older than the
split of the library into parts: a line such as `GeoHawk imported from: src/GeoHawk` there shows the
old single folder. Running the tutorial again prints the folders in use now.

Products (figures, `.npz` data) go to `tutorials/_out/<engine>/`, which ignores itself in git. Each
tutorial picks a GPU if a usable NVIDIA card and the `nvc` compiler are found, otherwise the CPU; set
`GEOHAWK_TUTORIAL_DEVICE=cpu` (or `gpu`) to choose. The first cell of every tutorial states its
measured run time.

Every tutorial checks itself. It prints lines `CHECK <name> OK` or `CHECK <name> FAIL`, each with the
measured number next to its threshold, and the text explains where each threshold comes from.

## Which engine does what: the comparison table

GeoHawk has seven wave-equation engines, one folder each under `GeoHawk/simulations/`. They share
one way of working: you build an engine from a grid, a material model and an absorbing layer, and then
call the same **verbs** (methods) on it, with sources and receivers passed as lists of channels. The
physics is in the material model and the equation; the verbs are the same.

| engine (class) | physics: what it solves, which material numbers it needs |
|---|---|
| `acoustic` (`AcousticDevito`) | constant-density acoustic wave equation for the pressure p; velocity only |
| `acoustic_vd` (`AcousticVDDevito`) | variable-density acoustics (pressure + particle velocity); velocity AND density |
| `elastic_iso` (`ElasticDevito`) | isotropic elastic waves (P and S), velocity-stress form; vp, vs, density |
| `elastic_vti` (`ElasticVTIDevito`) | elastic waves in a vertically layered (VTI) anisotropic medium; stiffnesses or Thomsen parameters, density |
| `elastic_tti` (`ElasticTTIDevito`) | elastic waves in a tilted (TTI) anisotropic medium; 21 stiffnesses, density and the two tilt angles, cell by cell (a `MaterialGridTTI`: any other material is refused at construction, with the name of the engine to use instead) |
| `maxwell` (`MaxwellDevito`) | Maxwell's equations, 3-D or 2-D TM (ground-penetrating radar); eps, mu, sigma |
| `telegrapher` (`TelegrapherDevito`) | one scalar electromagnetic wave equation with loss (a simplified 2-D TM); eps, mu, sigma |

The table below lists, for each engine and each verb, the tutorial that teaches it. **"lib"** means
the library has the verb but no tutorial uses it yet. **"refused"** means the engine raises an error
that names the verb (not implemented for that physics). **"-"** means the library has no such routine for
that engine.

| engine | `forward_propagation` | `poststack_rtm` | `boundary_wavefield_reconstruction` | `checkpoint_wavefield_reconstruction` | `hybrid_wavefield_reconstruction` | `adjoint_propagation` | time-domain Jacobian (`jacobian_time`) | frequency-domain Jacobian (`jacobian_frequency`) |
|---|---|---|---|---|---|---|---|---|
| acoustic | [forward](../packages/geohawk-acoustic/tutorials/acoustic/forward.py) | [poststack_rtm](../packages/geohawk-acoustic/tutorials/acoustic/poststack_rtm.py) | lib | lib | lib | lib | lib | lib |
| elastic_iso | [forward](../packages/geohawk-elastic/tutorials/elastic_iso/forward.py) | [poststack_rtm](../packages/geohawk-elastic/tutorials/elastic_iso/poststack_rtm.py) | lib | lib | lib | lib | lib | lib |
| maxwell | [forward](../packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py), [3-D](../packages/geohawk-maxwell/tutorials/maxwell/forward_3d.py) | [poststack_rtm](../packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.py), [3-D](../packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_3d.py) | 2-D (not in this release), 3-D (not in this release) | 2-D (not in this release), 3-D (not in this release) | 2-D (not in this release), 3-D (not in this release) | lib | lib | lib |
| telegrapher | [forward](../packages/geohawk-telegrapher/tutorials/telegrapher/forward.py), [GPR profile](../packages/geohawk-telegrapher/tutorials/telegrapher/profile_and_hyperbolas.py) | [poststack_rtm](../packages/geohawk-telegrapher/tutorials/telegrapher/poststack_rtm.py) | lib | lib | lib | lib | lib | lib |

What the verbs do, in one line each:

* `forward_propagation` (short name `fwd`): a forward simulation; inject sources, record receivers,
  snapshots or boundary bands, in any combination.
* `poststack_rtm`: post-stack reverse-time migration of zero-offset data (the "exploding reflector"
  picture, half the velocity).
* `boundary_wavefield_reconstruction`, `checkpoint_wavefield_reconstruction`,
  `hybrid_wavefield_reconstruction`: rebuild the source wavefield backwards in time, from a saved band
  of cells next to the absorbing layer, from saved full snapshots, or from both. Imaging needs the
  source wavefield in reverse time order, and storing all of it costs too much memory.
* `adjoint_propagation`: the exact transpose of the forward simulation (data -> sources).
* the time- and frequency-domain Jacobians (`build_time_jacobian`, `build_*_frequency_jacobian` in
  each engine's `jacobian_time.py` / `jacobian_frequency.py`): how the recorded data change when the
  material model changes a little, the building block of full-waveform inversion.

Outside the seven engines: model_generation/model_conversion (not in this release)
builds a GPR permittivity model from a seismic velocity model.

Kirchhoff migration (ray-based, not a wave-equation engine): kirchhoff/migration (not in this release)
migrates a zero-offset GPR profile over topography from traveltimes alone (no wave simulation): straight-ray
traveltimes, eikonal traveltimes, traveltime tables and the `KirchhoffOperator`, four routes to one image.

## Constant density or variable density: `acoustic` vs `acoustic_vd`

GeoHawk has two acoustic engines, and they differ in what can reflect a wave. `AcousticDevito` solves
the constant-density wave equation (1/c^2) d2p/dt2 = Laplacian(p) + source: the density has dropped
out of the equation, so only a change of the velocity c can make a reflection. The engine refuses a
density model that varies (it raises `NotImplementedError` rather than ignore it). `AcousticVDDevito`
solves the first-order system dp/dt = -rho c^2 div(v), dv/dt = -(1/rho) grad(p), with velocity and
density as two separate material fields. An interface then reflects with the full normal-incidence
coefficient R = (Z2 - Z1)/(Z2 + Z1) of the impedance Z = rho c.

The difference matters where the density changes more than the velocity. Take two breast tissues,
fat (rho = 937 kg/m^3, c = 1470 m/s) against fibroglandular tissue (rho = 1040 kg/m^3, c = 1515 m/s).
With both changes R = 0.067; with the velocity change alone (all a constant-density engine can see),
R = 0.015, 4.4 times too weak. For an interface where only the density changes, the constant-density
picture gives R = 0: there is nothing to reflect. The factor is different at every interface, so it
cannot be corrected afterwards. Use `acoustic` when the density is (nearly) constant, for example
in many seismic velocity-only studies, because it is cheaper (one field instead of three or four).
Use `acoustic_vd` when density contrasts carry the reflections. The tutorials of both engines
are built the same way (same survey, same checks), so you can compare them side by side.

## The "Try" cell at the end of a tutorial

A tutorial may end with a markdown cell headed **Try**: three open questions, often taken from the
former student examples. They tell you which number to change, what to predict BEFORE running it,
and what to look for afterwards. They are exercises, not checks: nothing in a Try cell is run by the
tutorial or tested anywhere, so a "wrong" answer there never produces a `CHECK ... FAIL`. If you
change the model for a Try question, expect some of the tutorial's own CHECK lines to fail. Their
thresholds were fixed for the model as written.
