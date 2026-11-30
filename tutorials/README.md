# GeoHawk tutorials

Each tutorial is one Python file in [Jupytext "percent" format](https://jupytext.readthedocs.io/en/latest/formats-scripts.html)
(`# %%` marks a code cell, `# %% [markdown]` a text cell) and, next to it, the same tutorial as an
executed Jupyter notebook (`.ipynb`) with its printed output and figures. The `.py` file is the source;
the notebook is generated from it by `tutorials/tools/py_to_ipynb.py`:

    python tutorials/tools/py_to_ipynb.py packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py

(This needs `nbformat`, `nbclient` and `ipykernel` in addition to GeoHawk.)

The tutorials live inside the library part they teach, in `packages/<part>/tutorials/<engine>/`. Run
one from the top folder of this repository after installing GeoHawk as the top-level README describes,
for example

    python packages/geohawk-telegrapher/tutorials/telegrapher/forward.py

Figures and `.npz` data go to `tutorials/_out/<engine>/`. Each tutorial runs on an NVIDIA GPU when a
usable card and the `nvc` compiler are found, and on the CPU otherwise; set
`GEOHAWK_TUTORIAL_DEVICE=cpu` (or `gpu`) to choose. The first cell of every tutorial states its
measured run time.

The output stored in a notebook comes from its last run, made before the library was arranged into the
parts of `packages/`: a line such as `GeoHawk imported from: src/GeoHawk` there names the older folder.
Running the tutorial again prints the folder in use.

Every tutorial checks itself. It prints lines `CHECK <name> OK` or `CHECK <name> FAIL`, each with the
measured number next to its threshold, and the text explains where each threshold comes from.

## The engines and their tutorials

The four engines of this release work the same way: you build an engine from a grid, a material model
and an absorbing boundary, and then call the same methods on it, with sources and receivers passed as
lists of channels. The physics is in the material model and the equation; the methods are the same.

| Engine (class) | What it solves; the material parameters it needs |
|---|---|
| `maxwell` (`MaxwellDevito`) | Maxwell's equations, 3-D or 2-D TM (ground-penetrating radar); permittivity, permeability, conductivity |
| `telegrapher` (`TelegrapherDevito`) | one scalar electromagnetic wave equation with conduction loss; permittivity, permeability, conductivity |
| `acoustic` (`AcousticDevito`) | the constant-density acoustic wave equation for the pressure; velocity |
| `elastic_iso` (`ElasticDevito`) | isotropic elastic waves (P and S) in velocity-stress form; P velocity, S velocity, density |

| Engine | Forward modelling (`forward_propagation`) | Post-stack RTM (`poststack_rtm`) |
|---|---|---|
| maxwell | [2-D TM](../packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py), [3-D](../packages/geohawk-maxwell/tutorials/maxwell/forward_3d.py) | [2-D TM](../packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.py), [3-D](../packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_3d.py) |
| telegrapher | [forward](../packages/geohawk-telegrapher/tutorials/telegrapher/forward.py), [GPR profile](../packages/geohawk-telegrapher/tutorials/telegrapher/profile_and_hyperbolas.py) | [poststack_rtm](../packages/geohawk-telegrapher/tutorials/telegrapher/poststack_rtm.py) |
| acoustic | [forward](../packages/geohawk-acoustic/tutorials/acoustic/forward.py) | [poststack_rtm](../packages/geohawk-acoustic/tutorials/acoustic/poststack_rtm.py) |
| elastic_iso | [forward](../packages/geohawk-elastic/tutorials/elastic_iso/forward.py) | [poststack_rtm](../packages/geohawk-elastic/tutorials/elastic_iso/poststack_rtm.py) |

What the two methods do:

* `forward_propagation` (short name `fwd`): a forward simulation; inject sources and record receiver
  traces, snapshots or slices, in any combination.
* `poststack_rtm`: post-stack reverse-time migration of zero-offset data (the "exploding reflector"
  picture, with half the propagation velocity).

## The "Try it yourself" cells

Some tutorials end with a text cell headed **Try it yourself**: open questions that tell you which number to
change, what to predict before running it, and what to look for afterwards. They are exercises, not
checks: nothing in a Try cell is run by the tutorial or tested anywhere. If you change the model for a
Try question, expect some of the tutorial's own CHECK lines to fail, because their thresholds were set
for the model as written.
