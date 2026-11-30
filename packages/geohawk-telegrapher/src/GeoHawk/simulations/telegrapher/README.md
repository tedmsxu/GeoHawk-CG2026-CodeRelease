# `GeoHawk.simulations.telegrapher`

The telegrapher engine (one scalar electric field with conduction loss).

One module per capability. `forward.py` holds the engine class `TelegrapherDevito`
and forward modelling; every other module adds one capability. A release of GeoHawk may
leave some of them out; see `GeoHawk.simulations.common.capabilities`.

---
This text was the docstring of this folder's `__init__.py` until 2026-10-23. That file is now
empty (licence header only): GeoHawk is being split into several installable parts, and two of
them (for example an engine and its inversion add-on) will put files into this same folder. A
folder shared that way must not carry code or text in its `__init__.py` (plan: toolbox P1-c).
