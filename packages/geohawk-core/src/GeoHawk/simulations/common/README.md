# `GeoHawk.simulations.common`

Code shared by several engines, one module per capability.

`capabilities.py` assembles each engine class from the capability modules that exist.

`engine_registry.py` says which of the seven engines are installed and loads one engine module by name
(`engine_module('maxwell', 'forward')`); the cross-engine tests use it to skip, by name, the engines that are absent.

---
This text was the docstring of this folder's `__init__.py` until 2026-10-23. That file is now
empty (licence header only): GeoHawk is being split into several installable parts, and two of
them (for example an engine and its inversion add-on) will put files into this same folder. A
folder shared that way must not carry code or text in its `__init__.py` (plan: toolbox P1-c).
