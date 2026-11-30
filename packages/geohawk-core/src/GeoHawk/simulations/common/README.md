# `GeoHawk.simulations.common`

Code shared by several engines, one module per capability.

`capabilities.py` assembles each engine class from the capability modules that exist.

`engine_registry.py` says which of the seven engines are installed and loads one engine module by name
(`engine_module('maxwell', 'forward')`); the cross-engine tests use it to skip, by name, the engines that are absent.
