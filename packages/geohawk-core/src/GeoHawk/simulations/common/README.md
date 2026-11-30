# `GeoHawk.simulations.common`

Code shared by the engines.

| File | Contents |
|---|---|
| `capabilities.py` | assembles each engine class from the method modules present in this release |
| `engine_registry.py` | says which engines are installed and loads an engine module by name (`engine_module('maxwell', 'forward')`); the tests use it to skip, by name, engines that are absent |
| `forward_utils.py` | what a forward run stores so that its wavefield can be rebuilt backwards in time |
| `wavefield_reconstruction.py`, `adjoint.py` | shared reverse-time machinery, imported by the modules above; the engine methods built on it (wavefield reconstruction, adjoint propagation) are not part of this release |
| `poststack_rtm.py` | post-stack RTM helpers shared by the engines |
