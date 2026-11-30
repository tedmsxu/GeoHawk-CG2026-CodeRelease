# `GeoHawk.simulations.telegrapher`

The telegrapher engine (one scalar electric field with conduction loss).

One module per capability. `forward.py` holds the engine class `TelegrapherDevito`
and forward modelling; every other module adds one capability. A release of GeoHawk may
leave some of them out; see `GeoHawk.simulations.common.capabilities`.
