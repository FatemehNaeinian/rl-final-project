# Dev-seed tuning runs (report protocol)

100 dev seeds (200-299) per density; same seeds and order in every run. Collisions are not terminal.

| file prefix | configuration |
|---|---|
| `idm_v0` | IDM baseline |
| `mpc_v0` | first MPC on this protocol: spawn-lane route, 3.0 m/s^2 corner speed, 0.5 m road margin, w_road 500, 80 ms wall-clock IPOPT cap |
| `mpc_cand1` | v0 + middle-lane route, 1.5 m/s^2, 0.8 m margin, w_road 2000, IPOPT cap 60 iterations (0.5 s wall-clock safety net) |
| `mpc_term2` | cand1 + terminal cost w_terminal = 2 (**final configuration**, the code defaults) |
| `mpc_term5` | cand1 + terminal cost w_terminal = 5 |
| `mpc_latm04` | cand1 + traffic ellipse margin_lat 0.4 (instead of 0.8) |
| `mpc_iter25` | cand1 + IPOPT max_iter 25 |

These runs reused one environment for all seeds of a density. MetaDrive's reset() does not clear all physics
state, so an episode depended very slightly on the ones before it; the final evaluation (results/test) uses a fresh
environment per episode instead.
