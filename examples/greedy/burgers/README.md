# Greedy Burgers experiment (1D viscous Burgers equation, Chen et al.)

| File | Content |
|---|---|
| `burgers_greedy.py` | thin experiment script (settings block at the top): Gaussian or Matern, f-greedy and geometric greedy; Gaussian shape parameters chosen by the search with validation set (`optimize_parameters`, `validation`; results table in the script), Matern ones of `examples/collocation/burgers/burgers_chen.py` (not tuned yet) |
| `model.py` | shared driver: `build_kernel` (space–time kernel without pressure), `TestMonitor` (space–time test mesh, Cole–Hopf reference), `solve` (cyclic greedy via `NavierStokesGreedyProblem` with d = 1), `evaluate` (errors, convergence, selection, field plots) |
| `_paths.py` | puts `examples/common` and `src` on `sys.path` |

```bash
cd examples/greedy/burgers
python burgers_greedy.py
```

Problem: Chen, Hosseini, Owhadi & Stuart, Section 3.5.2: `u_t + u u_x - nu u_xx = 0` on `[-1, 1] x [0, 1]`, `nu = 0.02`,
`u(t, +-1) = 0`, `u(0, x) = -sin(pi x)` (`flow_problems.BurgersSine`, Cole–Hopf reference from `burgers_reference.py`).
Candidate grids: a uniform `n_space x n_time` space–time grid (default `80 x 60`; momentum, lateral boundary x = ±1), closure grid at t = 0 (initial).
`M_max` counts scalar functionals; the paper's M counts points (M_Omega = 5/6 M interior points with 3 functionals each), so its M corresponds to `M_max = 8/3 M`: Table 2, M = 600 / 1200 / 2400 / 4800 -> `M_max` = 1600 / 3200 / 6400 / 12800 (default 6400 = Figure 3).
Cycle `(Lt, B, Lt, B0)`; every recovery is Gauss–Newton started at `Lambda~_k(s_{k-1})`.

Nothing is written unless `save_figures = True`; figures then go to `output/experiments/`.
