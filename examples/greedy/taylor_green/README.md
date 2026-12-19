# Greedy Taylor–Green experiment (2D Navier–Stokes)

| File | Content |
|---|---|
| `taylor_green_greedy.py` | thin experiment script (settings block at the top): one velocity kernel DIAG / DIV, Gaussian or Matern, f-greedy and geometric greedy; shape parameters `(eps_u, eps_p, eps_t)` per kernel and selection rule chosen by the search of the thesis (smallest final validation residual Res_V of that rule's greedy, breakdowns excluded; stored searches in `output/shape_search/` (suffix `_val`), `optimize_parameters = True` reruns or reloads them; the table in the file also lists the former f-greedy Res choices) |
| `compare_kernels.py` | both kernels (DIAG, DIV) x families (Gaussian, Matern) x rules with the shape parameters of `taylor_green_greedy.py` (per rule): summary table, convergence per rule, functional selection |
| `model.py` | shared driver: `build_kernel` (space–time kernel), `TestMonitor` (space–time test mesh), `solve` (cyclic greedy via `NavierStokesGreedyProblem`), `evaluate` (errors, convergence, selection, errors over time, field plots) |
| `_paths.py` | puts `examples/common` and `src` on `sys.path` |

```bash
cd examples/greedy/taylor_green
python taylor_green_greedy.py
```

Problem: `flow_problems.TaylorGreen(nu=0.025, n_cells=2)`, as in `examples/collocation/taylor_green/taylor_green_collocation.py`.
Candidate grids: `n_space^2` spatial grid x `n_time` levels in (0, 1] (momentum, lateral boundary), closure grid at t = 0 (initial).
Every recovery is Gauss–Newton started at `Lambda~_k(s_{k-1})`.

Nothing is written unless `save_figures = True`; figures then go to `output/experiments/` (`taylor_green_greedy.py`) or `output/comparison/` (`compare_kernels.py`, plus a CSV table).
