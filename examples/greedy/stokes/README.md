# Greedy Stokes experiment

| File | Content |
|---|---|
| `stokes_greedy.py` | thin experiment script (settings block at the top, as in greedy_Forschungsarbeit): one kernel DIAG / DIFF / DIV, Gaussian or Matern, f-greedy and geometric greedy; shape parameters per kernel chosen by the search of the thesis (smallest final training residual Res of the f-greedy, breakdowns excluded); `optimize_parameters = True` reruns or reloads that search over `search_grid` |
| `compare_kernels.py` | all kernels (DIAG, DIFF, DIV) x families (Gaussian, Matern) x rules with the tuned shape parameters: summary table, convergence per rule, functional selection |
| `model.py` | shared driver: `build_kernel`, `TestMonitor`, `solve` (cyclic greedy), `search_parameters` (shape-parameter search, `src/shape_parameters.py`), `evaluate` (errors, convergence and field plots) |
| `_paths.py` | puts `examples/common` and `src` on `sys.path` |

```bash
cd examples/greedy/stokes
python stokes_greedy.py
```

Nothing is written unless `save_figures = True`; figures then go to `output/experiments/` (`stokes_greedy.py`) or `output/comparison/` (`compare_kernels.py`, plus a CSV table).

The stored searches behind the table of `stokes_greedy.py` (fine grids `search_grid`, M_max = 300, n_grid = 70) are in `output/shape_search/`; with other settings the search runs again (about 3 s per pair).
