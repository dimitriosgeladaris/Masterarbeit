# Greedy Stokes experiment: localized vortex

    q(t) = t^2 (1-t)^2,   E = exp(-gamma ((x-a)^2 + (y-b)^2)),   psi = q(x) q(y) E,
    u = C_u (d_y psi, -d_x psi),   p = C_p (x-a) E + C,
    f = -nu Delta u + grad p,   u = 0 on the boundary,

with gamma and (a, b) set in `stokes_greedy.py` (gamma = 50, (a, b) = (0.5, 0.5); defaults of
`flow_problems.StokesVortex`: gamma = 100, (a, b) = (0.3, 0.7)). f is evaluated exactly via
psi = F(x) G(y), F(t) = q(t) exp(-gamma (t-a)^2), G(t) = q(t) exp(-gamma (t-b)^2):
d_y Delta psi = F'' G' + F G''', d_x Delta psi = F''' G + F' G''. By default
C_u = 1 / max |grad psi| (over the closed square) and C_p = sqrt(2 gamma e), so that
||u||_inf = ||p||_inf = 1 (C = 0).

| File | Content |
|---|---|
| `stokes_greedy.py` | thin experiment script (settings block at the top): `gamma`, `center`, `C_u`, `C_p`, one kernel DIAG, DIFF or DIV, Gaussian or Matern, f-greedy and geometric greedy; shape parameters `(eps_u, eps_p)` per kernel and selection rule chosen by the search of the thesis with validation set (smallest final validation residual Res_V of that rule's greedy, breakdowns excluded; gamma = 50, (a, b) = (0.5, 0.5), n_grid = 100, M_max = 500; results table in the script; `optimize_parameters = True` reruns or reloads the stored searches in `output/shape_search/`) |
| `model.py` | shared driver: `build_kernel`, `TestMonitor`, `solve` (cyclic greedy), `search_parameters` (shape-parameter search, `src/shape_parameters.py`), `evaluate` (errors, convergence and field plots; for the greedy steps `selection_steps` of the script the point selection of the f-greedy: momentum residual, selected points and next point) |
| `_paths.py` | puts `examples/common` and `src` on `sys.path` (`src` first, so that `src/stokes_greedy.py` is imported and not the experiment script of the same name) |

The problem is in `examples/common/flow_problems.py` (`StokesVortex`); the full-collocation
counterpart is `examples/collocation/stokes/stokes_collocation.py`.

```bash
cd examples/greedy/stokes
python stokes_greedy.py
```

Nothing is written unless `save_figures = True`; figures then go to `output/experiments/`.
