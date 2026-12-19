# Greedy experiments

Experiments of the Numerical Experiments chapter (cyclic f-greedy and geometric greedy). The
methods are in `src/greedy.py`, `src/stokes_greedy.py` and `src/navier_stokes_greedy.py`; the
problem definitions, collocation grids and plot style are shared with the full-collocation
experiments in `examples/common/`.

Each script starts with `import _paths` (puts `examples/common` and `src` on `sys.path`), like the
scripts in `examples/collocation/`. Each experiment has its own subfolder (e.g. `stokes/`) with its
scripts and an `output/<profile>/` folder for its data, results and figures.

## Kernel choice and error measures (thesis Section "Error measures and kernel shape parameters")

`src/shape_parameters.py` lets an experiment either set its kernel by hand or choose the shape
parameters as in the thesis (grid search, smallest final training residual `Res` for the given
`M_max`, Cholesky breakdowns excluded). `src/error_measures.py` has the test set
`Omega_test = T_test x X_test` and the test errors `Err_u`, `Err_p`, `Err_div`, plus `Res_A`, `Res`.
Factors: `u` (velocity, `eps_u`), `p` (pressure, `eps_p`), `t` (temporal factor, `eps_t`);
Navier–Stokes uses all three, Stokes `u, p`, Burgers `u, t`.

```python
import _paths
from error_measures import TestErrors, box_test_set
from greedy import CyclicGreedy
from navier_stokes_greedy import NavierStokesGreedyProblem
from shape_parameters import KernelSpec, resolve_kernel

# Settings: either fixed parameters ...
spec = KernelSpec(velocity="divfree", family="Matern", eps=dict(u=3.0, p=4.0, t=2.0))
# ... or a search grid (one family for all factors, as in the thesis)
spec = KernelSpec(velocity="divfree", family="Matern",
                  search=dict(u=[2, 3, 4], p=[2, 4, 6], t=[2, 3, 4]))

make_problem = lambda kernel: NavierStokesGreedyProblem(kernel, f, g, u0, XL, XB, X0,
                                                        gn_options=dict(mode="armijo", max_iter=50))
choice = resolve_kernel(spec, dim=2, nu=nu, make_problem=make_problem, M_max=1000,
                        rule="fgreedy", cache="results/shape_search_matern.json",
                        cache_key=dict(grid=(9, 4)))   # anything that make_problem depends on
print(choice.describe())                                # and choice.search.table() after a search

test_set = box_test_set(lows, highs, n_space=1000, n_boundary=200, n_times=11, t_max=1.0, seed=0)
errors = TestErrors(test_set, u_exact, p_exact, kernel=choice.kernel)   # Err_div: componentwise only
result = CyclicGreedy(make_problem(choice.kernel), "fgreedy", M_max=1000,
                      monitor=errors, monitor_every=10).run()
M, err_u, res = result.history("M"), result.history("err_u"), result.history("res_all")
```

With a fixed spec, `resolve_kernel` only builds the kernel (`make_problem`, `M_max` are not needed).
For kernels a `KernelSpec` cannot build (e.g. `W = Phi_diff`, Matern generators of another order),
pass `build_kernel=lambda eps: ...` (eps: dict `u`, `p`, `t` -> value) to `resolve_kernel` or
`search_shape_parameters`; the spec then only gives the grids and the labels. With
`make_validation` (kernel -> the same greedy problem on validation points, e.g. from
`grids.random_box` / `grids.random_space_time_cylinder`) the search chooses by the validation
residual `Res_V` (the same residuals at random points off the candidate grids) instead of `Res`.
The experiment scripts use this through `model.search_parameters` (their own `model.build_kernel`):
set `optimize_parameters = True` in the settings block to replace the tabulated shape parameters by
the search over `search_grid` (stored in `<experiment>/output/shape_search/` and reused), and
`validation = dict(n_interior, n_boundary[, n_initial], seed)` to choose by `Res_V` (`None`: by
`Res`; searches with validation set are stored with suffix `_val`). Defaults: all three with
validation set (their tables were chosen by `Res_V`; Stokes and Taylor--Green per selection rule).
A hand-set kernel may also mix families per factor, e.g. `family=dict(u="Matern", p="Matern",
t="Gaussian")`. Stationary Stokes: `resolve_kernel(..., time=False)`, `box_test_set` without
`n_times`; Burgers: `pressure=False`, `TestErrors(test_set, u_ref)` without a pressure.

## Experiments

| Folder | Experiment |
|---|---|
| `stokes/` | greedy Stokes, localized vortex (`stokes_greedy.py`, shared driver `model.py`): DIAG / DIFF / DIV x Gaussian / Matern, f-greedy / geometric greedy, see `stokes/README.md` |
| `taylor_green/` | greedy Navier–Stokes, Taylor–Green vortex (`taylor_green_greedy.py`): DIAG / DIV x f-greedy / geometric greedy, see `taylor_green/README.md` |
| `burgers/` | greedy viscous Burgers equation of Chen et al. (`burgers_greedy.py`): Gaussian / Matern x f-greedy / geometric greedy, see `burgers/README.md` |
