# Greedy cavity experiment (2D Navier–Stokes, regularized lid-driven cavity)

| File | Content |
|---|---|
| `cavity_greedy.py` | thin experiment script (settings block at the top): one velocity kernel DIAG / DIV, Gaussian or Matern, f-greedy and/or geometric greedy |
| `cavity_model.py` | problem data and finite element reference (`RegularizedCavity`), test monitor, `solve`, optional shape-parameter search, video; kernels and figures come from `../taylor_green/model.py` |
| `cavity_search.py` | parallel shape-parameter search for both families (one process per triple); stores `Res_V`, three further validation residuals and the errors against the reference, a restarted search skips finished runs |
| `_paths.py` | puts `examples/common`, `src` and `../taylor_green` on `sys.path` |

```bash
python fem/cavity.py                               # in .venv-fenics, optional: writes the reference
cd examples/greedy/cavity && python cavity_greedy.py
```

Viscosity `nu` (Re = 1 / nu), `ramp_time` and final time `T` are set in `cavity_greedy.py`. The reference is only
used to measure the errors and for the figures. It is picked by these three values from `fem/output/`, e.g.
`cavity_ramp0.1_Re100_T1.npz`; to get one, run `fem/cavity.py` with the same values. Without it the experiment
runs the same, but all errors are NaN and the error plots stay empty. Reading it needs no FEniCS. Test and
plot times must be among its exported times (41 equidistant times by default).

The lid starts smoothly: its velocity is multiplied by `1 - exp(-(t / ramp_time)^2)`, so the data match at
t = 0. `ramp_time = 0` is the
impulsive start (the pressure is then unbounded as t -> 0). The reference has no pressure at t = 0, so
`Err_p` uses the test times t > 0 only. In the figure of the errors over time, the velocity value at
t = 0 is an absolute error, because the reference is zero there.
