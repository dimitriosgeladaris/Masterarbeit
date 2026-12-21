# Greedy cavity experiment (2D Navier–Stokes, regularized lid-driven cavity, Re = 100)

| File | Content |
|---|---|
| `cavity_greedy.py` | thin experiment script (settings block at the top): one velocity kernel DIAG / DIV, Gaussian or Matern, f-greedy and/or geometric greedy |
| `cavity_model.py` | problem data and finite element reference (`RegularizedCavity`), test monitor, `solve`, optional shape-parameter search, video; kernels and figures come from `../taylor_green/model.py` |
| `_paths.py` | puts `examples/common`, `src` and `../taylor_green` on `sys.path` |

```bash
python fem/cavity.py                               # in .venv-fenics: writes the reference, figures and video
cd examples/greedy/cavity && python cavity_greedy.py
```

The reference `fem/output/cavity_ramp0.1_Re100_T1.npz` is only used to measure the errors and for the figures;
its viscosity, final time and ramp time are those of the experiment. Reading it needs no FEniCS. Test and plot
times must be among its exported times (41 equidistant times by default).

The lid starts smoothly: its velocity is multiplied by `1 - exp(-(t / ramp_time)^2)`, so the data match at
t = 0. `ramp_time` is set in `fem/cavity.py` and stored in the reference file; `ramp_time = 0` is the
impulsive start (the pressure is then unbounded as t -> 0). The reference has no pressure at t = 0, so
`Err_p` uses the test times t > 0 only. In the figure of the errors over time, the velocity value at
t = 0 is an absolute error, because the reference is zero there.
