# Kernel collocation and nonlinear optimal recovery for the Stokes and Navier–Stokes equations

Code accompanying the thesis *Nonlinear optimal recovery for the Navier–Stokes
equations in reproducing kernel Hilbert spaces* (chapters "Optimal Recovery for the
Stokes Equations" and "Nonlinear Optimal Recovery for the Navier–Stokes Equations").
The joint kernel is `K((t,x),(t',x')) = psi(t-t') diag(W(x-x'), phi_p(x-x'))` with

* `W = phi_u I_d` (**diagonal**, any `d >= 1`; incompressibility collocated at `X_D`), or
* `W = Phi_div` (**divfree**, `d >= 2`): the Fourier-projected kernel
  `(phi - h) I + (d h - phi) z z^T / r^2` (radial average `h`). It keeps the native-space
  norm of `phi_u I_d`; it is *not* the differential kernel `(-Delta I + grad grad^T) phi_u`.

Stationary problems use `psi = 1`; `pressure=None` removes the pressure (Burgers,
used as a 1D test case of the Navier–Stokes recovery).

## Repository layout

```
├── README.md
├── requirements.txt
├── thesis.tex
├── src/
│   ├── kernels.py            temporal kernels psi (Gaussian, IMQ, Matern_7_2, Wendland_C6),
│   │                         radial generators, DiagonalVelocityKernel, DivergenceFreeVelocityKernel,
│   │                         RadialScalarKernel, VelocityPressureKernel.block(row_type, X, col_type, Y)
│   │                         (types L momentum, V value, D divergence, G gradient, P pressure)
│   ├── grids.py              equidistant box / space–time cylinder grids
│   ├── optimal_recovery.py   functional groups, Gram assembly, SPD (Cholesky) solver,
│   │                         Gauss–Newton (modes 'full' and 'armijo')
│   ├── stokes.py             StokesCollocation (stationary and unsteady Stokes)
│   └── navier_stokes.py      NavierStokesRecovery (Navier–Stokes, and Burgers for d = 1)
├── examples/                 one runnable file per experiment
│   ├── stokes_2d.py
│   ├── navier_stokes_2d_taylor_green.py
│   ├── burgers_1d.py
│   ├── burgers_gn_comparison.py
│   ├── burgers_reference.py  Cole–Hopf reference + accuracy check
│   ├── flow_model.py         shared driver (kernels, Gauss–Newton runs, error measures)
│   ├── flow_plots.py         figures and videos
│   └── figures/              output of the examples
└── tests/                    pytest suite (kernels vs. sympy and thesis formulas, solvers, examples)
```

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3 with NumPy, SciPy and Matplotlib (pytest and SymPy for the tests).
Videos are written as MP4 if ffmpeg is installed, otherwise as GIF.

## Kernels

Kernel derivatives are written in `s = |z|^2` (`phi(z) = f(s)`); all derivative
tensors are polynomials in `z` with coefficients `f^(k)(s)`, so the coincident-point
limits (also for `t != t'`) are exact without case distinctions. The temporal factor
enters only through `K_AC = psi K^S_AC + [A=L] psi' K^S_VC - [C=L] psi' K^S_AV - [A=L][C=L] psi'' K^S_VV`,
reusing the spatial Stokes blocks `K^S`. Currently the Gaussian is the available spatial generator;
the temporal factor can be a Gaussian, IMQ, Matérn-7/2 or Wendland C6 kernel (`kernel_time`).

## Running

```bash
python -m pytest tests -q                         # ~60 s
cd examples
python stokes_2d.py                               # both velocity kernels
python burgers_1d.py                              # nu = 0.1, full steps and Armijo
python navier_stokes_2d_taylor_green.py           # both kernels x both strategies
python burgers_reference.py                       # reference accuracy check only
python burgers_gn_comparison.py                   # Gauss–Newton strategies over nu (~1 min)
```

Each file starts with a settings block (kernel, shape
parameters, point counts, Gauss–Newton strategies, ...); edit it and rerun.
Figures are shown and saved to `examples/figures/` (`save_figures = False` to only
show them). With `make_video = True` (default) the time-dependent examples also write
an MP4 video of the solution (GIF if ffmpeg is not installed). Plot labels use the
thesis notation: `s_M = (s_{u,M}, s_{p,M})` is the recovered velocity and pressure,
`s^0_{p,M}` the pressure with its spatial mean removed, `u` and `p` the exact solution.

| Example | Figures | Video |
|---|---|---|
| `stokes_2d.py` | `stokes_2d_solution` (speed/streamlines, pressure, points), `stokes_2d_errors` (velocity, pressure and divergence error maps, both kernels) | – (stationary) |
| `burgers_1d.py` | `burgers_1d_solution` (space–time field, error map, snapshots vs. Cole–Hopf, l2 error over time), `burgers_1d_convergence` (merit, step norm, error, step length per iteration) | `burgers_1d_solution.mp4` (prediction vs. reference, error) |
| `burgers_gn_comparison.py` | `burgers_gn_comparison_histories`, `burgers_gn_comparison_summary` (iterations/time/error over nu, merit along the first step) | `burgers_gn_comparison_solutions.mp4` (all viscosities) |
| `navier_stokes_2d_taylor_green.py` | `tg_solution`, `tg_errors_time`, `tg_error_maps`, `tg_convergence` | `tg_solution.mp4` (velocity and pressure: prediction, exact, error) |

### Gauss–Newton: full steps vs. Armijo (Burgers, 31 x 15 grid, eps_s = 10, eps_t = 8)

| nu | full (z~0 = 0) | Armijo (z~0 = 0) | Armijo (z~0 = linear recovery) | rel. L2 error |
|---|---|---|---|---|
| 0.1  | 7 it, 0.15 s | 45 it, 0.8 s | 4 it, 0.1 s | 1.16e-2 |
| 0.05 | 8 it, 0.16 s | 540 it, 10 s | 13 it, 0.25 s | 2.67e-2 |
| 0.02 | 11 it, 0.22 s | 3221 it, 72 s | 34 it, 0.6 s | 6.16e-2 |
| 0.01 | 15 it, 0.28 s | 2821 it, 64 s | 23 it, 0.4 s | 1.03e-1 |

All runs that converge reach the same minimizer (relative distance of z~ below 1e-6); the error
column is the same for every strategy and is limited by the discretization. From z~ = 0 the merit along
the Gauss–Newton direction drops by at most 4–9 % (at alpha ~ 0.03–0.07) and is 1e3–1e4 times
Phi(0) at alpha = 1 (Phi is quartic along a line because P~ is quadratic). Armijo therefore accepts
only short steps (median alpha ~ 1e-3 at nu = 0.02), while full steps pass through merit values
up to 1e11 and still converge. Starting Armijo from the linear recovery avoids this.
(The 540–3221 iteration counts come from `max_iter = 20000`; the default cap of 500 stops earlier.)

Notes. Gaussian Gram matrices become numerically singular for small shape
parameters or fine grids (Cholesky then fails with a message); the divergence-free
Gram matrix is markedly worse conditioned than the diagonal one at the same points.
An optional relative `nugget` regularization exists but is off in all reported runs.
Started from `z~ = 0`, Armijo-damped Gauss–Newton can need many short steps
(Burgers: ~45 at the default setting), whereas full steps pass through large merit
values and converge in a few iterations; both reach the same minimizer.
The Armijo mode also stops with `converged_merit` when the predicted decrease is below
the floating-point resolution of the merit function.
