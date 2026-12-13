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

All factors (`phi_u`, `phi_p` and `psi`) use one of the two radial generators of the thesis
(Table `div_free_radial_h`), with a shape parameter `r -> ep r`:

* **Gaussian** `phi(r) = exp(-r^2)` (Example `ex:div_free_gaussian`);
* **Matérn of minimal order** `tau = (d+5)/2` (Example `ex:div_free_matern`), Bessel order 5/2:
  `phi(r) = c_tau sqrt(pi/2) exp(-r) (r^2 + 3r + 3)`, i.e. `exp(-r)(r^2+3r+3)/15` for d = 2,
  `sqrt(pi/2) exp(-r)(r^2+3r+3)/48` for d = 3 and `sqrt(pi/2) exp(-r)(r^2+3r+3)/8` for d = 1
  (temporal factor, Burgers). It is C^4, exactly what the momentum x momentum blocks need.

Every example runs both generators (setting `generators`, shape parameters per generator in
`shape_parameters`) and writes its figures with the suffix `_gaussian` / `_matern`.

## Repository layout

```
├── README.md
├── requirements.txt
├── thesis.tex
├── src/
│   ├── kernels.py            radial generators GaussianProfile, MaternProfile (also used as the
│   │                         temporal factor psi, dim = 1), DiagonalVelocityKernel, DivergenceFreeVelocityKernel,
│   │                         RadialScalarKernel, VelocityPressureKernel.block(row_type, X, col_type, Y)
│   │                         (types L momentum, V value, D divergence, G gradient, P pressure)
│   ├── grids.py              equidistant box / space–time cylinder grids
│   ├── optimal_recovery.py   functional groups, Gram assembly, SPD (Cholesky) solver,
│   │                         Gauss–Newton (modes 'full' and 'armijo')
│   ├── differential_kernel.py  Wendland's differential kernel Phi_diff[phi] (comparison only),
│   │                         its Matérn generator of order (d+7)/2 (DifferentialMaternProfile),
│   │                         evaluation functionals A = Delta u, Q = grad p
│   ├── stokes.py             StokesCollocation (stationary and unsteady Stokes)
│   ├── navier_stokes.py      NavierStokesRecovery (Navier–Stokes, and Burgers for d = 1)
│   ├── greedy.py             cyclic f-greedy / geometric greedy with incremental Cholesky updates
│   ├── error_measures.py     test set, Err_u / Err_p / Err_div, training residuals Res_A, Res
│   ├── shape_parameters.py   KernelSpec (kernel set by hand or shape-parameter search by Res)
│   ├── stokes_greedy.py      greedy conditions and recovery for Stokes
│   └── navier_stokes_greedy.py  greedy conditions and recovery for Navier–Stokes and Burgers
├── examples/
│   ├── common/               shared by the full-collocation and greedy experiments
│   │   ├── flow_problems.py  problem definitions (domains, data, exact/reference solutions, grids)
│   │   ├── burgers_reference.py  Cole–Hopf reference + accuracy check
│   │   ├── flow_model.py     shared driver (kernels, Gauss–Newton runs, error measures)
│   │   └── flow_plots.py     figures and videos
│   ├── collocation/          full collocation: one runnable file per experiment
│   │   ├── stokes_2d.py
│   │   ├── navier_stokes_2d_taylor_green.py
│   │   ├── burgers_1d.py
│   │   ├── burgers_gn_comparison.py
│   │   ├── burgers_chen.py   Burgers setting of Chen et al. (2021), full steps vs. Armijo
│   │   ├── stokes_kernel_comparison.py  Phi_diff vs. Phi_div vs. phi I on Wendland's Stokes problem
│   │   ├── gn_merit_stop_comparison.py  full steps with the merit-based stop vs. Armijo (all problems)
│   │   ├── burgers_full_step_failure.py scan for Burgers cases where full steps fail
│   │   ├── burgers_armijo_safeguard.py  Burgers case where full steps cycle and Armijo converges
│   │   └── figures/          output of the full-collocation experiments
│   └── greedy/               greedy experiments (cyclic f-greedy, geometric greedy); see README.md there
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
`psi(theta) = f_t(theta^2)` enters only through
`K_AC = psi K^S_AC + [A=L] psi' K^S_VC - [C=L] psi' K^S_AV - [A=L][C=L] psi'' K^S_VV`,
reusing the spatial Stokes blocks `K^S`.

For the Matérn generator `f^(k)(s) = 2^-k D^k phi` (`D = (1/r) d/dr`) is evaluated in closed
form; for `k >= 3` it is singular at `s = 0`, but it multiplies monomials in `z` that vanish
there for every derivative tensor of order `<= 4`, which gives the exact limits. The radial
average `h` and its s-derivatives are `q^(k)(s) = int_0^1 t^(d-1+2k) f^(k)(s t^2) dt`, written
with the regularized incomplete gamma function (equal to the thesis' `h_{7/2}`, `h_4`, without
their cancellation at small `r`). Tensors that need more derivatives than the generator has
(`kernels.RadialProfile.smoothness`) are refused at coincident points.

Wendland's differential kernel `Phi_diff[phi] = (-Delta I + grad grad^T) phi` (comparison only,
`src/differential_kernel.py`) needs six derivatives of `phi` in the Stokes momentum x momentum
block, so the C^4 Matérn `(d+5)/2` cannot generate it. In the comparison it uses the Matérn
function of order `(d+7)/2` instead (`DifferentialMaternProfile`, Bessel order 7/2, C^6):
`phi(r) = c_tau sqrt(pi/2) exp(-r) (r^3 + 6r^2 + 15r + 15)`, i.e. `exp(-r)(r^3+6r^2+15r+15)/105`
for d = 2. Then `Phi_diff[phi_{9/2}]` and `Phi_div[phi_{7/2}]` both have velocity native spaces
of Sobolev order 7/2 (Wendland 2009, Corollary 3.5). The Gaussian family uses the same Gaussian
for all three velocity kernels. The pressure `phi_p` is Matérn `(d+5)/2` (7/2 in 2D) for all three
velocity kernels.

## Running

```bash
python -m pytest tests -q                         # ~3 min
cd examples/collocation
python stokes_2d.py                               # both velocity kernels
python burgers_1d.py                              # nu = 0.1, full steps and Armijo
python navier_stokes_2d_taylor_green.py           # both kernels x both strategies
python ../common/burgers_reference.py             # reference accuracy check only
python burgers_gn_comparison.py                   # Gauss–Newton strategies over nu (~2 min)
python stokes_kernel_comparison.py                # Phi_diff / Phi_div / phi I (~3 min)
python burgers_chen.py                            # Chen et al. setting (several minutes)
python gn_merit_stop_comparison.py                # stopping-rule comparison (~8 min)
python burgers_full_step_failure.py               # full-step failure scan (~2 min)
python burgers_armijo_safeguard.py                # full steps cycle, Armijo converges (~5 s)
```

All Gauss–Newton runs start at `z~^(0) = 0` (strategies `"full"` and `"armijo"`). The strategy
`"armijo_linear"` (Armijo started at the linear recovery, i.e. the first full Gauss–Newton
iterate) is still implemented but switched off in every script.

Each file starts with a settings block (kernel, shape
parameters, point counts, Gauss–Newton strategies, ...); edit it and rerun.
Figures are shown and saved to `examples/collocation/figures/` (`save_figures = False` to only
show them). With `make_video = True` (default) the time-dependent examples also write
an MP4 video of the solution (GIF if ffmpeg is not installed). Plot labels use the
thesis notation: `s_M = (s_{u,M}, s_{p,M})` is the recovered velocity and pressure,
`s^0_{p,M}` the pressure with its spatial mean removed, `u` and `p` the exact solution.

Every name below exists twice, with the suffix `_gaussian` and `_matern`.

| Example | Figures | Video |
|---|---|---|
| `stokes_2d.py` | `stokes_2d_solution` (speed/streamlines, pressure, points), `stokes_2d_errors` (velocity, pressure and divergence error maps, both kernels) | – (stationary) |
| `burgers_1d.py` | `burgers_1d_solution` (space–time field, error map, snapshots vs. Cole–Hopf, l2 error over time), `burgers_1d_convergence` (merit, step norm, error, step length per iteration) | `burgers_1d_solution` (prediction vs. reference, error) |
| `burgers_gn_comparison.py` | `burgers_gn_comparison_histories`, `burgers_gn_comparison_summary` (iterations/time/error over nu, merit along the first step) | `burgers_gn_comparison_solutions` (all viscosities) |
| `navier_stokes_2d_taylor_green.py` | `tg_solution`, `tg_errors_time`, `tg_error_maps`, `tg_convergence` | `tg_solution` (velocity and pressure: prediction, exact, error) |
| `burgers_chen.py` | `burgers_chen_comparison_<sampling>` (style of Chen et al., Figure 3) | – |

`stokes_kernel_comparison.py` writes `stokes_kernel_comparison_{convergence,kernels,error_maps}.png`
and the tables `stokes_kernel_comparison.md` (both generators in one file).
`gn_merit_stop_comparison.py` writes the table `gn_merit_stop_comparison.md`;
`burgers_armijo_safeguard.py` writes `burgers_armijo_safeguard_gaussian.png` (Gaussian only);
`burgers_full_step_failure.py` only prints its table.

### Results with both generators (default settings)

Relative L2 errors on the evaluation grids (pressure with the mean removed):

| Experiment | Gaussian | Matérn tau = (d+5)/2 |
|---|---|---|
| Stokes, n = 11, `phi I` / `Phi_div` (velocity) | 5.6e-3 / 1.1e-3 (eps = 3) | 3.0e-3 / 4.5e-4 (eps_u = 0.5, eps_p = 2) |
| Stokes, `phi I` / `Phi_div` (pressure) | 3.0e-2 / 1.0e-2 | 1.8e-2 / 6.2e-3 |
| Taylor–Green, `phi I` / `Phi_div` (velocity) | 5.2e-2 / 1.6e-2 (eps_t, eps_u, eps_p = 3, 5, 5) | 4.4e-2 / 1.2e-2 (6, 3, 6) |
| Taylor–Green, `phi I` / `Phi_div` (pressure) | 1.5e-1 / 8.0e-2 | 2.0e-1 / 1.8e-1 |
| Burgers nu = 0.1 (31 x 15 grid) | 1.16e-2 (eps_t, eps_x = 8, 10) | 1.76e-2 (8, 4) |
| Chen et al. setting, nu = 0.02, uniform grid | 9.2e-2 (full steps, stopped at 50 it.) | 1.06e-1 (converged, 13 it.) |
| Chen et al. setting, nu = 0.02, random points (paper) | 8.6e-4 (eps_x, eps_t = 20, 3) | 1.6e-2 (10, 8) |

Kernel comparison (Wendland's Stokes problem, `stokes_kernel_comparison.md`). Matérn: `Phi_div[7/2]`
and `Phi_diff[9/2]` (equal Sobolev order) behave almost identically. Both have observed orders of
about 2.9 in `||e_u||_inf`, 3.3 in `||e_u||_2` and 1.5 in `||Delta e_u||_2` (Wendland's `h^(tau-2)`),
and both stay factorizable up to h = 1/32. At h = 1/32, `||e_u||_inf` is 5.0e-4 for `Phi_div` and
5.6e-4 for `Phi_diff`; `Phi_diff` is about 3 times better conditioned. Gaussian: all three kernels
converge fast until the Gram matrices become singular beyond h = 1/12.

### Gauss–Newton: full steps vs. Armijo (Burgers, 31 x 15 grid)

`burgers_gn_comparison.py`, both strategies from z~ = 0, `max_iter = 500`.

Gaussian, eps_x = 10, eps_t = 8:

| nu | full | Armijo | rel. L2 error full / Armijo |
|---|---|---|---|
| 0.1  | 7 it, 0.14 s | 45 it, 0.8 s | 1.16e-2 / 1.16e-2 |
| 0.05 | 8 it, 0.15 s | 500 it (not converged), 8.6 s | 2.67e-2 / 6.96e-2 |
| 0.02 | 11 it, 0.19 s | 500 it (not converged), 8.7 s | 6.16e-2 / 4.63e-1 |
| 0.01 | 15 it, 0.25 s | 500 it (not converged), 9.0 s | 1.03e-1 / 5.31e-1 |

Matérn (tau = 3 in d = 1), eps_x = 4, eps_t = 8:

| nu | full | Armijo | rel. L2 error (both) |
|---|---|---|---|
| 0.1  | 6 it, 0.11 s | 6 it, 0.11 s | 1.76e-2 |
| 0.05 | 11 it, 0.19 s | 9 it, 0.15 s | 9.56e-2 |
| 0.02 | 21 it, 0.33 s | 17 it, 0.27 s | 3.80e-1 |
| 0.01 | 34 it, 0.51 s | 26 it, 0.40 s | 5.48e-1 |

With the Matérn generator both strategies reach the same minimizer (relative distance of z~
below 1e-6), and the error is limited by the discretization: the wide kernels (eps_x = 4, chosen
for nu = 0.1) resolve the steep fronts at small nu poorly on this grid. For the Gaussian, from
z~ = 0 the merit along the first Gauss–Newton direction drops by at most 4–9 % (at alpha ~
0.03–0.07) and is 1e3–1e4 times Phi(0) at alpha = 1 (Phi is quartic along a line because P~ is
quadratic). Armijo therefore accepts only short steps and does not converge within 500
iterations for nu <= 0.05, while full steps pass through merit values up to 1e11 and converge
in 7–15 iterations.

#### Stopping rule (`gn_merit_stop_comparison.py`)

Only the Armijo mode of `optimal_recovery.gauss_newton` stops with `converged_merit`; full
steps stop only on `||Delta|| <= tol (1 + ||z~||)`. Giving full steps the same merit-based stop
(a copy of the solver in the script; the core solver is unchanged) shows that the smaller
Armijo iteration counts above come from the stopping rule, not from the line search:

| Case | full | full + merit stop | Armijo |
|---|---|---|---|
| Burgers 31 x 15, Matérn, nu = 0.05 / 0.02 / 0.01 | 11 / 21 / 34 | 9 / 17 / 27 | 9 / 17 / 26 |
| Burgers 31 x 15, Gaussian, nu = 0.1 / 0.05 / 0.02 / 0.01 | 7 / 8 / 11 / 15 | 5 / 7 / 9 / 12 | 45 / 500* / 500* / 500* |
| Chen et al., Matérn, uniform / random | 13 / 23 | 10 / 9 | 10 / 9 |
| Chen et al., Gaussian, random | 7 | 7 | 50* |
| Chen et al., Gaussian, uniform | 50* (error 9.2e-2) | 50* (9.2e-2) | 50* (1.14e-1) |
| Taylor–Green, `phi I`, Gaussian / Matérn | 6 / 4 | 5 / 3 | 5 / 3 |
| Taylor–Green, `Phi_div`, Gaussian / Matérn | 4 / 4 | 4 / 3 | 4 / 3 |

(Iterations; * = stopped at `max_iter`.) Wherever Armijo had fewer iterations, it accepted
alpha = 1 in every step (two backtracking steps at Matérn nu = 0.02 and 0.01), so its iterates
equal the full-step iterates. With the same stopping rule Armijo never gives a smaller error
and saves at most one iteration (Matérn nu = 0.01). All converged runs agree to 3e-5 in z~.

#### When full steps fail (`burgers_full_step_failure.py`, `burgers_armijo_safeguard.py`)

On the default grids full steps never failed. On a coarse 16 x 8 grid they can: with the Gaussian,
eps_x = 7, eps_t = 3, u(0, x) = -sin(pi x) and nu = 0.02 (`burgers_armijo_safeguard.py`), the first
full step raises Phi from 3.7e3 to 2.8e7, and the iteration ends in a 2-cycle (Phi alternating
between 323717.69 and 323722.29, ||Delta|| = 16.98) with relative error 3.1e-1, also with the merit
stop and after 2000 iterations. Armijo converges to Phi = 14.45 in 145 iterations with error
7.7e-2. Near the minimizer Armijo accepts alpha = 0.5, i.e. the full step overshoots by about a
factor 2 (a large-residual effect), which explains both the cycle of full steps and the linear
convergence of Armijo. The scan in `burgers_full_step_failure.py` (amplitude A of
u(0, x) = -A sin(pi x), nu, grid, generator; reference by the scaling A u(A t, x) of the
Cole–Hopf solution with viscosity nu / A) finds similar 2-cycles for the Gaussian on the 16 x 8
grid with A = 2, 4 and nu = 0.02, but there both strategies have errors near 60–70 %.

Notes. Gaussian Gram matrices become numerically singular for small shape
parameters or fine grids (Cholesky then fails with a message); the Matérn Gram matrices are
much better conditioned at the same points. The divergence-free
Gram matrix is markedly worse conditioned than the diagonal one at the same points.
An optional relative `nugget` regularization exists but is off in all reported runs.
Started from `z~ = 0`, Armijo-damped Gauss–Newton can need many short steps with the
Gaussian (Burgers: 45 at the default setting, no convergence within 500 for nu <= 0.05),
whereas full steps pass through large merit values and converge in a few iterations; on
coarse grids full steps can instead end in a 2-cycle where Armijo converges (see above).
The Armijo mode also stops with `converged_merit` when the predicted decrease is below
the floating-point resolution of the merit function.
