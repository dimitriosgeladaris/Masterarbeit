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
│   ├── grids.py              equidistant box / space–time cylinder grids and their random
│   │                         counterparts (validation sets, random collocation points)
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
│   │   ├── flow_problems.py  problem definitions (domains, data, exact/reference solutions, grids,
│   │   │                     test meshes)
│   │   ├── burgers_reference.py  Cole–Hopf reference + accuracy check
│   │   ├── plot_style.py     common plot template of all experiments
│   │   ├── collocation_model.py  full-collocation driver (kernels, solves, test errors)
│   │   ├── collocation_plots.py  full-collocation figures
│   │   ├── flow_model.py     former full-collocation driver (puts src on sys.path for flow_problems)
│   │   └── flow_plots.py     former full-collocation figures and videos (no longer used)
│   ├── collocation/          full collocation, one subfolder per problem; see README.md there
│   │   ├── burgers/          Chen et al. (2021): Figure 3 (burgers_chen.py), Table 2 (burgers_chen_table.py)
│   │   ├── stokes/           one velocity kernel on an n x n grid (stokes_collocation.py)
│   │   └── taylor_green/     one velocity kernel, Gauss–Newton (taylor_green_collocation.py)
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
python -m pytest tests -q                         # test suite
python examples/common/burgers_reference.py       # Cole–Hopf reference accuracy check only
cd examples/collocation/burgers && python burgers_chen.py   # see examples/collocation/README.md
cd examples/greedy/stokes && python stokes_greedy.py        # see examples/greedy/README.md
```

Every experiment script starts with a settings block (kernel, shape parameters, points,
Gauss–Newton, ...); edit it and rerun. Figures are shown, or saved to the experiment's `output/`
folder with `save_figures = True`. The full-collocation experiments (`examples/collocation/`) use
the problems, kernels, test meshes and error measures of the greedy experiments
(`examples/greedy/`), so their errors compare directly at the same number `M` of functionals.
Full-collocation Gauss–Newton runs start at `z~^(0) = 0` (strategies `"full"` and `"armijo"`).
Results are in the README files of the two folders.

Notes. Gaussian Gram matrices become numerically singular for small shape
parameters or fine grids (Cholesky then fails with a message); the Matérn Gram matrices are
much better conditioned at the same points. The divergence-free
Gram matrix is markedly worse conditioned than the diagonal one at the same points.
An optional relative `nugget` regularization exists but is off in all reported runs.
Started from `z~ = 0`, Armijo-damped Gauss–Newton can need many short steps with the
Gaussian, whereas full steps pass through large merit values and converge in a few iterations;
on coarse grids full steps can instead end in a 2-cycle where Armijo converges (former Burgers
studies, in the git history before the rebuild of `examples/collocation`).
The Armijo mode also stops with `converged_merit` when the predicted decrease is below
the floating-point resolution of the merit function.
