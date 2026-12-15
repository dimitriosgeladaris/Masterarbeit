"""
Shared driver for the full-collocation experiments (examples/collocation/<pde>/).

Every experiment script there is a thin, editable script: it fixes the problem and a block of
settings (velocity kernel, generator family, shape parameters, points, Gauss--Newton), then calls

    kernel = collocation_model.build_kernel(...)                       # joint kernel, unscaled
    errors = collocation_model.CollocationErrors(problem.test_set(...), u_ref, p_ref)
    run    = collocation_model.solve_stokes(...)                       # linear problem (Stokes)
    runs   = collocation_model.solve_navier_stokes(...)                # Gauss--Newton, one run per strategy
    collocation_plots.<figure>(...)                                    # figures (plot template)

Comparison with the greedy experiments (examples/greedy/<pde>/model.py). Full collocation uses
every point of a set; the greedy methods select functionals from candidate sets of the same kind.
To compare the two directly, both use
  * the same kernels: build_kernel gives the joint kernels of the greedy drivers (unscaled
    generators phi(eps r); velocity kernels DIAG = phi I_d, DIFF = Phi_diff, DIV = Phi_div;
    Matern of the minimal order (d+5)/2, and of order (d+7)/2 for velocity and pressure with
    DIFF, which needs a C^6 generator);
  * the same problems, grids and test meshes (flow_problems.<Problem> and its test_set);
  * the same error measures (src/error_measures: Err_u, Err_p relative with mean-free pressures,
    Err_div = max |div s_u|), plus the absolute RMS and max velocity errors (the "L2" and "Linf"
    errors of Chen et al.);
  * M = number of scalar functionals in Lambda (the M of the greedy), reported for every run.
The divergence of the componentwise kernel (DIAG) is collocated at X_D = X_L (X_{L^t}), as the
greedy candidates do. Gauss--Newton starts at z~^(0) = 0 (modes 'full' and 'armijo').

This file only wires up the existing code in src/ (kernels, StokesCollocation,
NavierStokesRecovery, error_measures).
"""

import copy
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

import differential_kernel as DK
import kernels as K
from error_measures import TestErrors, relative_or_absolute, test_norm
from greedy import evaluate_chunked
from navier_stokes import NavierStokesRecovery
from optimal_recovery import evaluate_expansion
from stokes import StokesCollocation


VELOCITY_KERNELS = {"DIAG": "diagonal", "DIFF": "divfree_diff", "DIV": "divfree"}   # DK.VELOCITY_KERNELS
KERNEL_LABEL = {"DIAG": r"$W = \varphi I_d$", "DIFF": r"$W = \Phi_{\mathrm{diff}}$",
                "DIV": r"$W = \Phi_{\mathrm{div}}$"}
STRATEGY_LABEL = {"full": r"full steps ($\alpha = 1$)", "armijo": "Armijo"}


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
def matern_order(kernel, dim):
    """Matern order tau of phi_u and phi_p: the minimal order (d+5)/2, or (d+7)/2 for DIFF
    (Delta^2 Phi_diff needs a C^6 generator)."""
    return (dim + 7) / 2 if kernel == "DIFF" else (dim + 5) / 2


def make_generator(family, dim, ep, tau=None):
    """Radial generator phi(ep r): Gaussian, or Matern of order tau = (d+5)/2 (default) or (d+7)/2."""
    if family == "Gaussian":
        return K.GaussianProfile(dim, ep)
    if family != "Matern":
        raise ValueError(f"Unknown generator family '{family}' (Gaussian or Matern).")
    tau = (dim + 5) / 2 if tau is None else tau
    if tau == (dim + 5) / 2:
        return K.MaternProfile(dim, ep)
    if tau == (dim + 7) / 2:
        return DK.DifferentialMaternProfile(dim, ep)
    raise ValueError(f"Matern order {tau:g} is not available in d = {dim} ((d+5)/2 or (d+7)/2).")


def build_kernel(dim, family, eps_u, nu, kernel="DIAG", eps_p=None, eps_t=None):
    """Joint kernel psi(eps_t |t - t'|) diag(W, phi_p(eps_p r)), unscaled.

    dim    : spatial dimension d.
    family : "Gaussian" or "Matern", the same for phi_u, phi_p and psi (Matern: order
             matern_order(kernel, d) for phi_u, phi_p and the minimal order 3 for psi).
    eps_u  : shape parameter of the velocity generator phi_u.
    nu     : viscosity.
    kernel : velocity kernel W: "DIAG" (phi_u I_d), "DIFF" (Phi_diff[phi_u]) or "DIV" (Phi_div[phi_u]).
    eps_p  : shape parameter of the pressure generator phi_p; None: no pressure (Burgers).
    eps_t  : shape parameter of the temporal factor psi; None: stationary.
    """
    if kernel not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{kernel}'. Available: {', '.join(VELOCITY_KERNELS)}")
    if dim == 1 and kernel != "DIAG":
        raise ValueError("In d = 1 only the scalar kernel DIAG exists.")
    tau = matern_order(kernel, dim)
    velocity = DK.VELOCITY_KERNELS[VELOCITY_KERNELS[kernel]](make_generator(family, dim, eps_u, tau))
    pressure = None if eps_p is None else K.RadialScalarKernel(make_generator(family, dim, eps_p, tau))
    time_kernel = None if eps_t is None else K.make_profile(family, 1, eps_t)
    return K.VelocityPressureKernel(velocity, pressure, time_kernel, nu=nu)


def kernel_label(family, kernel, dim, eps):
    """Plot label, e.g. 'W = Phi_div, Matern tau = 3.5 (eps_u = 1, eps_p = 2)'; eps: dict u/p/t."""
    tau = rf" $\tau = {matern_order(kernel, dim):g}$" if family == "Matern" else ""
    shapes = ", ".join(rf"$\varepsilon_{k} = {v:g}$" for k, v in eps.items() if v is not None)
    head = f"{KERNEL_LABEL[kernel]}, " if dim > 1 else ""
    return f"{head}{family}{tau} ({shapes})"


# ---------------------------------------------------------------------------
# Test errors
# ---------------------------------------------------------------------------
class CollocationErrors(TestErrors):
    """Test errors of fitted collocation models on a fixed test set (thesis error measures).

    Calling the object on a model returns the measures of error_measures.TestErrors,
        err_u   Err_u = ||s_u - u*||_test / ||u*||_test,
        err_p   Err_p (pressures mean-free at every test time; only with p_ref),
        err_div Err_div = max |div s_u| (only with divergence=True),
    and the absolute velocity errors
        err_rms ||s_u - u*||_test (root mean square of |s_u - u*| over the test points),
        err_max max |s_u - u*|,
    the "L2" and "Linf" errors of Chen et al. (their code computes sqrt(sum e_i^2 / N_test) and
    max |e_i|) and of the greedy Burgers monitor.

    ``iterate(model, coeffs)`` gives err_u, err_rms, err_max of another coefficient vector of the
    same model (the Gauss--Newton iterates), via the velocity evaluation matrix on the test points
    (built once per model if it needs at most ``max_bytes``, otherwise evaluated directly).
    """

    __test__ = False          # not a pytest test class

    def __init__(self, test_set, u_ref, p_ref=None, divergence=False, max_bytes=2 ** 29):
        super().__init__(test_set, u_ref, p_ref, divergence=divergence)
        self.max_bytes = max_bytes
        self._model = None
        self._E = None

    def _velocity_errors(self, su):
        e = np.asarray(su, float).reshape(self.u_ref.shape) - self.u_ref
        rms = test_norm(e)
        err_u, _ = relative_or_absolute(rms, self.u_ref_norm)
        return dict(err_u=err_u, err_rms=rms, err_max=float(np.max(np.linalg.norm(e, axis=1))))

    def __call__(self, model):
        out = self._velocity_errors(evaluate_chunked(model.velocity, self.points))
        if self.has_pressure:
            out["err_p"], _ = self.pressure_error(model)
        if self.divergence:
            out["err_div"] = self.divergence_error(model)
        return out

    def iterate(self, model, coeffs):
        """Velocity errors of s = sum_j coeffs_j v_{lambda_j} for the functionals of ``model``."""
        if self._model is not model:
            self._model, self._E = model, None
            M = sum(g.size for g in model.groups)
            if self.u_ref.size * M * 8 <= self.max_bytes:
                self._E = np.vstack([model.evaluation_matrix("V", self.points[i:i + 2000])
                                     for i in range(0, len(self.points), 2000)])
        if self._E is not None:
            return self._velocity_errors(self._E @ coeffs)
        su = evaluate_chunked(lambda Y: evaluate_expansion(model.kernel, "V", Y, model.groups, coeffs),
                              self.points)
        return self._velocity_errors(su)


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
@dataclass
class CollocationRun:
    """One full-collocation solve.

    label      : name of the run (kernel, strategy, ...).
    M          : number of scalar functionals of Lambda.
    points     : collocation points per condition ('L' / 'Lt', 'B', 'B0', 'D').
    model      : the fitted StokesCollocation / NavierStokesRecovery (None if the solve failed).
    result     : optimal_recovery.GaussNewtonResult (None for Stokes).
    errors     : final test errors (CollocationErrors).
    iterates   : test errors of every Gauss--Newton iterate z~^(0) = 0, z~^(1), ...
    residual   : max collocation residual of the final field (round-off check).
    cond       : lower bound for the condition number of the (scaled) K_Lambda (SPDSolver).
    t_assemble : seconds for the Gram matrix and its Cholesky factor (Stokes: the whole fit).
    t_solve    : seconds for the Gauss--Newton iteration (Stokes: 0).
    status     : 'ok', 'cholesky_breakdown' or 'solve_failed'; message: the error message.
    """

    label: str
    M: int = 0
    points: dict = field(default_factory=dict)
    model: object = None
    result: object = None
    errors: dict = field(default_factory=dict)
    iterates: list = field(default_factory=list)
    residual: float = np.nan
    cond: float = np.nan
    t_assemble: float = 0.0
    t_solve: float = 0.0
    status: str = "ok"
    message: str = ""

    @property
    def ok(self):
        return self.status == "ok"

    @property
    def termination(self):
        """Gauss--Newton termination reason, or the status."""
        return self.result.termination if (self.ok and self.result is not None) else self.status

    @property
    def n_iter(self):
        return self.result.n_iter if self.result is not None else 0

    def history(self, key):
        """Test error ``key`` of the Gauss--Newton iterates k = 0, 1, ..."""
        return np.array([e[key] for e in self.iterates])


def _M(model):
    return int(sum(g.size for g in model.groups))


def solve_stokes(kernel, f_func, g_func, XL, XB, test_errors, XD=None, nugget=0.0, label=""):
    """Stationary Stokes collocation (src/stokes.StokesCollocation) on X_L, X_B (and X_D for
    DIAG): Gram matrix, Cholesky factor, coefficients and test errors. A Cholesky breakdown is
    returned as a run with status 'cholesky_breakdown'."""
    points = dict(L=XL, B=XB) if XD is None else dict(L=XL, B=XB, D=XD)
    run = CollocationRun(label, points=points)
    model = StokesCollocation(kernel, f_func, g_func, XL, XB, divergence_points=XD, nugget=nugget)
    start = perf_counter()
    try:
        model.fit()
    except np.linalg.LinAlgError as exc:
        run.M, run.status, run.message = _M(model), "cholesky_breakdown", str(exc)
        return run
    run.t_assemble = perf_counter() - start
    run.M, run.model, run.cond = _M(model), model, model.solver.cond_estimate
    run.residual = float(max(model.collocation_residuals().values()))
    run.errors = test_errors(model)
    return run


def solve_navier_stokes(kernel, f_func, g_func, u0_func, XL, XB, XB0, test_errors, XD=None,
                        strategies=("full", "armijo"), tol=1e-8, max_iter=50, nugget=0.0,
                        track_iterates=True, label=""):
    """Navier--Stokes (or Burgers, d = 1 without pressure) recovery (src/navier_stokes): K_Lambda
    is assembled and factorized once, then Gauss--Newton runs from z~^(0) = 0 with every strategy
    ('full': alpha = 1, 'armijo': backtracking on Phi).

    tol, max_iter : stopping test ||Delta_k|| <= tol (1 + ||z~^(k)||) and k_max.
    nugget : regularization K_Lambda + nugget I (absolute; zero = the thesis), used by the merit,
             the linearized systems A (K_Lambda + nugget I) A^T and the updates alike.
    track_iterates : test errors of every iterate (CollocationErrors.iterate) in run.iterates.
    Returns dict strategy -> CollocationRun (each with its own fitted copy of the model).
    """
    points = dict(Lt=XL, B=XB, B0=XB0) if XD is None else dict(Lt=XL, B=XB, B0=XB0, D=XD)
    model = NavierStokesRecovery(kernel, f_func, g_func, u0_func, XL, XB, XB0, divergence_points=XD,
                                 nugget=nugget)
    start = perf_counter()
    try:
        model.assemble()
    except np.linalg.LinAlgError as exc:
        return {s: CollocationRun(f"{label}{s}", M=model.M, points=points, status="cholesky_breakdown",
                                  message=str(exc)) for s in strategies}
    t_assemble = perf_counter() - start
    runs = {}
    for strategy in strategies:
        run = CollocationRun(f"{label}{strategy}", M=model.M, points=points,
                             cond=model.K_solver.cond_estimate, t_assemble=t_assemble)
        callback = None
        if track_iterates:
            def callback(k, zt):
                run.iterates.append(test_errors.iterate(model, model.K_solver.solve(model.rho(zt))))
        start = perf_counter()
        try:
            run.result = model.solve(mode=strategy, tol=tol, max_iter=max_iter, callback=callback)
        except np.linalg.LinAlgError as exc:       # singular linearized system A K A^T
            run.status, run.message = "solve_failed", str(exc)
            runs[strategy] = run
            continue
        run.t_solve = perf_counter() - start
        run.model = copy.copy(model)                # keeps the coefficients of this strategy
        run.residual = float(max(model.collocation_residuals().values()))
        run.errors = test_errors(run.model)
        runs[strategy] = run
    return runs


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
ERROR_COLUMNS = (("err_u", "Err_u"), ("err_p", "Err_p"), ("err_div", "Err_div"),
                 ("err_rms", "RMS"), ("err_max", "max"))


def print_runs(runs, columns=ERROR_COLUMNS):
    """One line per run: termination, Gauss--Newton iterations, M, times and test errors.
    runs: dict name -> CollocationRun."""
    keys = [(k, h) for k, h in columns if any(k in r.errors for r in runs.values())]
    width = max([len(str(n)) for n in runs] + [4])
    print(f"\n{'run':{width}s} {'termination':18s} {'it':>3s} {'M':>6s} {'cond >=':>9s} {'t_asm':>7s} "
          f"{'t_GN':>7s} " + " ".join(f"{h:>9s}" for _, h in keys))
    for name, r in runs.items():
        errs = " ".join(f"{r.errors[k]:9.2e}" if k in r.errors else f"{'-':>9s}" for k, _ in keys)
        print(f"{str(name):{width}s} {r.termination:18s} {r.n_iter:3d} {r.M:6d} {r.cond:9.1e} "
              f"{r.t_assemble:7.2f} {r.t_solve:7.2f} {errs}")
    for name, r in runs.items():
        if not r.ok:
            print(f"  {name}: {r.message}")


def print_iterations(run, key="err_u"):
    """Gauss--Newton table of one run (first 6 and last 4 iterations if there are more than 12)."""
    if run.result is None:
        return
    history = run.result.history
    if len(history) > 12:
        history = history[:6] + history[-4:]
    errors = run.history(key) if run.iterates else None
    print(f"\n{run.label}: {run.result.termination} after {run.result.n_iter} iterations "
          f"({run.result.backtracks} backtracking steps)")
    print(f"  {'k':>4} {'Phi(z~^(k))':>16} {'||Delta_k||':>11} {'alpha':>9}" + (f" {key:>10}" if errors is not None else ""))
    for h in history:
        row = f"  {h['iter']:>4} {h['merit']:>16.8e} {h['step_norm']:>11.3e} {h['alpha']:>9.2e}"
        if errors is not None and h["iter"] < len(errors):
            row += f" {errors[h['iter']]:>10.3e}"
        print(row)
