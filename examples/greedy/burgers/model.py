"""
Shared driver for the greedy Burgers experiments (1D viscous Burgers equation of Chen et al.).

Every experiment script in this folder is a thin, editable script: it fixes the problem and a small
block of settings (generator family, shape parameters, selection rules, discretization), then calls
the functions in this module:

    runs = {rule: model.solve(problem, rule, ...) for rule in rules}   # kernel + grids, cyclic greedy
    model.evaluate(runs, problem, ...)                                 # final errors and figures

Space--time kernel K = psi(t - t') phi_u(x - x') (thesis eq. ns_product_kernel with d = 1, scalar
velocity kernel W = phi_u, no pressure), unscaled. Cycle (navier_stokes_greedy.CYCLES["burgers"]):
(Lt, B, Lt, B0); every momentum point adds Lambda_{L^t}, Lambda_U, Lambda_G (3 functionals),
every boundary or initial point one value.
Generators (kernels.make_profile): Gaussian, or Matern of the minimal order (d+5)/2 = 3 (d = 1)
for both phi_u and psi.
Every recovery is Gauss--Newton started at Lambda~_k(s_{k-1}) (NavierStokesGreedyProblem.recover).

This file only wires up the existing code in src/ (kernels, NavierStokesGreedyProblem, CyclicGreedy,
shape_parameters for the optional shape-parameter search).
"""

import os
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import grids
import kernels as K
import plot_style as ps
import shape_parameters as SP
from error_measures import TestSet, relative_or_absolute, test_norm
from greedy import CyclicGreedy, ExpansionColumns, ZeroApproximation, evaluate_chunked
from navier_stokes_greedy import NavierStokesGreedyProblem


RULE_LABEL = {"fgreedy": "f-greedy", "geometric": "geometric greedy"}
RULE_STYLE = {"fgreedy": "-", "geometric": "--"}
RULE_COLOR = {"fgreedy": ps.COLORS[0], "geometric": ps.COLORS[1]}
CONDITION_LABEL = {"Lt": "momentum", "B": "boundary", "B0": "initial"}
CONDITION_KIND = {"Lt": "interior", "B": "boundary", "B0": "initial"}       # plot_style.POINTS
CONDITION_COLOR = {c: ps.POINTS[kind]["color"] for c, kind in CONDITION_KIND.items()}


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_kernel(family, eps_u, eps_t, nu):
    """Space--time kernel psi(eps_t |t - t'|) phi_u(eps_u |x - x'|), unscaled, without pressure;
    phi_u and psi of the same family (Matern: order 3 in d = 1)."""
    velocity = K.make_velocity_kernel("diagonal", K.make_profile(family, 1, eps_u))
    time_kernel = K.make_profile(family, 1, eps_t)
    return K.VelocityPressureKernel(velocity, None, time_kernel, nu=nu)


def candidate_grids(problem, n_space, n_time):
    """Omega_{G,L^t}, Omega_{G,B}, Omega_{G,B_0} with rows (t, x): interior n_space grid on
    (-1, 1) x t_k = k T / n_time (k = 1..n_time), x = +-1 x the same times, closure grid at t = 0
    (the uniform space--time grid of examples/collocation/burgers/burgers_chen.py)."""
    return problem.collocation_points(n_space, n_time)


class TestMonitor:
    """Errors of s_k on the space--time test mesh T_test x X_test against the Cole--Hopf reference:
    X_test = n_test equidistant points on [-1, 1] (x = +-1 included), T_test = n_test_t equidistant
    times incl. 0 and T.

        err_u    Err_u = ||s_u - u*||_test / ||u*||_test     (thesis error measures, relative)
        err_rms  ||s_u - u*||_test = (mean of |s_u - u*|^2)^(1/2)   (absolute)
        err_max  max |s_u - u*|                                     (absolute)

    err_rms and err_max are the "L2" and "Linf" errors of Chen et al. (Table 2): their code
    (NonLinPDEs-GPsolver, solver.get_test_error) computes sqrt(sum e_i^2 / N_test) and max |e_i|
    on the 60 x 60 grid linspace(0, 1, 60) x linspace(-1, 1, 60), i.e. n_test = n_test_t = 60 here."""

    def __init__(self, problem, nu, n_test, n_test_t, column_memory=2 ** 28):
        d = problem.domain
        X = grids.box_closure_grid([d["x_min"]], [d["x_max"]], n_test)
        self.test_set = TestSet(X=X, times=np.linspace(d["t_min"], d["t_max"], n_test_t), n_boundary=2)
        self.points = self.test_set.points
        self.U = problem.reference_at(self.points, nu)[:, None]
        self.u_norm = test_norm(self.U)
        # Kernel columns of u on the test mesh against the selected functionals, kept over the
        # steps (only the columns of new functionals are evaluated), created on first use.
        self.column_memory = column_memory
        self.columns = None

    def __call__(self, approx):
        if isinstance(approx, ZeroApproximation):
            su = np.zeros_like(self.U)
        else:
            if self.columns is None:
                self.columns = ExpansionColumns(approx.kernel, "V", self.points, self.column_memory)
            su = self.columns.apply(approx).reshape(self.U.shape)
        err_rms = test_norm(su - self.U)
        err_u, _ = relative_or_absolute(err_rms, self.u_norm)
        return dict(err_u=err_u, err_rms=err_rms, err_max=float(np.max(np.abs(su - self.U))))


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
def solve(problem, nu, rule, family, eps_u, eps_t, n_space, n_time, M_max, eps_G=1e-6,
          pivot_tol=1e-12, gn_options=None, nugget=0.0, n_test=60, n_test_t=60,
          monitor_every=5, verbose=False):
    """Build the kernel and the candidate grids, run the cyclic greedy with one selection rule
    and return the GreedyResult (test errors in its records).

    Parameters
    ----------
    problem : flow_problems.BurgersSine (data, Cole--Hopf reference, grids).
    nu : viscosity.
    rule : "fgreedy" or "geometric".
    family : generator family "Gaussian" or "Matern" (same for space and time).
    eps_u, eps_t : shape parameters of phi_u and psi.
    n_space, n_time : candidate grid, n_space points on [-1, 1], n_time time levels in (0, T].
    M_max : maximal number of scalar functionals.
    eps_G : f-greedy tolerance.
    pivot_tol : Cholesky breakdown test (dmm^2, absolute).
    gn_options : options of the Gauss--Newton recoveries (mode, tol, max_iter, ...).
    nugget : regularization K_Lambda + nugget I (absolute), see NavierStokesGreedyProblem.
    n_test, n_test_t : test mesh n_test points (incl. x = +-1) x n_test_t times (incl. 0, T);
                       60 x 60 is the test grid of Chen et al.
    monitor_every : test errors and residuals every ... steps (1 = every step, slower).
    verbose : print the errors every monitor_every steps.
    """
    XL, XB, XB0 = candidate_grids(problem, n_space, n_time)
    greedy_problem = NavierStokesGreedyProblem(
        build_kernel(family, eps_u, eps_t, nu), problem.zero, problem.zero, problem.u0_func,
        XL, XB, XB0, gn_options=gn_options, nugget=nugget)   # f = g = 0
    monitor = TestMonitor(problem, nu, n_test, n_test_t)

    def logged(approx):
        out = monitor(approx)
        if verbose:
            M = 0 if isinstance(approx, ZeroApproximation) else len(approx.coeffs)
            print(f"  M = {M:5d}   Err_u = {out['err_u']:.2e}   RMS = {out['err_rms']:.2e}   "
                  f"max = {out['err_max']:.2e}", flush=True)
        return out

    print(f"\n{RULE_LABEL[rule]}:")
    greedy = CyclicGreedy(greedy_problem, rule, M_max=M_max, eps_G=eps_G, pivot_tol=pivot_tol,
                          monitor=logged, monitor_every=monitor_every, diagnostics_every=monitor_every)
    start = perf_counter()
    result = greedy.run()
    n_gn = int(np.nansum(gn_iterations(result)))
    print(f"  -> {result.termination} at M = {result.M} (k = {result.k}) in {perf_counter() - start:.1f} s, "
          f"{n_gn} Gauss--Newton iterations")
    if result.termination in ("cholesky_breakdown", "recovery_failed"):
        print(f"     {result.message}")
    return result


def search_parameters(problem, nu, family, grid, n_space, n_time, M_max, rule="fgreedy", eps_G=1e-6,
                      pivot_tol=1e-12, gn_options=None, nugget=0.0, validation=None, cache_dir=None):
    """Shape parameters (eps_u, eps_t) chosen by the search of the thesis (shape_parameters.py):
    the greedy with ``rule`` is run for every pair of grid["u"] x grid["t"], and the pair with the
    smallest final training residual Res is returned (Cholesky breakdowns and failed recoveries
    excluded). With ``validation`` = dict(n_interior, n_boundary, n_initial, seed) the pair with the
    smallest validation residual Res_V is returned instead: the residuals of the final s_k on random
    points off the candidate grid (grids.random_space_time_cylinder). With ``cache_dir`` the search
    is stored as <cache_dir>/<family>_nu<nu>_<rule>_n<n_space>x<n_time>_M<M_max>[_val].json and
    reused for the same settings."""
    XL, XB, XB0 = candidate_grids(problem, n_space, n_time)
    make_validation = None
    if validation is not None:
        d = problem.domain
        VL, VB, VB0 = grids.random_space_time_cylinder([d["x_min"]], [d["x_max"]], t_max=d["t_max"],
                                                       t_min=d["t_min"], **validation)
        make_validation = lambda k: NavierStokesGreedyProblem(k, problem.zero, problem.zero, problem.u0_func,
                                                              VL, VB, VB0, column_memory=0)
    cache = None
    if cache_dir is not None:
        cache = os.path.join(cache_dir, f"{family}_nu{nu:g}_{rule}_n{n_space}x{n_time}_M{M_max}"
                                        f"{'' if validation is None else '_val'}.json")
    choice = SP.resolve_kernel(
        SP.KernelSpec("scalar", family, search=grid), 1, nu, pressure=False,
        make_problem=lambda k: NavierStokesGreedyProblem(k, problem.zero, problem.zero, problem.u0_func,
                                                         XL, XB, XB0, gn_options=gn_options, nugget=nugget),
        M_max=M_max, rule=rule, eps_G=eps_G, greedy_options=dict(pivot_tol=pivot_tol), cache=cache,
        cache_key=dict(problem=type(problem).__name__, n_space=n_space, n_time=n_time,
                       gn_options=gn_options, nugget=nugget),
        build_kernel=lambda eps: build_kernel(family, eps["u"], eps["t"], nu),
        make_validation=make_validation, validation_key=validation)
    print(choice.search.table())
    print(choice.describe())
    return choice.eps["u"], choice.eps["t"]


def gn_iterations(res):
    """Gauss--Newton iterations of every accepted step (NaN at k = 0)."""
    return np.array([np.nan if r.get("gn") is None else r["gn"]["n_iter"] for r in res.records], dtype=float)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(runs, problem, nu, title, n_plot_x=401, n_plot_t=101, slice_times=(0.2, 0.5, 0.8),
             save_as=None):
    """Final errors per rule, then the convergence, selection and field figures.
    save_as: path prefix for <save_as>_<figure>.{pdf,png}; None shows the figures instead."""
    print(f"\n{'rule':18s} {'termination':20s} {'M':>5s} {'Res':>10s} {'Err_u':>10s} "
          f"{'RMS (L2)':>10s} {'max (Linf)':>10s}")
    for rule, res in runs.items():
        r = res.records[-1]
        print(f"{RULE_LABEL[rule]:18s} {res.termination:20s} {res.M:5d} {r['res_all']:10.3e} "
              f"{r['err_u']:10.3e} {r['err_rms']:10.3e} {r['err_max']:10.3e}")
    print("(Err_u relative as in the thesis; RMS and max absolute, the L2 / Linf errors of Chen et al.)")
    ps.apply()
    figs = {"convergence": plot_convergence(runs, title),
            "selection": plot_selection(runs, title),
            "fields": plot_fields(runs, problem, nu, title, n_plot_x, n_plot_t, slice_times)}
    if save_as:
        for name, fig in figs.items():
            print("saved:", ps.save(fig, f"{save_as}_{name}"))
    else:
        plt.show()


# ----------------------------- convergence --------------------------------
def _curve(res, key):
    M, y = res.history("M"), res.history(key)
    ok = np.isfinite(y) & (y > 0)              # Res_Lt(s_0) = 0 for f = 0: not on a log axis
    return M[ok], y[ok]


def plot_convergence(runs, title):
    """Training residual Res, test errors (relative Err_u; absolute RMS and max error, the L2 and
    Linf errors of Chen et al.) and the Gauss--Newton iterations per step versus M, per rule."""
    fig, axes = plt.subplots(1, 3, figsize=ps.FIGSIZE["triple"])
    for rule, res in runs.items():
        ls, lab = RULE_STYLE[rule], RULE_LABEL[rule]
        axes[0].semilogy(*_curve(res, "res_all"), color=ps.COLORS[0], ls=ls, label=rf"$\mathrm{{Res}}$, {lab}")
        axes[1].semilogy(*_curve(res, "err_u"), color=ps.COLORS[0], ls=ls, label=rf"$\mathrm{{Err}}_u$, {lab}")
        axes[1].semilogy(*_curve(res, "err_rms"), color=ps.COLORS[1], ls=ls,
                         label=rf"$\|s_u - u^*\|_{{\mathrm{{test}}}}$ (RMS), {lab}")
        axes[1].semilogy(*_curve(res, "err_max"), color=ps.COLORS[2], ls=ls,
                         label=rf"$\max|s_u - u^*|$, {lab}")
        axes[2].plot(res.history("M"), gn_iterations(res), color=ps.COLORS[3], ls=ls, label=lab)
    for ax, t, yl in zip(axes, ("Training residual", "Test errors", "Gauss--Newton iterations per step"),
                         ("residual", "error", "iterations")):
        ax.set_title(t)
        ax.set_xlabel("$M$")
        ax.set_ylabel(yl)
        ps.grid(ax)
        ps.legend(ax, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ----------------------------- functional selection -----------------------
def cumulative_selection(res):
    """Iterations k = 0, 1, ... and, per condition of the cycle, the cumulative number of scalar
    functionals selected up to step k (Lambda_{L^t} with Lambda_U, Lambda_G: 3 per point,
    Lambda_B, Lambda_{B_0}: 1)."""
    steps = res.records[1:]
    k = np.arange(len(steps) + 1)
    counts = {}
    for cond in dict.fromkeys(res.cycle):
        added = [r["n_added"] if r["condition"] == cond else 0 for r in steps]
        counts[cond] = np.concatenate([[0], np.cumsum(added)])
    return k, counts


def condition_residuals(res):
    """Iterations k with diagnostics and, per condition, max R_A[s_k] on its full candidate grid."""
    recs = [r for r in res.records if r.get("res") is not None]
    k = np.array([r["k"] for r in recs])
    return k, {c: np.array([r["res"][c] for r in recs]) for c in dict.fromkeys(res.cycle)}


def plot_selection(runs, title):
    """Per rule (columns): cumulative functional selection over the iterations (top: number of
    selected scalar functionals per condition, their sum is M) and the maximal residual per
    condition on its candidate grid (bottom)."""
    fig, axes = plt.subplots(2, len(runs), figsize=(7 * len(runs), 9), squeeze=False)
    for j, (rule, res) in enumerate(runs.items()):
        ax = axes[0, j]
        k, counts = cumulative_selection(res)
        for cond, n in counts.items():
            ax.plot(k, n, color=CONDITION_COLOR[cond], linewidth=1.5, label=CONDITION_LABEL[cond])
        ax.set_title(f"{RULE_LABEL[rule]}: {res.termination} at $M = {res.M}$")
        ax.set_ylabel("number of selected functionals")
        ax = axes[1, j]
        k, R = condition_residuals(res)
        for cond, r in R.items():
            ok = r > 0                                   # R_Lt(s_0) = 0 for f = 0
            ax.semilogy(k[ok], r[ok], color=CONDITION_COLOR[cond], label=CONDITION_LABEL[cond])
        ax.set_title(f"{RULE_LABEL[rule]}: maximal residual per condition")
        ax.set_ylabel(r"$\max_{(t,x) \in \Omega_{G,A}} R_A[s_k](t,x)$")
        for ax in axes[:, j]:
            ax.set_xlabel("iteration $k$")
            ps.grid(ax)
            ps.legend(ax)
    fig.suptitle(f"Functional selection, {title}")
    fig.tight_layout()
    return fig


# ----------------------------- fields -------------------------------------
def _selected_points(approx, name):
    """Selected points (rows (t, x)) of the functional group ``name`` of the final model."""
    g = None if isinstance(approx, ZeroApproximation) else approx.g.get(name)   # NavierStokesRecovery.g
    if g is None or g.size == 0:
        return np.zeros((0, 2))
    return np.atleast_2d(g.points).reshape(-1, 2)


def _prediction(approx, X):
    if isinstance(approx, ZeroApproximation):
        return np.zeros(len(X))
    return evaluate_chunked(approx.velocity, X).ravel()


def plot_fields(runs, problem, nu, title, n_plot_x, n_plot_t, slice_times):
    """Per rule (rows): predicted solution s_u(t, x) with the selected points and the absolute
    error |s_u - u*| (one log color scale for all rules); last row: solutions at ``slice_times``
    against the Cole--Hopf reference (the layout of examples/collocation/burgers/burgers_chen.py)."""
    d = problem.domain
    x = np.linspace(d["x_min"], d["x_max"], n_plot_x)
    t = np.linspace(d["t_min"], d["t_max"], n_plot_t)
    T, Xg = np.meshgrid(t, x, indexing="ij")
    X = np.column_stack([T.ravel(), Xg.ravel()])
    U_ref = problem.reference(t, x, nu)                                   # [it, ix]
    U = {rule: _prediction(res.approximation, X).reshape(U_ref.shape) for rule, res in runs.items()}
    E = {rule: np.abs(u - U_ref) for rule, u in U.items()}
    pos = np.concatenate([e[e > 0] for e in E.values()])
    norm = ps.error_norm(max(np.percentile(pos, 1), pos.max() * 1e-12), pos.max()) if pos.size else None

    n_cols = max(2, len(slice_times))
    fig, axes = plt.subplots(len(runs) + 1, n_cols, figsize=(6 * n_cols, 4.6 * (len(runs) + 1)), squeeze=False)
    for i, (rule, res) in enumerate(runs.items()):
        ax = axes[i, 0]
        ps.field(ax, x, t, U[rule], r"$s_u(t,x)$",
                 title=f"{RULE_LABEL[rule]}: prediction and selected points, $M = {res.M}$")
        for cond in ("Lt", "B", "B0"):
            P = _selected_points(res.approximation, cond)
            if len(P):
                ps.points(ax, P[:, ::-1], CONDITION_KIND[cond], f"{CONDITION_LABEL[cond]} ({len(P)})",
                          size=8, edge="white")
        ps.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
        ax = axes[i, 1]
        ps.field(ax, x, t, np.maximum(E[rule], norm.vmin) if norm else E[rule], r"$|s_u - u^*|$",
                 cmap=ps.ERROR_CMAP, norm=norm, title=f"{RULE_LABEL[rule]}: absolute error")
        for ax in axes[i, :2]:
            ax.set_xlabel("$x$")
            ax.set_ylabel("$t$")
        for ax in axes[i, 2:]:
            ax.axis("off")
    for ax, ts in zip(axes[-1], slice_times):
        it = int(np.argmin(np.abs(t - ts)))
        for rule, u in U.items():
            ax.plot(x, u[it], color=RULE_COLOR[rule], ls=RULE_STYLE[rule], label=RULE_LABEL[rule])
        ax.plot(x, U_ref[it], ":", color="black", linewidth=1.0, label="reference (Cole--Hopf)")
        ax.set_title(f"Solution at $t = {t[it]:.3f}$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$u(t,x)$")
        ps.grid(ax)
        ps.legend(ax, fontsize=8)
    for ax in axes[-1, len(slice_times):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def run_label(family, eps_u, eps_t):
    tau = r" $\tau = 3$" if family == "Matern" else ""
    return rf"{family}{tau} ($\varepsilon_u = {eps_u:g}$, $\varepsilon_t = {eps_t:g}$)"
