"""
Shared driver for the greedy Taylor--Green experiments (2D Navier--Stokes).

Every experiment script in this folder is a thin, editable script: it fixes the problem and a small
block of settings (velocity kernel, generator family, shape parameters, selection rules,
discretization), then calls the functions in this module:

    runs = {rule: model.solve(problem, rule, ...) for rule in rules}   # kernel + grids, cyclic greedy
    model.evaluate(runs, problem, ...)                                 # final errors and figures

Space--time kernel K = psi(t - t') diag(W, phi_p) (thesis eq. ns_product_kernel), velocity kernels W:
    DIAG  W = phi I_2           kernels.DiagonalVelocityKernel; div u = 0 collocated explicitly
    DIV   W = Phi_div[phi]      kernels.DivergenceFreeVelocityKernel; divergence-free
Cycles (navier_stokes_greedy.CYCLES): DIAG (Lt, D, B, Lt, D, B0), DIV (Lt, B, Lt, B0).
Generators (kernels.make_profile): Gaussian, or Matern of the minimal order (d+5)/2, i.e. 7/2 for
phi_u, phi_p (d = 2) and 3 for psi (d = 1).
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
from error_measures import TestSet, mean_free, relative_or_absolute, test_norm
from greedy import CyclicGreedy, ExpansionColumns, ZeroApproximation, evaluate_chunked
from navier_stokes_greedy import NavierStokesGreedyProblem


VELOCITY_KERNELS = {"DIAG": "diagonal", "DIV": "divfree"}                   # kernels.VELOCITY_KERNELS
RULE_LABEL = {"fgreedy": "f-greedy", "geometric": "geometric greedy"}
RULE_STYLE = {"fgreedy": "-", "geometric": "--"}
CONDITION_LABEL = {"Lt": "momentum", "D": "divergence", "B": "boundary", "B0": "initial"}
CONDITION_KIND = {"Lt": "interior", "D": "other", "B": "boundary", "B0": "initial"}   # plot_style.POINTS
CONDITION_COLOR = {c: ps.POINTS[kind]["color"] for c, kind in CONDITION_KIND.items()}
# Plot names of the velocity kernels (thesis notation).
KERNEL_LABEL = {"DIAG": r"$W = \varphi I_d$", "DIV": r"$W = \Phi_{\mathrm{div}}$"}
KERNEL_COLOR = {"DIAG": ps.COLORS[0], "DIV": ps.COLORS[2]}         # as in the Stokes experiment
FAMILY_STYLE = {"Gaussian": "-", "Matern": "--"}


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_kernel(kernel, family, eps_u, eps_p, eps_t, nu):
    """Space--time joint kernel psi diag(W, phi_p), unscaled; W by name (DIAG, DIV); phi_u, phi_p
    and psi(eps_t |t - t'|) of the same family (Matern: order 7/2 in d = 2, 3 in d = 1)."""
    if kernel not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{kernel}'. Available: {', '.join(VELOCITY_KERNELS)}")
    velocity = K.make_velocity_kernel(VELOCITY_KERNELS[kernel], K.make_profile(family, 2, eps_u))
    pressure = K.RadialScalarKernel(K.make_profile(family, 2, eps_p))
    time_kernel = K.make_profile(family, 1, eps_t)
    return K.VelocityPressureKernel(velocity, pressure, time_kernel, nu=nu)


def candidate_grids(problem, n_space, n_time):
    """Omega_{G,L^t}, Omega_{G,B}, Omega_{G,B_0} with rows (t, x, y): interior n_space^2 grid x
    t_k = k T / n_time (k = 1..n_time), boundary grid x the same times, closure grid at t = 0."""
    return problem.collocation_points(n_space, n_time)


class TestMonitor:
    """Errors of s_k on the space--time test mesh T_test x X_test (thesis error measures):
    X_test = n_test x n_test grid incl. the boundary, T_test = n_test_t equidistant times incl. 0
    and T. Err_u, Err_p (relative; pressures mean-free at every test time) and max |div s_u|."""

    def __init__(self, problem, n_test, n_test_t, column_memory=2 ** 29):
        d = problem.domain
        X = grids.box_closure_grid(problem.lows, problem.highs, n_test)
        self.test_set = TestSet(X=X, times=np.linspace(d["t_min"], d["t_max"], n_test_t),
                                n_boundary=4 * (n_test - 1))
        self.points = self.test_set.points
        self.U = problem.u_exact(self.points)
        self.P0 = mean_free(problem.p_exact(self.points), self.test_set)
        self.u_norm, self.p_norm = test_norm(self.U), test_norm(self.P0)
        # Kernel columns of u, p, div u on the test mesh against the selected functionals, kept
        # over the steps (only the columns of new functionals are evaluated), created on first use.
        self.column_memory = {"V": column_memory / 2, "P": column_memory / 4, "D": column_memory / 4}
        self.columns = {}

    def _eval(self, approx, ftype, q):
        if isinstance(approx, ZeroApproximation):
            return np.zeros((len(self.points), q))
        if ftype not in self.columns:
            self.columns[ftype] = ExpansionColumns(approx.kernel, ftype, self.points, self.column_memory[ftype])
        return self.columns[ftype].apply(approx).reshape(len(self.points), q)

    def __call__(self, approx):
        su = self._eval(approx, "V", 2)
        sp = mean_free(self._eval(approx, "P", 1).ravel(), self.test_set)
        div = self._eval(approx, "D", 1).ravel()
        err_u, _ = relative_or_absolute(test_norm(su - self.U), self.u_norm)
        err_p, _ = relative_or_absolute(test_norm(sp - self.P0), self.p_norm)
        return dict(err_u=err_u, err_p=err_p, div_max=float(np.max(np.abs(div))))


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
def solve(problem, rule, kernel, family, eps_u, eps_p, eps_t, n_space, n_time, M_max,
          eps_G=1e-6, pivot_tol=1e-12, gn_options=None, n_test=25, n_test_t=11, monitor_every=5,
          verbose=False):
    """Build the kernel and the candidate grids, run the cyclic greedy with one selection rule
    and return the GreedyResult (test errors in its records).

    Parameters
    ----------
    problem : flow problem (flow_problems.TaylorGreen): data, exact solution, grids.
    rule : "fgreedy" or "geometric".
    kernel : velocity kernel "DIAG" or "DIV".
    family : generator family "Gaussian" or "Matern" (same for velocity, pressure and time).
    eps_u, eps_p, eps_t : shape parameters of phi_u, phi_p and psi.
    n_space, n_time : candidate grid n_space x n_space in space, n_time time levels in (0, T].
    M_max : maximal number of scalar functionals.
    eps_G : f-greedy tolerance.
    pivot_tol : Cholesky breakdown test (dmm^2, absolute).
    gn_options : options of the Gauss--Newton recoveries (mode, tol, max_iter, ...).
    n_test, n_test_t : test mesh n_test x n_test (incl. boundary) x n_test_t times (incl. 0, T).
    monitor_every : test errors and residuals every ... steps (1 = every step, slower).
    verbose : print the errors every monitor_every steps.
    """
    XL, XB, XB0 = candidate_grids(problem, n_space, n_time)
    greedy_problem = NavierStokesGreedyProblem(
        build_kernel(kernel, family, eps_u, eps_p, eps_t, problem.nu),
        problem.f_func, problem.u_exact, problem.u_exact, XL, XB, XB0,        # g = u0 = u*
        gn_options=gn_options)
    monitor = TestMonitor(problem, n_test, n_test_t)

    def logged(approx):
        out = monitor(approx)
        if verbose:
            M = 0 if isinstance(approx, ZeroApproximation) else len(approx.coeffs)
            print(f"  M = {M:5d}   Err_u = {out['err_u']:.2e}   Err_p = {out['err_p']:.2e}   "
                  f"max|div s_u| = {out['div_max']:.2e}", flush=True)
        return out

    print(f"\n{kernel}, {RULE_LABEL[rule]}:")
    greedy = CyclicGreedy(greedy_problem, rule, M_max=M_max, eps_G=eps_G, pivot_tol=pivot_tol,
                          monitor=logged, monitor_every=monitor_every, diagnostics_every=monitor_every)
    start = perf_counter()
    result = greedy.run()
    result.time_levels = np.unique(np.concatenate([XB0[:, 0], XL[:, 0]]))   # 0 and t_1..t_n (plots)
    n_gn = int(np.nansum(gn_iterations(result)))
    print(f"  -> {result.termination} at M = {result.M} (k = {result.k}) in {perf_counter() - start:.1f} s, "
          f"{n_gn} Gauss--Newton iterations")
    if result.termination in ("cholesky_breakdown", "recovery_failed"):
        print(f"     {result.message}")
    return result


def search_parameters(problem, kernel, family, grid, n_space, n_time, M_max, rule="fgreedy", eps_G=1e-6,
                      pivot_tol=1e-12, gn_options=None, validation=None, cache_dir=None):
    """Shape parameters (eps_u, eps_p, eps_t) chosen by the search of the thesis (shape_parameters.py):
    the greedy with ``rule`` is run for every triple of grid["u"] x grid["p"] x grid["t"], and the
    triple with the smallest final training residual Res is returned (Cholesky breakdowns and failed
    recoveries excluded). With ``validation`` = dict(n_interior, n_boundary, n_initial, seed) the
    triple with the smallest validation residual Res_V is returned instead: the residuals of the
    final s_k on random points off the candidate grid (grids.random_space_time_cylinder; for DIAG
    the divergence residual is validated at the momentum points). With ``cache_dir`` the search is
    stored as <cache_dir>/<kernel>_<family>_<rule>_n<n_space>x<n_time>_M<M_max>[_val].json and
    reused for the same settings."""
    XL, XB, XB0 = candidate_grids(problem, n_space, n_time)
    make_validation = None
    if validation is not None:
        d = problem.domain
        VL, VB, VB0 = grids.random_space_time_cylinder(problem.lows, problem.highs, t_max=d["t_max"],
                                                       t_min=d["t_min"], **validation)
        make_validation = lambda k: NavierStokesGreedyProblem(k, problem.f_func, problem.u_exact, problem.u_exact,
                                                              VL, VB, VB0, column_memory=0)
    cache = None
    if cache_dir is not None:
        cache = os.path.join(cache_dir, f"{kernel}_{family}_{rule}_n{n_space}x{n_time}_M{M_max}"
                                        f"{'' if validation is None else '_val'}.json")
    choice = SP.resolve_kernel(
        SP.KernelSpec(kernel, family, search=grid), 2, problem.nu,
        make_problem=lambda k: NavierStokesGreedyProblem(k, problem.f_func, problem.u_exact, problem.u_exact,
                                                         XL, XB, XB0, gn_options=gn_options),
        M_max=M_max, rule=rule, eps_G=eps_G, greedy_options=dict(pivot_tol=pivot_tol), cache=cache,
        cache_key=dict(problem=type(problem).__name__, n_cells=problem.n_cells, n_space=n_space,
                       n_time=n_time, gn_options=gn_options),
        build_kernel=lambda eps: build_kernel(kernel, family, eps["u"], eps["p"], eps["t"], problem.nu),
        make_validation=make_validation, validation_key=validation)
    print(choice.search.table())
    print(choice.describe())
    return choice.eps["u"], choice.eps["p"], choice.eps["t"]


def gn_iterations(res):
    """Gauss--Newton iterations of every accepted step (NaN at k = 0)."""
    return np.array([np.nan if r.get("gn") is None else r["gn"]["n_iter"] for r in res.records], dtype=float)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(runs, problem, title, n_plot=81, t_map=0.5, n_curve_t=41, save_as=None):
    """Final errors per rule, then the convergence, selection, error-over-time and field figures.
    save_as: path prefix for <save_as>_<figure>.{pdf,png}; None shows the figures instead."""
    print(f"\n{'rule':18s} {'termination':20s} {'M':>5s} {'Res':>10s} {'Err_u':>10s} {'Err_p':>10s} "
          f"{'max|div|':>10s}")
    for rule, res in runs.items():
        r = res.records[-1]
        print(f"{RULE_LABEL[rule]:18s} {res.termination:20s} {res.M:5d} {r['res_all']:10.3e} "
              f"{r['err_u']:10.3e} {r['err_p']:10.3e} {r['div_max']:10.3e}")
    ps.apply()
    figs = {"convergence": plot_convergence(runs, title),
            "selection": plot_selection(runs, title),
            "time": plot_over_time(runs, problem, title, n_curve_t)}
    for rule, res in runs.items():
        figs[f"fields_{rule}"] = plot_fields(res, problem, f"{title}, {RULE_LABEL[rule]}", n_plot, t_map)
    if save_as:
        for name, fig in figs.items():
            print("saved:", ps.save(fig, f"{save_as}_{name}"))
    else:
        plt.show()


# ----------------------------- convergence --------------------------------
def _curve(res, key):
    M, y = res.history("M"), res.history(key)
    ok = (M > 0) & np.isfinite(y) & (y > 0)    # s_0 (M = 0) and Res_Lt(s_0) = 0: not on log axes
    return M[ok], y[ok]


def plot_convergence(runs, title):
    """Training residual Res, test errors Err_u / Err_p, max |div s_u| and the Gauss--Newton
    iterations per step versus M, per rule."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for rule, res in runs.items():
        ls, lab = RULE_STYLE[rule], RULE_LABEL[rule]
        axes[0].loglog(*_curve(res, "res_all"), color=ps.COLORS[0], ls=ls, label=rf"$\mathrm{{Res}}$, {lab}")
        axes[1].loglog(*_curve(res, "err_u"), color=ps.COLORS[0], ls=ls, label=rf"$\mathrm{{Err}}_u$, {lab}")
        axes[1].loglog(*_curve(res, "err_p"), color=ps.COLORS[1], ls=ls, label=rf"$\mathrm{{Err}}_p$, {lab}")
        axes[2].loglog(*_curve(res, "div_max"), color=ps.COLORS[2], ls=ls, label=lab)
        M, n_gn = res.history("M"), gn_iterations(res)
        axes[3].semilogx(M[M > 0], n_gn[M > 0], color=ps.COLORS[3], ls=ls, label=lab)   # M axis as the others
    for ax, t, yl in zip(axes, ("Training residual", "Test errors", r"Divergence of $s_u$ on the test mesh",
                                "Gauss--Newton iterations per step"),
                         ("residual", "relative error", r"$\max|\nabla\cdot s_u|$", "iterations")):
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
    functionals selected up to step k (Lambda_{L^t} with Lambda_U, Lambda_G: 7 or 8 per point,
    Lambda_B, Lambda_{B_0}: d, Lambda_D: 1, or 0 if it replaces a gradient row)."""
    steps = res.records[1:]
    k = np.arange(len(steps) + 1)
    counts = {}
    for cond in dict.fromkeys(res.cycle):
        added = [r["n_added"] if r["condition"] == cond else 0 for r in steps]
        counts[cond] = np.concatenate([[0], np.cumsum(added)])
    return k, counts


def _selection_axes(ax, res, ls="-", suffix=""):
    k, counts = cumulative_selection(res)
    for cond, n in counts.items():
        ax.plot(k, n, color=CONDITION_COLOR[cond], ls=ls, linewidth=1.5,
                label=f"{CONDITION_LABEL[cond]}{suffix}")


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
        _selection_axes(ax, res)
        ax.set_title(f"{RULE_LABEL[rule]}: {res.termination} at $M = {res.M}$")
        ax.set_ylabel("number of selected functionals")
        ax = axes[1, j]
        k, R = condition_residuals(res)
        for cond, r in R.items():
            ok = (k > 0) & (r > 0)                       # k = 0 and R_Lt(s_0) = 0: not on log axes
            ax.loglog(k[ok], r[ok], color=CONDITION_COLOR[cond], label=CONDITION_LABEL[cond])
        ax.set_title(f"{RULE_LABEL[rule]}: maximal residual per condition")
        ax.set_ylabel(r"$\max_{(t,x) \in \Omega_{G,A}} R_A[s_k](t,x)$")
        for ax in axes[:, j]:
            ax.set_xlabel("iteration $k$")
            ps.grid(ax)
            ps.legend(ax)
    fig.suptitle(f"Functional selection, {title}")
    fig.tight_layout()
    return fig


# ----------------------------- errors and points over time ------------------
def _spatial_grid(problem, n):
    """Axis values and the points (x, y) of an n x n grid; arrays reshape to [iy, ix]."""
    x = np.linspace(problem.domain["x_min"], problem.domain["x_max"], n)
    return x, np.column_stack([g.ravel() for g in np.meshgrid(x, x)])


def _at_time(t, xy):
    return np.column_stack([np.full(len(xy), t), xy])


def _selected_points(approx, name):
    """Selected points (rows (t, x, y)) of the functional group ``name`` of the final model."""
    g = None if isinstance(approx, ZeroApproximation) else approx.g.get(name)   # NavierStokesRecovery.g
    if g is None or g.size == 0:
        return np.zeros((0, 3))
    return np.atleast_2d(g.points).reshape(-1, 3)


def errors_over_time(approx, problem, times, n_space=25):
    """Relative Err_u(t), Err_p(t) (mean-free) and max |div s_u|(t) on an n_space^2 grid per time."""
    _, xy = _spatial_grid(problem, n_space)
    out = dict(err_u=[], err_p=[], div_max=[])
    for t in times:
        X = _at_time(t, xy)
        U, U_ref = evaluate_chunked(approx.velocity, X), problem.u_exact(X)
        P, P_ref = evaluate_chunked(approx.pressure, X).ravel(), problem.p_exact(X)
        P, P_ref = P - P.mean(), P_ref - P_ref.mean()
        out["err_u"].append(relative_or_absolute(np.linalg.norm(U - U_ref), np.linalg.norm(U_ref))[0])
        out["err_p"].append(relative_or_absolute(np.linalg.norm(P - P_ref), np.linalg.norm(P_ref))[0])
        out["div_max"].append(np.abs(evaluate_chunked(approx.divergence, X)).max())
    return {k: np.array(v) for k, v in out.items()}


def plot_over_time(runs, problem, title, n_curve_t):
    """Final approximation per rule: errors over time (left, middle) and the number of selected
    points per time level and condition (right)."""
    d = problem.domain
    times = np.linspace(d["t_min"], d["t_max"], n_curve_t)
    fig, axes = plt.subplots(1, 3, figsize=ps.FIGSIZE["triple"])
    for rule, res in runs.items():
        if isinstance(res.approximation, ZeroApproximation):
            continue
        ls, lab = RULE_STYLE[rule], RULE_LABEL[rule]
        e = errors_over_time(res.approximation, problem, times)
        axes[0].semilogy(times, e["err_u"], color=ps.COLORS[0], ls=ls, label=rf"$\mathrm{{Err}}_u(t)$, {lab}")
        axes[0].semilogy(times, e["err_p"], color=ps.COLORS[1], ls=ls, label=rf"$\mathrm{{Err}}_p(t)$, {lab}")
        axes[1].semilogy(times, np.maximum(e["div_max"], 1e-300), color=ps.COLORS[2], ls=ls, label=lab)
        for cond, name in (("Lt", "Lt"), ("D", "D"), ("B", "B"), ("B0", "B0")):
            P = _selected_points(res.approximation, name)
            if len(P) == 0:
                continue
            # all candidate levels of the condition (zeros included): t = 0 for B0, t_1..t_n otherwise
            levels = res.time_levels[:1] if cond == "B0" else res.time_levels[1:]
            counts = np.array([np.sum(np.isclose(P[:, 0], t)) for t in levels])
            st = ps.POINTS[CONDITION_KIND[cond]]
            axes[2].plot(levels, counts, color=st["color"], marker=st["marker"], ls=ls,
                         label=f"{CONDITION_LABEL[cond]}, {lab}")
    for ax, t, yl in zip(axes, ("Test errors over time", r"Divergence of $s_u$ over time",
                                "Selected points per time level"),
                         ("relative error", r"$\max_x|\nabla\cdot s_u(t,x)|$", "number of points")):
        ax.set_title(t)
        ax.set_xlabel("$t$")
        ax.set_ylabel(yl)
        ps.grid(ax)
        ps.legend(ax, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ----------------------------- kernel comparison ---------------------------
def run_label(family, kernel, eps_u, eps_p, eps_t):
    tau = r" $\tau = 3.5$" if family == "Matern" else ""
    return (rf"{KERNEL_LABEL[kernel]}, {family}{tau} ($\varepsilon_u = {eps_u:g}$, "
            rf"$\varepsilon_p = {eps_p:g}$, $\varepsilon_t = {eps_t:g}$)")


def plot_kernel_comparison(results, rule, labels):
    """Training residual, Err_u, Err_p and max |div s_u| versus M for every (family, kernel) of one
    rule: color = velocity kernel, line style = generator family."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = (("res_all", "Training residual", r"$\mathrm{Res}$"),
              ("err_u", "Velocity test error", r"$\mathrm{Err}_u$"),
              ("err_p", "Pressure test error", r"$\mathrm{Err}_p$"),
              ("div_max", r"Divergence of $s_u$ on the test mesh", r"$\max|\nabla\cdot s_u|$"))
    for ax, (key, t, yl) in zip(axes.ravel(), panels):
        for (family, kernel, r), res in results.items():
            if r == rule:
                ax.loglog(*_curve(res, key), color=KERNEL_COLOR[kernel], ls=FAMILY_STYLE[family],
                            label=labels[family, kernel])
        ax.set_title(t)
        ax.set_xlabel("$M$")
        ax.set_ylabel(yl)
        ps.grid(ax)
    handles, names = axes[0, 0].get_legend_handles_labels()
    ps.legend(fig, handles=handles, labels=names, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(f"Kernel comparison, {RULE_LABEL[rule]}")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def plot_selection_comparison(results, families, kernels, rules):
    """Functional selection for all runs: per generator family two rows (cumulative number of
    selected functionals per condition; maximal residual per condition), columns = velocity
    kernel, line style = selection rule."""
    fig, axes = plt.subplots(2 * len(families), len(kernels),
                             figsize=(5.5 * len(kernels), 4.2 * 2 * len(families)), squeeze=False)
    for i, family in enumerate(families):
        for j, kernel in enumerate(kernels):
            top, bottom = axes[2 * i, j], axes[2 * i + 1, j]
            for rule in rules:
                res = results.get((family, kernel, rule))
                if res is None:
                    continue
                _selection_axes(top, res, RULE_STYLE[rule], f", {RULE_LABEL[rule]}")
                k, R = condition_residuals(res)
                for cond, r in R.items():
                    ok = (k > 0) & (r > 0)                   # k = 0 and R_Lt(s_0) = 0: not on log axes
                    bottom.loglog(k[ok], r[ok], color=CONDITION_COLOR[cond], ls=RULE_STYLE[rule],
                                    label=f"{CONDITION_LABEL[cond]}, {RULE_LABEL[rule]}")
            top.set_title(f"{KERNEL_LABEL[kernel]}, {family}: selected functionals")
            bottom.set_title(f"{KERNEL_LABEL[kernel]}, {family}: maximal residual per condition")
            if j == 0:
                top.set_ylabel("number of selected functionals")
                bottom.set_ylabel(r"$\max_{(t,x) \in \Omega_{G,A}} R_A[s_k](t,x)$")
            for ax in (top, bottom):
                ax.set_xlabel("iteration $k$")
                ps.grid(ax)
                ps.legend(ax, fontsize=7)
    fig.suptitle("Functional selection")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


def summary_table(results, shape_parameters):
    """Final values per run as rows of a table (printed and written as CSV by the caller);
    shape_parameters[family, kernel][rule] = (eps_u, eps_p, eps_t)."""
    rows = []
    for (family, kernel, rule), res in results.items():
        r = res.records[-1]
        eps_u, eps_p, eps_t = shape_parameters[family, kernel][rule]
        rows.append(dict(family=family, kernel=kernel, rule=rule, eps_u=eps_u, eps_p=eps_p, eps_t=eps_t,
                         termination=res.termination, M=res.M, res=r["res_all"], err_u=r["err_u"],
                         err_p=r["err_p"], div_max=r["div_max"], gn_iter=int(np.nansum(gn_iterations(res))),
                         time=res.time))
    return rows


# ----------------------------- selected points in space--time ---------------
def _points_3d(ax, approx, problem):
    """Selected points of the final model in the space--time cylinder Omega x [0, T] on the 3D axes
    ``ax`` (axes x1, x2, t), one marker style per condition as in plot_style.POINTS."""
    d = problem.domain
    sizes = {"Lt": 18, "B": 12, "B0": 24, "D": 8}
    for cond in ("B0", "Lt", "B", "D"):
        P = _selected_points(approx, cond)
        if len(P) == 0:
            continue
        st = ps.POINTS[CONDITION_KIND[cond]]
        ax.scatter(P[:, 1], P[:, 2], P[:, 0], c=st["color"], marker=st["marker"], s=sizes[cond],
                   depthshade=False, label=f"{CONDITION_LABEL[cond]} points ({len(P)})")
    ax.set_xlim(d["x_min"], d["x_max"])
    ax.set_ylim(d["y_min"], d["y_max"])
    ax.set_zlim(d["t_min"], d["t_max"])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_zlabel(r"$t$")
    ax.set_title("Selected points in space-time")


# ----------------------------- fields -------------------------------------
def _log_field(ax, x, F, label, title):
    pos = F[F > 0]
    norm = ps.error_norm(max(np.percentile(pos, 1), pos.max() * 1e-12), pos.max()) if pos.size else None
    ps.field(ax, x, x, np.maximum(F, norm.vmin) if norm else F, label, cmap=ps.ERROR_CMAP, norm=norm, title=title)


def plot_fields(res, problem, title, n_plot, t_map):
    """Final approximation at t = t_map: speed, pressure, |div s_u| (top); velocity and pressure
    errors and the selected points in space--time, all times (bottom)."""
    approx = res.approximation
    x, xy = _spatial_grid(problem, n_plot)
    X = _at_time(t_map, xy)
    if isinstance(approx, ZeroApproximation):
        U, P, D = np.zeros((len(X), 2)), np.zeros(len(X)), np.zeros(len(X))
    else:
        U = evaluate_chunked(approx.velocity, X)
        P = evaluate_chunked(approx.pressure, X).ravel()
        D = evaluate_chunked(approx.divergence, X).ravel()
    U, P, D = U.reshape(n_plot, n_plot, 2), (P - P.mean()).reshape(n_plot, n_plot), D.reshape(n_plot, n_plot)
    U_true = problem.u_exact(X).reshape(n_plot, n_plot, 2)
    P_true = problem.p_exact(X).reshape(n_plot, n_plot)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ps.field(axes[0, 0], x, x, np.linalg.norm(U, axis=-1), r"$|s_u(t,x)|$",
             title=rf"Speed $|s_u|$ and streamlines, $t = {t_map:g}$")
    axes[0, 0].streamplot(x, x, U[..., 0], U[..., 1], color="white", linewidth=0.6, density=1.0)
    ps.field(axes[0, 1], x, x, P, r"$s^0_p(t,x)$", title=rf"Pressure $s^0_p$ (mean removed), $t = {t_map:g}$")
    _log_field(axes[0, 2], x, np.abs(D), r"$|\nabla\cdot s_u(t,x)|$",
               rf"Divergence $|\nabla\cdot s_u|$ (max {np.abs(D).max():.1e})")
    _log_field(axes[1, 0], x, np.linalg.norm(U - U_true, axis=-1), r"$|s_u - u^*|$", rf"Velocity error, $t = {t_map:g}$")
    _log_field(axes[1, 1], x, np.abs(P - (P_true - P_true.mean())), r"$|s^0_p - p^{*,0}|$",
               rf"Pressure error, $t = {t_map:g}$")
    for ax in axes.ravel()[:5]:
        ax.set_xlim(problem.domain["x_min"], problem.domain["x_max"])
        ax.set_ylim(problem.domain["y_min"], problem.domain["y_max"])
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
    # Selected points of all time levels in space--time (only in their own panel: on the fields
    # they would hide the solution).
    axes[1, 2].remove()
    ax3 = fig.add_subplot(2, 3, 6, projection="3d")
    _points_3d(ax3, approx, problem)
    ps.legend(ax3, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.suptitle(f"{title}: {res.termination} at $M = {res.M}$")
    fig.tight_layout()
    return fig
