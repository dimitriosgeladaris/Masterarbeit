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
RULE_LABEL = {"fgreedy": "f-greedy", "geometric": "geometric greedy"}       # console; plots: ps.RULE_NAME
CONDITION_LABEL = {"Lt": "momentum", "D": "divergence", "B": "boundary", "B0": "initial"}
CONDITION_KIND = {"Lt": "interior", "D": "other", "B": "boundary", "B0": "initial"}   # plot_style.POINTS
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
        figs[f"fields_{rule}"] = plot_fields(res, problem, rule, title, n_plot, t_map)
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
    """Training residual Res, test errors Err_u, Err_p, Err_div = max |div s_u| and the Gauss--Newton
    iterations per greedy step versus M_k; line style = selection rule."""
    fig, axes = plt.subplots(3, 2, figsize=ps.FIGSIZE["3x2"], layout="constrained")
    axes = axes.ravel()
    panels = (("res_all", "Training residual", ps.SYMBOL["res"], ps.COLORS[0]),
              ("err_u", "Velocity error", ps.SYMBOL["err_u"], ps.COLORS[0]),
              ("err_p", "Pressure error", ps.SYMBOL["err_p"], ps.COLORS[1]),
              ("div_max", "Divergence error", ps.SYMBOL["err_div"], ps.COLORS[2]))
    for ax, (key, name, symbol, color) in zip(axes, panels):
        ps.rule_panel(ax, {rule: _curve(res, key) for rule, res in runs.items()}, name, symbol, color)
    steps = {rule: (res.history("M")[1:], gn_iterations(res)[1:]) for rule, res in runs.items()}
    ps.rule_panel(axes[4], steps, "Gauss–Newton iterations per greedy step", "number of iterations",
                  ps.COLORS[3], yscale="linear")
    axes[5].axis("off")
    ps.suptitle(fig, "Greedy convergence", title)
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


def _condition_style(cond, rule):
    """Label and style of the curve of one condition; rule: if several rules share the panel."""
    kind = CONDITION_KIND[cond]
    if rule is None:
        return dict(label=CONDITION_LABEL[cond], **ps.condition_curve(kind))
    return dict(label=f"{CONDITION_LABEL[cond]}, {ps.RULE_NAME[rule]}", **ps.rule_condition_curve(kind, rule))


def _selection_axes(ax, res, rule=None):
    k, counts = cumulative_selection(res)
    for cond, n in counts.items():
        ax.plot(k, n, **_condition_style(cond, rule))


def _residual_axes(ax, res, rule=None):
    k, R = condition_residuals(res)
    for cond, r in R.items():
        ok = (k > 0) & (r > 0)                           # k = 0 and R_Lt(s_0) = 0: not on log axes
        ax.loglog(k[ok], r[ok], **_condition_style(cond, rule))


def condition_residuals(res):
    """Iterations k with diagnostics and, per condition, max R_A[s_k] on its full candidate grid."""
    recs = [r for r in res.records if r.get("res") is not None]
    k = np.array([r["k"] for r in recs])
    return k, {c: np.array([r["res"][c] for r in recs]) for c in dict.fromkeys(res.cycle)}


def plot_selection(runs, title):
    """Cumulative functional selection over the greedy steps (left: number of selected scalar
    functionals per condition, their sum is M_k) and the residual Res_A(s_k) per condition on its
    candidate grid (right), all rules in the same panels: marker and hue = condition, line style and
    shade = selection rule."""
    fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.9), layout="constrained")
    several = len(runs) > 1
    for rule, res in runs.items():
        _selection_axes(axes[0], res, rule if several else None)
        _residual_axes(axes[1], res, rule if several else None)
    for ax, name, ylabel in zip(axes, ("Selected functionals", "Residual per condition"),
                                (ps.LABEL["functionals"], ps.SYMBOL["res_cond"])):
        ax.set(title=name, xlabel=ps.LABEL["k"], ylabel=ylabel)
        ps.grid(ax)
    handles, names = axes[0].get_legend_handles_labels()
    ps.legend(fig, handles=handles, labels=names, loc="outside lower center",
              ncol=len(runs) if several else len(names))
    ps.suptitle(fig, "Functional selection", title)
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
    """Final approximation per rule: Err_u(t), Err_p(t), max_x |div s_u|(t) (line style = rule) and the
    number of selected points per time level (color and marker = condition, line style = rule)."""
    d = problem.domain
    times = np.linspace(d["t_min"], d["t_max"], n_curve_t)
    fig, axes = plt.subplots(2, 2, figsize=(ps.WIDTH, 5.8), layout="constrained")
    axes = axes.ravel()
    runs = {rule: res for rule, res in runs.items() if not isinstance(res.approximation, ZeroApproximation)}
    errors = {rule: errors_over_time(res.approximation, problem, times) for rule, res in runs.items()}
    panels = (("err_u", "Velocity error over time", r"$\mathrm{Err}_u(t)$", ps.COLORS[0]),
              ("err_p", "Pressure error over time", r"$\mathrm{Err}_p(t)$", ps.COLORS[1]),
              ("div_max", "Divergence error over time", r"$\max_x\,|(\nabla\cdot s_u)(t,x)|$", ps.COLORS[2]))
    for ax, (key, name, symbol, color) in zip(axes, panels):
        curves = {rule: (times, np.maximum(e[key], 1e-300)) for rule, e in errors.items()}
        ps.rule_panel(ax, curves, name, symbol, color, xlabel="time $t$", xscale="linear")
    ax = axes[3]
    for cond, kind in CONDITION_KIND.items():
        for rule, res in runs.items():
            P = _selected_points(res.approximation, cond)
            if len(P) == 0:
                continue
            # all candidate levels of the condition (zeros included): t = 0 for B0, t_1..t_n otherwise
            levels = res.time_levels[:1] if cond == "B0" else res.time_levels[1:]
            counts = np.array([np.sum(np.isclose(P[:, 0], t)) for t in levels])
            ax.plot(levels, counts, label=f"{CONDITION_LABEL[cond]}, {ps.RULE_NAME[rule]}",
                    **dict(ps.condition_curve(kind, ps.RULE_STYLE[rule]), markevery=None))
    ax.set(title="Selected points per time level", xlabel="time $t$", ylabel="number of points")
    ps.grid(ax)
    handles, names = ax.get_legend_handles_labels()
    ps.legend(fig, handles=handles, labels=names, loc="outside lower center", ncol=4, fontsize=7,
              title="Selected points per time level", title_fontsize=7)
    ps.suptitle(fig, "Errors and selected points over time", title)
    return fig


# ----------------------------- kernel comparison ---------------------------
def plot_kernel_comparison(results, rule, title):
    """Training residual, Err_u, Err_p and Err_div = max |div s_u| versus M_k for every (family,
    kernel) of one rule: color and marker = velocity kernel, line style = generator family.
    title: name of the problem."""
    fig, axes = plt.subplots(2, 2, figsize=(ps.WIDTH, 6.0), layout="constrained")
    panels = (("res_all", "Training residual", ps.SYMBOL["res"]), ("err_u", "Velocity error", ps.SYMBOL["err_u"]),
              ("err_p", "Pressure error", ps.SYMBOL["err_p"]),
              ("div_max", "Divergence error", ps.SYMBOL["err_div"]))
    for ax, (key, name, symbol) in zip(axes.ravel(), panels):
        for (family, kernel, r), res in results.items():
            if r == rule:
                ax.loglog(*_curve(res, key), color=KERNEL_COLOR[kernel], ls=FAMILY_STYLE[family],
                          marker=ps.KERNEL_MARKER[kernel], markersize=4, markevery=0.12,
                          label=f"{ps.KERNEL_NAME[kernel]}, {ps.FAMILY_NAME[family]}")
        ax.set_title(name)
        ax.set_xlabel(ps.LABEL["M"])
        ax.set_ylabel(symbol)
        ps.grid(ax)
    handles, names = axes[0, 0].get_legend_handles_labels()
    ps.legend(fig, handles=handles, labels=names, loc="outside lower center", ncol=2)
    kernels = ", ".join(ps.KERNEL_NAME[k] for k in dict.fromkeys(key[1] for key in results))
    ps.suptitle(fig, f"Kernel comparison ({ps.RULE_NAME[rule]})", f"{title}, {kernels}")
    return fig


def plot_selection_comparison(results, families, kernels, rules, title):
    """Functional selection for all runs: per generator family two rows (cumulative number of
    selected functionals per condition; residual Res_A(s_k) per condition), columns = velocity
    kernel; marker and hue = condition, line style and shade = selection rule. title: name of the problem."""
    fig, axes = plt.subplots(2 * len(families), len(kernels), figsize=(ps.WIDTH, 2.4 * 2 * len(families)),
                             squeeze=False, layout="constrained")
    for i, family in enumerate(families):
        for j, kernel in enumerate(kernels):
            top, bottom = axes[2 * i, j], axes[2 * i + 1, j]
            for rule in rules:
                res = results.get((family, kernel, rule))
                if res is not None:
                    _selection_axes(top, res, rule)
                    _residual_axes(bottom, res, rule)
            top.set_title(f"{ps.KERNEL_NAME[kernel]}, {ps.FAMILY_NAME[family]}")
            if j == 0:
                top.set_ylabel(ps.LABEL["functionals"])
                bottom.set_ylabel(ps.SYMBOL["res_cond"])
            for ax in (top, bottom):
                ax.set_xlabel(ps.LABEL["k"])
                ps.grid(ax)
    # One legend for all panels (the kernels have different conditions).
    entries = {name: h for ax in axes.ravel() for h, name in zip(*ax.get_legend_handles_labels())}
    ps.legend(fig, handles=list(entries.values()), labels=list(entries), loc="outside lower center", ncol=3)
    ps.suptitle(fig, "Functional selection", title + ", " + ", ".join(ps.KERNEL_NAME[k] for k in kernels))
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
    sizes = {"Lt": 7, "B": 5, "B0": 9, "D": 4}
    for cond in ("B0", "Lt", "B", "D"):
        P = _selected_points(approx, cond)
        if len(P) == 0:
            continue
        st = ps.POINTS[CONDITION_KIND[cond]]
        ax.scatter(P[:, 1], P[:, 2], P[:, 0], c=st["color"], marker=st["marker"], s=sizes[cond],
                   depthshade=False, label=f"{CONDITION_LABEL[cond]} ({len(P)})")
    ax.set_xlim(d["x_min"], d["x_max"])
    ax.set_ylim(d["y_min"], d["y_max"])
    ax.set_zlim(d["t_min"], d["t_max"])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_zlabel(r"$t$")
    ax.locator_params(nbins=3)
    ax.set_box_aspect(None, zoom=0.9)
    ax.set_title("Selected points")


# ----------------------------- fields -------------------------------------
def plot_fields(res, problem, rule, title, n_plot, t_map):
    """Final approximation at t = t_map: speed with streamlines and pressure (top), velocity and
    pressure errors (middle), |div s_u| and the selected points of all times in space--time (bottom)."""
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
    fig, axes = plt.subplots(3, 2, figsize=ps.FIGSIZE["fields"], layout="constrained")
    axes = axes.ravel()
    ps.flow_fields(axes, x, U, P, D, U_true, P_true - P_true.mean())
    for ax in axes[:5]:
        ps.spatial_axes(ax, problem.domain)
    # Selected points of all time levels in space--time (only in their own panel: on the fields
    # they would hide the solution).
    axes[5].remove()
    ax3 = fig.add_subplot(3, 2, 6, projection="3d")
    _points_3d(ax3, approx, problem)
    ps.points_legend(ax3, ncol=2, drop=0.15)
    ps.suptitle(fig, f"Approximation at $t = {t_map:g}$ ({ps.RULE_NAME[rule]}, $M = {res.M}$)", title)
    return fig
