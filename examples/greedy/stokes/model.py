"""
Shared driver for the greedy Stokes experiment (stokes_greedy.py, localized vortex).

The experiment script is a thin, editable script: it fixes the problem and a small
block of settings (velocity kernel, generator family, shape parameters, selection rules,
discretization), then calls the functions in this module:

    runs = {rule: model.solve(rule, ...) for rule in rules}   # kernel + candidate grids, cyclic greedy
    model.evaluate(runs, ...)                                 # final errors, convergence and field plots

Velocity kernels W (joint kernel diag(W, phi_p), thesis eq. stokes_joint_kernel):
    DIAG  W = phi I_2           kernels.DiagonalVelocityKernel; div u = 0 collocated explicitly
    DIFF  W = Phi_diff[phi]     differential_kernel, (-Delta I + grad grad^T) phi; divergence-free
    DIV   W = Phi_div[phi]      kernels.DivergenceFreeVelocityKernel; divergence-free
Cycles (stokes_greedy.CYCLES): DIAG (L, D, B, L, D), DIFF/DIV (L, B, L).

This file only wires up the existing code in src/ (kernels, StokesGreedyProblem, CyclicGreedy,
shape_parameters for the optional shape-parameter search).
"""

import os
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import differential_kernel as DK
import grids
import kernels as K
import plot_style as ps
import shape_parameters as SP
from error_measures import TestSet, mean_free, relative_or_absolute, test_norm
from greedy import CyclicGreedy, ExpansionColumns, ZeroApproximation, evaluate_chunked
from stokes_greedy import StokesGreedyProblem


VELOCITY_KERNELS = {"DIAG": "diagonal", "DIFF": "divfree_diff", "DIV": "divfree"}
MATERN_BY_TAU = {3.5: K.MaternProfile, 4.5: DK.DifferentialMaternProfile}    # tau = d/2 + Bessel order
RULE_LABEL = {"fgreedy": "f-greedy", "geometric": "geometric greedy"}       # console; plots: ps.RULE_NAME
CONDITION_LABEL = {"L": "momentum", "D": "divergence", "B": "boundary"}
CONDITION_KIND = {"L": "interior", "D": "other", "B": "boundary"}            # plot_style.POINTS
KERNEL_COLOR = {"DIAG": ps.COLORS[0], "DIFF": ps.COLORS[1], "DIV": ps.COLORS[2]}
FAMILY_STYLE = {"Gaussian": "-", "Matern": "--"}


def matern_orders(kernel):
    """Matern Sobolev orders (tau_u, tau_p): 3.5, except DIFF (C^6 generator for Delta^2 Phi_diff): 4.5."""
    tau = 4.5 if kernel == "DIFF" else 3.5
    return tau, tau


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_generator(family, ep, tau):
    """Radial generator phi(ep r) in d = 2: Gaussian, or Matern of Sobolev order tau (3.5 or 4.5)."""
    if family == "Gaussian":
        return K.GaussianProfile(2, ep)
    if family != "Matern" or tau not in MATERN_BY_TAU:
        raise ValueError(f"Unknown generator {family} (Matern orders: {sorted(MATERN_BY_TAU)}).")
    return MATERN_BY_TAU[tau](2, ep)


def build_kernel(kernel, family, eps_u, eps_p, tau_u, tau_p, nu=1.0):
    """Joint kernel diag(W, phi_p), unscaled; W by name (DIAG, DIFF, DIV)."""
    if kernel not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{kernel}'. Available: {', '.join(VELOCITY_KERNELS)}")
    if kernel == "DIFF" and family == "Matern" and tau_u < 4.5:
        raise ValueError("DIFF needs a C^6 generator (Delta^2 Phi_diff): use tau_u = 4.5.")
    velocity = DK.VELOCITY_KERNELS[VELOCITY_KERNELS[kernel]](build_generator(family, eps_u, tau_u))
    pressure = K.RadialScalarKernel(build_generator(family, eps_p, tau_p))
    return K.VelocityPressureKernel(velocity, pressure, None, nu=nu)


class TestMonitor:
    """Errors of s_k on the n x n test mesh incl. the boundary (thesis error measures):
    Err_u, Err_p (relative; both pressures centered by their means) and max |div s_u|."""

    def __init__(self, problem, n_test):
        self.X = grids.box_closure_grid(problem.lows, problem.highs, n_test)
        self.test_set = TestSet(X=self.X, n_boundary=4 * (n_test - 1))
        self.U = problem.u_exact(self.X)
        self.P0 = mean_free(problem.p_exact(self.X), self.test_set)
        self.u_norm, self.p_norm = test_norm(self.U), test_norm(self.P0)
        # Kernel columns of u, p, div u on the test mesh against the selected functionals, kept
        # over the steps (only the columns of new functionals are evaluated), created on first use.
        self.columns = {}

    def _eval(self, approx, ftype, q):
        if isinstance(approx, ZeroApproximation):
            return np.zeros((len(self.X), q))
        if ftype not in self.columns:
            self.columns[ftype] = ExpansionColumns(approx.kernel, ftype, self.X)
        return self.columns[ftype].apply(approx).reshape(len(self.X), q)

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
def solve(problem, rule, kernel, family, eps_u, eps_p, tau_u, tau_p, n_grid, M_max,
          eps_G=1e-6, pivot_tol=1e-12, n_test=70, monitor_every=5, verbose=False):
    """Build the kernel and the candidate grids, run the cyclic greedy with one selection rule
    and return the GreedyResult (test errors in its records).

    Parameters
    ----------
    problem : flow problem (flow_problems.StokesVortex): data, exact solution, grids.
    rule : "fgreedy" or "geometric".
    kernel : velocity kernel "DIAG", "DIFF" or "DIV".
    family : generator family "Gaussian" or "Matern" (same for velocity and pressure).
    eps_u, eps_p : shape parameters of the velocity and pressure generators, phi(eps r).
    tau_u, tau_p : Matern Sobolev orders (3.5 or 4.5; DIFF needs tau_u = 4.5), unused for Gaussian.
    n_grid : candidate grid n x n on [0,1]^2.
    M_max : maximal number of scalar functionals.
    eps_G : f-greedy tolerance.
    pivot_tol : Cholesky breakdown test (dmm^2, absolute).
    n_test : test mesh n x n (incl. boundary) for the errors.
    monitor_every : test errors and residuals every ... steps (1 = every step, slower).
    verbose : print the errors every monitor_every steps.
    """
    XL, XB = problem.collocation_points(n_grid)
    greedy_problem = StokesGreedyProblem(build_kernel(kernel, family, eps_u, eps_p, tau_u, tau_p, problem.nu),
                                         problem.f_func, problem.u_exact, XL, XB)   # boundary data u = u*
    monitor = TestMonitor(problem, n_test)

    def logged(approx):
        out = monitor(approx)
        if verbose:
            M = 0 if isinstance(approx, ZeroApproximation) else len(approx.b)
            print(f"  M = {M:4d}   Err_u = {out['err_u']:.2e}   Err_p = {out['err_p']:.2e}   "
                  f"max|div s_u| = {out['div_max']:.2e}", flush=True)
        return out

    print(f"\n{kernel}, {RULE_LABEL[rule]}:")
    greedy = CyclicGreedy(greedy_problem, rule, M_max=M_max, eps_G=eps_G, pivot_tol=pivot_tol,
                          monitor=logged, monitor_every=monitor_every, diagnostics_every=monitor_every)
    start = perf_counter()
    result = greedy.run()
    print(f"  -> {result.termination} at M = {result.M} (k = {result.k}) in {perf_counter() - start:.1f} s")
    if result.termination in ("cholesky_breakdown", "recovery_failed"):
        print(f"     {result.message}")
    return result


def search_parameters(problem, kernel, family, grid, n_grid, M_max, rule="fgreedy", eps_G=1e-6,
                      pivot_tol=1e-12, validation=None, cache_dir=None):
    """Shape parameters (eps_u, eps_p) chosen by the search of the thesis (shape_parameters.py):
    the greedy with ``rule`` is run for every pair of grid["u"] x grid["p"], and the pair with the
    smallest final training residual Res is returned (Cholesky breakdowns excluded). With
    ``validation`` = dict(n_interior, n_boundary, seed) the pair with the smallest validation
    residual Res_V is returned instead: the residuals of the final s_k on random points off the
    candidate grid (grids.random_box; for DIAG the divergence residual is validated at the
    interior points). With ``cache_dir`` the search is stored as
    <cache_dir>/<kernel>_<family>_<rule>_n<n_grid>_M<M_max>[_val].json and reused for the same
    settings; the problem's ``parameters`` (if it has any, e.g. gamma of StokesVortex) are part of
    the cache settings."""
    tau_u, tau_p = matern_orders(kernel)
    XL, XB = problem.collocation_points(n_grid)
    make_validation = None
    if validation is not None:
        VL, VB = grids.random_box(problem.lows, problem.highs, **validation)
        make_validation = lambda k: StokesGreedyProblem(k, problem.f_func, problem.u_exact, VL, VB)
    cache = None
    if cache_dir is not None:
        cache = os.path.join(cache_dir, f"{kernel}_{family}_{rule}_n{n_grid}_M{M_max}"
                                        f"{'' if validation is None else '_val'}.json")
    choice = SP.resolve_kernel(
        SP.KernelSpec(kernel, family, search=grid), 2, problem.nu, time=False,
        make_problem=lambda k: StokesGreedyProblem(k, problem.f_func, problem.u_exact, XL, XB),
        M_max=M_max, rule=rule, eps_G=eps_G, greedy_options=dict(pivot_tol=pivot_tol), cache=cache,
        cache_key=dict(problem=type(problem).__name__, n_grid=n_grid, tau=[tau_u, tau_p],
                       **getattr(problem, "parameters", {})),
        build_kernel=lambda eps: build_kernel(kernel, family, eps["u"], eps["p"], tau_u, tau_p, problem.nu),
        make_validation=make_validation, validation_key=validation)
    print(choice.search.table())
    print(choice.describe())
    return choice.eps["u"], choice.eps["p"]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(runs, problem, title, n_plot=121, save_as=None, n_grid=None, selection_steps=()):
    """Final errors per rule, then the convergence figure and one field figure per rule. With
    selection_steps (greedy steps k) and n_grid (candidate grid of the runs) also the point
    selection of the f-greedy at these steps (plot_selection_steps).
    save_as: path prefix for <save_as>_<figure>.{pdf,png}; None shows the figures instead."""
    print(f"\n{'rule':18s} {'termination':20s} {'M':>5s} {'Res':>10s} {'Err_u':>10s} {'Err_p':>10s} "
          f"{'max|div|':>10s}")
    for rule, res in runs.items():
        r = res.records[-1]
        print(f"{RULE_LABEL[rule]:18s} {res.termination:20s} {res.M:5d} {r['res_all']:10.3e} "
              f"{r['err_u']:10.3e} {r['err_p']:10.3e} {r['div_max']:10.3e}")
    ps.apply()
    figs = {"convergence": plot_convergence(runs, title),
            "selection": plot_selection(runs, title)}
    if selection_steps and "fgreedy" in runs:
        figs["selection_steps"] = plot_selection_steps(runs["fgreedy"], problem, "fgreedy", title, n_grid,
                                                       selection_steps)
    for rule, res in runs.items():
        figs[f"fields_{rule}"] = plot_fields(res, problem, rule, title, n_plot)
    if save_as:
        for name, fig in figs.items():
            print("saved:", ps.save(fig, f"{save_as}_{name}"))
    else:
        plt.show()


# ----------------------------- convergence --------------------------------
def _curve(res, key):
    M, y = res.history("M"), res.history(key)
    ok = (M > 0) & np.isfinite(y) & (y > 0)    # s_0 (M = 0) and Res_L(s_0) = 0: not on log axes
    return M[ok], y[ok]


def plot_convergence(runs, title):
    """Training residual Res, test errors Err_u, Err_p and Err_div = max |div s_u| versus M_k; line
    style = selection rule."""
    fig, axes = plt.subplots(2, 2, figsize=ps.FIGSIZE["2x2"], layout="constrained")
    panels = (("res_all", "Training residual", ps.SYMBOL["res"], ps.COLORS[0]),
              ("err_u", "Velocity error", ps.SYMBOL["err_u"], ps.COLORS[0]),
              ("err_p", "Pressure error", ps.SYMBOL["err_p"], ps.COLORS[1]),
              ("div_max", "Divergence error", ps.SYMBOL["err_div"], ps.COLORS[2]))
    for ax, (key, name, symbol, color) in zip(axes.ravel(), panels):
        ps.rule_panel(ax, {rule: _curve(res, key) for rule, res in runs.items()}, name, symbol, color)
    ps.suptitle(fig, "Greedy convergence", title)
    return fig


# ----------------------------- functional selection -----------------------
def cumulative_selection(res):
    """Iterations k = 0, 1, ... and, per condition of the cycle, the cumulative number of scalar
    functionals selected up to step k (Lambda_L, Lambda_B: d per point, Lambda_D: 1)."""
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
        ok = (k > 0) & (r > 0)                           # k = 0 and R_L(s_0) = 0: not on log axes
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
    shade = selection rule. The cyclic greedy fixes the order of the conditions, so the
    left panel deviates from the cycle ratio only where an entry is skipped (residual <= eps_G); the
    right panel shows which condition limits s_k."""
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


# ----------------------------- point selection step by step ----------------
def residual_snapshots(res, problem, n_grid, steps):
    """Momentum residual R_L[s_k] on the n_grid x n_grid candidates for the greedy steps k in ``steps``:
    dict k -> array [iy, ix], and the coordinates x of the grid. The recorded selections of ``res``
    are repeated (CyclicGreedy.select), so s_k is the approximation of the run itself."""
    XL, XB = problem.collocation_points(n_grid)
    greedy = CyclicGreedy(StokesGreedyProblem(res.approximation.kernel, problem.f_func, problem.u_exact, XL, XB),
                          res.method, M_max=res.M_max, eps_G=res.eps_G, pivot_tol=0.0,
                          diagnostics_every=len(res.records) + 1)
    x, ix = np.unique(XL[:, 0].round(12), return_inverse=True)
    y, iy = np.unique(XL[:, 1].round(12), return_inverse=True)
    fields = {}
    for k in range(max(steps) + 1):
        if k > 0:
            status, message = greedy.select(res.records[k]["condition"], res.records[k]["index"])
            if status != "ok":
                raise RuntimeError(f"Selection {k} could not be repeated: {status} ({message})")
        if k in steps:
            fields[k] = np.full((len(y), len(x)), np.nan)
            fields[k][iy, ix] = greedy.residual("L")
    return x, y, fields


def plot_selection_steps(res, problem, rule, title, n_grid, steps):
    """How the greedy picks its points: per step k of ``steps`` (panels) the momentum residual
    R_L[s_k] on the candidate grid relative to its maximum (given in the panel title), the points
    selected so far and the next point x_{k+1} (star), for the f-greedy the maximizer of the residual of
    its condition. Steps without a next point (k >= final k) are left out; if x_{k+1} is not a momentum
    point, the star is not at the maximum of the field shown."""
    steps = [k for k in sorted(set(steps)) if k < res.k]
    x, y, fields = residual_snapshots(res, problem, n_grid, steps)
    n_rows = int(np.ceil(len(steps) / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(ps.WIDTH, 0.8 + 2.2 * n_rows), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    for ax, k in zip(axes.ravel(), steps):
        R_max = fields[k].max()
        im = ax.pcolormesh(x, y, fields[k] / R_max, shading="auto", cmap=ps.ERROR_CMAP, vmin=0, vmax=1,
                           rasterized=True)
        picks = res.records[1:k + 1]
        for cond in dict.fromkeys(res.cycle):
            P = np.array([r["point"] for r in picks if r["condition"] == cond]).reshape(-1, 2)
            ps.points(ax, P, CONDITION_KIND[cond], CONDITION_LABEL[cond], size=13, edge="white")
        ax.scatter(*res.records[k + 1]["point"], marker="*", s=130, c="cyan", edgecolors="black", linewidths=0.7,
                   zorder=5, clip_on=False, label="next point $x_{k+1}$")
        ps.spatial_axes(ax, dict(x_min=0, x_max=1, y_min=0, y_max=1), nbins=2)
        ax.label_outer()
        mantissa, exponent = f"{R_max:.1e}".split("e")
        ax.set_title(f"$k = {k}$, $M_k = {res.records[k]['M']}$\n"
                     rf"$\max\,\mathcal{{R}}_{{\mathcal{{L}}}}[s_k] = {mantissa} \cdot 10^{{{int(exponent)}}}$")
    for ax in axes.ravel()[len(steps):]:
        ax.set_visible(False)
    fig.colorbar(im, ax=axes, aspect=30,
                 label=r"$\mathcal{R}_{\mathcal{L}}[s_k]\,/\,\max\,\mathcal{R}_{\mathcal{L}}[s_k]$")
    handles, names = axes.ravel()[0].get_legend_handles_labels()
    ps.legend(fig, handles=handles, labels=names, loc="outside lower center", ncol=len(names))
    ps.suptitle(fig, f"Point selection ({ps.RULE_NAME[rule]})", title)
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
    ps.legend(fig, handles=handles, labels=names, loc="outside lower center", ncol=3)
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
    """Final values per run as rows of a table (printed and written as CSV by the caller)."""
    rows = []
    for (family, kernel, rule), res in results.items():
        r = res.records[-1]
        rows.append(dict(family=family, kernel=kernel, rule=rule, eps_u=shape_parameters[family, kernel][0],
                         eps_p=shape_parameters[family, kernel][1], termination=res.termination, M=res.M,
                         res=r["res_all"], err_u=r["err_u"], err_p=r["err_p"], div_max=r["div_max"],
                         time=res.time))
    return rows


# ----------------------------- fields -------------------------------------
def plot_fields(res, problem, rule, title, n_plot):
    """Final approximation: speed with streamlines, pressure and the selected points (top), velocity
    and pressure errors and |div s_u| (bottom)."""
    approx = res.approximation
    x = np.linspace(0, 1, n_plot)
    X = np.column_stack([g.ravel() for g in np.meshgrid(x, x)])                # [iy, ix] order
    ev = lambda f, q: evaluate_chunked(lambda Y: approx.apply(f, Y), X, 2000).reshape(n_plot, n_plot, q)
    U, P, D = ev("V", 2), ev("P", 1)[..., 0], ev("D", 1)[..., 0]
    P = P - P.mean()
    U_true = problem.u_exact(X).reshape(n_plot, n_plot, 2)
    P_true = problem.p_exact(X).reshape(n_plot, n_plot)
    fig, axes = ps.flow_figure()
    ps.flow_fields(axes, x, U, P, D, U_true, P_true - P_true.mean())
    ax = axes[5]
    for cond, size in (("L", 4), ("B", 4), ("D", 3)):                          # D on top of L
        group = approx.group(cond)
        if group is not None and len(group.points):
            ps.points(ax, group.points, CONDITION_KIND[cond], f"{CONDITION_LABEL[cond]} ({len(group.points)})",
                      size=size)
    ax.set_title("Selected points")
    ps.grid(ax)
    ps.points_legend(ax, ncol=2, drop=0.14)
    ps.flow_axes(axes, dict(x_min=0, x_max=1, y_min=0, y_max=1))
    ps.suptitle(fig, f"Approximation ({ps.RULE_NAME[rule]}, $M = {res.M}$)", title)
    return fig
