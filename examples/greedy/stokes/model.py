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
RULE_LABEL = {"fgreedy": "f-greedy", "geometric": "geometric greedy"}
RULE_STYLE = {"fgreedy": "-", "geometric": "--"}
CONDITION_LABEL = {"L": "momentum", "D": "divergence", "B": "boundary"}
CONDITION_COLOR = {"L": ps.POINTS["interior"]["color"], "D": ps.POINTS["other"]["color"],
                   "B": ps.POINTS["boundary"]["color"]}                       # as the selected points
# Plot names of the velocity kernels (thesis notation).
KERNEL_LABEL = {"DIAG": r"$W = \varphi I_d$", "DIFF": r"$W = \Phi_{\mathrm{diff}}$",
                "DIV": r"$W = \Phi_{\mathrm{div}}$"}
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
    candidate grid (shape_parameters.validation_points; for DIAG the divergence residual is
    validated at the interior points). With ``cache_dir`` the search is stored as
    <cache_dir>/<kernel>_<family>_<rule>_n<n_grid>_M<M_max>[_val].json and reused for the same
    settings; the problem's ``parameters`` (if it has any, e.g. gamma of StokesVortex) are part of
    the cache settings."""
    tau_u, tau_p = matern_orders(kernel)
    XL, XB = problem.collocation_points(n_grid)
    make_validation = None
    if validation is not None:
        VL, VB = SP.validation_points(problem.lows, problem.highs, **validation)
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
def evaluate(runs, problem, title, n_plot=121, save_as=None):
    """Final errors per rule, then the convergence figure and one field figure per rule.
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
    for rule, res in runs.items():
        figs[f"fields_{rule}"] = plot_fields(res, problem, f"{title}, {RULE_LABEL[rule]}", n_plot)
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
    """Training residual Res, test errors Err_u / Err_p and max |div s_u| versus M, per rule."""
    fig, axes = plt.subplots(1, 3, figsize=ps.FIGSIZE["triple"])
    for rule, res in runs.items():
        ls, lab = RULE_STYLE[rule], RULE_LABEL[rule]
        axes[0].loglog(*_curve(res, "res_all"), color=ps.COLORS[0], ls=ls, label=rf"$\mathrm{{Res}}$, {lab}")
        axes[1].loglog(*_curve(res, "err_u"), color=ps.COLORS[0], ls=ls, label=rf"$\mathrm{{Err}}_u$, {lab}")
        axes[1].loglog(*_curve(res, "err_p"), color=ps.COLORS[1], ls=ls, label=rf"$\mathrm{{Err}}_p$, {lab}")
        axes[2].loglog(*_curve(res, "div_max"), color=ps.COLORS[2], ls=ls, label=lab)
    for ax, t, yl in zip(axes, ("Training residual", "Test errors", r"Divergence of $s_u$ on the test mesh"),
                         ("residual", "relative error", r"$\max|\nabla\cdot s_u|$")):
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
    functionals selected up to step k (Lambda_L, Lambda_B: d per point, Lambda_D: 1)."""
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
    """Per rule (columns): cumulative functional selection over the iterations, as in
    greedy_Forschungsarbeit (top: number of selected scalar functionals per condition, their sum is
    M), and the maximal residual per condition on its candidate grid (bottom). The cyclic greedy
    fixes the order of the conditions, so the top row deviates from the cycle ratio only where an
    entry is skipped (residual <= eps_G); the bottom row shows which condition limits s_k."""
    fig, axes = plt.subplots(2, len(runs), figsize=(7 * len(runs), 9), squeeze=False)
    for j, (rule, res) in enumerate(runs.items()):
        ax = axes[0, j]
        _selection_axes(ax, res)
        ax.set_title(f"{RULE_LABEL[rule]}: {res.termination} at $M = {res.M}$")
        ax.set_ylabel("number of selected functionals")
        ax = axes[1, j]
        k, R = condition_residuals(res)
        for cond, r in R.items():
            ok = (k > 0) & (r > 0)                       # k = 0 and R_L(s_0) = 0: not on log axes
            ax.loglog(k[ok], r[ok], color=CONDITION_COLOR[cond], label=CONDITION_LABEL[cond])
        ax.set_title(f"{RULE_LABEL[rule]}: maximal residual per condition")
        ax.set_ylabel(r"$\max_{x \in \Omega_{G,A}} R_A[s_k](x)$")
        for ax in axes[:, j]:
            ax.set_xlabel("iteration $k$")
            ps.grid(ax)
            ps.legend(ax)
    fig.suptitle(f"Functional selection, {title}")
    fig.tight_layout()
    return fig


# ----------------------------- kernel comparison ---------------------------
def run_label(family, kernel, eps_u, eps_p):
    tau = ""
    if family == "Matern":
        tau = rf" $\tau = {matern_orders(kernel)[0]:g}$"
    return rf"{KERNEL_LABEL[kernel]}, {family}{tau} ($\varepsilon_u = {eps_u:g}$, $\varepsilon_p = {eps_p:g}$)"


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
                    ok = (k > 0) & (r > 0)                   # k = 0 and R_L(s_0) = 0: not on log axes
                    bottom.loglog(k[ok], r[ok], color=CONDITION_COLOR[cond], ls=RULE_STYLE[rule],
                                    label=f"{CONDITION_LABEL[cond]}, {RULE_LABEL[rule]}")
            top.set_title(f"{KERNEL_LABEL[kernel]}, {family}: selected functionals")
            bottom.set_title(f"{KERNEL_LABEL[kernel]}, {family}: maximal residual per condition")
            if j == 0:
                top.set_ylabel("number of selected functionals")
                bottom.set_ylabel(r"$\max_{x \in \Omega_{G,A}} R_A[s_k](x)$")
            for ax in (top, bottom):
                ax.set_xlabel("iteration $k$")
                ps.grid(ax)
                ps.legend(ax, fontsize=7)
    fig.suptitle("Functional selection")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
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
def _log_field(ax, x, F, label, title):
    pos = F[F > 0]
    norm = ps.error_norm(max(np.percentile(pos, 1), pos.max() * 1e-12), pos.max()) if pos.size else None
    ps.field(ax, x, x, np.maximum(F, norm.vmin) if norm else F, label, cmap=ps.ERROR_CMAP, norm=norm, title=title)


def plot_fields(res, problem, title, n_plot):
    """Final approximation: speed, pressure, |div s_u| (top); velocity and pressure errors and the
    selected points (bottom)."""
    approx = res.approximation
    x = np.linspace(0, 1, n_plot)
    X = np.column_stack([g.ravel() for g in np.meshgrid(x, x)])                # [iy, ix] order
    ev = lambda f, q: evaluate_chunked(lambda Y: approx.apply(f, Y), X, 2000).reshape(n_plot, n_plot, q)
    U, P, D = ev("V", 2), ev("P", 1)[..., 0], ev("D", 1)[..., 0]
    P = P - P.mean()
    U_true = problem.u_exact(X).reshape(n_plot, n_plot, 2)
    P_true = problem.p_exact(X).reshape(n_plot, n_plot)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ps.field(axes[0, 0], x, x, np.linalg.norm(U, axis=-1), r"$|s_u(x)|$", title=r"Speed $|s_u|$ and streamlines")
    axes[0, 0].streamplot(x, x, U[..., 0], U[..., 1], color="white", linewidth=0.6, density=1.0)
    ps.field(axes[0, 1], x, x, P, r"$s^0_p(x)$", title=r"Pressure $s^0_p$ (mean removed)")
    _log_field(axes[0, 2], x, np.abs(D), r"$|\nabla\cdot s_u(x)|$",
               rf"Divergence $|\nabla\cdot s_u|$ (max {np.abs(D).max():.1e})")
    _log_field(axes[1, 0], x, np.linalg.norm(U - U_true, axis=-1), r"$|s_u - u^*|$", "Velocity error")
    _log_field(axes[1, 1], x, np.abs(P - (P_true - P_true.mean())), r"$|s^0_p - p^{*,0}|$", "Pressure error")
    pts = lambda name: approx.group(name).points if approx.group(name) is not None else np.zeros((0, 2))
    axes[1, 2].set_title("Selected points")
    for ax in axes.ravel():
        edge = None if ax is axes[1, 2] else "white"
        ps.points(ax, pts("L"), "interior", rf"momentum points ({len(pts('L'))})", size=22, edge=edge)
        ps.points(ax, pts("B"), "boundary", rf"boundary points ({len(pts('B'))})", size=14, edge=edge)
        if len(pts("D")):
            ps.points(ax, pts("D"), "other", rf"divergence points ({len(pts('D'))})", size=8)   # on top of L
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
    ps.grid(axes[1, 2])
    ps.legend(axes[1, 2], loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(f"{title}: {res.termination} at $M = {res.M}$")
    fig.tight_layout()
    return fig
