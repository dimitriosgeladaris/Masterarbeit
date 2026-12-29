"""
Figures of the full-collocation experiments (examples/collocation/<pde>/), in the project plot
template (plot_style.py: standard matplotlib, viridis fields, inferno log errors, color cycle
C0.. with one line style per curve, dotted grid; points interior blue o, boundary red s, initial green ^, divergence orange x).

    plot_loss_history        loss Phi(z~^(k)) over the Gauss--Newton steps (Chen et al., Figure 3(b))
    plot_gauss_newton        merit, step norm, test error and step length per iteration (all)
    plot_burgers_solution    Burgers: points over the reference, merit history, error fields,
                             time slices (the content of Chen et al., Figure 3)
    plot_error_over_M        Burgers: RMS / max error over M with the values of Chen et al., Table 2
    plot_fields_2d           Stokes, Taylor--Green: speed, pressure, divergence, errors, points
    plot_errors_over_time    Taylor--Green: Err_u(t), Err_p(t), max |div s_u|(t)
    finish                   show or save (PDF + PNG) the figures

Runs are collocation_model.CollocationRun objects; the field figures evaluate run.model.
"""

import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps
from greedy import evaluate_chunked

POINT_KIND = {"L": "interior", "Lt": "interior", "B": "boundary", "B0": "initial", "D": "other"}
POINT_LABEL = {"L": "momentum", "Lt": "momentum", "B": "boundary", "B0": "initial", "D": "divergence"}
RMS = r"$\|s_u - u^*\|_{\mathrm{test}}$"
MERIT = r"$\Phi(\tilde z^{(k)})$"


def finish(figs, save_as=None):
    """Save every figure as <save_as>_<name>.{pdf,png}, or show them if save_as is None."""
    if save_as:
        for name, fig in figs.items():
            print("saved:", ps.save(fig, f"{save_as}_{name}"))
    else:
        plt.show()


def _run_style(i):
    """Color, line style and marker of the i-th run."""
    return dict(color=ps.COLORS[i % len(ps.COLORS)], ls=ps.LINESTYLES[i % len(ps.LINESTYLES)],
                marker=ps.MARKERS[i % len(ps.MARKERS)], ms=4)


# ---------------------------------------------------------------------------
# Gauss--Newton
# ---------------------------------------------------------------------------
def _merit_axes(ax, runs):
    """Merit function Phi(z~^(k)) over the Gauss--Newton iterations, one curve per run."""
    for i, (label, run) in enumerate(runs.items()):
        if run.result is not None:
            merits = run.result.merits
            ax.semilogy(np.arange(len(merits)), merits, label=label, **_run_style(i))
    ax.set_title("Merit function")
    ax.set_xlabel(ps.LABEL["gn"])
    ax.set_ylabel(MERIT)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ps.grid(ax)


def plot_loss_history(runs, title):
    """Loss function over the Gauss--Newton steps, as in Chen et al. (2021), Figures 2(b), 3(b), 4(b):
    the merit function Phi(z~^(k)) = rho(z~^(k))^T K_Lambda^{-1} rho(z~^(k)) (their eq. (27), the
    constraints eliminated; with the nugget of K_Lambda) at the iterates k = 0 (z~^(0) = 0), 1, ...
    runs: dict label -> CollocationRun (one curve each)."""
    fig, ax = plt.subplots(figsize=ps.FIGSIZE["single"], layout="constrained")
    _merit_axes(ax, runs)
    ax.set_title("")                                     # one panel: only the figure title
    ps.legend(ax)
    ps.suptitle(fig, "Merit function", title)
    return fig


def plot_gauss_newton(runs, title, error_key="err_u", error_label=r"$\mathrm{Err}_u$"):
    """Per Gauss--Newton iteration k: merit Phi(z~^(k)), step norm ||Delta_k||, test error of the
    iterate and accepted step length alpha. runs: dict label -> CollocationRun (one color, line style
    and marker each)."""
    fig, axes = plt.subplots(2, 2, figsize=ps.FIGSIZE["2x2"], layout="constrained")
    axes = axes.ravel()
    _merit_axes(axes[0], runs)
    for i, (label, run) in enumerate(runs.items()):
        if run.result is None:
            continue
        style = _run_style(i)
        h = run.result.history
        axes[1].semilogy([e["iter"] for e in h], [e["step_norm"] for e in h], **style)
        if run.iterates:
            err = run.history(error_key)
            axes[2].semilogy(np.arange(len(err)), err, **style)
        acc = [e for e in h if e["alpha"] > 0]
        axes[3].plot([e["iter"] for e in acc], [e["alpha"] for e in acc], **style)
    panels = (("Norm of the Gauss–Newton step", r"$\|\Delta_k\|_2$"), ("Test error of the iterate", error_label),
              ("Step length", r"$\alpha$"))
    for ax, (name, symbol) in zip(axes[1:], panels):
        ax.set_title(name)
        ax.set_xlabel(ps.LABEL["gn"])
        ax.set_ylabel(symbol)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ps.grid(ax)
    handles, names = axes[0].get_legend_handles_labels()
    ps.legend(fig, handles=handles, labels=names, loc="outside lower center", ncol=2)
    ps.suptitle(fig, "Gauss–Newton iterations", title)
    return fig


# ---------------------------------------------------------------------------
# Burgers
# ---------------------------------------------------------------------------
def _space_time_grid(problem, n_x, n_t):
    d = problem.domain
    x = np.linspace(d["x_min"], d["x_max"], n_x)
    t = np.linspace(d["t_min"], d["t_max"], n_t)
    T, Xg = np.meshgrid(t, x, indexing="ij")
    return x, t, np.column_stack([T.ravel(), Xg.ravel()])


def plot_burgers_solution(runs, problem, nu, title, n_plot_x=401, n_plot_t=101, slice_times=(0.2, 0.5, 0.8),
                          point_size=4):
    """Content of Chen et al., Figure 3, for every run:
    collocation points over the reference u* (Cole--Hopf) and merit history of every run (first row),
    absolute error |s_u - u*| of every run (one log color scale), s_u and u* at ``slice_times``.
    runs: dict label -> CollocationRun of the same point set."""
    runs = {k: r for k, r in runs.items() if r.ok}
    x, t, X = _space_time_grid(problem, n_plot_x, n_plot_t)
    U_ref = problem.reference(t, x, nu)                                       # [it, ix]
    U = {k: evaluate_chunked(r.model.velocity, X).reshape(U_ref.shape) for k, r in runs.items()}
    E = {k: np.abs(u - U_ref) for k, u in U.items()}
    norm = ps.log_norm(*E.values())

    # Points and merit, then the error fields (two per row), below one panel per time slice.
    n_rows = 1 + (len(runs) + 1) // 2
    fig = plt.figure(figsize=(ps.WIDTH, 3.0 * n_rows + 2.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.0 * n_rows, 2.5])
    panels = top.subplots(n_rows, 2).ravel() if n_rows > 1 else top.subplots(1, 2)
    slices = np.atleast_1d(bottom.subplots(1, len(slice_times)))
    ax = panels[0]
    ps.field(ax, x, t, U_ref, r"$u^*(t,x)$", title="Reference and collocation points")
    first = next(iter(runs.values()), None)
    if first is not None:
        for cond in ("Lt", "B", "B0"):
            P = first.points.get(cond)
            if P is not None and len(P):
                ps.points(ax, P[:, ::-1], POINT_KIND[cond], f"{POINT_LABEL[cond]} ({len(P)})", size=point_size)
        ps.points_legend(ax, markerscale=2)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t$")
    ax = panels[1]
    _merit_axes(ax, runs)
    ps.legend(ax)
    for ax in panels[2 + len(runs):]:
        ax.axis("off")
    for ax, (label, e) in zip(panels[2:], E.items()):
        ps.log_field(ax, x, t, e, r"$|s_u - u^*|$", f"Absolute error, {label}", norm)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
    for ax, ts in zip(slices, slice_times):
        it = int(np.argmin(np.abs(t - ts)))
        for i, (label, u) in enumerate(U.items()):
            ax.plot(x, u[it], label=label, **dict(_run_style(i), marker=None))
        ax.plot(x, U_ref[it], ":", color="black", label="reference $u^*$")
        ax.set_title(f"$t = {t[it]:.3g}$")
        ax.set_xlabel("$x$")
        ps.grid(ax)
    slices[0].set_ylabel("$u(t,x)$")
    # One legend for all time slices, below the figure.
    handles, names = slices[0].get_legend_handles_labels()
    ps.legend(bottom, handles=handles, labels=names, loc="outside lower center", ncol=3)
    ps.suptitle(fig, "Full collocation", title)
    return fig


def plot_error_over_M(table, title, paper=None):
    """Absolute RMS ("L2") and max ("Linf") errors over M: mean over the random draws with their
    range (min, max) as error bars, and the values of Chen et al., Table 2 (``paper``:
    dict(M=..., rms=..., max=...)). table: dict M -> dict(rms=array, max=array) over the draws."""
    fig, axes = plt.subplots(1, 2, figsize=ps.FIGSIZE["wide"], layout="constrained")
    Ms = np.array(sorted(table))
    for ax, key, symbol, name in zip(axes, ("rms", "max"), (RMS, r"$\max|s_u - u^*|$"), ("Root mean square error", "Maximum error")):
        vals = [np.asarray(table[M][key], float) for M in Ms]
        mean = np.array([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in vals])
        lo = np.array([np.nanmin(v) if np.isfinite(v).any() else np.nan for v in vals])
        hi = np.array([np.nanmax(v) if np.isfinite(v).any() else np.nan for v in vals])
        ax.errorbar(Ms, mean, yerr=[mean - lo, hi - mean], fmt="o-", color=ps.COLORS[0], capsize=4,
                    label="full collocation")
        if paper is not None:
            ax.plot(paper["M"], paper[key], "s--", color=ps.COLORS[1], label="Chen et al.")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(Ms)
        ax.set_xticklabels([str(M) for M in Ms])
        ax.set_title(name)
        ax.set_xlabel("number of collocation points")
        ax.set_ylabel(symbol)
        ps.grid(ax)
        ps.legend(ax)
    ps.suptitle(fig, "Error of the full collocation", title)
    return fig


# ---------------------------------------------------------------------------
# 2D fields (Stokes, Taylor--Green)
# ---------------------------------------------------------------------------
def _spatial_grid(problem, n):
    """Axis values and the points (x, y) of an n x n grid; arrays reshape to [iy, ix]."""
    x = np.linspace(problem.domain["x_min"], problem.domain["x_max"], n)
    return x, np.column_stack([g.ravel() for g in np.meshgrid(x, x)])


def _spatial_points(P, t):
    """Points of a collocation set: rows x, or the spatial part of the rows (t, x) (one copy of
    every spatial point, i.e. the grid of one time level)."""
    if P is None or len(P) == 0:
        return np.zeros((0, 2))
    if t is None:
        return P
    return np.unique(np.round(P[:, 1:], 12), axis=0)


def plot_fields_2d(run, problem, title, n_plot=101, t=None):
    """Final approximation of one run (at time t for Taylor--Green): speed with streamlines and
    pressure s_p° (top), velocity and pressure errors (middle), |div s_u| and the collocation points
    (bottom; space--time sets: their spatial grid)."""
    model = run.model
    x, xy = _spatial_grid(problem, n_plot)
    X = xy if t is None else np.column_stack([np.full(len(xy), t), xy])
    U = evaluate_chunked(model.velocity, X).reshape(n_plot, n_plot, 2)
    P = evaluate_chunked(model.pressure, X).reshape(n_plot, n_plot)
    D = evaluate_chunked(model.divergence, X).reshape(n_plot, n_plot)
    P = P - P.mean()
    U_true = problem.u_exact(X).reshape(n_plot, n_plot, 2)
    P_true = problem.p_exact(X).reshape(n_plot, n_plot)
    fig, axes = plt.subplots(3, 2, figsize=ps.FIGSIZE["fields"], layout="constrained")
    axes = axes.ravel()
    ps.flow_fields(axes, x, U, P, D, U_true, P_true - P_true.mean())
    ax = axes[5]
    for cond, size in (("L", 9), ("Lt", 9), ("B", 9), ("D", 6)):               # B0: L and B together
        if cond in run.points:
            S = _spatial_points(run.points[cond], t)
            ps.points(ax, S, POINT_KIND[cond], f"{POINT_LABEL[cond]} ({len(S)})", size=size)
    ax.set_title("Collocation points" + ("" if t is None else " per time level"))
    ps.grid(ax)
    ps.points_legend(ax)
    for ax in axes:
        ps.spatial_axes(ax, problem.domain)
    ps.suptitle(fig, "Full collocation" + ("" if t is None else f" at $t = {t:g}$") + f" ($M = {run.M}$)", title)
    return fig


def errors_over_time(model, problem, times, n_space=25):
    """Relative Err_u(t), Err_p(t) (mean-free) and max |div s_u|(t) on an n_space^2 grid per time
    (the definition of the greedy Taylor--Green driver)."""
    _, xy = _spatial_grid(problem, n_space)
    out = dict(err_u=[], err_p=[], div_max=[])
    for t in times:
        X = np.column_stack([np.full(len(xy), t), xy])
        U, U_ref = evaluate_chunked(model.velocity, X), problem.u_exact(X)
        P, P_ref = evaluate_chunked(model.pressure, X).ravel(), problem.p_exact(X)
        P, P_ref = P - P.mean(), P_ref - P_ref.mean()
        out["err_u"].append(np.linalg.norm(U - U_ref) / np.linalg.norm(U_ref))
        out["err_p"].append(np.linalg.norm(P - P_ref) / np.linalg.norm(P_ref))
        out["div_max"].append(np.abs(evaluate_chunked(model.divergence, X)).max())
    return {k: np.array(v) for k, v in out.items()}


def plot_errors_over_time(runs, problem, title, times):
    """Err_u(t), Err_p(t) and max_x |div s_u(t, x)| of the final approximations; one color, line style
    and marker per run.
    runs: dict label -> CollocationRun."""
    fig, axes = plt.subplots(2, 2, figsize=ps.FIGSIZE["2x2"], layout="constrained")
    axes = axes.ravel()
    for i, (label, run) in enumerate(runs.items()):
        if not run.ok:
            continue
        e = errors_over_time(run.model, problem, times)
        for ax, key in zip(axes, ("err_u", "err_p", "div_max")):
            ax.semilogy(times, np.maximum(e[key], 1e-300), label=label, **dict(_run_style(i), markevery=0.12))
    panels = (("Velocity error over time", r"$\mathrm{Err}_u(t)$"),
              ("Pressure error over time", r"$\mathrm{Err}_p(t)$"),
              ("Divergence error over time", r"$\max_x\,|(\nabla\cdot s_u)(t,x)|$"))
    for ax, (name, symbol) in zip(axes, panels):
        ax.set_title(name)
        ax.set_xlabel("time $t$")
        ax.set_ylabel(symbol)
        ps.grid(ax)
    axes[3].axis("off")
    handles, names = axes[0].get_legend_handles_labels()
    ps.legend(fig, handles=handles, labels=names, loc="outside lower center", ncol=1)
    ps.suptitle(fig, "Errors over time", title)
    return fig
