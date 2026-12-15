"""
Figures of the full-collocation experiments (examples/collocation/<pde>/), in the project plot
template (plot_style.py: standard matplotlib, viridis fields, inferno log errors, color cycle
C0.., dotted grid; points interior blue o, boundary red s, initial green ^, divergence orange x).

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


def finish(figs, save_as=None):
    """Save every figure as <save_as>_<name>.{pdf,png}, or show them if save_as is None."""
    if save_as:
        for name, fig in figs.items():
            print("saved:", ps.save(fig, f"{save_as}_{name}"))
    else:
        plt.show()


def _log_norm(*arrays):
    pos = np.concatenate([np.ravel(a)[np.ravel(a) > 0] for a in arrays])
    if not pos.size:
        return None
    return ps.error_norm(max(np.percentile(pos, 1), pos.max() * 1e-12), pos.max())


def _log_field(ax, x, y, F, label, title, norm=None):
    norm = norm or _log_norm(F)
    ps.field(ax, x, y, np.maximum(F, norm.vmin) if norm else F, label, cmap=ps.ERROR_CMAP, norm=norm,
             title=title)


# ---------------------------------------------------------------------------
# Gauss--Newton
# ---------------------------------------------------------------------------
def plot_loss_history(runs, title):
    """Loss function over the Gauss--Newton steps, as in Chen et al. (2021), Figures 2(b), 3(b), 4(b):
    the reduced objective Phi(z~^(k)) = rho(z~^(k))^T K_Lambda^{-1} rho(z~^(k)) (their eq. (27), the
    constraints eliminated; with the nugget of K_Lambda) at the iterates k = 0 (z~^(0) = 0), 1, ...
    runs: dict label -> CollocationRun (one curve each)."""
    fig, ax = plt.subplots(figsize=ps.FIGSIZE["single"])
    n_max = 0
    for i, (label, run) in enumerate(runs.items()):
        if run.result is None:
            continue
        loss = run.result.merits
        n_max = max(n_max, len(loss))
        ax.semilogy(np.arange(len(loss)), loss, marker="o", ms=4, color=ps.COLORS[i % len(ps.COLORS)],
                    ls=ps.LINESTYLES[i % len(ps.LINESTYLES)],
                    label=f"{label}: {run.result.termination}, $k = {run.result.n_iter}$")
    if n_max <= 30:
        ax.set_xticks(np.arange(n_max))
    ax.set_title(r"Loss function history: $\Phi(\tilde z^{(k)}) = \|\rho(\tilde z^{(k)})\|^2_{K_\Lambda^{-1}}$")
    ax.set_xlabel("Gauss--Newton step $k$")
    ax.set_ylabel(r"loss $\Phi(\tilde z^{(k)})$")
    ps.grid(ax)
    ps.legend(ax, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_gauss_newton(runs, title, error_key="err_u", error_label=r"$\mathrm{Err}_u$"):
    """Per Gauss--Newton iteration k: merit Phi(z~^(k)), step norm ||Delta_k||, test error of the
    iterate and accepted step length alpha_k. runs: dict label -> CollocationRun (one color each)."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for i, (label, run) in enumerate(runs.items()):
        if run.result is None:
            continue
        c = ps.COLORS[i % len(ps.COLORS)]
        h = run.result.history
        merits = run.result.merits
        axes[0].semilogy(np.arange(len(merits)), merits, "o-", color=c, ms=3, label=label)
        axes[1].semilogy([e["iter"] for e in h], [e["step_norm"] for e in h], "o-", color=c, ms=3, label=label)
        if run.iterates:
            err = run.history(error_key)
            axes[2].semilogy(np.arange(len(err)), err, "o-", color=c, ms=3, label=label)
        acc = [e for e in h if e["alpha"] > 0]
        axes[3].plot([e["iter"] for e in acc], [e["alpha"] for e in acc], "o-", color=c, ms=3, label=label)
    panels = ((r"Merit $\Phi(\tilde z^{(k)})$", r"$\Phi$"), (r"Step norm $\|\Delta_k\|$", r"$\|\Delta_k\|$"),
              ("Test error of the iterate", error_label), (r"Step length $\alpha_k$", r"$\alpha_k$"))
    for ax, (t, yl) in zip(axes, panels):
        ax.set_title(t)
        ax.set_xlabel("Gauss--Newton iteration $k$")
        ax.set_ylabel(yl)
        ps.grid(ax)
        ps.legend(ax, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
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
    """Content of Chen et al., Figure 3, for every run (columns):
    top: collocation points over the reference u* (Cole--Hopf), merit history of every run, absolute
    error |s_u - u*| of every run (one log color scale); bottom: s_u and u* at ``slice_times``.
    runs: dict label -> CollocationRun of the same point set."""
    runs = {k: r for k, r in runs.items() if r.ok}
    x, t, X = _space_time_grid(problem, n_plot_x, n_plot_t)
    U_ref = problem.reference(t, x, nu)                                       # [it, ix]
    U = {k: evaluate_chunked(r.model.velocity, X).reshape(U_ref.shape) for k, r in runs.items()}
    E = {k: np.abs(u - U_ref) for k, u in U.items()}
    norm = _log_norm(*E.values())
    n_cols = max(2 + len(runs), len(slice_times))
    fig, axes = plt.subplots(2, n_cols, figsize=(5.6 * n_cols, 9.5), squeeze=False)

    ax = axes[0, 0]
    ps.field(ax, x, t, U_ref, r"$u^*(t,x)$", title="Collocation points and reference solution")
    first = next(iter(runs.values()), None)
    if first is not None:
        for cond in ("Lt", "B", "B0"):
            P = first.points.get(cond)
            if P is not None and len(P):
                ps.points(ax, P[:, ::-1], POINT_KIND[cond], f"{POINT_LABEL[cond]} ({len(P)})", size=point_size)
        ps.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)

    ax = axes[0, 1]
    for i, (label, r) in enumerate(runs.items()):
        m = r.result.merits
        ax.semilogy(np.arange(len(m)), m, "o-", ms=3, color=ps.COLORS[i], label=label)
    ax.set_title(r"Merit $\Phi(\tilde z^{(k)})$")
    ax.set_xlabel("Gauss--Newton iteration $k$")
    ax.set_ylabel(r"$\Phi$")
    ps.grid(ax)
    ps.legend(ax, fontsize=8)

    for ax, (label, e) in zip(axes[0, 2:], E.items()):
        _log_field(ax, x, t, e, r"$|s_u - u^*|$", f"Absolute error, {label}", norm)
    for ax in (axes[0, 0], *axes[0, 2:2 + len(runs)]):
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
    for ax in axes[0, 2 + len(runs):]:
        ax.axis("off")

    for ax, ts in zip(axes[1], slice_times):
        it = int(np.argmin(np.abs(t - ts)))
        for i, (label, u) in enumerate(U.items()):
            ax.plot(x, u[it], color=ps.COLORS[i], ls=ps.LINESTYLES[i % 4], label=label)
        ax.plot(x, U_ref[it], ":", color="black", linewidth=1.2, label="reference (Cole--Hopf)")
        ax.set_title(f"Solution at $t = {t[it]:.3g}$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$u(t,x)$")
        ps.grid(ax)
        ps.legend(ax, fontsize=8)
    for ax in axes[1, len(slice_times):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_error_over_M(table, title, paper=None):
    """Absolute RMS ("L2") and max ("Linf") errors over M: mean over the random draws with their
    range (min, max) as error bars, and the values of Chen et al., Table 2 (``paper``:
    dict(M=..., rms=..., max=...)). table: dict M -> dict(rms=array, max=array) over the draws."""
    fig, axes = plt.subplots(1, 2, figsize=ps.FIGSIZE["wide"])
    Ms = np.array(sorted(table))
    for ax, key, name in zip(axes, ("rms", "max"), (r"$L^2$ (RMS) error", r"$L^\infty$ (max) error")):
        vals = [np.asarray(table[M][key], float) for M in Ms]
        mean = np.array([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in vals])
        lo = np.array([np.nanmin(v) if np.isfinite(v).any() else np.nan for v in vals])
        hi = np.array([np.nanmax(v) if np.isfinite(v).any() else np.nan for v in vals])
        ax.errorbar(Ms, mean, yerr=[mean - lo, hi - mean], fmt="o-", color=ps.COLORS[0], capsize=4,
                    label="full collocation (mean, range over the draws)")
        if paper is not None:
            ax.plot(paper["M"], paper[key], "s--", color=ps.COLORS[1], label="Chen et al., Table 2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(Ms)
        ax.set_xticklabels([str(M) for M in Ms])
        ax.set_title(name)
        ax.set_xlabel("number of collocation points $M$")
        ax.set_ylabel("error")
        ps.grid(ax)
        ps.legend(ax, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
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
    """Final approximation of one run (at time t for Taylor--Green): speed with streamlines,
    pressure s^0_p (mean removed) and |div s_u| (top); velocity and pressure errors and the
    collocation points (bottom; space--time sets: their spatial grid)."""
    model = run.model
    x, xy = _spatial_grid(problem, n_plot)
    X = xy if t is None else np.column_stack([np.full(len(xy), t), xy])
    U = evaluate_chunked(model.velocity, X).reshape(n_plot, n_plot, 2)
    P = evaluate_chunked(model.pressure, X).reshape(n_plot, n_plot)
    D = evaluate_chunked(model.divergence, X).reshape(n_plot, n_plot)
    P = P - P.mean()
    U_true = problem.u_exact(X).reshape(n_plot, n_plot, 2)
    P_true = problem.p_exact(X).reshape(n_plot, n_plot)
    at = "" if t is None else f", $t = {t:g}$"
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ps.field(axes[0, 0], x, x, np.linalg.norm(U, axis=-1), r"$|s_u|$", title=rf"Speed $|s_u|$ and streamlines{at}")
    axes[0, 0].streamplot(x, x, U[..., 0], U[..., 1], color="white", linewidth=0.6, density=1.0)
    ps.field(axes[0, 1], x, x, P, r"$s^0_p$", title=rf"Pressure $s^0_p$ (mean removed){at}")
    _log_field(axes[0, 2], x, x, np.abs(D), r"$|\nabla\cdot s_u|$",
               rf"Divergence $|\nabla\cdot s_u|$ (max {np.abs(D).max():.1e}){at}")
    _log_field(axes[1, 0], x, x, np.linalg.norm(U - U_true, axis=-1), r"$|s_u - u^*|$", f"Velocity error{at}")
    _log_field(axes[1, 1], x, x, np.abs(P - (P_true - P_true.mean())), r"$|s^0_p - p^{*,0}|$",
               f"Pressure error{at}")
    ax = axes[1, 2]
    space_time = t is not None
    for cond, size in (("L", 22), ("Lt", 22), ("B", 14), ("B0", 6), ("D", 8)):
        if cond == "B0" or cond not in run.points:
            continue                           # initial points: the closure grid, as L and B together
        S = _spatial_points(run.points[cond], t)
        ps.points(ax, S, POINT_KIND[cond], f"{POINT_LABEL[cond]} ({len(S)}{' per time level' if space_time else ''})",
                  size=size)
    ax.set_title("Collocation points" + (" (spatial grid)" if space_time else ""))
    ps.grid(ax)
    ps.legend(ax, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    for ax in axes.ravel():
        ax.set_xlim(problem.domain["x_min"], problem.domain["x_max"])
        ax.set_ylim(problem.domain["y_min"], problem.domain["y_max"])
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
    fig.suptitle(f"{title}: $M = {run.M}$")
    fig.tight_layout()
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
    """Err_u(t), Err_p(t) and max_x |div s_u(t, x)| of the final approximations, one color per run.
    runs: dict label -> CollocationRun."""
    fig, axes = plt.subplots(1, 3, figsize=ps.FIGSIZE["triple"])
    for i, (label, run) in enumerate(runs.items()):
        if not run.ok:
            continue
        e = errors_over_time(run.model, problem, times)
        c = ps.COLORS[i % len(ps.COLORS)]
        axes[0].semilogy(times, e["err_u"], color=c, label=label)
        axes[1].semilogy(times, e["err_p"], color=c, label=label)
        axes[2].semilogy(times, np.maximum(e["div_max"], 1e-300), color=c, label=label)
    for ax, t, yl in zip(axes, ("Velocity error over time", "Pressure error over time",
                                r"Divergence of $s_u$ over time"),
                         (r"$\mathrm{Err}_u(t)$", r"$\mathrm{Err}_p(t)$", r"$\max_x|\nabla\cdot s_u(t,x)|$")):
        ax.set_title(t)
        ax.set_xlabel("$t$")
        ax.set_ylabel(yl)
        ps.grid(ax)
        ps.legend(ax, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
