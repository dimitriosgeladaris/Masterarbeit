"""
Plots and videos for the Stokes, Burgers and Navier--Stokes examples.

Solution fields use ``viridis``, absolute errors use ``inferno`` on a log scale, the
prediction is drawn solid and the reference dashed. Notation as in the thesis:
s_M = (s_{u,M}, s_{p,M}) is the recovered velocity and pressure, s^0_{p,M} the
pressure with its spatial mean removed, u and p the exact solution.

Every plot function returns its figure. ``finish`` saves it to ``FIG_DIR``
(``examples/collocation/figures``) and shows it; ``save_video`` writes an MP4 (or a GIF if
ffmpeg is not installed) to the same folder.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.colors import LogNorm

# Figures of the full-collocation examples (examples/collocation/figures).
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collocation", "figures")

KERNEL_LABEL = {"diagonal": r"$W = \varphi_u\, I_d$", "divfree": r"$W = \Phi_{\mathrm{div}}$"}
KERNEL_COLOR = {"diagonal": "C0", "divfree": "C1"}
# Radial generators of the thesis (Table "div_free_radial_h").
GENERATOR_LABEL = {"Gaussian": "Gaussian", "Matern": r"Matérn $\tau = (d+5)/2$"}


def figure_name(base, generator):
    """File name of a figure or video for one generator, e.g. stokes_2d_solution_matern."""
    return f"{base}_{generator.lower()}"
STRATEGY_LABEL = {"full": r"Full steps ($\alpha = 1$), $\tilde z^{(0)} = 0$",
                  "armijo": r"Armijo, $\tilde z^{(0)} = 0$",
                  "armijo_linear": r"Armijo, $\tilde z^{(0)}$ = linear recovery"}
STRATEGY_COLOR = {"full": "C0", "armijo": "C1", "armijo_linear": "C2"}

# Thesis symbols used in titles and labels.
S_U = r"$s_{u,M}$"
SPEED = r"$|s_{u,M}|$"
PRESSURE = r"$s^0_{p,M}$"


# ---------------------------------------------------------------------------
# Saving and showing
# ---------------------------------------------------------------------------
def finish(fig, name, save=True):
    """Save the figure as FIG_DIR/<name>.png (if save) and show it."""
    if save:
        os.makedirs(FIG_DIR, exist_ok=True)
        path = os.path.join(FIG_DIR, f"{name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {path}")
    plt.show()
    plt.close(fig)


def save_video(fig, update, n_frames, name, fps):
    """Render update(frame) for every frame into FIG_DIR/<name>.mp4 (GIF without ffmpeg)."""
    os.makedirs(FIG_DIR, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    if FFMpegWriter.isAvailable():
        path = os.path.join(FIG_DIR, f"{name}.mp4")
        anim.save(path, writer=FFMpegWriter(fps=fps), dpi=120)
    else:
        path = os.path.join(FIG_DIR, f"{name}.gif")
        anim.save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    print(f"Video saved to {path}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def error_norm(*errors):
    """Common log color scale for nonnegative error fields (floor at the 1st percentile)."""
    values = np.concatenate([np.ravel(e) for e in errors])
    positive = values[values > 0]
    if positive.size == 0:
        return LogNorm(1e-16, 1.0)
    return LogNorm(np.percentile(positive, 1), positive.max())


def plot_field(ax, x, y, F, title, label, cmap="viridis", norm=None):
    """Colored field F[iy, ix] on the tensor grid (x, y) with a colorbar."""
    if isinstance(norm, LogNorm):
        F = np.maximum(F, norm.vmin)
    im = ax.pcolormesh(x, y, F, shading="gouraud", cmap=cmap, norm=norm)
    ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, label=label)
    return im


def plot_points(ax, interior, boundary, interior_label, boundary_label, size=10):
    """Collocation points: interior (blue dots) and boundary/initial (red squares)."""
    ax.scatter(interior[:, 0], interior[:, 1], s=size, c="blue", marker="o", label=interior_label)
    ax.scatter(boundary[:, 0], boundary[:, 1], s=size, c="red", marker="s", label=boundary_label)


def grid_lines(ax):
    ax.grid(True, which="both", linestyle=":", linewidth=0.8)


# ---------------------------------------------------------------------------
# Stokes
# ---------------------------------------------------------------------------
def plot_stokes_solution(x, y, U, P, interior, boundary, kernel, generator="Gaussian"):
    """Predicted speed with streamlines, predicted pressure and the collocation points.

    U : velocity [iy, ix, 2], P : pressure [iy, ix] on the grid (x, y).
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    plot_field(axes[0], x, y, np.linalg.norm(U, axis=-1),
               f"Predicted velocity {SPEED} and streamlines", r"$|s_{u,M}(x,y)|$")
    axes[0].streamplot(x, y, U[..., 0], U[..., 1], color="white", linewidth=0.6, density=1.0)
    plot_field(axes[1], x, y, P - P.mean(), f"Predicted pressure {PRESSURE} (mean removed)",
               r"$s^0_{p,M}(x,y)$")
    plot_points(axes[2], interior, boundary,
                rf"Interior points $X_{{\mathcal{{L}}}}$ ({len(interior)})",
                rf"Boundary points $X_{{\mathcal{{B}}}}$ ({len(boundary)})")
    axes[2].set_title("Collocation points")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
    fig.suptitle(f"Stokes flow: predicted solution ({KERNEL_LABEL[kernel]}, {GENERATOR_LABEL[generator]})")
    fig.tight_layout()
    return fig


def plot_error_maps(x, y, rows, titles, suptitle, points=None):
    """Absolute-error maps: one row per kernel, one shared log color scale per column.

    rows   : list of (kernel, [E_0, E_1, ...]) with E_j[iy, ix] >= 0.
    titles : one title per column.
    points : optional (interior, boundary) collocation points to overlay.
    """
    n_rows, n_cols = len(rows), len(titles)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.2 * n_rows), squeeze=False)
    for j, title in enumerate(titles):
        norm = error_norm(*[errors[j] for _, errors in rows])
        for i, (kernel, errors) in enumerate(rows):
            ax = axes[i, j]
            plot_field(ax, x, y, errors[j], f"{title}, {KERNEL_LABEL[kernel]}", "Absolute error",
                       cmap="inferno", norm=norm)
            if points is not None:
                ax.scatter(points[0][:, 0], points[0][:, 1], s=6, c="white", marker="o")
                ax.scatter(points[1][:, 0], points[1][:, 1], s=6, c="white", marker="s")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Burgers
# ---------------------------------------------------------------------------
def plot_burgers_solution(t, x, U, U_ref, interior, boundary, nu):
    """Predicted field with collocation points, error map, snapshots and l2 error over time.

    U, U_ref : arrays [it, ix] on the grid (t, x); points are rows (t, x).
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    error = np.abs(U - U_ref)

    ax = axes[0, 0]
    plot_field(ax, x, t, U, f"Predicted solution {S_U}", r"$s_{u,M}(t,x)$")
    plot_points(ax, interior[:, ::-1], boundary[:, ::-1],
                r"Interior points $X_{\mathcal{L}^t}$",
                r"Boundary / initial points $X_{\mathcal{B}} \cup X_{\mathcal{B}_0}$", size=6)
    ax.set_xlabel("x")
    ax.set_ylabel("Time t")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    ax = axes[0, 1]
    plot_field(ax, x, t, error, r"Absolute error $|s_{u,M} - u|$", "Absolute error",
               cmap="inferno", norm=error_norm(error))
    ax.set_xlabel("x")
    ax.set_ylabel("Time t")

    ax = axes[1, 0]
    for i, ti in enumerate([0, len(t) // 4, len(t) // 2, -1]):
        ax.plot(x, U[ti], color=f"C{i}", label=f"Prediction t = {t[ti]:.3f}")
        ax.plot(x, U_ref[ti], "--", color="black", linewidth=0.8)
    ax.plot([], [], "--", color="black", linewidth=0.8, label="Reference (Cole--Hopf)")
    ax.set_title("Solution at different times")
    ax.set_xlabel("x")
    ax.set_ylabel("u(t,x)")
    ax.legend()
    ax.grid()

    ax = axes[1, 1]
    dx = x[1] - x[0]
    ax.semilogy(t, np.linalg.norm(U - U_ref, axis=1) * np.sqrt(dx), "-o", markersize=3)
    ax.set_title(r"Spatial $\ell^2$-error over time")
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"Absolute $\ell^2$ error over space")
    grid_lines(ax)

    fig.suptitle(rf"Viscous Burgers equation, $\nu$ = {nu:g}")
    fig.tight_layout()
    return fig


def plot_gauss_newton(runs, suptitle):
    """Merit, step norm, error (if recorded) and step length per Gauss--Newton iteration.

    runs : dict label -> (GaussNewtonResult, errors per iterate or None, line style dict).
    """
    with_errors = any(errors is not None for _, errors, _ in runs.values())
    n_panels = 4 if with_errors else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(4.8 * n_panels, 4.5))
    ax_merit, ax_step, ax_alpha = axes[0], axes[1], axes[-1]
    for label, (result, errors, style) in runs.items():
        history = result.history
        style = dict(dict(marker="o" if len(history) <= 40 else None, markersize=3), **style)
        merits = result.merits
        ax_merit.semilogy(np.arange(len(merits)), merits, label=label, **style)
        ax_step.semilogy([h["iter"] for h in history], [h["step_norm"] for h in history], **style)
        if errors is not None:
            axes[2].semilogy(np.arange(len(errors)), errors, **style)
        accepted = [(h["iter"], h["alpha"]) for h in history if h["alpha"] > 0]
        if accepted:
            iteration, alpha = np.array(accepted).T
            markers_only = dict(style, linestyle="", marker=style["marker"] or "o")
            ax_alpha.semilogy(iteration, alpha, **markers_only)
    ax_merit.set_title(r"Merit function $\Phi(\tilde z^{(k)})$")
    ax_step.set_title(r"Gauss--Newton step $\|\Delta_k\|$")
    if with_errors:
        axes[2].set_title(f"Relative L2 error of {S_U} vs. reference")
    ax_alpha.set_title(r"Accepted step length $\alpha$")
    for ax in axes:
        ax.set_xlabel("Iteration k")
        ax.xaxis.get_major_locator().set_params(integer=True)
        grid_lines(ax)
    ax_merit.legend()
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def plot_gn_histories(study, title_suffix=""):
    """Merit and error per iterate for every strategy, one column per viscosity.

    study : dict nu -> dict strategy -> dict(result, errors).
    """
    nus = list(study)
    fig, axes = plt.subplots(2, len(nus), figsize=(4.5 * len(nus), 8.5), sharey="row", squeeze=False)
    for j, nu in enumerate(nus):
        for strategy, run in study[nu].items():
            merits, errors = run["result"].merits, run["errors"]
            color = STRATEGY_COLOR[strategy]
            axes[0, j].loglog(np.arange(1, len(merits) + 1), merits, color=color,
                              label=STRATEGY_LABEL[strategy])
            axes[1, j].loglog(np.arange(1, len(errors) + 1), errors, color=color)
            if not run["result"].converged:        # cross: stopped at k_max
                axes[0, j].plot(len(merits), merits[-1], "x", color=color, markersize=8)
                axes[1, j].plot(len(errors), errors[-1], "x", color=color, markersize=8)
        axes[0, j].set_title(rf"$\nu$ = {nu:g}")
        axes[1, j].set_xlabel("Iteration k + 1")
        for ax in axes[:, j]:
            grid_lines(ax)
    axes[0, 0].set_ylabel(r"Merit function $\Phi(\tilde z^{(k)})$")
    axes[1, 0].set_ylabel(f"Relative L2 error of {S_U}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle(r"Burgers: Gauss--Newton iterations for different viscosities (x: stopped at $k_{\max}$)"
                 + title_suffix)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_gn_summary(study, linesearch, title_suffix=""):
    """Iterations, time and error over nu, and the merit along the first Gauss--Newton step."""
    nus = np.array(list(study))
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    # Strategies often give the same values: earlier ones get larger markers so all stay visible.
    for i, strategy in enumerate(next(iter(study.values()))):
        markersize = 9 - 2 * i
        runs = [study[nu][strategy] for nu in nus]
        color = STRATEGY_COLOR[strategy]
        converged = np.array([run["result"].converged for run in runs])
        values = ([run["result"].n_iter for run in runs], [run["time"] for run in runs],
                  [run["error"] for run in runs])
        for ax, y in zip(axes[:3], values):
            y = np.array(y)
            ax.loglog(nus, y, "-", color=color, label=STRATEGY_LABEL[strategy])
            ax.plot(nus[converged], y[converged], "o", color=color, markersize=markersize)
            ax.plot(nus[~converged], y[~converged], "x", color=color, markersize=8)
    panels = (("Gauss--Newton iterations", "Accepted steps"),
              ("Computation time", "Seconds"),
              (f"Error of the returned {S_U}", "Relative L2 error vs. reference"))
    for ax, (title, ylabel) in zip(axes[:3], panels):
        ax.set_title(title)
        ax.set_xlabel(r"Viscosity $\nu$")
        ax.set_ylabel(ylabel)
        ax.invert_xaxis()
        grid_lines(ax)

    ax = axes[3]
    for i, nu in enumerate(nus):
        d = linesearch[nu]
        ax.semilogx(d["alpha"], d["ratio"], color=f"C{i}", label=rf"$\nu$ = {nu:g}")
        if d["accepted"] is not None:
            ax.plot(d["accepted"], d["accepted_ratio"], "o", color=f"C{i}")
    ax.axhline(1.0, color="gray", linestyle=":")
    ax.set_ylim(0.85, 1.25)
    ax.set_title(r"Merit along the first step $\Delta_0$ from $\tilde z^{(0)} = 0$")
    ax.set_xlabel(r"Step length $\alpha$")
    ax.set_ylabel(r"$\Phi(\alpha \Delta_0) / \Phi(0)$")
    ax.legend(title="dot: accepted Armijo step")
    grid_lines(ax)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle(r"Burgers: Gauss--Newton strategies for different viscosities (x: stopped at $k_{\max}$)"
                 + title_suffix)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def video_1d(t, x, lines, title, name, error=None, fps=20):
    """Video of 1D solutions over time.

    lines : list of (U[it, ix], label, plot-kwargs), drawn in the left panel.
    error : optional absolute error [it, ix], drawn on a log scale in a right panel.
    """
    n_panels = 1 if error is None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5), squeeze=False)
    ax = axes[0, 0]
    u_min = min(U.min() for U, _, _ in lines)
    u_max = max(U.max() for U, _, _ in lines)
    margin = 0.05 * (u_max - u_min)
    curves = [ax.plot(x, U[0], label=label, **kw)[0] for U, label, kw in lines]
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(u_min - margin, u_max + margin)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("u(t,x)")
    ax.legend(loc="upper right")
    ax.grid()
    time_text = ax.text(0.05, 0.95, "", transform=ax.transAxes, verticalalignment="top")

    if error is not None:
        ax_err = axes[0, 1]
        norm = error_norm(error)
        err_line, = ax_err.semilogy(x, np.maximum(error[0], norm.vmin), color="red")
        ax_err.set_xlim(x.min(), x.max())
        ax_err.set_ylim(norm.vmin, 2 * norm.vmax)
        ax_err.set_title(r"Absolute error $|s_{u,M} - u|$")
        ax_err.set_xlabel("x")
        ax_err.set_ylabel("Error")
        grid_lines(ax_err)
    fig.tight_layout()

    def update(frame):
        for curve, (U, _, _) in zip(curves, lines):
            curve.set_ydata(U[frame])
        if error is not None:
            err_line.set_ydata(np.maximum(error[frame], norm.vmin))
        time_text.set_text(f"t = {t[frame]:.3f}")

    save_video(fig, update, len(t), name, fps)


# ---------------------------------------------------------------------------
# Navier--Stokes (Taylor--Green vortex)
# ---------------------------------------------------------------------------
def plot_tg_solution(x, times, Us, Ps, kernel, generator="Gaussian"):
    """Predicted speed with streamlines (top row) and pressure (bottom row) at several times.

    Us : velocities [iy, ix, 2], Ps : pressures [iy, ix], one per time.
    """
    n = len(times)
    fig, axes = plt.subplots(2, n, figsize=(5 * n + 1, 9), squeeze=False, layout="constrained")
    speed_max = max(np.linalg.norm(U, axis=-1).max() for U in Us)
    Ps = [P - P.mean() for P in Ps]
    p_min, p_max = min(P.min() for P in Ps), max(P.max() for P in Ps)
    for j, (t, U, P) in enumerate(zip(times, Us, Ps)):
        im_u = axes[0, j].pcolormesh(x, x, np.linalg.norm(U, axis=-1), shading="gouraud",
                                     cmap="viridis", vmin=0, vmax=speed_max)
        axes[0, j].streamplot(x, x, U[..., 0], U[..., 1], color="white", linewidth=0.6, density=0.8)
        axes[0, j].set_title(f"Predicted velocity {SPEED} at t = {t:.3f}")
        im_p = axes[1, j].pcolormesh(x, x, P, shading="gouraud", cmap="viridis", vmin=p_min, vmax=p_max)
        axes[1, j].set_title(f"Predicted pressure {PRESSURE} at t = {t:.3f}")
        for ax in axes[:, j]:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")
    fig.colorbar(im_u, ax=axes[0, :], label=r"$|s_{u,M}(t,x,y)|$")
    fig.colorbar(im_p, ax=axes[1, :], label=r"$s^0_{p,M}(t,x,y)$")
    fig.suptitle(f"Taylor--Green vortex: predicted solution ({KERNEL_LABEL[kernel]}, {GENERATOR_LABEL[generator]})")
    return fig


def plot_errors_over_time(t, curves, t_levels, suptitle):
    """Velocity error, pressure error and divergence over time for every kernel.

    curves   : dict kernel -> dict(velocity, pressure, divergence) arrays over t.
    t_levels : collocation time levels (gray vertical lines).
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panels = (("velocity", "Velocity error over time", r"Relative L2 error of $s_{u,M}(t,\cdot)$"),
              ("pressure", "Pressure error over time", r"Relative L2 error of $s^0_{p,M}(t,\cdot)$"),
              ("divergence", "Divergence over time", r"$\max_x |\nabla\cdot s_{u,M}(t,x)|$"))
    for ax, (key, title, ylabel) in zip(axes, panels):
        for t_level in t_levels:
            ax.axvline(t_level, color="lightgray", linewidth=0.8, zorder=0)
        for kernel, curve in curves.items():
            ax.semilogy(t, np.maximum(curve[key], 1e-16), color=KERNEL_COLOR[kernel],
                        label=KERNEL_LABEL[kernel])
        ax.set_title(title)
        ax.set_xlabel("Time t")
        ax.set_ylabel(ylabel)
        grid_lines(ax)
    axes[0].legend()
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def video_tg(x, t, U, U_ref, P, P_ref, name, fps=10, arrow_step=4, title="Taylor--Green vortex"):
    """Video of the Taylor--Green vortex: prediction, exact solution and absolute error.

    U, U_ref : velocity [it, iy, ix, 2]; P, P_ref : pressure [it, iy, ix] (mean removed).
    Top row: velocity (speed with arrows), bottom row: pressure.
    """
    speed, speed_ref = np.linalg.norm(U, axis=-1), np.linalg.norm(U_ref, axis=-1)
    err_u = np.linalg.norm(U - U_ref, axis=-1)
    err_p = np.abs(P - P_ref)
    # One fixed color scale per quantity over all times, so the decay is visible.
    speed_norm = plt.Normalize(0.0, max(speed.max(), speed_ref.max()))
    pressure_norm = plt.Normalize(min(P.min(), P_ref.min()), max(P.max(), P_ref.max()))

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    panels = [
        (axes[0, 0], speed, f"Predicted velocity {SPEED}", "viridis", speed_norm),
        (axes[0, 1], speed_ref, "Exact velocity $|u|$", "viridis", speed_norm),
        (axes[0, 2], err_u, r"Absolute error $|s_{u,M} - u|$", "inferno", error_norm(err_u)),
        (axes[1, 0], P, f"Predicted pressure {PRESSURE}", "viridis", pressure_norm),
        (axes[1, 1], P_ref, "Exact pressure $p^0$", "viridis", pressure_norm),
        (axes[1, 2], err_p, r"Absolute error $|s^0_{p,M} - p^0|$", "inferno", error_norm(err_p)),
    ]
    images = []
    for ax, F, title, cmap, norm in panels:
        im = ax.pcolormesh(x, x, np.maximum(F[0], norm.vmin), shading="gouraud", cmap=cmap, norm=norm)
        fig.colorbar(im, ax=ax, label="Absolute error" if cmap == "inferno" else None)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        images.append((im, F, norm))
    every = slice(None, None, arrow_step)
    arrows = [ax.quiver(x[every], x[every], V[0][every, every, 0], V[0][every, every, 1],
                        color="white", scale=15)
              for ax, V in ((axes[0, 0], U), (axes[0, 1], U_ref))]
    time_text = axes[0, 0].text(0.03, 0.97, "", transform=axes[0, 0].transAxes,
                                verticalalignment="top", color="white", fontsize=12)
    fig.suptitle(title)
    fig.tight_layout()

    def update(frame):
        for im, F, norm in images:
            im.set_array(np.maximum(F[frame], norm.vmin).ravel())
        for arrow, V in zip(arrows, (U, U_ref)):
            arrow.set_UVC(V[frame][every, every, 0], V[frame][every, every, 1])
        time_text.set_text(f"t = {t[frame]:.3f}")

    save_video(fig, update, len(t), name, fps)
