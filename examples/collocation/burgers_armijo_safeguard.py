"""
Example: a Burgers problem where full Gauss--Newton steps fail and Armijo converges.

Viscous Burgers equation of burgers_1d.py (u(0, x) = -sin(pi x), u(t, +-1) = 0,
nu = 0.02) on a coarse 16 x 8 space--time grid with the Gaussian generator and
eps_x = 7, eps_t = 3. Strategies, all from z~^(0) = 0 unless noted:

    "full"          full steps alpha = 1, stopped by ||Delta|| or the merit test
                    (gn_merit_stop_comparison.gauss_newton_merit_stop, so a failure
                    is not an artefact of the stopping rule),
    "armijo"        Armijo backtracking (core solver),
    "armijo_linear" Armijo backtracking from the linear recovery (core solver).

Full steps leave the basin of the minimizer in the first step and end in a 2-cycle
with a merit about 2e4 times the minimum; both Armijo runs reach the same
minimizer. The figure shows the merit, step norm, error and step length per
iteration and the solutions at three times.

Run with:  python burgers_armijo_safeguard.py
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import matplotlib.pyplot as plt
import numpy as np

import flow_model
import flow_plots
from burgers_reference import cole_hopf
from flow_model import grids, NavierStokesRecovery
from gn_merit_stop_comparison import gauss_newton_merit_stop
from optimal_recovery import gauss_newton

# ============================== settings =================================
nu = 0.02
generator = "Gaussian"
shape_parameters = dict(ep_space=7.0, ep_time=3.0)
n_space, n_time = 16, 8  # coarse grid (the default 31 x 15 grid of burgers_1d.py does not fail)
strategies = ["full", "armijo"]   # "armijo_linear" available, off: z~^(0) = 0 only
tol = 1e-8
max_iter = 300
snapshot_times = (0.25, 0.5, 1.0)
N_eval_x, N_eval_t = 100, 20  # cell-centred error grid
N_plot_x = 401
save_figures = True
# =========================================================================

domain = dict(t_min=0.0, t_max=1.0, x_min=-1.0, x_max=1.0)


def build_problem():
    X_L, X_B, X_B0 = grids.space_time_cylinder([domain["x_min"]], [domain["x_max"]], n_space, n_time,
                                               domain["t_max"], t_min=domain["t_min"])
    kernel = flow_model.build_kernel("diagonal", 1, nu=nu, pressure=False, generator=generator,
                                     **shape_parameters)
    u0 = lambda X: -np.sin(np.pi * X[:, 1:2])  # noqa: E731
    zero = lambda X: np.zeros((len(X), 1))  # noqa: E731
    return NavierStokesRecovery(kernel, zero, zero, u0, X_L, X_B, X_B0).assemble()


def solve(model, strategy, error_of):
    errors = []
    track = lambda k, zt: errors.append(error_of(zt))  # noqa: E731
    if strategy == "full":
        result = gauss_newton_merit_stop(model, mode="full", tol=tol, max_iter=max_iter, callback=track)
    else:
        zt0 = model.first_linear_solve()[1] if strategy == "armijo_linear" else None
        result = gauss_newton(model, mode="armijo", zt0=zt0, tol=tol, max_iter=max_iter, callback=track)
    print(f"{strategy:<14} {result.termination:<16} {result.n_iter:>4} it "
          f"({result.backtracks} backtr.), final Phi {result.merits[-1]:.4e}, "
          f"max Phi {result.merits.max():.2e}, rel. L2 error {errors[-1]:.3e}")
    return result, np.array(errors)


def plot(model, runs):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for s, (result, errors) in runs.items():
        style = dict(color=flow_plots.STRATEGY_COLOR[s], label=flow_plots.STRATEGY_LABEL[s])
        steps = [h for h in result.history if h["alpha"] > 0]
        axes[0, 0].semilogy(result.merits, **style)
        axes[0, 1].semilogy([h["step_norm"] for h in result.history], **style)
        axes[0, 2].semilogy(errors, **style)
        axes[0, 3].semilogy([h["iter"] for h in steps], [h["alpha"] for h in steps], ".",
                            color=style["color"])
    for ax, title in zip(axes[0], [r"Merit function $\Phi(\tilde z^{(k)})$",
                                   r"Gauss--Newton step $\|\Delta_k\|$",
                                   f"Relative L2 error of {flow_plots.S_U}",
                                   r"Accepted step length $\alpha$"]):
        ax.set(title=title, xlabel="Iteration k")
        ax.grid(True, which="both", linestyle=":")
    axes[0, 0].legend(fontsize=8)

    x = np.linspace(domain["x_min"], domain["x_max"], N_plot_x)
    for ax, t in zip(axes[1, :3], snapshot_times):
        X = flow_model.at_time(t, x[:, None])
        ax.plot(x, cole_hopf(t, x, nu), "k", linewidth=2, label="Cole--Hopf")
        for s, (result, _) in runs.items():
            model.coeffs = result.coeffs
            ax.plot(x, model.velocity(X).ravel(), color=flow_plots.STRATEGY_COLOR[s],
                    linestyle="--" if s == "full" else ":", label=flow_plots.STRATEGY_LABEL[s])
        ax.set(title=f"t = {t:g}", xlabel="x", ylim=(-1.6, 1.6))
        ax.grid(True, linestyle=":")
    axes[1, 0].legend(fontsize=8)

    ax = axes[1, 3]
    X_L, X_B, X_B0 = model.g["Lt"].points, model.g["B"].points, model.g["B0"].points
    ax.plot(X_L[:, 1], X_L[:, 0], "x", color="C0", markersize=4, label="interior")
    ax.plot(np.r_[X_B[:, 1], X_B0[:, 1]], np.r_[X_B[:, 0], X_B0[:, 0]], "x", color="C3",
            markersize=4, label="boundary / initial")
    ax.set(title=f"Collocation points ({n_space} x {n_time} grid)", xlabel="x", ylabel="t")
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(rf"Burgers, $\nu$ = {nu:g}: full Gauss--Newton steps vs. Armijo "
                 rf"({flow_plots.GENERATOR_LABEL[generator]}, $\varepsilon_x$ = {shape_parameters['ep_space']:g}, "
                 rf"$\varepsilon_t$ = {shape_parameters['ep_time']:g})")
    fig.tight_layout()
    return fig


def run():
    model = build_problem()
    print(model.describe())
    t = flow_model.cell_centres(domain["t_min"], domain["t_max"], N_eval_t)
    x = flow_model.cell_centres(domain["x_min"], domain["x_max"], N_eval_x)
    T, X = np.meshgrid(t, x, indexing="ij")
    points = np.column_stack([T.ravel(), X.ravel()])
    u_ref = cole_hopf(T, X, nu).ravel()
    E = model.evaluation_matrix("V", points)
    error_of = lambda zt: flow_model.relative_error(E @ model.K_solver.solve(model.rho(zt)), u_ref)  # noqa: E731

    runs = {s: solve(model, s, error_of) for s in strategies}
    if "armijo" in runs and "armijo_linear" in runs:
        za, zl = runs["armijo"][0].z_tilde, runs["armijo_linear"][0].z_tilde
        print(f"|z~_armijo - z~_armijo_linear| / |z~_armijo| = {np.linalg.norm(za - zl) / np.linalg.norm(za):.1e}")
    flow_plots.finish(plot(model, runs), flow_plots.figure_name("burgers_armijo_safeguard", generator),
                      save=save_figures)
    return runs


if __name__ == "__main__":
    run()
