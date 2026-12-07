"""
Comparison: Burgers' equation of Chen, Hosseini, Owhadi & Stuart, "Solving and
learning nonlinear PDEs with Gaussian processes", Section 3.5.2 (Figure 3),
solved with the recovery of burgers_1d.py; full Gauss--Newton steps versus
Armijo backtracking.

    u_t + u u_x - nu u_xx = 0,   x in [-1, 1],  t in [0, 1],   nu = 0.02,
    u(t, -1) = u(t, 1) = 0,  u(0, x) = -sin(pi x).

Setup of the paper, translated to burgers_1d.py:
  * kernel exp(-(x - x')^2 / sigma_1^2 - (t - t')^2 / sigma_2^2) with
    sigma = (1/20, 1/3), i.e. the Gaussian psi(t - t') varphi_u(x - x') of
    flow_model.build_kernel with ep_space = 20 and ep_time = 3 (generator "Gaussian").
    The same comparison is also run with the Matern generator of minimal order of the
    thesis, tau = (d+5)/2 = 3 in d = 1 (generator "Matern", own shape parameters);
  * about M = 2400 collocation points, selected by ``sampling``:
      "uniform"  the space--time grid of burgers_1d.py (n_space x n_time),
      "random"   as in the paper: M_interior points drawn uniformly from
                 [-1, 1] x (0, 1] and M_boundary points drawn uniformly (by arc
                 length) from {t = 0} u {x = -1} u {x = 1};
  * nugget eta = 1e-10: SPDSolver adds eta * diag(K_Lambda), which for this
    stationary kernel is the adaptive nugget eta R of the paper's Appendix A.1
    up to the trace normalization of R. The linearized systems A K_Lambda A^T
    are formed without it and get their own relative nugget lin_nugget;
  * Gauss--Newton with full steps alpha = 1 (the paper) and with Armijo
    backtracking on the merit function Phi, both from z~^(0) = 0.

The recovery itself is that of burgers_1d.py (functionals L^t = d_t - nu d_xx at
X_{L^t}, values at X_B and X_{B_0}, convection unknowns u, u_x at X_{L^t}); the
paper uses delta, d_t, d_x, d_xx with u_t eliminated instead.

Output: one figure per generator, examples/figures/burgers_chen_comparison_<sampling>_<generator>.png,
in the style of the paper's Figure 3.

Run with:  python burgers_chen.py
"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

import flow_model
import flow_plots
from flow_model import grids, NavierStokesRecovery
from burgers_reference import cole_hopf, check_reference

# ============================== settings =================================
nu = 0.02                # viscosity (paper: 0.02)
generators = ["Gaussian", "Matern"]   # radial generators of psi and varphi_u (one run each)
# Shape parameters in x and t. Gaussian: the paper's sigma_1 = 1/20, sigma_2 = 1/3.
shape_parameters = {"Gaussian": dict(ep_space=20.0, ep_time=3.0),
                    "Matern": dict(ep_space=10.0, ep_time=8.0)}
nugget = 1e-10           # relative nugget of the Cholesky factor of K_Lambda (paper: eta = 1e-10)
lin_nugget = 1e-10       # relative nugget of the linearized systems A K_Lambda A^T

sampling = "uniform"     # collocation points: "uniform" (grid of burgers_1d.py) or "random" (paper)

# sampling = "uniform":
n_space = 61             # x-grid points on [-1, 1] (including the two boundary points)
n_time = 40              # time levels t_k = k / n_time, k = 1..n_time
# -> 59 * 40 interior + 2 * 40 boundary + 61 initial = 2501 points (paper: M = 2400)

# sampling = "random":
M_interior = 2000        # interior points X_{L^t} (paper: M_Omega = 2000)
M_boundary = 400         # points on {t = 0} u {x = -1} u {x = 1} (paper: M - M_Omega = 400)
seed = 0                 # random number seed

strategies = ["full", "armijo"]   # "full": alpha = 1 (paper), "armijo": backtracking on Phi
tol = 1e-8               # stop when ||Delta_k|| <= tol (1 + ||z~^(k)||)
max_iter = 50            # maximal number of Gauss--Newton iterations k_max

slice_times = (0.2, 0.5, 0.8)   # time slices of the paper's Figure 3 (d)-(f)
N_eval_x = 200           # cell-centred evaluation grid in x (errors, error per iterate)
N_eval_t = 100           # cell-centred evaluation grid in t
N_pred_x = 401           # plotting grid in x
N_pred_t = 101           # plotting grid in t (contains the slice times)

verify_reference = True  # check the Cole--Hopf reference against an independent solver
save_figures = True      # save the figure to examples/figures
# =========================================================================

domain = dict(t_min=0.0, t_max=1.0, x_min=-1.0, x_max=1.0)

LABEL = {"full": r"full steps $\alpha = 1$ (paper)", "armijo": "Armijo backtracking"}
COLOR = {"full": "C0", "armijo": "C1"}
LINE = {"full": dict(linestyle="--", color="red"), "armijo": dict(linestyle=":", color="C1")}

# Plot style of the paper's figures (inward ticks on all sides, small fonts).
PAPER_STYLE = {"xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
               "ytick.right": True, "font.size": 9, "axes.titlesize": 10,
               "legend.fontsize": 8, "lines.linewidth": 1.3}


def u0_func(X):
    return -np.sin(np.pi * X[:, 1:2])


def zero(X):
    return np.zeros((len(X), 1))


def collocation_points():
    """X_{L^t}, X_B and X_{B_0} with rows (t, x), uniform grid or random (see ``sampling``)."""
    if sampling == "uniform":
        return grids.space_time_cylinder([domain["x_min"]], [domain["x_max"]], n_space, n_time,
                                         domain["t_max"], t_min=domain["t_min"])
    if sampling != "random":
        raise ValueError("sampling must be 'uniform' or 'random'.")
    rng = np.random.default_rng(seed)
    (t0, t1), (x0, x1) = (domain["t_min"], domain["t_max"]), (domain["x_min"], domain["x_max"])
    # (0, 1] instead of [0, 1): no interior point on the initial line t = 0.
    X_L = np.column_stack([t1 - rng.uniform(0.0, t1 - t0, M_interior), rng.uniform(x0, x1, M_interior)])
    # Arc length on the boundary: [0, x1 - x0) bottom, then the left and the right side.
    s = rng.uniform(0.0, (x1 - x0) + 2 * (t1 - t0), M_boundary)
    bottom = s < x1 - x0
    X_B0 = np.column_stack([np.full(bottom.sum(), t0), x0 + s[bottom]])
    s = s[~bottom] - (x1 - x0)
    left = s < t1 - t0
    X_B = np.column_stack([t0 + np.where(left, s, s - (t1 - t0)), np.where(left, x0, x1)])
    return X_L, X_B, X_B0


def build_problem(generator):
    X_L, X_B, X_B0 = collocation_points()
    kernel = flow_model.build_kernel("diagonal", 1, nu=nu, pressure=False, generator=generator,
                                     **shape_parameters[generator])
    model = NavierStokesRecovery(kernel, zero, zero, u0_func, X_L, X_B, X_B0, nugget=nugget,
                                 lin_nugget=lin_nugget).assemble()
    return model, X_L, X_B, X_B0


def grid(n_x, n_t, cell_centred):
    if cell_centred:
        t = flow_model.cell_centres(domain["t_min"], domain["t_max"], n_t)
        x = flow_model.cell_centres(domain["x_min"], domain["x_max"], n_x)
    else:
        t = np.linspace(domain["t_min"], domain["t_max"], n_t)
        x = np.linspace(domain["x_min"], domain["x_max"], n_x)
    T, X = np.meshgrid(t, x, indexing="ij")
    return t, x, np.column_stack([T.ravel(), X.ravel()])


def solve_tracked(model, strategy, points, u_ref):
    """Gauss--Newton with one strategy; relative L2 error of every iterate on ``points``."""
    E = model.evaluation_matrix("V", points)
    errors = []

    def track(k, z_tilde):
        errors.append(flow_model.relative_error(E @ model.K_solver.solve(model.rho(z_tilde)), u_ref))

    result, elapsed = flow_model.run_gauss_newton(model, strategy, tol, max_iter, callback=track)
    return result, errors, elapsed


def run():
    """Returns out[generator][strategy]."""
    if verify_reference:
        check_reference(nu)
    return {generator: run_generator(generator) for generator in generators}


def run_generator(generator):
    print(f"\n=========================== generator {generator} ===========================")
    start = perf_counter()
    model, interior, X_B, X_B0 = build_problem(generator)
    boundary = np.vstack([X_B, X_B0])
    flow_model.print_points(interior=len(interior), boundary=len(X_B), initial=len(X_B0))
    print(f"Assembly and factorization: {perf_counter() - start:.1f} s")
    print(model.describe())

    _, _, eval_points = grid(N_eval_x, N_eval_t, cell_centred=True)
    u_eval = cole_hopf(eval_points[:, 0], eval_points[:, 1], nu)
    t, x, pred_points = grid(N_pred_x, N_pred_t, cell_centred=False)
    U_ref = cole_hopf(pred_points[:, 0], pred_points[:, 1], nu).reshape(len(t), len(x))

    out = {}
    for strategy in strategies:
        print()
        result, errors, elapsed = solve_tracked(model, strategy, eval_points, u_eval)
        flow_model.print_iterations(result, errors)
        e = model.velocity(eval_points).ravel() - u_eval
        print(f"Errors on the {N_eval_x} x {N_eval_t} evaluation grid: relative L2 {errors[-1]:.3e}, "
              f"RMS {np.sqrt(np.mean(e ** 2)):.3e}, max {np.abs(e).max():.3e}")
        model_U = flow_model.evaluate_in_chunks(model.velocity, pred_points).reshape(U_ref.shape)
        out[strategy] = dict(result=result, errors=errors, time=elapsed, U=model_U,
                             rms=float(np.sqrt(np.mean(e ** 2))), max=float(np.abs(e).max()))

    if "full" in out and "armijo" in out:
        dz = (np.linalg.norm(out["armijo"]["result"].z_tilde - out["full"]["result"].z_tilde)
              / np.linalg.norm(out["full"]["result"].z_tilde))
        print(f"\nRelative distance of z~ (armijo) to the full-step solution: {dz:.2e}")

    fig = plot_comparison(t, x, U_ref, out, interior, boundary, generator)
    flow_plots.finish(fig, flow_plots.figure_name(f"burgers_chen_comparison_{sampling}", generator),
                      save_figures)
    return out


def _scientific_colorbar(fig, mappable, ax):
    cbar = fig.colorbar(mappable, ax=ax)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((0, 0))
    cbar.formatter = fmt
    cbar.update_ticks()


def plot_comparison(t, x, U_ref, out, interior, boundary, generator):
    """Figure 3 of the paper with both strategies.

    (a) collocation points over the true solution, (b) loss history Phi, (c) relative
    error of the iterates, (d) contour of the error of the final solution (first
    strategy), (e)-(g) time slices, (h) accepted step sizes alpha_k.
    """
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), constrained_layout=True)
        Xg, Tg = np.meshgrid(x, t)

        ax = axes[0, 0]
        cs = ax.contourf(Xg, Tg, U_ref, levels=40, cmap="coolwarm")
        _scientific_colorbar(fig, cs, ax)
        ax.scatter(interior[:, 1], interior[:, 0], marker="x", s=8, linewidths=0.6, color="C0",
                   label="Interior nodes")
        ax.scatter(boundary[:, 1], boundary[:, 0], marker="x", s=8, linewidths=0.6, color="C1",
                   label="Boundary nodes", clip_on=False, zorder=3)
        ax.legend(loc="upper right", framealpha=0.9)
        ax.set(title="Collocation points", xlabel="$x$\n(a)", ylabel="$t$")

        for s, run in out.items():
            res = run["result"]
            style = dict(color=COLOR[s], marker="o", markersize=3, label=LABEL[s])
            merits = res.merits
            axes[0, 1].semilogy(np.arange(len(merits)), merits, **style)
            axes[0, 2].semilogy(np.arange(len(run["errors"])), run["errors"], **style)
            accepted = [h for h in res.history if h["alpha"] > 0]
            axes[1, 3].plot([h["iter"] for h in accepted], [h["alpha"] for h in accepted], **style)
        axes[0, 1].set(title="Loss function history", xlabel="Gauss-Newton step\n(b)")
        axes[0, 2].set(title=r"Relative $L^2$ error of the iterates", xlabel="Gauss-Newton step\n(c)")
        axes[1, 3].set(title=r"Accepted step size $\alpha_k$", xlabel="Gauss-Newton step\n(h)",
                       ylim=(0, 1.08))
        for ax in (axes[0, 1], axes[0, 2], axes[1, 3]):
            ax.grid(True, which="major", linestyle=":", linewidth=0.6)
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.legend()

        first = next(iter(out))
        ax = axes[0, 3]
        cs = ax.contourf(Xg, Tg, np.abs(out[first]["U"] - U_ref), levels=40, cmap="coolwarm")
        _scientific_colorbar(fig, cs, ax)
        diff = [f"max |u_{s} - u_{first}| = {np.abs(out[s]['U'] - out[first]['U']).max():.1e}"
                for s in out if s != first]
        ax.set(title="Contour of errors (" + first + ")" + ("\n" + ", ".join(diff) if diff else ""),
               xlabel="$x$\n(d)", ylabel="$t$")

        for ax, ts, label in zip(axes[1, :3], slice_times, "efg"):
            i = int(np.argmin(np.abs(t - ts)))
            ax.plot(x, U_ref[i], color="C0", label="true sol")
            for s, run in out.items():
                ax.plot(x, run["U"][i], label=f"numeric sol, {LABEL[s]}", **LINE[s])
            ax.legend(loc="lower left")
            ax.set(title=f"At time $t$ = {t[i]:g}", xlabel=f"$x$\n({label})")

        points_label = (f"{n_space} x {n_time} grid" if sampling == "uniform"
                        else f"random points, seed {seed}")
        fig.suptitle(rf"Burgers' equation, $\nu$ = {nu:g}: full Gauss--Newton steps vs. Armijo backtracking "
                     rf"({points_label}, M = {len(interior) + len(boundary)}, "
                     rf"{flow_plots.GENERATOR_LABEL[generator]}, "
                     rf"$\varepsilon_x$ = {shape_parameters[generator]['ep_space']:g}, "
                     rf"$\varepsilon_t$ = {shape_parameters[generator]['ep_time']:g}, "
                     rf"nuggets {nugget:g} / {lin_nugget:g})")
    return fig


if __name__ == "__main__":
    run()
