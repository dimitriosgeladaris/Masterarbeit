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

Output: two figures per generator in examples/figures, in the layout of burgers_1d.py:
  burgers_chen_comparison_<sampling>_<generator>.png   predicted field with collocation points,
      absolute error of both strategies (one log scale), solutions at the slice times of the
      paper's Figure 3 (d)-(f) vs. Cole--Hopf;
  burgers_chen_convergence_<sampling>_<generator>.png  merit, step norm, error and step length
      per Gauss--Newton iteration (flow_plots.plot_gauss_newton).

Run with:  python burgers_chen.py
"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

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
save_figures = True      # save the figures to examples/figures
# =========================================================================

domain = dict(t_min=0.0, t_max=1.0, x_min=-1.0, x_max=1.0)

# Short strategy names for panel titles (legends use flow_plots.STRATEGY_LABEL).
SHORT_LABEL = {"full": r"full steps ($\alpha = 1$)", "armijo": "Armijo"}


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
        print(f"max |s_u,M (armijo) - s_u,M (full)| on the plotting grid: "
              f"{np.abs(out['armijo']['U'] - out['full']['U']).max():.2e}")

    plot(t, x, U_ref, out, interior, boundary, generator)
    return out


def setting_label(generator, M):
    """Points, generator and shape parameters, for the figure titles."""
    points = (f"{n_space} x {n_time} grid" if sampling == "uniform"
              else f"random points, seed {seed}")
    eps = shape_parameters[generator]
    return (rf"{flow_plots.GENERATOR_LABEL[generator]}, {points}, M = {M}, "
            rf"$\varepsilon_t$ = {eps['ep_time']:g}, $\varepsilon_x$ = {eps['ep_space']:g}")


def plot(t, x, U_ref, out, interior, boundary, generator):
    """Solution/error figure and Gauss--Newton convergence, as in burgers_1d.py."""
    name = lambda base: flow_plots.figure_name(f"{base}_{sampling}", generator)
    setting = setting_label(generator, len(interior) + len(boundary))

    fig = plot_comparison(t, x, U_ref, out, interior, boundary)
    fig.suptitle(rf"Viscous Burgers equation, $\nu$ = {nu:g}: setting of Chen et al. ({setting})")
    fig.tight_layout()
    flow_plots.finish(fig, name("burgers_chen_comparison"), save_figures)

    runs = {flow_plots.STRATEGY_LABEL[s]: (r["result"], r["errors"], dict(color=flow_plots.STRATEGY_COLOR[s]))
            for s, r in out.items()}
    fig = flow_plots.plot_gauss_newton(
        runs, rf"Viscous Burgers equation, $\nu$ = {nu:g}: Gauss--Newton convergence ({setting})")
    flow_plots.finish(fig, name("burgers_chen_convergence"), save_figures)


def plot_comparison(t, x, U_ref, out, interior, boundary):
    """Top: predicted field of the first strategy with the collocation points, absolute error of
    every strategy (one log color scale). Bottom: solutions at ``slice_times`` vs. Cole--Hopf.

    U, U_ref : arrays [it, ix] on the grid (t, x); points are rows (t, x).
    """
    strategies_run = list(out)
    n_cols = max(1 + len(strategies_run), len(slice_times))
    fig, axes = plt.subplots(2, n_cols, figsize=(6 * n_cols, 9.5), squeeze=False)
    errors = {s: np.abs(run["U"] - U_ref) for s, run in out.items()}
    norm = flow_plots.error_norm(*errors.values())

    first = strategies_run[0]
    ax = axes[0, 0]
    flow_plots.plot_field(ax, x, t, out[first]["U"],
                          f"Predicted solution {flow_plots.S_U}, {SHORT_LABEL[first]}", r"$s_{u,M}(t,x)$")
    flow_plots.plot_points(ax, interior[:, ::-1], boundary[:, ::-1],
                           r"Interior points $X_{\mathcal{L}^t}$",
                           r"Boundary / initial points $X_{\mathcal{B}} \cup X_{\mathcal{B}_0}$", size=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    for ax, s in zip(axes[0, 1:], strategies_run):
        flow_plots.plot_field(ax, x, t, errors[s], rf"Absolute error $|s_{{u,M}} - u|$, {SHORT_LABEL[s]}",
                              "Absolute error", cmap="inferno", norm=norm)
    for ax in axes[0, :1 + len(strategies_run)]:
        ax.set_xlabel("x")
        ax.set_ylabel("Time t")
    for ax in axes[0, 1 + len(strategies_run):]:
        ax.axis("off")

    for ax, ts in zip(axes[1], slice_times):
        i = int(np.argmin(np.abs(t - ts)))
        for s, run in out.items():
            ax.plot(x, run["U"][i], color=flow_plots.STRATEGY_COLOR[s], label=flow_plots.STRATEGY_LABEL[s])
        ax.plot(x, U_ref[i], "--", color="black", linewidth=0.8, label="Reference (Cole--Hopf)")
        ax.set_title(f"Solution at t = {t[i]:.3f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u(t,x)")
        ax.grid()
    axes[1, 0].legend()
    for ax in axes[1, len(slice_times):]:
        ax.axis("off")
    return fig


if __name__ == "__main__":
    run()
