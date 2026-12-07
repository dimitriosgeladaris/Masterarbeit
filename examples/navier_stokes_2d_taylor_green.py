"""
Experiment: 2D Navier--Stokes equations, decaying Taylor--Green vortex.

    u_t - nu (u_xx + u_yy) + (u . grad) u + grad p = 0,   div u = 0,
    (x,y) in [0,1]^2,  t in [0,1],
    boundary and initial velocity taken from the exact solution.

Reference solution: with k = n_cells pi and E(t) = exp(-2 nu k^2 t),
    u(t,x,y) = E(t) (sin(k x) cos(k y), -cos(k x) sin(k y)),
    p(t,x,y) = E(t)^2 (cos(2 k x) + cos(2 k y)) / 4,
i.e. n_cells^2 counter-rotating vortex cells in [0,1]^2.

Nonlinear optimal recovery with Lambda = (Lambda_{L^t}, Lambda_B, Lambda_{B_0},
Lambda_D, Lambda_U, Lambda_G), solved by Gauss--Newton, for the velocity kernels
    "diagonal": psi varphi_u I_2, divergence collocated at X_D = X_{L^t}, so
                d_y u_2 is omitted from Lambda_G and reconstructed at every interior point,
    "divfree" : psi Phi_div, N_D = 0, d_y u_2 omitted everywhere,
each with the radial generators of the thesis, the same family for varphi_u, varphi_p and psi:
    "Gaussian": exp(-(ep r)^2),
    "Matern"  : Matern function of minimal order tau = (d+5)/2 (d = 2 in space, d = 1 in time),
                c exp(-ep r) ((ep r)^2 + 3 ep r + 3).
Points: X_{L^t} = interior n_space x n_space grid x times t_k = k / n_time
(k = 1..n_time), X_B = boundary grid x the same times, X_{B_0} = full grid at
t = 0. Errors are measured on a cell-centred grid at several times; pressure
errors use s^0_{p,M} and p^0 (spatial mean removed at every time).

Run with:  python navier_stokes_2d_taylor_green.py
"""

from time import time

import numpy as np

import flow_model
import flow_plots
from flow_model import at_time, grids, NavierStokesRecovery

# ============================== settings =================================
velocity_kernel = "both"   # "diagonal" (W = varphi_u I_2), "divfree" (W = Phi_div) or "both"
generators = ["Gaussian", "Matern"]   # radial generators of psi, varphi_u and varphi_p (one run each)

# Gauss--Newton strategies: "full" (alpha = 1), "armijo" (backtracking) and/or
# "armijo_linear" (backtracking started at the linear recovery).
strategies = ["full", "armijo"]

# Shape parameters in time (psi) / space (varphi_u) and of the pressure kernel varphi_p.
shape_parameters = {"Gaussian": dict(ep_time=3.0, ep_space=5.0, ep_pressure=5.0),
                    "Matern": dict(ep_time=6.0, ep_space=3.0, ep_pressure=6.0)}

n_space = 9              # grid points per axis (interior: (n_space-2)^2 per time level)
n_time = 8               # time levels t_k = k / n_time, k = 1..n_time
tol = 1e-8               # stop when ||Delta_k|| <= tol (1 + ||z~^(k)||)
max_iter = 100           # maximal number of Gauss--Newton iterations k_max

N_eval = 20              # cell-centred evaluation grid per axis (for the errors)
N_eval_t = 10            # cell-centred evaluation times (plus t = t_max)
N_pred = 41              # prediction-grid resolution per axis (plots and video)
N_pred_t = 41            # times of the error curves (= number of video frames)
plot_times = [0.1, 0.5, 1.0]   # times shown in the solution figure
t_map = 0.5              # time of the error maps

save_figures = True      # save the figures to examples/figures
make_video = True        # write a video of the solution over time to examples/figures
# =========================================================================

nu = 0.025               # viscosity (2 nu k^2 ~ 2: same decay E(1) ~ 0.14 as nu = 0.1 with one cell)
n_cells = 2              # vortex cells per axis (n_cells^2 vortices in [0,1]^2)
k = n_cells * np.pi      # wavenumber; the amplitude decays like exp(-2 nu k^2 t)
domain = dict(t_min=0.0, t_max=1.0, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)


def u_exact(X):
    t, x, y = X[:, 0], X[:, 1], X[:, 2]
    E = np.exp(-2 * nu * k ** 2 * t)
    return np.column_stack([E * np.sin(k * x) * np.cos(k * y),
                            -E * np.cos(k * x) * np.sin(k * y)])


def p_exact(X):
    t, x, y = X[:, 0], X[:, 1], X[:, 2]
    E = np.exp(-2 * nu * k ** 2 * t)
    return E ** 2 * (np.cos(2 * k * x) + np.cos(2 * k * y)) / 4


def f_func(X):
    return np.zeros((len(X), 2))


def collocation_points():
    """X_{L^t}, X_B and X_{B_0} with rows (t, x, y)."""
    return grids.space_time_cylinder([domain["x_min"], domain["y_min"]],
                                     [domain["x_max"], domain["y_max"]],
                                     n_space, n_time, domain["t_max"], t_min=domain["t_min"])


def spatial_grid(n, cell_centred=False):
    """Axis values and the points (x, y) of an n x n grid; arrays reshape to [iy, ix]."""
    if cell_centred:
        x = flow_model.cell_centres(domain["x_min"], domain["x_max"], n)
    else:
        x = np.linspace(domain["x_min"], domain["x_max"], n)
    X, Y = np.meshgrid(x, x)
    return x, np.column_stack([X.ravel(), Y.ravel()])


def build_problem(kernel_name, generator, X_L, X_B, X_B0):
    kernel = flow_model.build_kernel(kernel_name, 2, nu=nu, generator=generator, **shape_parameters[generator])
    # Divergence functionals vanish for Phi_div, so they are only used for the diagonal kernel.
    X_D = X_L if kernel_name == "diagonal" else None
    start = time()
    model = NavierStokesRecovery(kernel, f_func, u_exact, u_exact, X_L, X_B, X_B0,
                                 divergence_points=X_D).assemble()
    print(f"\nVelocity kernel '{kernel_name}', generator {generator}: {model.describe()}")
    print(f"Assembly and Cholesky factorization of K_Lambda took {time() - start:.2f} seconds "
          f"(condition estimate ~ {model.K_solver.cond_estimate:.2e}).")
    return model


def evaluate(model):
    """Errors of s_M on the cell-centred evaluation grid at N_eval_t times and t = t_max."""
    _, xy = spatial_grid(N_eval, cell_centred=True)
    times = np.append(flow_model.cell_centres(domain["t_min"], domain["t_max"], N_eval_t), domain["t_max"])
    X = np.vstack([at_time(t, xy) for t in times])
    per_time = np.split(np.arange(len(X)), len(times))
    U, U_ref = model.velocity(X), u_exact(X)
    div = model.divergence(X)
    errors = dict(velocity=flow_model.relative_error(U, U_ref),
                  velocity_max=np.abs(U - U_ref).max(),
                  pressure=flow_model.pressure_error(model.pressure(X), p_exact(X), per_time),
                  divergence_max=np.abs(div).max())
    print(f"Relative L2 error of s_u,M vs. exact solution:  {errors['velocity']:.6e} "
          f"(max error {errors['velocity_max']:.3e})")
    print(f"Relative L2 error of s^0_p,M vs. exact solution: {errors['pressure']:.6e}")
    print(f"Divergence of s_u,M on the evaluation grid: max {errors['divergence_max']:.3e}")
    flow_model.print_residuals(model.collocation_residuals())
    return errors


def evaluate_fields(model):
    """Fields of the fitted model (its last Gauss--Newton solve) for the figures."""
    x, xy = spatial_grid(N_pred)
    shape = (N_pred, N_pred)

    def fields_at(t):
        X = at_time(t, xy)
        U = flow_model.evaluate_in_chunks(model.velocity, X)
        P = flow_model.evaluate_in_chunks(model.pressure, X)
        return X, U, P

    snapshots = []
    for t in plot_times:
        _, U, P = fields_at(t)
        snapshots.append((t, U.reshape(*shape, 2), P.reshape(shape)))

    X, U, P = fields_at(t_map)
    dp = P - p_exact(X)
    error_maps = [np.linalg.norm(U - u_exact(X), axis=1).reshape(shape),
                  np.abs(dp - dp.mean()).reshape(shape),
                  np.abs(flow_model.evaluate_in_chunks(model.divergence, X)).reshape(shape)]

    # Errors over time on the cell-centred grid.
    _, xy_eval = spatial_grid(N_eval, cell_centred=True)
    times = np.linspace(domain["t_min"], domain["t_max"], N_pred_t)
    curves = dict(velocity=[], pressure=[], divergence=[])
    for t in times:
        X = at_time(t, xy_eval)
        curves["velocity"].append(flow_model.relative_error(model.velocity(X), u_exact(X)))
        curves["pressure"].append(flow_model.pressure_error(model.pressure(X), p_exact(X)))
        curves["divergence"].append(np.abs(model.divergence(X)).max())
    return dict(x=x, times=times, snapshots=snapshots, error_maps=error_maps,
                curves={k: np.array(v) for k, v in curves.items()})


def make_solution_video(model, generator):
    """Video of s_{u,M}, s^0_{p,M}, the exact solution and the errors on the prediction grid."""
    x, xy = spatial_grid(N_pred)
    shape = (N_pred, N_pred)
    times = np.linspace(domain["t_min"], domain["t_max"], N_pred_t)
    U, U_ref, P, P_ref = [], [], [], []
    for t in times:
        X = at_time(t, xy)
        p = flow_model.evaluate_in_chunks(model.pressure, X)
        p_ref = p_exact(X)
        U.append(flow_model.evaluate_in_chunks(model.velocity, X).reshape(*shape, 2))
        U_ref.append(u_exact(X).reshape(*shape, 2))
        P.append((p - p.mean()).reshape(shape))
        P_ref.append((p_ref - p_ref.mean()).reshape(shape))
    flow_plots.video_tg(x, times, np.array(U), np.array(U_ref), np.array(P), np.array(P_ref),
                        flow_plots.figure_name("tg_solution", generator),
                        title=f"Taylor--Green vortex ({flow_plots.GENERATOR_LABEL[generator]})")


def plot(models, fields, out, X_L, X_B, generator):
    """Figures for all kernels of one generator; solution figure and video for Phi_div if it was run."""
    kernel_names = list(fields)
    shown = "divfree" if "divfree" in fields else kernel_names[0]
    d = fields[shown]
    eps = shape_parameters[generator]
    grid = (rf"{flow_plots.GENERATOR_LABEL[generator]}, $\varepsilon_t$ = {eps['ep_time']:g}, "
            rf"$\varepsilon_u$ = {eps['ep_space']:g}, $\varepsilon_p$ = {eps['ep_pressure']:g}; "
            rf"$\nu$ = {nu:g}, {n_space}$^2$ x {n_time} grid")
    name = lambda base: flow_plots.figure_name(base, generator)

    times, Us, Ps = zip(*d["snapshots"])
    fig = flow_plots.plot_tg_solution(d["x"], times, Us, Ps, shown, generator)
    flow_plots.finish(fig, name("tg_solution"), save_figures)

    t_levels = np.linspace(domain["t_min"], domain["t_max"], n_time + 1)
    fig = flow_plots.plot_errors_over_time(
        d["times"], {k: fields[k]["curves"] for k in kernel_names}, t_levels,
        f"Taylor--Green vortex: errors over time ({grid}; gray lines: collocation times)")
    flow_plots.finish(fig, name("tg_errors_time"), save_figures)

    interior = np.unique(X_L[:, 1:], axis=0)
    boundary = np.unique(X_B[:, 1:], axis=0)
    fig = flow_plots.plot_error_maps(
        d["x"], d["x"], [(k, fields[k]["error_maps"]) for k in kernel_names],
        [r"$|s_{u,M} - u|$", r"$|s^0_{p,M} - p^0|$", r"$|\nabla\cdot s_{u,M}|$"],
        f"Taylor--Green vortex: absolute errors at t = {t_map:g} ({grid})",
        points=(interior, boundary))
    flow_plots.finish(fig, name("tg_error_maps"), save_figures)

    # Color by kernel, marker by strategy. The strategies often coincide, so full steps
    # (small dots) are drawn on top of Armijo (large hollow squares).
    styles = {"full": dict(linestyle="-", marker="o", markersize=3.5, zorder=3),
              "armijo": dict(linestyle="--", marker="s", markersize=8, markerfacecolor="none"),
              "armijo_linear": dict(linestyle=":", marker="^", markersize=8, markerfacecolor="none")}
    runs = {f"{flow_plots.KERNEL_LABEL[k]}, {flow_plots.STRATEGY_LABEL[s]}":
            (run["result"], None, dict(color=flow_plots.KERNEL_COLOR[k], **styles[s]))
            for (k, s), run in out.items()}
    fig = flow_plots.plot_gauss_newton(runs, f"Taylor--Green vortex: Gauss--Newton convergence ({grid})")
    flow_plots.finish(fig, name("tg_convergence"), save_figures)

    if make_video:
        make_solution_video(models[shown], generator)


def run():
    """Returns out[generator][(velocity kernel, strategy)]."""
    X_L, X_B, X_B0 = collocation_points()
    flow_model.print_points(interior=len(X_L), boundary=len(X_B), initial=len(X_B0))
    kernel_names = ["diagonal", "divfree"] if velocity_kernel == "both" else [velocity_kernel]
    out = {}
    for generator in generators:
        out[generator], models, fields = {}, {}, {}
        for kernel_name in kernel_names:
            model = models[kernel_name] = build_problem(kernel_name, generator, X_L, X_B, X_B0)
            for strategy in strategies:
                print()
                result, _ = flow_model.run_gauss_newton(model, strategy, tol, max_iter)
                flow_model.print_iterations(result)
                out[generator][(kernel_name, strategy)] = dict(result=result, **evaluate(model),
                                                               residuals=model.collocation_residuals())
            fields[kernel_name] = evaluate_fields(model)
        plot(models, fields, out[generator], X_L, X_B, generator)
    return out


if __name__ == "__main__":
    run()
