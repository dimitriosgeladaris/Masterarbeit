"""
Experiment: 1D viscous Burgers equation.

    u_t + u u_x - nu u_xx = 0,   x in [-1, 1],  t in [0, 1],
    u(t, -1) = u(t, 1) = 0,  u(0, x) = -sin(pi x).

Reference solution: Cole--Hopf formula (burgers_reference.py), checked at
start-up against a higher quadrature order and an independent method-of-lines
solution.

Nonlinear optimal recovery with the Navier--Stokes code for d = 1: kernel
psi(t - t') varphi_u(x - x'), no pressure and no divergence functionals (a divergence-free
kernel does not exist for d = 1). psi and varphi_u are the radial generators of the thesis:
    "Gaussian": exp(-(ep r)^2),
    "Matern"  : Matern function of minimal order tau = (d+5)/2 = 3 (d = 1),
                sqrt(pi/2) / 8 exp(-ep r) ((ep r)^2 + 3 ep r + 3).
The
convection values u and u_x at the interior points X_{L^t} are additional
unknowns (Lambda_U, Lambda_G), and the reduced problem is solved by
Gauss--Newton. The relative error of s_{u,M} is recorded for every iterate.

Points: X_{L^t} = interior x-grid x times t_k = k / n_time (k = 1..n_time),
X_B = {-1, 1} x the same times, X_{B_0} = full x-grid at t = 0. The errors are
measured on a cell-centred grid that contains no collocation point.

Run with:  python burgers_1d.py
See burgers_gn_comparison.py for the comparison of the strategies over nu.
"""

import numpy as np

import flow_model
import flow_plots
from flow_model import grids, NavierStokesRecovery
from burgers_reference import cole_hopf, check_reference

# ============================== settings =================================
nu = 0.1                 # viscosity (> 0)

# Gauss--Newton strategies to run (each one from the same assembled problem):
#   "full"          full steps alpha = 1 from z~^(0) = 0,
#   "armijo"        Armijo backtracking on the merit function Phi from z~^(0) = 0,
#   "armijo_linear" Armijo backtracking started at the linear recovery.
strategies = ["full", "armijo"]

generators = ["Gaussian", "Matern"]   # radial generators of psi and varphi_u (one run each)

# Shape parameters in time (psi) and space (varphi_u) for each generator.
shape_parameters = {"Gaussian": dict(ep_time=8.0, ep_space=10.0),
                    "Matern": dict(ep_time=8.0, ep_space=4.0)}

n_space = 31             # x-grid points on [-1, 1] (including the two boundary points)
n_time = 15              # time levels t_k = k / n_time, k = 1..n_time
tol = 1e-8               # stop when ||Delta_k|| <= tol (1 + ||z~^(k)||)
max_iter = 300           # maximal number of Gauss--Newton iterations k_max

N_eval_x = 100           # cell-centred evaluation grid in x (for the errors)
N_eval_t = 20            # cell-centred evaluation grid in t
N_pred_x = 201           # prediction-grid resolution in x (plots and video)
N_pred_t = 101           # prediction-grid resolution in t (= number of video frames)

verify_reference = True  # check the Cole--Hopf reference against an independent solver
save_figures = True      # save the figures to examples/figures
make_video = True        # write a video of the solution over time to examples/figures
# =========================================================================

domain = dict(t_min=0.0, t_max=1.0, x_min=-1.0, x_max=1.0)


def u0_func(X):
    return -np.sin(np.pi * X[:, 1:2])


def zero(X):
    return np.zeros((len(X), 1))


def reference(t_pred, x_pred, nu):
    """Cole--Hopf solution for viscosity nu on the grid (t_pred, x_pred), array [it, ix]."""
    T, X = np.meshgrid(t_pred, x_pred, indexing="ij")
    return cole_hopf(T, X, nu)


def collocation_points():
    """X_{L^t}, X_B and X_{B_0} with rows (t, x)."""
    return grids.space_time_cylinder([domain["x_min"]], [domain["x_max"]], n_space, n_time,
                                     domain["t_max"], t_min=domain["t_min"])


def build_problem(nu, generator):
    """Assembled recovery problem: kernel psi * varphi_u, f = g = 0, u(0, x) = -sin(pi x)."""
    X_L, X_B, X_B0 = collocation_points()
    kernel = flow_model.build_kernel("diagonal", 1, nu=nu, pressure=False, generator=generator,
                                     **shape_parameters[generator])
    return NavierStokesRecovery(kernel, zero, zero, u0_func, X_L, X_B, X_B0).assemble()


def evaluation_grid():
    """Cell-centred (t, x) grid; returns the axes and the points with rows (t, x)."""
    t = flow_model.cell_centres(domain["t_min"], domain["t_max"], N_eval_t)
    x = flow_model.cell_centres(domain["x_min"], domain["x_max"], N_eval_x)
    T, X = np.meshgrid(t, x, indexing="ij")
    return t, x, np.column_stack([T.ravel(), X.ravel()])


def solve_tracked(model, strategy, u_ref, points, max_iter):
    """Run one Gauss--Newton strategy and record the relative error of every iterate.

    u_ref are the reference values at ``points``. Returns (result, errors, seconds).
    """
    # s_{u,M} = E a at the points; the coefficients of an iterate are a = K^{-1} rho(z~).
    E = model.evaluation_matrix("V", points)
    errors = []

    def track(k, z_tilde):
        u = E @ model.K_solver.solve(model.rho(z_tilde))
        errors.append(flow_model.relative_error(u, u_ref))

    result, elapsed = flow_model.run_gauss_newton(model, strategy, tol, max_iter, callback=track)
    return result, errors, elapsed


def run():
    """Returns out[generator][strategy]."""
    if verify_reference:
        check_reference(nu)
    return {generator: run_generator(generator) for generator in generators}


def run_generator(generator):
    print(f"\n=========================== generator {generator} ===========================")
    X_L, X_B, X_B0 = collocation_points()
    flow_model.print_points(interior=len(X_L), boundary=len(X_B), initial=len(X_B0))
    model = build_problem(nu, generator)
    print(model.describe())

    t_eval, x_eval, points = evaluation_grid()
    u_ref = reference(t_eval, x_eval, nu).ravel()
    out = {}
    for strategy in strategies:
        print()
        result, errors, elapsed = solve_tracked(model, strategy, u_ref, points, max_iter)
        flow_model.print_iterations(result, errors)
        u = model.velocity(points).ravel()
        print(f"Relative L2 error vs. reference solution: {errors[-1]:.6e} "
              f"(max error {np.abs(u - u_ref).max():.3e})")
        flow_model.print_residuals(model.collocation_residuals())
        out[strategy] = dict(result=result, errors=errors, time=elapsed, error=errors[-1])

    if "full" in out and len(out) > 1:
        z_full = out["full"]["result"].z_tilde
        for strategy in [s for s in out if s != "full"]:
            dz = np.linalg.norm(out[strategy]["result"].z_tilde - z_full) / np.linalg.norm(z_full)
            print(f"Relative distance of z~ ({strategy}) to the full-step solution: {dz:.2e}")

    plot(model, out, X_L, np.vstack([X_B, X_B0]), generator)
    return out


def plot(model, out, interior, boundary, generator):
    """Solution figure, Gauss--Newton convergence and (optionally) the video.

    The plots show the last solved strategy (all converged strategies give the same field).
    """
    t = np.linspace(domain["t_min"], domain["t_max"], N_pred_t)
    x = np.linspace(domain["x_min"], domain["x_max"], N_pred_x)
    T, X = np.meshgrid(t, x, indexing="ij")
    U = flow_model.evaluate_in_chunks(model.velocity, np.column_stack([T.ravel(), X.ravel()]))
    U = U.reshape(T.shape)
    U_ref = reference(t, x, nu)

    name = lambda base: flow_plots.figure_name(base, generator)
    label = flow_plots.GENERATOR_LABEL[generator]
    eps = shape_parameters[generator]
    fig = flow_plots.plot_burgers_solution(t, x, U, U_ref, interior, boundary, nu)
    fig.suptitle(rf"Viscous Burgers equation, $\nu$ = {nu:g} ({label})")
    flow_plots.finish(fig, name("burgers_1d_solution"), save_figures)

    runs = {flow_plots.STRATEGY_LABEL[s]: (r["result"], r["errors"], dict(color=flow_plots.STRATEGY_COLOR[s]))
            for s, r in out.items()}
    fig = flow_plots.plot_gauss_newton(
        runs, rf"Viscous Burgers equation, $\nu$ = {nu:g}: Gauss--Newton convergence "
              rf"({label}, {n_space} x {n_time} grid, $\varepsilon_t$ = {eps['ep_time']:g}, "
              rf"$\varepsilon_x$ = {eps['ep_space']:g})")
    flow_plots.finish(fig, name("burgers_1d_convergence"), save_figures)

    if make_video:
        flow_plots.video_1d(
            t, x, [(U, "Prediction", dict(linewidth=2)),
                   (U_ref, "Reference (Cole--Hopf)", dict(linestyle="--", color="black"))],
            rf"Burgers equation solution ($\nu$ = {nu:g}, {label})", name("burgers_1d_solution"),
            error=np.abs(U - U_ref))


if __name__ == "__main__":
    run()
