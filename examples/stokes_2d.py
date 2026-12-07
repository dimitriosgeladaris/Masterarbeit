"""
Experiment: 2D stationary Stokes flow.

    -nu (u_xx + u_yy) + grad p = 0,   div u = 0,   (x,y) in [0,1]^2,   nu = 1,
    u = exact velocity on the boundary.

Reference solution: the polynomial solution
    u(x,y) = (20 x y^3, 5 x^4 - 5 y^4),
    p(x,y) = 60 x^2 y - 20 y^3 + const.

The minimum-norm interpolant s_M = (s_{u,M}, s_{p,M}) is computed for the
velocity kernels
    "diagonal": W = varphi_u I_2, incompressibility collocated at X_D = X_L,
    "divfree" : W = Phi_div (projected divergence-free kernel), N_D = 0,
each with the radial generators of the thesis (varphi_u and varphi_p of the same family):
    "Gaussian": phi(r) = exp(-(ep r)^2),
    "Matern"  : Matern function of minimal order tau = (d+5)/2 = 7/2,
                phi(r) = exp(-ep r) ((ep r)^2 + 3 ep r + 3) / 15.
X_L are the interior and X_B the boundary points of an n x n grid. Errors are
measured on an independent N_eval x N_eval grid; the pressure is unique only
up to a constant, so its error uses s^0_{p,M} and p^0 (spatial mean removed).

The solution is stationary, so this example has no video.

Run with:  python stokes_2d.py
"""

from time import time

import numpy as np

import flow_model
import flow_plots
from flow_model import grids, StokesCollocation

# ============================== settings =================================
velocity_kernel = "both"   # "diagonal" (W = varphi_u I_2), "divfree" (W = Phi_div) or "both"
generators = ["Gaussian", "Matern"]   # radial generators of varphi_u and varphi_p (one run each)

# Shape parameters of varphi_u and varphi_p for each generator.
shape_parameters = {"Gaussian": dict(ep_space=3.0, ep_pressure=3.0),
                    "Matern": dict(ep_space=0.5, ep_pressure=2.0)}

n = 11                   # grid points per axis (interior points X_L: (n-2)^2)
N_eval = 40              # evaluation-grid resolution for the errors
N_pred = 101             # prediction-grid resolution for the plots

save_figures = True      # save the figures to examples/figures
# =========================================================================

nu = 1.0 # viscosity
domain = dict(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)


def u_exact(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([20 * x * y ** 3, 5 * x ** 4 - 5 * y ** 4])


def p_exact(X):
    x, y = X[:, 0], X[:, 1]
    return 60 * x ** 2 * y - 20 * y ** 3


def f_func(X):
    return np.zeros((len(X), 2))


def collocation_points():
    """Interior points X_L and boundary points X_B of the n x n grid."""
    lows = [domain["x_min"], domain["y_min"]]
    highs = [domain["x_max"], domain["y_max"]]
    return grids.box_interior_grid(lows, highs, n), grids.box_boundary_grid(lows, highs, n)


def solve(kernel_name, generator, X_L, X_B):
    """Fit s_M for one velocity kernel and generator."""
    kernel = flow_model.build_kernel(kernel_name, 2, nu=nu, generator=generator, **shape_parameters[generator])
    # Divergence functionals vanish for Phi_div, so they are only used for the diagonal kernel.
    X_D = X_L if kernel_name == "diagonal" else None
    start = time()
    model = StokesCollocation(kernel, f_func, u_exact, X_L, X_B, divergence_points=X_D).fit()
    print(f"\nVelocity kernel '{kernel_name}', generator {generator}: {len(model.b)} functionals, "
          f"solve took {time() - start:.2f} seconds "
          f"(condition estimate of the scaled Gram matrix ~ {model.solver.cond_estimate:.2e}).")
    return model


def evaluate(model):
    """Errors of s_M on the evaluation grid (independent of the collocation points)."""
    X = grids.box_closure_grid([domain["x_min"], domain["y_min"]],
                               [domain["x_max"], domain["y_max"]], N_eval)
    U_ref = u_exact(X)
    U = model.velocity(X)
    div = model.divergence(X)
    errors = dict(velocity=flow_model.relative_error(U, U_ref),
                  velocity_max=np.abs(U - U_ref).max(),
                  pressure=flow_model.pressure_error(model.pressure(X), p_exact(X)),
                  divergence_max=np.abs(div).max())
    print(f"Relative L2 error of s_u,M vs. exact solution:  {errors['velocity']:.6e} "
          f"(max error {errors['velocity_max']:.3e})")
    print(f"Relative L2 error of s^0_p,M vs. exact solution: {errors['pressure']:.6e}")
    print(f"Divergence of s_u,M on the evaluation grid: max {errors['divergence_max']:.3e}")
    flow_model.print_residuals(model.collocation_residuals())
    return errors


def plot(models, X_L, X_B, generator):
    """Predicted solution (divergence-free kernel if available) and error maps of all kernels."""
    x = np.linspace(domain["x_min"], domain["x_max"], N_pred)
    y = np.linspace(domain["y_min"], domain["y_max"], N_pred)
    X, Y = np.meshgrid(x, y)                          # arrays [iy, ix]
    points = np.column_stack([X.ravel(), Y.ravel()])
    shape = X.shape

    rows = []
    for kernel_name, model in models.items():
        U = flow_model.evaluate_in_chunks(model.velocity, points)
        P = flow_model.evaluate_in_chunks(model.pressure, points)
        div = flow_model.evaluate_in_chunks(model.divergence, points)
        dp = P - p_exact(points)
        rows.append((kernel_name, [np.linalg.norm(U - u_exact(points), axis=1).reshape(shape),
                                   np.abs(dp - dp.mean()).reshape(shape),
                                   np.abs(div).reshape(shape)]))
        if kernel_name == "divfree" or len(models) == 1:
            shown = (kernel_name, U.reshape(*shape, 2), P.reshape(shape))

    kernel_name, U, P = shown
    fig = flow_plots.plot_stokes_solution(x, y, U, P, X_L, X_B, kernel_name, generator)
    flow_plots.finish(fig, flow_plots.figure_name("stokes_2d_solution", generator), save_figures)

    eps = shape_parameters[generator]
    fig = flow_plots.plot_error_maps(
        x, y, rows,
        [r"$|s_{u,M} - u|$", r"$|s^0_{p,M} - p^0|$", r"$|\nabla\cdot s_{u,M}|$"],
        rf"Stokes flow: absolute errors ({flow_plots.GENERATOR_LABEL[generator]}, n = {n}, "
        rf"$\varepsilon_u$ = {eps['ep_space']:g}, $\varepsilon_p$ = {eps['ep_pressure']:g})",
        points=(X_L, X_B))
    flow_plots.finish(fig, flow_plots.figure_name("stokes_2d_errors", generator), save_figures)


def run():
    """Returns errors[generator][velocity kernel]."""
    X_L, X_B = collocation_points()
    flow_model.print_points(interior=len(X_L), boundary=len(X_B))
    kernel_names = ["diagonal", "divfree"] if velocity_kernel == "both" else [velocity_kernel]
    errors = {}
    for generator in generators:
        models, errors[generator] = {}, {}
        for kernel_name in kernel_names:
            models[kernel_name] = solve(kernel_name, generator, X_L, X_B)
            errors[generator][kernel_name] = evaluate(models[kernel_name])
        plot(models, X_L, X_B, generator)
    return errors


if __name__ == "__main__":
    run()
