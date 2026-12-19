"""
Experiment: full collocation of the 2D Navier--Stokes equations, decaying Taylor--Green vortex
(nonlinear optimal recovery, Gauss--Newton; one velocity kernel; the problem of
examples/greedy/taylor_green).

    u_t - nu Delta u + (u . grad) u + grad p = 0,   div u = 0   in (0,1)^2 x (0,1],
    u = u* on the lateral boundary,  u(0, .) = u*(0, .),

Reference solution (examples/common/flow_problems.TaylorGreen), k = n_cells pi, E(t) = exp(-2 nu k^2 t):
    u*(t,x) = E(t) (sin(k x1) cos(k x2), -cos(k x1) sin(k x2)),
    p*(t,x) = E(t)^2 (cos(2 k x1) + cos(2 k x2)) / 4,      nu = 0.025, n_cells = 2.

Velocity kernels W (space--time kernel psi diag(W, phi_p), as in the greedy experiment):
    DIAG  W = phi I_2           div u = 0 collocated at X_D = X_{L^t}
    DIV   W = Phi_div[phi]      divergence-free
Points: the space--time grid of the greedy candidates (n_space^2 spatial grid x n_time levels in
(0, 1]; closure grid at t = 0). Gauss--Newton from z~^(0) = 0. Test mesh and error measures
(Err_u, Err_p, Err_div) as in the greedy experiment.
Figures: loss function Phi(z~^(k)) over the Gauss--Newton steps (as in Chen et al. 2021, Figure
3(b)), Gauss--Newton convergence, errors over time, fields at t_map.

Run with:  python taylor_green_collocation.py
Nothing is written unless save_figures is set; the shared driver is
examples/common/collocation_model.py (figures: collocation_plots.py).
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os

import numpy as np

import collocation_model as cm
import collocation_plots as cp
import plot_style as ps
from flow_problems import TaylorGreen

# ============================== settings =================================
kernel = "DIV"                   # velocity kernel: "DIAG" or "DIV"
family = "Gaussian"              # generator family: "Gaussian" or "Matern" (velocity, pressure, time;
                                 # Matern of order 7/2 in space, 3 in time)

# Kernel shape parameters (eps_u, eps_p, eps_t) of phi_u(eps_u r), phi_p(eps_p r), psi(eps_t |t|):
# the values of the former full-collocation study on the 9^2 x 8 grid (Gaussian 5, 5, 3; Matern
# 3, 6, 6); Gaussian DIV needs eps_u = 6 (with 5 its Gram matrix is numerically singular; scan
# over (5..7, 5..6, 3..4): (6, 5, 3) has the smallest Err_u, 2.0e-2). The (not yet tuned) values of
# the greedy experiment (taylor_green_greedy.py) are wider: with them the Gaussian Gram matrices
# of the full grid are numerically singular.
shape_parameters = {
    ("Gaussian", "DIAG"): (5.0, 5.0, 3.0),
    ("Gaussian", "DIV"):  (6.0, 5.0, 3.0),
    ("Matern",   "DIAG"): (3.0, 6.0, 6.0),
    ("Matern",   "DIV"):  (3.0, 6.0, 6.0),
}
eps_u, eps_p, eps_t = shape_parameters[family, kernel]

n_space = 9              # spatial grid n_space x n_space on [0,1]^2 (h = 1/(n_space-1))
n_time = 8               # time levels t_k = k / n_time, k = 1..n_time
nugget = 0.0             # absolute nugget: K_Lambda + nugget I (zero = the thesis)
strategy = "armijo"        # Gauss--Newton: "full" (alpha = 1) or "armijo" (backtracking on Phi)
tol = 1e-8               # stop when ||Delta_k|| <= tol (1 + ||z~^(k)||)
max_iter = 100           # maximal number of Gauss--Newton iterations

n_test = 18              # test mesh n_test x n_test (incl. boundary) ...
n_test_t = 16            # ... at n_test_t equidistant times (incl. 0 and T), as in the greedy experiment
n_curve_t = 41           # times of the error curves
t_map = 0.5              # time of the field figure
n_plot = 81              # plot grid of the solution fields

# Optional: save the figures to output/<name>_*.{pdf,png} instead of showing them.
save_figures = False
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
# =========================================================================

problem = TaylorGreen(nu=0.025, n_cells=2)


def run():
    """Full collocation with the selected kernel and strategy; returns the CollocationRun."""
    XL, XB, XB0 = problem.collocation_points(n_space, n_time)
    print(f"Taylor--Green, nu = {problem.nu:g}, {kernel}: {family}, eps_u = {eps_u:g}, eps_p = {eps_p:g}, "
          f"eps_t = {eps_t:g}\ngrid {n_space}^2 x {n_time}: {len(XL)} momentum, {len(XB)} boundary, "
          f"{len(XB0)} initial points, test mesh {n_test}^2 x {n_test_t}")
    errors = cm.CollocationErrors(problem.test_set(n_test, n_test_t), problem.u_exact, problem.p_exact,
                                  divergence=True)
    K = cm.build_kernel(2, family, eps_u, problem.nu, kernel, eps_p=eps_p, eps_t=eps_t)
    result = cm.solve_navier_stokes(K, problem.f_func, problem.u_exact, problem.u_exact, XL, XB, XB0, errors,
                                    XD=XL if kernel == "DIAG" else None, strategies=(strategy,), tol=tol,
                                    max_iter=max_iter, nugget=nugget,
                                    label=f"{kernel}, ")[strategy]
    cm.print_iterations(result, "err_u")
    cm.print_runs({result.label: result}, columns=cm.ERROR_COLUMNS[:3])

    figs = {}
    if result.ok:
        ps.apply()
        label = (cm.kernel_label(family, kernel, 2, dict(u=eps_u, p=eps_p, t=eps_t))
                 + f", {cm.STRATEGY_LABEL[strategy]}")
        title = rf"Taylor--Green, $\nu = {problem.nu:g}$, ${n_space}^2 \times {n_time}$ grid: {label}"
        runs = {label: result}
        figs["loss"] = cp.plot_loss_history(runs, title)
        figs["gauss_newton"] = cp.plot_gauss_newton(runs, title)
        figs["time"] = cp.plot_errors_over_time(runs, problem, title, np.linspace(0.0, 1.0, n_curve_t))
        figs["fields"] = cp.plot_fields_2d(result, problem, f"Taylor--Green, {label}", n_plot, t=t_map)
    save_as = (os.path.join(output_dir, f"{kernel}_{family}_eu{eps_u:g}_ep{eps_p:g}_et{eps_t:g}_"
                                        f"grid{n_space}x{n_time}_{strategy}") if save_figures else None)
    cp.finish(figs, save_as)
    return result


if __name__ == "__main__":
    run()
