"""
Experiment: greedy Navier--Stokes, regularized lid-driven cavity (one velocity kernel, f-greedy
and/or geometric greedy).

    u_t - nu Delta u + (u . grad) u + grad p = 0,   div u = 0   in (0,1]x(0,1)^2,
    u = (16 x1^2 (1 - x1)^2 r(t), 0) on the lid x2 = 1,  u = 0 on the other sides,  u(0, .) = 0,
    r(t) = 1 - exp(-(t / ramp_time)^2)   (smooth start of the lid, so the data match at t = 0).

The problem (nu, ramp_time, T) is set below. Reference: finite element solution
fem/output/cavity[_ramp<ramp_time>]_Re<Re>_T<T>.npz (fem/cavity.py), used only to measure the errors and
picked by nu, ramp_time and T. Without such a file the experiment runs the same, but the errors are NaN.
Err_p uses the test times t > 0 (no pressure at t = 0, see cavity_model.py).

Velocity kernels W (space--time kernel psi diag(W, phi_p)), as in the Taylor--Green experiment:
    DIAG  W = phi I_2           div u = 0 collocated explicitly, cycle (Lt, D, B, Lt, D, B0)
    DIV   W = Phi_div[phi]      divergence-free,                 cycle (Lt, B, Lt, B0)
Every recovery is Gauss--Newton from z~^(0) = Lambda~_k(s_{k-1}).

Run with:  python cavity_greedy.py
Nothing is written unless save_figures or save_video is set; the driver is cavity_model.py.
"""

import _paths  # noqa: F401  (examples/common, src and the Taylor--Green driver on sys.path)

import os

import cavity_model as cm
import matplotlib.pyplot as plt
import model as driver
import plot_style as ps

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))

# ============================== settings =================================
nu = 0.1                # viscosity (Re = 1 / nu)
ramp_time = 0.3          # smooth start of the lid: r(0.1) = 0.63, r(0.2) = 0.98; 0: impulsive start
T = 1.0                  # final time
reference_dir = os.path.join(_ROOT, "fem", "output")     # FEM references (errors only)

kernel = "DIV"                  # velocity kernel: "DIAG" or "DIV"
family = "Gaussian"               # generator family: "Gaussian" or "Matern" (velocity, pressure, time)
rules = ("fgreedy",)            # selection rules: "fgreedy", "geometric" (one or both)

# Kernel shape parameters (eps_u, eps_p, eps_t) of phi_u(eps_u r), phi_p(eps_p r), psi(eps_t |t|).
# Not tuned (Re = 100): the best of two hand-picked triples per family at M = 500 (DIV, f-greedy), by the residual Res.
eps = {"Gaussian": dict(fgreedy=(3.5, 2.5, 2.0), geometric=(6.0, 4.0, 4.0)),
       "Matern":   dict(fgreedy=(2, 2.0, 2.5), geometric=(3.0, 3.0, 6.0))}[family]

# f-greedy: chosen by cavity_search.py (Re = 10, ramp_time = 0.3, DIV, M_max = 4500), smallest wall-weighted momentum
# residual at the validation points, breakdowns excluded; geometric: not tuned.
eps = {"Gaussian": dict(fgreedy=(6.5, 4.0, 3.0), geometric=(6.0, 4.0, 4.0)),
       "Matern":   dict(fgreedy=(4.0, 3.5, 6.0), geometric=(3.0, 3.0, 6.0))}[family]

# Optional: choose them by the search of the thesis instead (smallest final validation residual Res_V,
# breakdowns excluded; no reference solution needed). Stored in output/shape_search/ and reused.
optimize_parameters = False
validation = dict(n_interior=4000, n_boundary=800, n_initial=400, seed=1)
search_grid = dict(u=[3.5, 5.0, 7.0], p=[2.0, 3.5, 5.0], t=[1.5, 3.0, 5.0])

n_space = 20             # candidate grid n_space x n_space on [0,1]^2 (h = 1/(n_space-1))
n_time = 20              # candidate time levels t_k = k T / n_time, k = 1..n_time
M_max = 4500             # maximal number of scalar functionals
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)
gn_options = dict(mode="armijo", tol=1e-8, max_iter=100)   # Gauss--Newton of every recovery

n_test = 18              # test mesh n_test x n_test (incl. boundary) ...
n_test_t = 21            # ... at n_test_t equidistant times (incl. 0 and T; must be exported times)
monitor_every = 1       # test errors and residuals every ... steps
n_plot = 81              # plot grid for the solution fields
t_map = 0.5              # time of the field figures (an exported time)

save_figures = True      # output/experiments/<name>_*.{pdf,png} instead of showing the figures
save_video = True        # output/experiments/<name>_<rule>.mp4: greedy next to the reference
# =========================================================================


if __name__ == "__main__":
    problem = cm.RegularizedCavity(nu, ramp_time, T, reference_dir)
    if optimize_parameters:
        for rule in rules:
            eps[rule] = cm.search_parameters(problem, kernel, family, search_grid, n_space, n_time, M_max, rule,
                                             eps_G, pivot_tol, gn_options, validation,
                                             os.path.join(_HERE, "output", "shape_search"))
    print(f"Regularized cavity, Re = {1 / problem.nu:g}, ramp time {problem.ramp_time:g}, T = {T:g}, "
          f"candidate grid {n_space}^2 x {n_time}, M_max = {M_max}")
    print(f"reference: {problem.reference}" if problem.has_reference else
          f"No reference {problem.reference}: errors are NaN. Write it with fem/cavity.py (same nu, ramp_time, T).")
    for rule in rules:
        print(f"  {driver.RULE_LABEL[rule]}: eps_u, eps_p, eps_t = " + ", ".join(f"{e:g}" for e in eps[rule]))

    runs = {rule: cm.solve(problem, rule, kernel, family, eps[rule], n_space, n_time, M_max, eps_G=eps_G,
                           pivot_tol=pivot_tol, gn_options=gn_options, n_test=n_test, n_test_t=n_test_t,
                           monitor_every=monitor_every)
            for rule in rules}

    name = (f"{problem.prefix}{kernel}_{family}_Re{1 / problem.nu:g}_T{T:g}_"
            + "_".join(f"{r}_eu{eps[r][0]:g}_ep{eps[r][1]:g}_et{eps[r][2]:g}" for r in rules) + f"_M{M_max}")
    save_as = os.path.join(_HERE, "output", "experiments", name)
    title = ps.setting(f"Cavity, Re = {1 / problem.nu:g}", family, kernel)
    if save_video:
        for rule, result in runs.items():
            print("saved:", cm.write_video(f"{save_as}_{rule}", result, problem, title))
    ps.apply()
    driver.evaluate(runs, problem, title, n_plot, t_map, save_as=save_as if save_figures else None)
    plt.close("all")
