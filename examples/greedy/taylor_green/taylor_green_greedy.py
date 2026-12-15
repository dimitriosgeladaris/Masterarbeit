"""
Experiment: greedy Navier--Stokes, decaying Taylor--Green vortex (one velocity kernel, f-greedy and
geometric greedy).

    u_t - nu Delta u + (u . grad) u + grad p = 0,   div u = 0   in (0,1)^2 x (0,1],
    u = u* on the lateral boundary,  u(0, .) = u*(0, .),

Reference solution (examples/common/flow_problems.TaylorGreen), k = n_cells pi, E(t) = exp(-2 nu k^2 t):
    u*(t,x) = E(t) (sin(k x1) cos(k x2), -cos(k x1) sin(k x2)),
    p*(t,x) = E(t)^2 (cos(2 k x1) + cos(2 k x2)) / 4,
nu = 0.025, n_cells = 2 (as in examples/collocation/taylor_green/taylor_green_collocation.py).

Velocity kernels W (space--time kernel psi diag(W, phi_p)):
    DIAG  W = phi I_2           div u = 0 collocated explicitly, cycle (Lt, D, B, Lt, D, B0)
    DIV   W = Phi_div[phi]      divergence-free,                 cycle (Lt, B, Lt, B0)
Every recovery is Gauss--Newton from z~^(0) = Lambda~_k(s_{k-1}).

Run with:  python taylor_green_greedy.py
Nothing is written unless save_figures is set; the shared driver is model.py.
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os

import model
from flow_problems import TaylorGreen

# ============================== settings =================================
kernel = "DIV"                  # velocity kernel: "DIAG" or "DIV"
family = "Gaussian"              # generator family: "Gaussian" or "Matern" (velocity, pressure, time;
                                 # Matern of order 7/2 in space, 3 in time)
rules = ("fgreedy", "geometric")   # selection rules to run and compare (one or both)

# Kernel shape parameters (eps_u, eps_p, eps_t) of phi_u(eps_u r), phi_p(eps_p r), psi(eps_t |t|).
# NOT TUNED YET: starting values from the full-collocation script
# (examples/collocation/taylor_green/taylor_green_collocation.py: Gaussian eps_space = 5, eps_pressure = 5,
# eps_time = 3; Matern 3, 6, 6), the same for all velocity kernels. Replace them by a scan for the
# chosen M_max and candidate grid, as for the Stokes experiment.
shape_parameters = {
    ("Gaussian", "DIAG"): (3.6, 3.4, 1.8),
    ("Gaussian", "DIV"):  (3.8, 3.2, 1.8),
    ("Matern",   "DIAG"): (3.0, 6.0, 6.0),
    ("Matern",   "DIV"):  (1.0, 1.8, 1.5),
}
eps_u, eps_p, eps_t = shape_parameters[family, kernel]

n_space = 17             # candidate grid n_space x n_space on [0,1]^2 (h = 1/(n_space-1))
n_time = 16              # candidate time levels t_k = k / n_time, k = 1..n_time
M_max = 2000             # maximal number of scalar functionals
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)
gn_options = dict(mode="armijo", tol=1e-8, max_iter=100)   # Gauss--Newton of every recovery

n_test = 18              # test mesh n_test x n_test (incl. boundary) ...
n_test_t = 16            # ... at n_test_t equidistant times (incl. 0 and T)
monitor_every = 25       # test errors and residuals every ... steps (1 = every step, slower)
n_plot = 81              # plot grid for the solution fields
t_map = 0.5              # time of the field figures
verbose = False          # print the errors every monitor_every steps

# Optional: save the figures to output/experiments/<name>_*.{pdf,png} instead of showing them.
save_figures = False
# =========================================================================

problem = TaylorGreen(nu=0.025, n_cells=2)


if __name__ == "__main__":
    title = f"{kernel}: {family}, eps_u = {eps_u:g}, eps_p = {eps_p:g}, eps_t = {eps_t:g}"
    print(f"{title}\ncandidate grid {n_space}^2 x {n_time}, M_max = {M_max}, "
          f"test mesh {n_test}^2 x {n_test_t}")

    runs = {rule: model.solve(problem, rule, kernel, family, eps_u, eps_p, eps_t,
                              n_space, n_time, M_max, eps_G=eps_G, pivot_tol=pivot_tol,
                              gn_options=gn_options, n_test=n_test, n_test_t=n_test_t,
                              monitor_every=monitor_every, verbose=verbose)
            for rule in rules}

    save_as = None
    if save_figures:
        name = f"{kernel}_{family}_eu{eps_u:g}_ep{eps_p:g}_et{eps_t:g}_M{M_max}"
        save_as = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "experiments", name)
    model.evaluate(runs, problem, model.run_label(family, kernel, eps_u, eps_p, eps_t), n_plot, t_map,
                   save_as=save_as)
