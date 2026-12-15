"""
Experiment: greedy viscous Burgers equation of Chen, Hosseini, Owhadi & Stuart, "Solving and learning
nonlinear PDEs with Gaussian processes", Section 3.5.2 (f-greedy and geometric greedy).

    u_t + u u_x - nu u_xx = 0   in (-1, 1) x (0, 1],   nu = 0.02,
    u(t, -1) = u(t, 1) = 0,  u(0, x) = -sin(pi x),

Reference solution: Cole--Hopf (examples/common/burgers_reference.py, flow_problems.BurgersSine).
Same problem and the same shape parameters as examples/collocation/burgers/burgers_chen.py: Gaussian
sigma = (1/20, 1/3) of the paper, i.e. eps_u = 20, eps_t = 3.

Space--time kernel psi(t - t') phi_u(x - x') (no pressure), cycle (Lt, B, Lt, B0).
Every recovery is Gauss--Newton from z~^(0) = Lambda~_k(s_{k-1}).

Run with:  python burgers_greedy.py
Nothing is written unless save_figures is set; the shared driver is model.py.
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os

import model
from flow_problems import BurgersSine

# ============================== settings =================================
nu = 0.02                        # viscosity (paper: 0.02)
family = "Gaussian"              # generator family: "Gaussian" or "Matern" (space and time;
                                 # Matern of order 3 in d = 1)
rules = ("fgreedy",)   # selection rules to run and compare (one or both)

# Kernel shape parameters (eps_u, eps_t) of phi_u(eps_u |x|), psi(eps_t |t|).
# NOT TUNED YET for the greedy: Gaussian = the paper's sigma = (1/20, 1/3); Matern = the values of
# examples/collocation/burgers/burgers_chen.py. Replace them by a scan for the chosen M_max and candidate
# grid, as for the Stokes experiment.
shape_parameters = {
    "Gaussian": (25.0, 6.0),
    "Matern":   (10.0, 8.0),
}
eps_u, eps_t = shape_parameters[family]

n_space = 80             # candidate points on [-1, 1] (x = +-1 included; h = 2/(n_space-1))
n_time = 60              # candidate time levels t_k = k / n_time, k = 1..n_time
                         # -> 78 x 60 momentum + 2 x 60 boundary + 80 initial candidates
M_max = 3000             # maximal number of scalar functionals (3 per momentum point, 1 otherwise).
                         # Chen et al. count points: M with M_Omega = 5/6 M interior points carrying
                         # u, u_x, u_xx (u_t eliminated), i.e. 3 M_Omega + (M - M_Omega) = 8/3 M
                         # functionals. Table 2: M = 600 / 1200 / 2400 / 4800
                         #   -> M_max = 1600 / 3200 / 6400 / 12800 (Figure 3: M = 2400 -> 6400).
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)
gn_options = dict(mode="armijo", tol=1e-8, max_iter=50)   # Gauss--Newton of every recovery
nugget = 0.0             # absolute nugget: K_Lambda + nugget I (paper: eta = 1e-10)
# Without nuggets (Gaussian, M_max = 1500): f-greedy reaches M_max (Err_u ~ 3e-3); the geometric
# greedy breaks down at M ~ 260 (boundary values at neighbouring times, eps_t = 3). With
# nugget = 1e-10 and the former separate nugget 1e-10 * diag of A K_Lambda A^T it reached M_max,
# but with Err_u ~ 0.15 (not rerun with the single nugget).

n_test = 60              # test mesh n_test points on [-1, 1] (incl. x = +-1) ...
n_test_t = 60            # ... at n_test_t equidistant times (incl. 0 and T); 60 x 60 = test grid
                         # of Chen et al. (their L2 / Linf = absolute RMS / max error, see model.py)
monitor_every = 10       # test errors and residuals every ... steps (1 = every step, slower)
n_plot_x, n_plot_t = 401, 101     # plot grid for the solution fields
slice_times = (0.2, 0.5, 0.8)     # time slices of the paper's Figure 3 (d)-(f)
verbose = False          # print the errors every monitor_every steps

# Optional: save the figures to output/experiments/<name>_*.{pdf,png} instead of showing them.
save_figures = False
# =========================================================================

problem = BurgersSine()


if __name__ == "__main__":
    title = f"Burgers, nu = {nu:g}: {family}, eps_u = {eps_u:g}, eps_t = {eps_t:g}"
    print(f"{title}\ncandidate grid {n_space} x {n_time}, M_max = {M_max}, test mesh {n_test} x {n_test_t}")

    runs = {rule: model.solve(problem, nu, rule, family, eps_u, eps_t, n_space, n_time, M_max,
                              eps_G=eps_G, pivot_tol=pivot_tol, gn_options=gn_options, nugget=nugget,
                              n_test=n_test, n_test_t=n_test_t,
                              monitor_every=monitor_every, verbose=verbose)
            for rule in rules}

    save_as = None
    if save_figures:
        name = f"{family}_nu{nu:g}_eu{eps_u:g}_et{eps_t:g}_M{M_max}"
        save_as = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "experiments", name)
    model.evaluate(runs, problem, nu, rf"Burgers, $\nu = {nu:g}$: " + model.run_label(family, eps_u, eps_t),
                   n_plot_x, n_plot_t, slice_times, save_as=save_as)
