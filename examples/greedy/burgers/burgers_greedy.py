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
import plot_style as ps
from flow_problems import BurgersSine

# ============================== settings =================================
nu = 0.02                        # viscosity (paper: 0.02)
family = "Gaussian"              # generator family: "Gaussian" or "Matern" (space and time;
                                 # Matern of order 3 in d = 1)
rules = ("fgreedy",)   # selection rules to run and compare (one or both)

# Kernel shape parameters (eps_u, eps_t) of phi_u(eps_u |x|), psi(eps_t |t|).
# Gaussian: chosen by the search with validation set below (f-greedy, M_max = 3200, 80 x 60
# candidates; before: (25, 6), the paper's sigma = (1/20, 1/3), which breaks down at M = 2973).
# Matern: chosen by the same search; it confirmed the values of
# examples/collocation/burgers/burgers_chen.py.
shape_parameters = {
    "Gaussian": (20.0, 9.0),
    "Matern":   (10.0, 8.0),
}
eps_u, eps_t = shape_parameters[family]

# Optional: choose (eps_u, eps_t) by the search of the thesis instead of the table above: the
# greedy with search_rule is run for every pair of search_grid, Cholesky breakdowns and failed
# recoveries are excluded, and the pair with the smallest final validation residual Res_V is used
# (src/shape_parameters.py): the residuals R_A of the final s_k at random points off the candidate
# grid (validation: n_interior in (0, 1] x (-1, 1), n_boundary on x = +-1, n_initial on t = 0;
# grids.random_space_time_cylinder). validation = None: smallest training residual Res on the
# candidate grid instead, which is NOT RELIABLE HERE: narrow kernels (eps_u ~ 1/h ~ 40) satisfy the
# equation at the candidates but not in between (overfitting to the grid). The search is stored in
# output/shape_search/ and reused (5-15 min per pair at M_max = 3200).
# Gaussian search (12/2026; f-greedy, M_max = 3200, 80 x 60 candidates). Err_u is the test error
# (not used by the search); "breakdown" = excluded:
#   (eps_u, eps_t)  termination  M     Res     Res_V    Err_u
#   (15,  6)        breakdown    1588  7.8e-1  6.3e-1   2.4e-2
#   (15,  9)        breakdown    2325  4.7e-1  7.8e-1   1.8e-2
#   (15, 12)        breakdown    2784  7.0e-1  7.9e-1   2.6e-2
#   (20,  6)        breakdown    2565  3.1e-1  6.5e-1   5.0e-3
#   (20,  9)        M_max        3198  3.4e-1  8.5e-1   8.6e-3   <- smallest Res_V (chosen)
#   (20, 12)        M_max        3199  1.4e+0  1.6e+0   6.1e-2
#   (25,  6)        breakdown    2973  1.3e-1  1.7e+0   3.4e-3
#   (25,  9)        M_max        3198  1.2e+0  2.1e+0   4.1e-2
#   (25, 12)        M_max        3199  3.6e+0  3.4e+0   1.6e-1
#   (30,  6)        M_max        3199  1.0e-1  3.0e+0   2.3e-2
#   (30,  9)        M_max        3200  1.9e+0  3.4e+0   8.3e-2
#   (30, 12)        M_max        3199  4.3e+0  5.7e+0   1.9e-1
#   (40,  6)        M_max        3199  8.2e-2  7.8e+0   8.1e-1   <- smallest Res (wrong solution)
#   (40,  9)        M_max        3200  1.0e-1  1.0e+1   8.6e-1
#   (40, 12)        M_max        3199  1.6e-1  1.2e+1   8.7e-1
# eps_t = 4 (search without validation): every eps_u <= 30 broke down; (40, 4) reached M_max with
# Res 1.7e-3 but Err_u 0.75.
# Matern search (12/2026; same settings, no breakdowns):
#   (eps_u, eps_t)  termination  M     Res     Res_V    Err_u
#   ( 5,  4)        M_max        3200  2.6e-4  1.1e+0   1.4e-1
#   ( 5,  8)        M_max        3200  8.7e-4  1.5e+0   8.1e-2
#   ( 5, 12)        M_max        3200  3.6e-3  5.9e+0   1.0e-1
#   (10,  4)        M_max        3199  1.0e-4  1.1e+0   1.5e-1
#   (10,  8)        M_max        3198  8.3e-4  6.3e-1   8.4e-2   <- smallest Res_V (chosen)
#   (10, 12)        M_max        3200  3.4e-3  6.9e-1   7.6e-2
#   (15,  4)        M_max        3199  8.6e-5  1.2e+0   1.7e-1   <- smallest Res
#   (15,  8)        M_max        3200  9.0e-4  6.8e-1   1.2e-1
#   (15, 12)        M_max        3199  5.1e-3  6.6e-1   1.1e-1
#   (20,  4)        M_max        3200  1.0e-4  1.4e+0   2.1e-1
#   (20,  8)        M_max        3199  1.1e-3  9.8e-1   2.2e-1
#   (20, 12)        M_max        3200  6.8e-3  9.3e-1   2.3e-1
# Matern (10, 8) has the smaller Res_V (6.3e-1, Gaussian (20, 9): 8.5e-1) but the larger Err_u
# (8.4e-2, Gaussian: 8.6e-3).
optimize_parameters = False
search_rule = "fgreedy"
validation = dict(n_interior=2000, n_boundary=200, n_initial=200, seed=1)
search_grid = {
    "Gaussian": dict(u=[15.0, 20.0, 25.0, 30.0, 40.0], t=[6.0, 9.0, 12.0]),
    "Matern":   dict(u=[5.0, 10.0, 15.0, 20.0], t=[4.0, 8.0, 12.0]),
}[family]

n_space = 80             # candidate points on [-1, 1] (x = +-1 included; h = 2/(n_space-1))
n_time = 60              # candidate time levels t_k = k / n_time, k = 1..n_time
                         # -> 78 x 60 momentum + 2 x 60 boundary + 80 initial candidates
M_max = 3200             # maximal number of scalar functionals (3 per momentum point, 1 otherwise).
                         # Chen et al. count points: M with M_Omega = 5/6 M interior points carrying
                         # u, u_x, u_xx (u_t eliminated), i.e. 3 M_Omega + (M - M_Omega) = 8/3 M
                         # functionals. Table 2: M = 600 / 1200 / 2400 / 4800
                         #   -> M_max = 1600 / 3200 / 6400 / 12800 (Figure 3: M = 2400 -> 6400).
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)
gn_options = dict(mode="armijo", tol=1e-8, max_iter=100)   # Gauss--Newton of every recovery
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
    if optimize_parameters:
        eps_u, eps_t = model.search_parameters(
            problem, nu, family, search_grid, n_space, n_time, M_max, rule=search_rule, eps_G=eps_G,
            pivot_tol=pivot_tol, gn_options=gn_options, nugget=nugget, validation=validation,
            cache_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "shape_search"))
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
    model.evaluate(runs, problem, nu, ps.setting(rf"Burgers, $\nu = {nu:g}$", family),
                   n_plot_x, n_plot_t, slice_times, save_as=save_as)
