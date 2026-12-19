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

# Kernel shape parameters (eps_u, eps_p, eps_t) of phi_u(eps_u r), phi_p(eps_p r), psi(eps_t |t|), per
# selection rule, for M_max = 2000 and the 17^2 x 16 candidate grid (other settings need a new search).
# Chosen by the search of the thesis (src/shape_parameters.py) with validation (below): smallest final
# validation residual Res_V of that rule's greedy, Cholesky breakdowns and failed recoveries excluded;
# coarse grids, then the finer grids search_grid around the minimizers (stored in output/shape_search/,
# suffix _val). Final Res, Res_V and test errors (single-threaded BLAS); in brackets the triple chosen
# before by the training residual Res of the f-greedy (the former table) and its values.
#
# f-greedy (fine grids around the former triples, Matern extended until the minimizer was interior):
#                  (eps_u, eps_p, eps_t)  Res     Res_V   Err_u   Err_p     [former: triple, Res_V, Err_u, Err_p]
#   Gaussian DIAG  (2.25, 2.75, 1.5)      7.9e-2  2.3e-1  5.4e-3  4.0e-2    [unchanged]
#   Gaussian DIV   (3.5, 2.75, 1.5)       8.9e-2  2.6e-1  4.5e-3  4.3e-2    [(3.5, 3, 1.75)  2.6e-1  4.6e-3  4.0e-2]
#   Matern   DIAG  (1, 2, 3)              5.4e-1  1.2e+0  3.2e-2  2.6e-1    [(3, 6, 6)       1.4e+0  2.4e-2  1.3e-1]
#   Matern   DIV   (1, 1.5, 3)            2.4e-1  9.6e-1  1.4e-2  1.9e-1    [(2, 2, 6)       1.1e+0  1.0e-2  1.4e-1]
#
# geometric greedy (coarse grids Gaussian DIAG eps_u 2.25..5, eps_p 2..6, eps_t 1..2.5; Gaussian DIV
# eps_u 3.5..6, eps_p 2..6, eps_t 1..2.5; Matern DIAG eps_u 0.25..3, eps_p 0.5..6, eps_t 1.5..12;
# Matern DIV eps_u 0.25..3, eps_p 1..12, eps_t 1.5..12; then search_grid). In brackets the geometric
# greedy at the f-greedy triple above, and at the former triple where different:
#                  (eps_u, eps_p, eps_t)  Res     Res_V   Err_u   Err_p     [at f-greedy triple: Res_V, Err_u, Err_p]
#   Gaussian DIAG  (3, 2.5, 1.375)        2.2e-1  4.2e-1  1.6e-2  1.2e-1    [breakdown M = 1858: 6.2e-1  6.3e-3  6.2e-2]
#   Gaussian DIV   (4.625, 3.5, 1.75)     3.7e-1  7.6e-1  1.4e-2  9.2e-2    [breakdown M = 1672: 1.3e+0  1.3e-2  1.0e-1;
#                                                                            former: breakdown M = 1672, 1.4e+0  1.3e-2  1.1e-1]
#   Matern   DIAG  (0.75, 1.5, 3)         1.1e+0  1.6e+0  6.8e-2  2.9e-1    [1.7e+0  6.7e-2  2.8e-1; former 1.9e+0  3.3e-2  1.8e-1]
#   Matern   DIV   (0.5, 10, 3)           1.7e+0  1.5e+0  4.8e-2  2.9e-1    [1.8e+0  1.9e-2  2.2e-1; former 2.0e+0  1.6e-2  2.4e-1]
#
# Res_V does not track the test errors here: apart from Gaussian f-greedy (unchanged / tie) the triples
# chosen by Res_V have larger test errors than the former ones, for Matern by a factor up to 3. The
# Matern Res_V is O(1) and flat (many triples within 5 %); the Gaussian geometric greedy breaks down at
# the f-greedy triples (excluded), although up to the breakdown DIAG has the smaller errors. The Gaussian
# triples lie at the breakdown boundary: f-greedy DIAG breaks down for eps_u = 2 and most eps_t = 1.25,
# DIV for eps_u = 3.25 and every eps_t = 1.25; geometric DIAG for eps_u = 2.25 with eps_t <= 1.75, DIV
# for eps_u = 3.5 and for eps_u = 4.25 with eps_t <= 1.75.
shape_parameters = {
    ("Gaussian", "DIAG"): dict(fgreedy=(2.25, 2.75, 1.5), geometric=(3.0, 2.5, 1.375)),
    ("Gaussian", "DIV"):  dict(fgreedy=(3.5, 2.75, 1.5),  geometric=(4.625, 3.5, 1.75)),
    ("Matern",   "DIAG"): dict(fgreedy=(1.0, 2.0, 3.0),   geometric=(0.75, 1.5, 3.0)),
    ("Matern",   "DIV"):  dict(fgreedy=(1.0, 1.5, 3.0),   geometric=(0.5, 10.0, 3.0)),
}
eps = dict(shape_parameters[family, kernel])   # rule -> (eps_u, eps_p, eps_t)

# Optional: choose (eps_u, eps_p, eps_t) per rule by the search instead of the table above: the greedy
# with that rule is run for every triple of search_grid[rule] and the triple with the smallest final
# validation residual Res_V is used, the residuals R_A of the final s_k at random points off the
# candidate grid (n_interior in (0, 1] x (0,1)^2, n_boundary on the lateral boundary, n_initial on
# t = 0; grids.random_space_time_cylinder), Cholesky breakdowns and failed recoveries excluded
# (src/shape_parameters.py). The searches are stored in output/shape_search/ (suffix _val) and reused;
# the stored searches give the table above. Every triple is a full greedy run with Gauss--Newton
# recoveries (1.5-3 min). validation = None chooses by the training residual Res instead (a new
# search for these grids; the former Res searches are stored without _val, for other grids).
optimize_parameters = False
validation = dict(n_interior=4000, n_boundary=800, n_initial=400, seed=1)
search_grid = {
    ("Gaussian", "DIAG"): dict(
        fgreedy=dict(u=[2.0, 2.125, 2.25, 2.5, 2.75], p=[2.5, 2.75, 3.0], t=[1.25, 1.5, 1.75]),
        geometric=dict(u=[2.625, 3.0, 3.5], p=[2.0, 2.5, 3.0, 3.5], t=[1.0, 1.375, 1.75, 2.125])),
    ("Gaussian", "DIV"): dict(
        fgreedy=dict(u=[3.25, 3.5, 3.75], p=[2.25, 2.5, 2.75, 3.0, 3.25], t=[1.25, 1.5, 1.75, 2.0]),
        geometric=dict(u=[4.25, 4.625, 5.0, 5.5], p=[2.5, 3.0, 3.5, 4.0], t=[1.375, 1.75, 2.125])),
    ("Matern", "DIAG"): dict(
        fgreedy=dict(u=[0.5, 0.75, 1.0, 1.5], p=[1.0, 1.5, 2.0, 3.0], t=[2.0, 3.0, 4.5]),
        geometric=dict(u=[0.375, 0.5, 0.75, 1.0], p=[0.75, 1.0, 1.5, 2.0], t=[2.25, 3.0, 4.5])),
    ("Matern", "DIV"): dict(
        fgreedy=dict(u=[0.5, 1.0, 1.5, 2.0, 2.5], p=[1.0, 1.5, 2.0, 3.0], t=[2.0, 3.0, 4.5, 6.0, 9.0]),
        geometric=dict(u=[0.375, 0.5, 0.75], p=[6.0, 8.0, 10.0, 12.0], t=[2.25, 3.0, 4.5])),
}[family, kernel]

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
save_figures = True
# =========================================================================

problem = TaylorGreen(nu=0.025, n_cells=2)


if __name__ == "__main__":
    if optimize_parameters:
        for rule in rules:
            eps[rule] = model.search_parameters(
                problem, kernel, family, search_grid[rule], n_space, n_time, M_max, rule=rule, eps_G=eps_G,
                pivot_tol=pivot_tol, gn_options=gn_options, validation=validation,
                cache_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "shape_search"))
    triples = "\n".join(f"  {model.RULE_LABEL[r]}: eps_u = {eps[r][0]:g}, eps_p = {eps[r][1]:g}, "
                        f"eps_t = {eps[r][2]:g}" for r in rules)
    print(f"{kernel}: {family}\n{triples}\ncandidate grid {n_space}^2 x {n_time}, M_max = {M_max}, "
          f"test mesh {n_test}^2 x {n_test_t}")

    runs = {rule: model.solve(problem, rule, kernel, family, *eps[rule],
                              n_space, n_time, M_max, eps_G=eps_G, pivot_tol=pivot_tol,
                              gn_options=gn_options, n_test=n_test, n_test_t=n_test_t,
                              monitor_every=monitor_every, verbose=verbose)
            for rule in rules}

    save_as = None
    if save_figures:
        name = (f"{kernel}_{family}_"
                + "_".join(f"{r}_eu{eps[r][0]:g}_ep{eps[r][1]:g}_et{eps[r][2]:g}" for r in rules) + f"_M{M_max}")
        save_as = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "experiments", name)
    tau_tex = r" $\tau = 3.5$" if family == "Matern" else ""
    title = rf"{model.KERNEL_LABEL[kernel]}, {family}{tau_tex}: " + ", ".join(
        rf"{model.RULE_LABEL[r]} ($\varepsilon_u = {eps[r][0]:g}$, $\varepsilon_p = {eps[r][1]:g}$, "
        rf"$\varepsilon_t = {eps[r][2]:g}$)" for r in rules)
    model.evaluate(runs, problem, title, n_plot, t_map, save_as=save_as)
