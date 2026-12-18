"""
Experiment: greedy Stokes flow with a localized vortex (one velocity kernel, f-greedy and geometric
greedy).

    -nu Delta u + grad p = f,   div u = 0   in (0,1)^2,  nu = 1,
    u = 0 on the boundary,

Reference solution (examples/common/flow_problems.StokesVortex):
    q(t) = t^2 (1-t)^2,   E(x) = exp(-gamma ((x1-a)^2 + (x2-b)^2)),   psi = q(x1) q(x2) E,
    u*(x) = C_u (d_2 psi, -d_1 psi),   p*(x) = C_p (x1-a) E,
    f = -nu Delta u* + grad p*  (evaluated exactly via the 1D factors of psi),
    gamma and the center (a, b) in the settings below (gamma = 50, (a, b) = (0.5, 0.5)).
Default normalization C_u = 1 / max |grad psi|, C_p = sqrt(2 gamma e): ||u*||_inf = ||p*||_inf = 1.

Velocity kernels W (joint kernel diag(W, phi_p)):
    DIAG  W = phi I_2           div u = 0 collocated explicitly, cycle (L, D, B, L, D)
    DIFF  W = Phi_diff[phi]     divergence-free,                 cycle (L, B, L)
    DIV   W = Phi_div[phi]      divergence-free,                 cycle (L, B, L)

Run with:  python stokes_greedy.py
Nothing is written unless save_figures is set; the shared driver is model.py (this folder).
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os

import model
from flow_problems import StokesVortex

# ============================== settings =================================
gamma = 50                     # vortex sharpness (width ~ 1/sqrt(2 gamma))
center = (0.5, 0.5)             # vortex center (a, b)
C_u = None                      # velocity amplitude, u = C_u (d_y psi, -d_x psi); None: ||u||_inf = 1
C_p = None                      # pressure amplitude, p = C_p (x-a) E; None: sqrt(2 gamma e), ||p||_inf = 1
kernel = "DIV"                  # velocity kernel: "DIAG", "DIFF" or "DIV"
family = "Gaussian"             # generator family: "Gaussian" or "Matern" (velocity and pressure;
                                # Matern of order 7/2, DIFF 9/2)
rules = ("fgreedy", "geometric")   # selection rules to run and compare (one or both)

# Kernel shape parameters (eps_u, eps_p) of phi_u(eps_u r), phi_p(eps_p r), for gamma = 50,
# (a, b) = (0.5, 0.5), M_max = 500 and the 100 x 100 candidate grid (other settings need a new
# search). Chosen by the search of the thesis with a validation set (src/shape_parameters.py,
# validation_points: 2000 random points in (0,1)^2, 400 on the boundary, seed 1): smallest final
# validation residual Res_V of the f-greedy, Cholesky breakdowns excluded; coarse grid eps_u, eps_p
# in {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 25} (Matern also eps_u in {0.5, 1, 1.5} and eps_p in
# {30, 40}), then the finer grids search_grid below around the minimizers. Final f-greedy Res,
# Res_V and test errors (Err_u, Err_p are not used by the search):
#                  (eps_u, eps_p)  Res     Res_V   Err_u   Err_p     [former: pair, Res, Res_V, Err_u, Err_p]
#   Gaussian DIAG  (6.5, 7.5)      6.5e-1  6.1e-1  1.3e-3  2.4e-2
#   Gaussian DIFF  (5.5, 7.5)      1.1e-1  1.5e-1  2.3e-4  5.6e-3
#   Gaussian DIV   (6.75, 7.25)    3.5e-2  3.3e-2  5.4e-5  1.6e-3    [(7, 7.25)  3.6e-2  3.6e-2  4.7e-5  1.9e-3]
#   Matern   DIAG  (1.5, 3.5)      6.7e+0  6.3e+0  6.9e-2  5.3e-1
#   Matern   DIFF  (3, 17)         2.4e+0  2.3e+0  2.4e-2  8.0e-2
#   Matern   DIV   (3.75, 11)      2.5e+0  2.4e+0  2.5e-2  1.0e-1
# No overfitting to the 100 x 100 candidates: Res_V and Res differ by at most a factor 2.3 over all
# admissible pairs and select the same Gaussian pairs (Matern: a neighbouring pair of the fine grid).
# Gaussian: Res_V has a clear minimum and follows the test errors (the chosen pairs are within a
# factor 1.2 of the smallest Err_u and Err_p of all coarse and fine runs); it lies near the
# breakdown boundary (every eps_p breaks down for eps_u = 2 (DIAG), eps_u <= 3 (DIFF), eps_u <= 4
# (DIV), most for eps_u = 4 (DIFF), 5 (DIV)). Matern: Res_V is flat along a valley (eps_p ~ 2-3.5
# eps_u for DIAG and DIV, ~ 5-8 eps_u for DIFF; the best 8 coarse pairs within 12 %), so the choice
# is weakly determined, and the test errors vary more along it: the smallest Err_u of all runs is
# 2.6 (DIAG), 2.0 (DIFF), 1.5 (DIV) times smaller than at the chosen pair, the smallest Err_p 4.9,
# 1.2, 1.7 times (DIAG: (6, 20) with Err_p 1.1e-1 at Res_V 7.2; Res_V sees the pressure only through
# grad p in the momentum residual). Matern eps_u = 0.5 breaks down for every eps_p (DIFF, DIV),
# eps_u = 1 mostly.
# The geometric greedy uses the same pairs and reaches M_max without breakdown for all six; Err_u
# 1.5e-2 / 2.2e-3 / 2.9e-3 (Gaussian DIAG / DIFF / DIV), 1.2e-1 / 7.7e-2 / 7.9e-2 (Matern)
# [former own geometric pair, Gaussian DIV: (6.55, 5.75), Err_u 2.0e-3].
shape_parameters = {
    ("Gaussian", "DIAG"): (6.5, 7.5),
    ("Gaussian", "DIFF"): (5.5, 7.5),
    ("Gaussian", "DIV"):  (6.75, 7.25),
    ("Matern",   "DIAG"): (1.5, 3.5),
    ("Matern",   "DIFF"): (3.0, 17.0),
    ("Matern",   "DIV"):  (3.75, 11.0),
}
eps_u, eps_p = shape_parameters[family, kernel]

# Optional: choose (eps_u, eps_p) by the search instead of the table above: the greedy with
# search_rule is run for every pair of search_grid and the pair with the smallest final training
# residual Res (for this M_max and n_grid) is used, Cholesky breakdowns excluded
# (src/shape_parameters.py; no validation set, unlike the table above). On the fine grids below
# this gives the Gaussian pairs of the table; for Matern the neighbouring pairs (1.5, 4) (DIAG),
# (2.75, 17) (DIFF), (4, 11) (DIV). The search is stored in output/shape_search/ and reused
# (3-10 s per pair).
optimize_parameters = False
search_rule = "fgreedy"


def grid(a, b, h):
    """a, a + h, ..., b (rounded, so that the grid matches a stored search)."""
    return [round(a + h * i, 3) for i in range(int(round((b - a) / h)) + 1)]


search_grid = {
    ("Gaussian", "DIAG"): dict(u=grid(6.0, 8.0, 0.25), p=grid(6.0, 10.0, 0.5)),
    ("Gaussian", "DIFF"): dict(u=grid(4.5, 6.5, 0.25), p=grid(5.0, 8.0, 0.5)),
    ("Gaussian", "DIV"):  dict(u=grid(6.25, 7.75, 0.25), p=grid(6.5, 9.0, 0.25)),
    ("Matern",   "DIAG"): dict(u=grid(1.0, 2.0, 0.25), p=grid(3.0, 5.0, 0.5)),
    ("Matern",   "DIFF"): dict(u=grid(2.5, 3.5, 0.25), p=grid(14.0, 20.0, 1.5)),
    ("Matern",   "DIV"):  dict(u=grid(3.5, 4.5, 0.25), p=grid(10.0, 14.0, 1.0)),
}[family, kernel]

# Matern Sobolev orders of phi_u, phi_p (unused for Gaussian): 3.5, except DIFF, which needs
# a C^6 generator (Delta^2 Phi_diff) and uses 4.5.
tau_u, tau_p = model.matern_orders(kernel)

n_grid = 100             # candidate grid n x n on [0,1]^2 (h = 1/(n-1); resolves gamma = 500)
M_max = 500             # maximal number of scalar functionals
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)

n_test = 100             # test mesh n x n (incl. boundary) for the errors
monitor_every = 10       # test errors and residuals every ... steps (1 = every step, slower)
n_plot = 161             # plot grid for the solution fields
verbose = False          # print the errors every monitor_every steps

# Optional: save the figures to output/experiments/<name>_*.{pdf,png} instead of showing them.
save_figures = False
# =========================================================================

problem = StokesVortex(gamma=gamma, a=center[0], b=center[1], C_u=C_u, C_p=C_p)


if __name__ == "__main__":
    if optimize_parameters:
        eps_u, eps_p = model.search_parameters(
            problem, kernel, family, search_grid, n_grid, M_max, rule=search_rule, eps_G=eps_G,
            pivot_tol=pivot_tol,
            cache_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "shape_search"))
    tau = f", tau_u = {tau_u:g}, tau_p = {tau_p:g}" if family == "Matern" else ""
    title = f"{kernel}: {family}{tau}, eps_u = {eps_u:g}, eps_p = {eps_p:g}"
    print(f"gamma = {gamma:g}, (a, b) = {center}, C_u = {problem.C_u:.6g}, C_p = {problem.C_p:.6g}\n"
          f"{title}\ncandidate grid {n_grid}^2, M_max = {M_max}, test mesh {n_test}^2")

    runs = {rule: model.solve(problem, rule, kernel, family, eps_u, eps_p, tau_u, tau_p, n_grid, M_max,
                              eps_G=eps_G, pivot_tol=pivot_tol, n_test=n_test,
                              monitor_every=monitor_every, verbose=verbose)
            for rule in rules}

    save_as = None
    if save_figures:
        name = f"gamma{gamma:g}_{kernel}_{family}_eu{eps_u:g}_ep{eps_p:g}_M{M_max}"
        save_as = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "experiments", name)
    model.evaluate(runs, problem, rf"$\gamma = {gamma:g}$, " + model.run_label(family, kernel, eps_u, eps_p),
                   n_plot, save_as)
