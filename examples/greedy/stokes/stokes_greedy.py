"""
Experiment: greedy Stokes flow with a polynomial solution (one velocity kernel, f-greedy and
geometric greedy).

    -nu Delta u + grad p = 0,   div u = 0   in (0,1)^2,  nu = 1,
    u = u* on the boundary,

Reference solution (examples/common/flow_problems.StokesPolynomial):
    u*(x) = (20 x1 x2^3, 5 x1^4 - 5 x2^4),   p*(x) = 60 x1^2 x2 - 20 x2^3 (+ const).

Velocity kernels W (joint kernel diag(W, phi_p)):
    DIAG  W = phi I_2           div u = 0 collocated explicitly, cycle (L, D, B, L, D)
    DIFF  W = Phi_diff[phi]     divergence-free,                 cycle (L, B, L)
    DIV   W = Phi_div[phi]      divergence-free,                 cycle (L, B, L)

Run with:  python stokes_greedy.py
Nothing is written unless save_figures is set; the shared driver is model.py.
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os

import model
from flow_problems import StokesPolynomial

# ============================== settings =================================
kernel = "DIV"                  # velocity kernel: "DIAG", "DIFF", "DIV"
family = "Gaussian"              # generator family: "Gaussian" or "Matern" (velocity and pressure)
rules = ("fgreedy", "geometric")   # selection rules to run and compare (one or both)

# Kernel shape parameters (eps_u, eps_p) of phi_u(eps_u r), phi_p(eps_p r), for M_max = 300 and
# n_grid = 70 (other M_max / n_grid need a new search). Chosen by the search of the thesis
# (src/shape_parameters.py): smallest final training residual Res of the f-greedy, Cholesky
# breakdowns excluded; first a coarse grid (Gaussian eps_u = 0.6:0.2:5, eps_p = 0.4:0.2:5;
# Matern eps_u = 0.1:0.1:3, eps_p = 0.2:0.2:4), then the finer grid search_grid below around its
# minimizer. Final f-greedy Res and test errors (single-threaded BLAS; with multithreaded BLAS
# round-off changes them by a few percent), and the former values chosen by the test errors:
#                  (eps_u, eps_p)  Res      Err_u   Err_p      [by Err_u + Err_p: pair, Err_u, Err_p]
#   Gaussian DIAG  (1.75, 1.75)    1.8e-2   2.7e-6  4.0e-5     [(1.8, 2.0)  3.9e-6  3.7e-5]
#   Gaussian DIFF  (2.3, 2.6)      5.0e-2   6.3e-6  6.3e-5     [(2.6, 1.8)  6.7e-6  5.3e-5]
#   Gaussian DIV   (3.1, 1.8)      7.2e-2   5.2e-6  8.3e-5     [(3.0, 2.2)  7.7e-6  7.8e-5]
#   Matern   DIAG  (0.3, 0.9)      9.0e-1   4.3e-4  4.4e-3     [the same]
#   Matern   DIFF  (0.8, 4.4)      7.9e-1   3.6e-4  5.6e-3     [(0.8, 2.6)  4.7e-4  5.1e-3]
#   Matern   DIV   (0.7, 1.8)      7.0e-1   3.5e-4  5.8e-3     [(0.8, 1.5)  5.2e-4  3.7e-3]
# These pairs lie at the breakdown boundary (neighbouring pairs may break down before M_max). The
# geometric greedy breaks down earlier with the Gaussian pairs (M = 259 / 272 / 290); the same search
# with search_rule = "geometric" (coarse Gaussian grid) gives DIAG (2.0, 2.2), DIFF (2.6, 2.4),
# DIV (3.4, 1.2) with Res 0.50 / 0.73 / 0.84 and Err_u 2.0e-5 / 2.7e-5 / 2.9e-5. Formerly chosen
# by the test errors for both rules: DIAG (2.1, 2.4), DIFF (2.7, 2.4), DIV (3.2, 2.6).
# Matern: the pairs above reach M_max with both rules.
shape_parameters = {
    ("Gaussian", "DIAG"): (1.75, 1.75),
    ("Gaussian", "DIFF"): (2.3, 2.6),
    ("Gaussian", "DIV"):  (3.1, 1.8),
    ("Matern",   "DIAG"): (0.3, 0.9),
    ("Matern",   "DIFF"): (0.8, 4.4),
    ("Matern",   "DIV"):  (0.7, 1.8),
}
eps_u, eps_p = shape_parameters[family, kernel]

# Optional: choose (eps_u, eps_p) by the search instead of the table above: the greedy with
# search_rule is run for every pair of search_grid and the pair with the smallest final training
# residual Res (for this M_max and n_grid) is used, Cholesky breakdowns excluded
# (src/shape_parameters.py). The search is stored in output/shape_search/ and reused; the stored
# searches of the fine grids below give the table above.
optimize_parameters = False
search_rule = "fgreedy"


def grid(a, b, h):
    """a, a + h, ..., b (rounded, so that the grid matches a stored search)."""
    return [round(a + h * i, 3) for i in range(int(round((b - a) / h)) + 1)]


search_grid = {
    ("Gaussian", "DIAG"): dict(u=grid(1.5, 2.1, 0.05), p=grid(1.5, 2.4, 0.05)),
    ("Gaussian", "DIFF"): dict(u=grid(2.1, 2.8, 0.05), p=grid(1.4, 3.2, 0.1)),
    ("Gaussian", "DIV"):  dict(u=grid(2.85, 3.5, 0.05), p=grid(1.0, 2.4, 0.1)),
    ("Matern",   "DIAG"): dict(u=grid(0.2, 0.5, 0.025), p=grid(0.6, 1.8, 0.1)),
    ("Matern",   "DIFF"): dict(u=grid(0.75, 1.0, 0.05), p=grid(2.4, 6.0, 0.2)),
    ("Matern",   "DIV"):  dict(u=grid(0.55, 0.95, 0.05), p=grid(1.2, 3.4, 0.1)),
}[family, kernel]

# Matern Sobolev orders of phi_u, phi_p (unused for Gaussian): 3.5, except DIFF, which needs
# a C^6 generator (Delta^2 Phi_diff) and uses 4.5.
tau_u, tau_p = model.matern_orders(kernel)

n_grid = 70              # candidate grid n x n on [0,1]^2 (h = 1/(n-1))
M_max = 300              # maximal number of scalar functionals
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)

n_test = 70              # test mesh n x n (incl. boundary) for the errors
monitor_every = 5        # test errors and residuals every ... steps (1 = every step, slower)
n_plot = 121             # plot grid for the solution fields
verbose = False          # print the errors every monitor_every steps

# Optional: save the figures to output/experiments/<name>_*.{pdf,png} instead of showing them.
save_figures = True
# =========================================================================

problem = StokesPolynomial()


if __name__ == "__main__":
    if optimize_parameters:
        eps_u, eps_p = model.search_parameters(
            problem, kernel, family, search_grid, n_grid, M_max, rule=search_rule, eps_G=eps_G,
            pivot_tol=pivot_tol,
            cache_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "shape_search"))
    tau = f", tau_u = {tau_u:g}, tau_p = {tau_p:g}" if family == "Matern" else ""
    title = f"{kernel}: {family}{tau}, eps_u = {eps_u:g}, eps_p = {eps_p:g}"
    print(f"{title}\ncandidate grid {n_grid}^2, M_max = {M_max}, test mesh {n_test}^2")

    runs = {rule: model.solve(problem, rule, kernel, family, eps_u, eps_p, tau_u, tau_p, n_grid, M_max,
                              eps_G=eps_G, pivot_tol=pivot_tol, n_test=n_test,
                              monitor_every=monitor_every, verbose=verbose)
            for rule in rules}

    save_as = None
    if save_figures:
        name = f"{kernel}_{family}_eu{eps_u:g}_ep{eps_p:g}_M{M_max}"
        save_as = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "experiments", name)
    model.evaluate(runs, problem, model.run_label(family, kernel, eps_u, eps_p), n_plot, save_as)
