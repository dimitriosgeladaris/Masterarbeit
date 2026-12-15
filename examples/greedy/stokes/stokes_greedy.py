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
# n_grid = 70 (other M_max / n_grid need a new search). Selected by a scan over (eps_u, eps_p):
# among the pairs for which the f-greedy reaches M_max without a Cholesky breakdown (for that eps_p
# and every larger eps_u), the one with the smallest Err_u + Err_p. Final f-greedy test errors
# (single-threaded BLAS; with multithreaded BLAS round-off changes them by a few percent):
#   Gaussian DIAG (1.8, 2.0)   Err_u 3.9e-6  Err_p 3.7e-5     [previously (2.2, 0.8): 1.8e-5, 2.3e-4]
#   Gaussian DIFF (2.6, 1.8)   Err_u 6.7e-6  Err_p 5.3e-5     [previously (2.8, 1.3): ~2e-5,  ~3e-4]
#   Gaussian DIV  (3.0, 2.2)   Err_u 7.7e-6  Err_p 7.8e-5
#   Matern   DIAG (0.3, 0.9)   Err_u 4.3e-4  Err_p 4.4e-3
#   Matern   DIFF (0.8, 2.6)   Err_u 4.7e-4  Err_p 5.1e-3
#   Matern   DIV  (0.8, 1.5)   Err_u 5.2e-4  Err_p 3.7e-3
# These pairs lie at the breakdown boundary (neighbouring pairs may break down at M ~ 290). The
# geometric greedy breaks down earlier; pairs for which both rules reach M_max (Gaussian):
#   DIAG (2.1, 2.4), DIFF (2.7, 2.4), DIV (3.2, 2.6)   (Matern: the pairs below reach M_max with both rules).
# Matern: a small eps_p is not better (eps_p <= 0.3 gives Err_p ~ 0.1).
shape_parameters = {
    ("Gaussian", "DIAG"): (1.8, 2.0),
    ("Gaussian", "DIFF"): (2.6, 1.8),
    ("Gaussian", "DIV"):  (3.0, 2.2),
    ("Matern",   "DIAG"): (0.3, 0.9),
    ("Matern",   "DIFF"): (0.8, 2.6),
    ("Matern",   "DIV"):  (0.8, 1.5),
}
eps_u, eps_p = shape_parameters[family, kernel]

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
save_figures = False
# =========================================================================

problem = StokesPolynomial()


if __name__ == "__main__":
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
