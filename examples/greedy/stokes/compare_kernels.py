"""
Experiment: comparison of the velocity kernels DIAG, DIFF, DIV with Gaussian and Matern generators
for the greedy Stokes problem of stokes_greedy.py (same problem, same discretization, the
tuned shape parameters of its table ``shape_parameters``).

For every (family, kernel, rule) one cyclic greedy run; then
    - a table of the final values (termination, M, Res, Err_u, Err_p, max |div s_u|, time),
    - per rule: Res, Err_u, Err_p and max |div s_u| versus M (color = kernel, line style = family),
    - the cumulative functional selection (rows = family, columns = kernel, line style = rule).

Run with:  python compare_kernels.py      (12 runs, a few minutes)
Nothing is written unless save_figures is set; the shared driver is model.py.
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import csv
import os
import runpy

import matplotlib.pyplot as plt

import model
import plot_style as ps
from flow_problems import StokesPolynomial

# tuned (eps_u, eps_p) per (family, kernel) from stokes_greedy.py, loaded by path: "import stokes_greedy"
# would give src/stokes_greedy.py
shape_parameters = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "stokes_greedy.py"))["shape_parameters"]

# ============================== settings =================================
families = ("Gaussian", "Matern")      # generator families to compare
kernels = ("DIAG", "DIFF", "DIV")      # velocity kernels to compare
rules = ("fgreedy", "geometric")       # selection rules (one figure each)

n_grid = 70              # candidate grid n x n on [0,1]^2 (shape parameters are tuned for 70)
M_max = 300              # maximal number of scalar functionals (shape parameters are tuned for 300)
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)

n_test = 70              # test mesh n x n (incl. boundary) for the errors
monitor_every = 5        # test errors and residuals every ... steps (resolution of the curves)

# Optional: save figures and table to output/comparison/ instead of showing the figures.
save_figures = False
# =========================================================================

problem = StokesPolynomial()


if __name__ == "__main__":
    results, labels = {}, {}
    for family in families:
        for kernel in kernels:
            eps_u, eps_p = shape_parameters[family, kernel]
            tau_u, tau_p = model.matern_orders(kernel)
            labels[family, kernel] = model.run_label(family, kernel, eps_u, eps_p)
            for rule in rules:
                print(f"\n=== {family}, eps_u = {eps_u:g}, eps_p = {eps_p:g}", end="")
                results[family, kernel, rule] = model.solve(
                    problem, rule, kernel, family, eps_u, eps_p, tau_u, tau_p, n_grid, M_max,
                    eps_G=eps_G, pivot_tol=pivot_tol, n_test=n_test, monitor_every=monitor_every)

    rows = model.summary_table(results, shape_parameters)
    print(f"\n{'family':9s} {'kernel':6s} {'rule':10s} {'eps_u':>5s} {'eps_p':>5s} {'termination':19s} "
          f"{'M':>4s} {'Res':>9s} {'Err_u':>9s} {'Err_p':>9s} {'max|div|':>9s} {'time':>6s}")
    for r in rows:
        print(f"{r['family']:9s} {r['kernel']:6s} {r['rule']:10s} {r['eps_u']:5g} {r['eps_p']:5g} "
              f"{r['termination']:19s} {r['M']:4d} {r['res']:9.2e} {r['err_u']:9.2e} {r['err_p']:9.2e} "
              f"{r['div_max']:9.2e} {r['time']:5.1f}s")

    ps.apply()
    figs = {f"convergence_{rule}": model.plot_kernel_comparison(results, rule, labels) for rule in rules}
    figs["selection"] = model.plot_selection_comparison(results, families, kernels, rules)

    if save_figures:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "comparison")
        for name, fig in figs.items():
            print("saved:", ps.save(fig, os.path.join(out, f"kernels_M{M_max}_{name}")))
        table = os.path.join(out, f"kernels_M{M_max}_summary.csv")
        with open(table, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("saved:", table)
    else:
        plt.show()
