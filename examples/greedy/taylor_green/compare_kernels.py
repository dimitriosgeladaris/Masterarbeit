"""
Experiment: comparison of the velocity kernels DIAG and DIV with Gaussian and Matern generators
for the greedy Taylor--Green problem of taylor_green_greedy.py (same problem, same discretization,
the shape parameters of its table ``shape_parameters``, per selection rule).

For every (family, kernel, rule) one cyclic greedy run; then
    - a table of the final values (termination, M, Res, Err_u, Err_p, max |div s_u|,
      Gauss--Newton iterations, time),
    - per rule: Res, Err_u, Err_p and max |div s_u| versus M (color = kernel, line style = family),
    - the cumulative functional selection (rows = family, columns = kernel, line style = rule).

Run with:  python compare_kernels.py      (8 runs)
Nothing is written unless save_figures is set; the shared driver is model.py.
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import csv
import os
import runpy

import matplotlib.pyplot as plt

import model
import plot_style as ps

# Problem and (eps_u, eps_p, eps_t) per (family, kernel) and rule from taylor_green_greedy.py (loaded by path,
# so that both scripts use the same values).
_settings = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "taylor_green_greedy.py"))
shape_parameters, problem = _settings["shape_parameters"], _settings["problem"]

# ============================== settings =================================
families = ("Gaussian", "Matern")      # generator families to compare
kernels = ("DIAG", "DIV")              # velocity kernels to compare
rules = ("fgreedy", "geometric")       # selection rules (one figure each)

n_space = 17             # candidate grid n_space x n_space on [0,1]^2
n_time = 16              # candidate time levels t_k = k / n_time, k = 1..n_time
M_max = 1000             # maximal number of scalar functionals
eps_G = 1e-6             # f-greedy tolerance
pivot_tol = 1e-12        # Cholesky breakdown test (dmm^2, absolute)
gn_options = dict(mode="armijo", tol=1e-8, max_iter=50)   # Gauss--Newton of every recovery

n_test = 25              # test mesh n_test x n_test (incl. boundary) ...
n_test_t = 11            # ... at n_test_t equidistant times (incl. 0 and T)
monitor_every = 5        # test errors and residuals every ... steps (resolution of the curves)

# Optional: save figures and table to output/comparison/ instead of showing the figures.
save_figures = False
# =========================================================================


if __name__ == "__main__":
    results, labels = {}, {}
    for family in families:
        for kernel in kernels:
            for rule in rules:
                eps_u, eps_p, eps_t = shape_parameters[family, kernel][rule]
                labels.setdefault(rule, {})[family, kernel] = model.run_label(family, kernel, eps_u, eps_p, eps_t)
                print(f"\n=== {family}, {rule}, eps_u = {eps_u:g}, eps_p = {eps_p:g}, eps_t = {eps_t:g}", end="")
                results[family, kernel, rule] = model.solve(
                    problem, rule, kernel, family, eps_u, eps_p, eps_t, n_space, n_time,
                    M_max, eps_G=eps_G, pivot_tol=pivot_tol, gn_options=gn_options, n_test=n_test,
                    n_test_t=n_test_t, monitor_every=monitor_every)

    rows = model.summary_table(results, shape_parameters)
    print(f"\n{'family':9s} {'kernel':6s} {'rule':10s} {'eps_u':>5s} {'eps_p':>5s} {'eps_t':>5s} "
          f"{'termination':19s} {'M':>5s} {'Res':>9s} {'Err_u':>9s} {'Err_p':>9s} {'max|div|':>9s} "
          f"{'GN':>5s} {'time':>7s}")
    for r in rows:
        print(f"{r['family']:9s} {r['kernel']:6s} {r['rule']:10s} {r['eps_u']:5g} {r['eps_p']:5g} "
              f"{r['eps_t']:5g} {r['termination']:19s} {r['M']:5d} {r['res']:9.2e} {r['err_u']:9.2e} "
              f"{r['err_p']:9.2e} {r['div_max']:9.2e} {r['gn_iter']:5d} {r['time']:6.1f}s")

    ps.apply()
    figs = {f"convergence_{rule}": model.plot_kernel_comparison(results, rule, labels[rule]) for rule in rules}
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
