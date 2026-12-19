"""
Experiment: error of the full collocation over the number of points M for the viscous Burgers
equation of Chen, Hosseini, Owhadi & Stuart (J. Comput. Phys. 447, 2021), Section 3.5.2, Table 2.

    u_t + u u_x - nu u_xx = 0   in (-1, 1) x (0, 1],   nu = 0.02,
    u(t, -1) = u(t, 1) = 0,  u(0, x) = -sin(pi x).

Setting of the paper (translation as in burgers_chen.py):
  * M = 600, 1200, 2400, 4800 random points with M_Omega / M = 5/6 in [-1, 1] x (0, 1], the rest
    on {t = 0} u {x = +-1}; results averaged over 10 draws of the points;
  * Gaussian kernel with sigma = (1/20, 1/3) (eps_u = 20, eps_t = 3);
  * nugget eta = 1e-5 for M <= 1200 and eta = 1e-10 otherwise (Appendix A.3);
  * Gauss--Newton with full steps, at most 30 iterations (here from z~^(0) = 0; the paper
    starts from a random Gaussian guess);
  * absolute RMS ("L2") and max ("Linf") errors on the 60 x 60 test grid.

Paper, Table 2:  M     600       1200      2400      4800
                 L2    1.75e-02  7.90e-03  8.65e-04  9.76e-05
                 Linf  6.61e-01  6.39e-02  5.50e-03  7.36e-04

Cost: M = 4800 has 12800 functionals (Gram matrix 1.3 GB, about 4 GB during the factorization,
about 30 s per draw); all four M with 10 draws take some minutes.

Run with:  python burgers_chen_table.py
Nothing is written unless save_figures is set (then also a CSV table of all draws).
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import csv
import os

import numpy as np

import collocation_model as cm
import collocation_plots as cp
import plot_style as ps
from flow_problems import BurgersSine

# ============================== settings =================================
nu = 0.02                        # viscosity (paper: 0.02)
family = "Gaussian"              # generator family of phi_u and psi: "Gaussian" (paper) or "Matern"
shape_parameters = {"Gaussian": (20.0, 3.0), "Matern": (10.0, 8.0)}   # (eps_u, eps_t), see burgers_chen.py
eps_u, eps_t = shape_parameters[family]

M_values = (600, 1200, 2400, 4800)   # numbers of collocation points (paper, Table 2)
interior_fraction = 5 / 6            # M_Omega / M (paper: 5/6)
n_draws = 10                         # random point sets per M (paper: 10), seeds 0 .. n_draws - 1


def nugget_of(M):
    """Absolute nugget eta of K_Lambda + eta I for M points (paper, Appendix A.3)."""
    return 1e-5 if M <= 1200 else 1e-10


strategy = "full"        # Gauss--Newton: "full" (alpha = 1, paper) or "armijo"
tol = 1e-8               # stop when ||Delta_k|| <= tol (1 + ||z~^(k)||)
max_iter = 30            # maximal number of Gauss--Newton iterations (paper: 30)
n_test, n_test_t = 60, 60   # test grid of the paper

# Optional: save the figure and a CSV table (all draws) to output/ instead of showing the figure.
save_figures = False
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
# =========================================================================

problem = BurgersSine()
PAPER = dict(M=[600, 1200, 2400, 4800], rms=[1.75e-2, 7.90e-3, 8.65e-4, 9.76e-5],
             max=[6.61e-1, 6.39e-2, 5.50e-3, 7.36e-4])


def run():
    """All draws for every M; returns (table M -> dict(rms, max, err_u, n_iter, ...), rows)."""
    errors = cm.CollocationErrors(problem.test_set(n_test, n_test_t), lambda X: problem.reference_at(X, nu))
    kernel = cm.build_kernel(1, family, eps_u, nu, eps_t=eps_t)
    print(f"Burgers (Chen et al., Table 2), nu = {nu:g}: {family}, eps_u = {eps_u:g}, eps_t = {eps_t:g}, "
          f"Gauss--Newton '{strategy}', {n_draws} draws per M")
    print(f"\n{'M':>5s} {'seed':>4s} {'functionals':>11s} {'termination':18s} {'it':>3s} {'time':>6s} "
          f"{'RMS (L2)':>10s} {'max (Linf)':>10s} {'Err_u':>10s}")
    rows = []
    for M in M_values:
        M_int = int(round(interior_fraction * M))
        for seed in range(n_draws):
            XL, XB, XB0 = problem.random_points(M_int, M - M_int, seed)
            r = cm.solve_navier_stokes(kernel, problem.zero, problem.zero, problem.u0_func, XL, XB, XB0,
                                       errors, strategies=(strategy,), tol=tol, max_iter=max_iter,
                                       nugget=nugget_of(M),
                                       track_iterates=False)[strategy]
            e = r.errors
            rows.append(dict(M=M, seed=seed, functionals=r.M, nugget=nugget_of(M), termination=r.termination,
                             n_iter=r.n_iter, time=r.t_assemble + r.t_solve, rms=e.get("err_rms", np.nan),
                             max=e.get("err_max", np.nan), err_u=e.get("err_u", np.nan)))
            row = rows[-1]
            print(f"{M:5d} {seed:4d} {r.M:11d} {r.termination:18s} {r.n_iter:3d} {row['time']:6.1f} "
                  f"{row['rms']:10.3e} {row['max']:10.3e} {row['err_u']:10.3e}", flush=True)
            del r                                   # free the Gram matrix before the next draw

    table = {M: {k: np.array([row[k] for row in rows if row["M"] == M], float)
                 for k in ("rms", "max", "err_u", "n_iter", "time")} for M in M_values}
    paper = dict(zip(PAPER["M"], zip(PAPER["rms"], PAPER["max"])))
    print(f"\nMean over {n_draws} draws (paper, Table 2, in brackets):")
    print(f"{'M':>5s} {'RMS (L2)':>21s} {'max (Linf)':>21s} {'Err_u':>10s} {'GN it.':>7s} {'time':>6s}")
    for M, t in table.items():
        pr, pm = paper.get(M, (np.nan, np.nan))
        print(f"{M:5d} {np.nanmean(t['rms']):10.3e} ({pr:8.2e}) {np.nanmean(t['max']):10.3e} ({pm:8.2e}) "
              f"{np.nanmean(t['err_u']):10.3e} {np.mean(t['n_iter']):7.1f} {np.mean(t['time']):6.1f}")

    ps.apply()
    title = (rf"Burgers, $\nu = {nu:g}$ (Chen et al., Table 2): " + cm.kernel_label(family, "DIAG", 1,
             dict(u=eps_u, t=eps_t)) + f", {n_draws} random point sets per $M$")
    figs = {"error_over_M": cp.plot_error_over_M(table, title, PAPER if family == "Gaussian" else None)}
    save_as = None
    if save_figures:
        save_as = os.path.join(output_dir, f"chen_table_{family}_eu{eps_u:g}_et{eps_t:g}_{strategy}")
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{save_as}.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("saved:", f"{save_as}.csv")
    cp.finish(figs, save_as)
    return table, rows


if __name__ == "__main__":
    run()
