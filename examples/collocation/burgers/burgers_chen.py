"""
Experiment: full collocation of the viscous Burgers equation of Chen, Hosseini, Owhadi & Stuart,
"Solving and learning nonlinear PDEs with Gaussian processes" (J. Comput. Phys. 447, 2021),
Section 3.5.2, Figure 3 (nonlinear optimal recovery, Gauss--Newton).

    u_t + u u_x - nu u_xx = 0   in (-1, 1) x (0, 1],   nu = 0.02,
    u(t, -1) = u(t, 1) = 0,  u(0, x) = -sin(pi x).

Reference solution: Cole--Hopf (examples/common/burgers_reference.py, flow_problems.BurgersSine).

Setting of the paper and its translation:
  * points: M = 2400 points drawn uniformly at random, M_Omega = 2000 of them in [-1, 1] x (0, 1]
    (momentum points X_{L^t}), the other 400 uniformly by arc length on {t = 0} u {x = +-1}
    (X_{B_0}, X_B); sampling = "uniform" uses the uniform space--time grid instead (the
    candidate grid of examples/greedy/burgers).
  * kernel: exp(-(x - x')^2 / sigma_1^2 - (t - t')^2 / sigma_2^2), sigma = (1/20, 1/3), i.e.
    psi(eps_t |t - t'|) phi_u(eps_u |x - x'|) with the Gaussian exp(-(eps r)^2), eps_u = 20,
    eps_t = 3. family = "Matern" uses the Matern generator of order 3 = (d+5)/2 instead.
  * functionals: the paper collocates delta, d_t, d_x, d_xx at the interior points and eliminates
    u_t = nu u_xx - u u_x. Here (thesis, src/navier_stokes.py with d = 1, no pressure):
    L^t = d_t - nu d_xx at X_{L^t} (constrained) with the free values u, u_x there, and values at
    X_B, X_{B_0}. The constraint depends on u only through these functionals, so both
    formulations have the same minimum-norm solution; ours has M_Omega functionals fewer
    (M = 3 M_Omega + 400 = 6400 instead of 8400).
  * nugget: the paper adds eta R to its Gram matrix (Appendix A.1: R = I on the delta block and
    tr(Theta_qq) / tr(Theta_11) I on the derivative blocks), eta = 1e-10. Here K_Lambda + eta I
    (absolute, eps of the Forschungsarbeit): the paper's R on the delta block, smaller relative
    to the derivative blocks. The same matrix is used throughout Gauss--Newton (merit,
    linearized systems A (K_Lambda + eta I) A^T, updates).
  * Gauss--Newton: full steps alpha = 1 (the paper) and Armijo backtracking on Phi, both from
    z~^(0) = 0 (the paper starts Table 2 from a random Gaussian guess).
  * errors on the 60 x 60 test grid of the paper: absolute RMS ("L2") and max ("Linf") errors,
    plus the relative Err_u of the thesis.
Paper, M = 2400 (Table 2, mean over 10 draws): L2 = 8.65e-4, Linf = 5.50e-3. Error over M (the
paper's Table 2): burgers_chen_table.py.

Figures (plot template examples/common/plot_style.py, not the paper's style): the content of the
paper's Figure 3 (points over the reference, merit history, error, slices at t = 0.2, 0.5, 0.8),
the loss function Phi(z~^(k)) over the Gauss--Newton steps (the paper's Figure 3(b) as a figure of
its own) and the Gauss--Newton convergence per iteration.

Run with:  python burgers_chen.py
Nothing is written unless save_figures is set; the shared driver is
examples/common/collocation_model.py (figures: collocation_plots.py).
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os

import collocation_model as cm
import collocation_plots as cp
import plot_style as ps
from burgers_reference import check_reference
from flow_problems import BurgersSine

# ============================== settings =================================
nu = 0.02                        # viscosity (paper: 0.02)
family = "Gaussian"              # generator family of phi_u and psi: "Gaussian" (paper) or "Matern"
                                 # (order 3 in d = 1)

# Shape parameters (eps_u, eps_t) of phi_u(eps_u |x|), psi(eps_t |t|).
# Gaussian: the paper's sigma = (1/20, 1/3). Matern: values of the former collocation study.
shape_parameters = {
    "Gaussian": (20.0, 3.0),
    "Matern":   (10.0, 8.0),
}
eps_u, eps_t = shape_parameters[family]

sampling = "random"      # collocation points: "random" (paper) or "uniform" (space--time grid)
# sampling = "random":
M = 2400                 # number of collocation points (paper, Figure 3: 2400)
M_interior = 2000        # of them in [-1, 1] x (0, 1] (paper: M_Omega = 2000); the rest on the boundary
seed = 0                 # random number seed of the points
# sampling = "uniform":
n_space = 61             # x-grid points on [-1, 1] (x = +-1 included)
n_time = 40              # time levels t_k = k / n_time, k = 1..n_time
                         # -> 59 x 40 momentum + 2 x 40 boundary + 61 initial = 2501 points

nugget = 1e-10           # absolute nugget: K_Lambda + nugget I (paper: eta = 1e-10)
strategies = ("full", "armijo")   # Gauss--Newton: "full" (alpha = 1, paper), "armijo" (backtracking)
tol = 1e-8               # stop when ||Delta_k|| <= tol (1 + ||z~^(k)||)
max_iter = 100            # maximal number of Gauss--Newton iterations (paper, Table 2: 30)

n_test = 60              # test grid n_test points on [-1, 1] (x = +-1 included) ...
n_test_t = 60            # ... at n_test_t equidistant times (0 and T included): the paper's 60 x 60
slice_times = (0.2, 0.5, 0.8)     # time slices of the paper's Figure 3 (d)-(f)
n_plot_x, n_plot_t = 401, 101     # plot grid of the solution fields
verify_reference = False # check the Cole--Hopf reference against a method-of-lines solution first

# Optional: save the figures to output/<name>_*.{pdf,png} instead of showing them.
save_figures = False
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
# =========================================================================

problem = BurgersSine()
PAPER = dict(M=2400, rms=8.65e-4, max=5.50e-3)     # Chen et al., Table 2


def collocation_points():
    """X_{L^t}, X_B, X_{B_0} (rows (t, x)) of the chosen sampling."""
    if sampling == "random":
        return problem.random_points(M_interior, M - M_interior, seed)
    if sampling == "uniform":
        return problem.collocation_points(n_space, n_time)
    raise ValueError("sampling must be 'random' or 'uniform'.")


def setting_label():
    pts = (f"{M} random points (seed {seed})" if sampling == "random"
           else f"{n_space} x {n_time} grid")
    return f"{pts}, " + cm.kernel_label(family, "DIAG", 1, dict(u=eps_u, t=eps_t))


def run():
    """Solve with every strategy; returns dict strategy -> CollocationRun (figures shown or saved)."""
    if verify_reference:
        check_reference(nu)
    XL, XB, XB0 = collocation_points()
    print(f"Burgers (Chen et al.), nu = {nu:g}: {family}, eps_u = {eps_u:g}, eps_t = {eps_t:g}\n"
          f"{len(XL)} momentum, {len(XB)} boundary, {len(XB0)} initial points, test grid {n_test} x {n_test_t}")
    errors = cm.CollocationErrors(problem.test_set(n_test, n_test_t), lambda X: problem.reference_at(X, nu))
    kernel = cm.build_kernel(1, family, eps_u, nu, eps_t=eps_t)
    runs = cm.solve_navier_stokes(kernel, problem.zero, problem.zero, problem.u0_func, XL, XB, XB0, errors,
                                  strategies=strategies, tol=tol, max_iter=max_iter, nugget=nugget)
    for r in runs.values():
        cm.print_iterations(r, "err_rms")
    cm.print_runs(runs)
    print(f"(RMS / max: absolute, the L2 / Linf errors of Chen et al.; paper, M = {PAPER['M']}, mean of "
          f"10 draws: L2 = {PAPER['rms']:.2e}, Linf = {PAPER['max']:.2e})")

    ps.apply()
    labelled = {cm.STRATEGY_LABEL[s]: r for s, r in runs.items() if r.ok}
    title = rf"Burgers, $\nu = {nu:g}$ (Chen et al.): {setting_label()}"
    figs = {}
    if labelled:
        figs["solution"] = cp.plot_burgers_solution(labelled, problem, nu, title, n_plot_x, n_plot_t, slice_times)
        figs["loss"] = cp.plot_loss_history(labelled, title)
        figs["gauss_newton"] = cp.plot_gauss_newton(labelled, title, "err_rms",
                                                    r"$\|s_u - u^*\|_{\mathrm{test}}$ (RMS)")
    save_as = None
    if save_figures:
        pts = f"M{M}_seed{seed}" if sampling == "random" else f"grid{n_space}x{n_time}"
        save_as = os.path.join(output_dir, f"chen_{family}_{pts}_eu{eps_u:g}_et{eps_t:g}")
    cp.finish(figs, save_as)
    return runs


if __name__ == "__main__":
    run()
