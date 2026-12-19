"""
Experiment: full collocation of the stationary Stokes problem with a localized vortex (one velocity
kernel; the problem of examples/greedy/stokes).

    -nu Delta u + grad p = f,   div u = 0   in (0,1)^2,  nu = 1,
    u = 0 on the boundary,

Reference solution (examples/common/flow_problems.StokesVortex):
    q(t) = t^2 (1-t)^2,   E(x) = exp(-gamma ((x1-a)^2 + (x2-b)^2)),   psi = q(x1) q(x2) E,
    u*(x) = C_u (d_2 psi, -d_1 psi),   p*(x) = C_p (x1-a) E,
    f = -nu Delta u* + grad p*,
    gamma and the center (a, b) in the settings below (gamma = 50, (a, b) = (0.5, 0.5), as in the
    greedy experiment). Default normalization: ||u*||_inf = ||p*||_inf = 1.

Velocity kernels W (joint kernel diag(W, phi_p), as in the greedy experiment):
    DIAG  W = phi I_2           div u = 0 collocated at X_D = X_L
    DIFF  W = Phi_diff[phi]     divergence-free (Matern: order 4.5, C^6, for velocity and pressure)
    DIV   W = Phi_div[phi]      divergence-free
Points: the n x n grid of [0,1]^2 (X_L interior, X_B boundary). Test mesh and error measures
(Err_u, Err_p, Err_div = max |div s_u|) as in the greedy experiment.

Run with:  python stokes_collocation.py
Nothing is written unless save_figures is set; the shared driver is
examples/common/collocation_model.py (figures: collocation_plots.py).
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import os

import collocation_model as cm
import collocation_plots as cp
import plot_style as ps
from flow_problems import StokesVortex

# ============================== settings =================================
gamma = 50                       # vortex sharpness (width ~ 1/sqrt(2 gamma))
center = (0.5, 0.5)              # vortex center (a, b)
C_u = None                       # velocity amplitude; None: ||u||_inf = 1
C_p = None                       # pressure amplitude; None: sqrt(2 gamma e), ||p||_inf = 1
kernel = "DIV"                   # velocity kernel: "DIAG", "DIFF", "DIV"
family = "Gaussian"              # generator family: "Gaussian" or "Matern" (velocity and pressure)

# Kernel shape parameters (eps_u, eps_p) of phi_u(eps_u r), phi_p(eps_p r): the values of the greedy
# experiment (examples/greedy/stokes/stokes_greedy.py, chosen there for gamma = 50, (a, b) =
# (0.5, 0.5), M_max = 500 on the 100 x 100 candidate grid). With them the Gaussian Gram matrices
# are numerically singular beyond n = 23 (DIAG, DIV) or n = 22 (DIFF); the Matern ones work up to
# n = 26 at least.
shape_parameters = {
    ("Gaussian", "DIAG"): (6.5, 7.5),
    ("Gaussian", "DIFF"): (5.5, 7.5),
    ("Gaussian", "DIV"):  (6.75, 7.25),
    ("Matern",   "DIAG"): (1.5, 3.5),
    ("Matern",   "DIFF"): (3.0, 17.0),
    ("Matern",   "DIV"):  (3.75, 11.0),
}
eps_u, eps_p = shape_parameters[family, kernel]

n = 16                   # collocation grid n x n on [0,1]^2 (h = 1/(n-1)); M = 512 for DIFF / DIV
nugget = 0.0             # absolute nugget: K_Lambda + nugget I (zero = the thesis)

n_test = 100             # test mesh n x n (incl. boundary), as in the greedy experiment
n_plot = 161             # plot grid of the solution fields

# Optional: save the figures to output/<name>_*.{pdf,png} instead of showing them.
save_figures = False
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
# =========================================================================

problem = StokesVortex(gamma=gamma, a=center[0], b=center[1], C_u=C_u, C_p=C_p)


def run():
    """Full collocation with the selected kernel; returns the CollocationRun."""
    print(f"Stokes vortex, gamma = {gamma:g}, (a, b) = {center}\n"
          f"{kernel}: {family}, eps_u = {eps_u:g}, eps_p = {eps_p:g}\n"
          f"collocation grid {n}^2, test mesh {n_test}^2")
    errors = cm.CollocationErrors(problem.test_set(n_test), problem.u_exact, problem.p_exact, divergence=True)
    K = cm.build_kernel(2, family, eps_u, problem.nu, kernel, eps_p=eps_p)
    XL, XB = problem.collocation_points(n)
    result = cm.solve_stokes(K, problem.f_func, problem.u_exact, XL, XB, errors,
                             XD=XL if kernel == "DIAG" else None, nugget=nugget, label=f"{kernel}, n = {n}")
    cm.print_runs({result.label: result}, columns=cm.ERROR_COLUMNS[:3])

    figs = {}
    if result.ok:
        ps.apply()
        label = cm.kernel_label(family, kernel, 2, dict(u=eps_u, p=eps_p))
        figs["fields"] = cp.plot_fields_2d(result, problem,
                                           rf"Stokes vortex $\gamma = {gamma:g}$, {label}, ${n} \times {n}$ grid",
                                           n_plot)
    save_as = (os.path.join(output_dir, f"gamma{gamma:g}_{kernel}_{family}_eu{eps_u:g}_ep{eps_p:g}_n{n}")
               if save_figures else None)
    cp.finish(figs, save_as)
    return result


if __name__ == "__main__":
    run()
