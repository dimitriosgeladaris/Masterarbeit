"""
Study: Gauss--Newton strategies for the viscous Burgers equation.

Same problem, discretization and kernels as burgers_1d.py (both radial generators of the
thesis, Gaussian and Matern of minimal order, with the shape parameters of burgers_1d.py),
for several viscosities nu. Each (generator, nu) uses one Gram matrix K_Lambda and its
Cholesky factor for the strategies

    "full"          full steps alpha = 1 from z~^(0) = 0,
    "armijo"        Armijo backtracking on Phi(z~) = rho(z~)^T K^{-1} rho(z~) from
                    z~^(0) = 0 (Algorithm "Gauss--Newton iteration with Armijo
                    backtracking for the reduced recovery problem"),
    "armijo_linear" Armijo backtracking started at the linear recovery z~^(1)
                    (the first full Gauss--Newton iterate).

Reported per (generator, nu, strategy): termination, accepted steps, backtracking steps,
time, final merit, relative error of s_{u,M} against the Cole--Hopf reference,
and the distance of z~ to the full-step solution. A line-search diagnostic
evaluates Phi(alpha Delta_0) / Phi(0) along the first Gauss--Newton step from
z~^(0) = 0.

Run with:  python burgers_gn_comparison.py
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

import numpy as np

import burgers_1d
import flow_model
import flow_plots
from burgers_reference import check_reference
from optimal_recovery import gauss_newton_step

# ============================== settings =================================
viscosities = [0.1, 0.05, 0.02, 0.01]
strategies = ["full", "armijo"]   # see the docstring ("armijo_linear" available, off: z~^(0) = 0 only)
max_iter = 500           # maximal number of Gauss--Newton iterations k_max
# The discretization and kernels (n_space, n_time, generators, shape_parameters, tol,
# grids) are taken from the settings block of burgers_1d.py.

verify_reference = True  # check the Cole--Hopf reference against an independent solver
save_figures = True      # save the figures to examples/collocation/figures
make_video = True        # write a video of the solutions for all viscosities
# =========================================================================


def line_search_profile(model, alphas):
    """Phi(alpha Delta_0) / Phi(0) along the first Gauss--Newton step from z~^(0) = 0."""
    z0 = np.zeros(model.M - model.n)
    delta = gauss_newton_step(model, z0)[0]
    return np.array([model.merit(alpha * delta) for alpha in alphas]) / model.merit(z0)


def run_viscosity(nu, alphas, generator):
    """All strategies for one viscosity and generator; returns (runs, line-search data, model)."""
    print(f"\n--------------------------- nu = {nu:g}, {generator} ---------------------------")
    if verify_reference and generator == burgers_1d.generators[0]:
        check_reference(nu)
    t_eval, x_eval, points = burgers_1d.evaluation_grid()
    u_ref = burgers_1d.reference(t_eval, x_eval, nu).ravel()
    model = burgers_1d.build_problem(nu, generator)

    runs = {}
    for strategy in strategies:
        result, errors, elapsed = burgers_1d.solve_tracked(model, strategy, u_ref, points, max_iter)
        runs[strategy] = dict(result=result, errors=errors, time=elapsed, error=errors[-1])

    ratio = line_search_profile(model, alphas)
    first = runs["armijo"]["result"].history[0] if "armijo" in runs else None
    linesearch = dict(alpha=alphas, ratio=ratio,
                      accepted=first["alpha"] if first else None,
                      accepted_ratio=first["merit_new"] / first["merit"] if first else None)
    k = np.argmin(ratio)
    print(f"Merit along Delta_0: min Phi(alpha Delta_0)/Phi(0) = {ratio[k]:.3f} at alpha = {alphas[k]:.3g}, "
          f"Phi(Delta_0)/Phi(0) = {ratio[np.argmin(np.abs(alphas - 1))]:.3e}")
    return runs, linesearch, model


def print_table(study, generator):
    print(f"\nGenerator: {generator}")
    print("=" * 122)
    print(f"{'nu':>6} {'strategy':<14} {'termination':<16} {'steps':>6} {'backtr.':>8} {'time [s]':>9} "
          f"{'final Phi':>12} {'max Phi':>10} {'rel. error':>11} {'|z~ - z~_full|/|z~_full|':>24}")
    print("-" * 122)
    for nu, runs in study.items():
        z_full = runs["full"]["result"].z_tilde if "full" in runs else None
        for strategy, run in runs.items():
            result = run["result"]
            run["dz"] = np.nan
            if z_full is not None:
                run["dz"] = np.linalg.norm(result.z_tilde - z_full) / np.linalg.norm(z_full)
            print(f"{nu:>6g} {strategy:<14} {result.termination:<16} {result.n_iter:>6d} "
                  f"{result.backtracks:>8d} {run['time']:>9.2f} {result.merits[-1]:>12.5e} "
                  f"{result.merits.max():>10.2e} {run['error']:>11.3e} {run['dz']:>24.2e}")
    print("=" * 122)


def converged_coefficients(runs):
    """Coefficients of the first converged strategy (all converged strategies agree)."""
    for run in runs.values():
        if run["result"].converged:
            return run["result"].coeffs
    return next(iter(runs.values()))["result"].coeffs


def make_solution_video(models, study, generator):
    """Video of s_{u,M} (solid) and the Cole--Hopf reference (dashed) for every viscosity."""
    d = burgers_1d.domain
    t = np.linspace(d["t_min"], d["t_max"], burgers_1d.N_pred_t)
    x = np.linspace(d["x_min"], d["x_max"], burgers_1d.N_pred_x)
    T, X = np.meshgrid(t, x, indexing="ij")
    points = np.column_stack([T.ravel(), X.ravel()])
    lines = []
    for i, (nu, model) in enumerate(models.items()):
        model.coeffs = converged_coefficients(study[nu])
        U = flow_model.evaluate_in_chunks(model.velocity, points).reshape(T.shape)
        lines.append((U, rf"Prediction $\nu$ = {nu:g}", dict(color=f"C{i}", linewidth=2)))
        reference_label = "Reference (Cole--Hopf, dashed)" if i == 0 else None
        lines.append((burgers_1d.reference(t, x, nu), reference_label,
                      dict(color=f"C{i}", linestyle="--", linewidth=0.8)))
    flow_plots.video_1d(t, x, lines, "Burgers equation solution for different viscosities "
                        f"({flow_plots.GENERATOR_LABEL[generator]})",
                        flow_plots.figure_name("burgers_gn_comparison_solutions", generator))


def run():
    for strategy in strategies:
        if strategy not in flow_model.GAUSS_NEWTON_LABEL:
            raise ValueError(f"Unknown strategy '{strategy}'. Use {', '.join(flow_model.GAUSS_NEWTON_LABEL)}.")
    alphas = np.logspace(-4, 0.3, 80)
    studies, linesearches = {}, {}
    for generator in burgers_1d.generators:
        study, linesearch, models = {}, {}, {}
        for nu in viscosities:
            study[nu], linesearch[nu], models[nu] = run_viscosity(nu, alphas, generator)
        print_table(study, generator)
        studies[generator], linesearches[generator] = study, linesearch

        label = f" ({flow_plots.GENERATOR_LABEL[generator]})"
        name = lambda base: flow_plots.figure_name(base, generator)
        flow_plots.finish(flow_plots.plot_gn_histories(study, label),
                          name("burgers_gn_comparison_histories"), save_figures)
        flow_plots.finish(flow_plots.plot_gn_summary(study, linesearch, label),
                          name("burgers_gn_comparison_summary"), save_figures)
        if make_video:
            make_solution_video(models, study, generator)
    return studies, linesearches


if __name__ == "__main__":
    run()
