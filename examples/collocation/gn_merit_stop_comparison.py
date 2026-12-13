"""
Side experiment: full Gauss--Newton steps with the merit-based stopping test.

In ``optimal_recovery.gauss_newton`` only mode 'armijo' can stop with 'converged_merit'
(-d <= merit_rtol max(Phi, 1), d = directional derivative of Phi along Delta); mode
'full' stops only when ||Delta|| <= tol (1 + ||z~||). In the default experiments the
Armijo runs with the Matern generator accept alpha = 1 in every step, so their iterates
coincide with the full-step iterates and the smaller iteration counts of Armijo come
import _paths  # noqa: F401  (examples/common and src on sys.path)

from this extra stopping test alone.

This script separates the two effects. ``gauss_newton_merit_stop`` is a copy of
``optimal_recovery.gauss_newton`` in which the merit test is applied in both modes
(the core solver is left unchanged). For every case it compares

    "full"        full steps alpha = 1, stop on ||Delta|| only (core solver),
    "full_merit"  full steps alpha = 1, stop on ||Delta|| or the merit test (this file),
    "armijo"      Armijo backtracking, stop on ||Delta|| or the merit test (core solver),

all from z~^(0) = 0, on the problems of burgers_1d.py / burgers_gn_comparison.py,
burgers_chen.py (uniform and random points) and navier_stokes_2d_taylor_green.py,
with the settings of those scripts. The table is printed and written to
examples/collocation/figures/gn_merit_stop_comparison.md.

Run with:  python gn_merit_stop_comparison.py      (several minutes)
"""

import os
from time import perf_counter

import numpy as np

import flow_model  # noqa: F401
import burgers_1d
import burgers_chen
import navier_stokes_2d_taylor_green as tg
from burgers_reference import cole_hopf
from optimal_recovery import GaussNewtonResult, gauss_newton, gauss_newton_step

# ============================== settings =================================
experiments = ["burgers", "chen", "taylor_green"]   # which problems to run
generators = ["Gaussian", "Matern"]
strategies = ["full", "full_merit", "armijo"]
burgers_viscosities = [0.1, 0.05, 0.02, 0.01]       # as in burgers_gn_comparison.py
burgers_max_iter = 500                              # as in burgers_gn_comparison.py
chen_samplings = ["uniform", "random"]
tg_kernels = ["diagonal", "divfree"]
merit_rtol = 1e-12                                  # default of optimal_recovery.gauss_newton
write_table = True                                  # write examples/collocation/figures/gn_merit_stop_comparison.md
# =========================================================================

TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures",
                          "gn_merit_stop_comparison.md")


def gauss_newton_merit_stop(problem, zt0=None, mode="full", tol=1e-8, max_iter=50,
                            sigma=1e-4, beta=0.5, max_backtracks=40, merit_rtol=1e-12,
                            callback=None):
    """``optimal_recovery.gauss_newton`` with the merit test 'converged_merit' in both modes.

    Identical to the core solver except that the test -d <= merit_rtol max(Phi, 1) is
    also applied for mode='full'.
    """
    if mode not in ("full", "armijo"):
        raise ValueError("mode must be 'full' or 'armijo'.")
    zt = np.zeros(problem.M - problem.n) if zt0 is None else np.array(zt0, dtype=float)
    phi = problem.merit(zt)
    history = []
    termination = "max_iter"
    t_start = perf_counter()
    if callback is not None:
        callback(0, zt)
    for k in range(max_iter):
        delta, c, b, _ = gauss_newton_step(problem, zt)
        step_norm = float(np.linalg.norm(delta))
        if not np.isfinite(step_norm):
            termination = "nonfinite"
            break
        if step_norm <= tol * (1.0 + np.linalg.norm(zt)):
            history.append(dict(iter=k, merit=phi, step_norm=step_norm, alpha=0.0,
                                backtracks=0, merit_new=phi, time=perf_counter() - t_start))
            termination = "converged"
            break
        alpha, n_bt = 1.0, 0
        dderiv = -2.0 * (phi - float(b @ c))
        if -dderiv <= merit_rtol * max(phi, 1.0):          # both modes (the only change)
            history.append(dict(iter=k, merit=phi, step_norm=step_norm, alpha=0.0,
                                backtracks=0, merit_new=phi, dderiv=dderiv,
                                time=perf_counter() - t_start))
            termination = "converged_merit"
            break
        phi_trial = problem.merit(zt + delta)
        if mode == "armijo":
            while not (np.isfinite(phi_trial) and phi_trial <= phi + sigma * alpha * dderiv):
                if n_bt >= max_backtracks:
                    break
                alpha *= beta
                n_bt += 1
                phi_trial = problem.merit(zt + alpha * delta)
            if not (np.isfinite(phi_trial) and phi_trial <= phi + sigma * alpha * dderiv):
                history.append(dict(iter=k, merit=phi, step_norm=step_norm, alpha=0.0,
                                    backtracks=n_bt, merit_new=phi, time=perf_counter() - t_start))
                termination = "line_search_failed"
                break
        zt = zt + alpha * delta
        history.append(dict(iter=k, merit=phi, step_norm=step_norm, alpha=alpha,
                            backtracks=n_bt, merit_new=phi_trial, dderiv=dderiv,
                            time=perf_counter() - t_start))
        if callback is not None:
            callback(k + 1, zt)
        phi = phi_trial
        if not np.isfinite(phi):
            termination = "nonfinite"
            break
    z = problem.rho(zt)
    coeffs = problem.K_solver.solve(z)
    n_iter = len([h for h in history if h["alpha"] > 0])
    return GaussNewtonResult(z_tilde=zt, z=z, coeffs=coeffs, termination=termination,
                             n_iter=n_iter, history=history)


def run_strategies(model, error_of, tol, max_iter):
    """All strategies on one assembled model. error_of(z~) is the relative L2 error of the
    field of z~. Returns {strategy: dict(result, time, error, best_error, dz)}."""
    runs = {}
    for strategy in strategies:
        errors = []
        track = lambda k, zt: errors.append(error_of(zt))  # noqa: E731
        start = perf_counter()
        if strategy == "full_merit":
            result = gauss_newton_merit_stop(model, mode="full", tol=tol, max_iter=max_iter,
                                             merit_rtol=merit_rtol, callback=track)
        else:
            result = gauss_newton(model, mode=strategy, tol=tol, max_iter=max_iter,
                                  merit_rtol=merit_rtol, callback=track)
        elapsed = perf_counter() - start
        runs[strategy] = dict(result=result, time=elapsed, error=errors[-1], best_error=min(errors))
        print(f"  {strategy:<11} {result.termination:<18} {result.n_iter:>5d} it "
              f"({result.backtracks} backtr.), {elapsed:7.2f} s, rel. error {errors[-1]:.3e}")
    z_ref = runs["full"]["result"].z_tilde
    for run in runs.values():
        run["dz"] = float(np.linalg.norm(run["result"].z_tilde - z_ref) / np.linalg.norm(z_ref))
    return runs


def field_error(model, E, u_ref):
    """error_of(z~): relative L2 error of E K^{-1} rho(z~) against u_ref."""
    return lambda zt: flow_model.relative_error(E @ model.K_solver.solve(model.rho(zt)), u_ref)


# ------------------------------------------------------------------ cases
def burgers_cases(generator):
    _, _, points = burgers_1d.evaluation_grid()
    t_eval, x_eval, _ = burgers_1d.evaluation_grid()
    for nu in burgers_viscosities:
        print(f"\nBurgers 31 x 15, {generator}, nu = {nu:g}")
        model = burgers_1d.build_problem(nu, generator)
        u_ref = burgers_1d.reference(t_eval, x_eval, nu).ravel()
        E = model.evaluation_matrix("V", points)
        yield (f"Burgers {burgers_1d.n_space} x {burgers_1d.n_time}, nu = {nu:g}",
               run_strategies(model, field_error(model, E, u_ref), burgers_1d.tol, burgers_max_iter))


def chen_cases(generator):
    for sampling in chen_samplings:
        print(f"\nChen et al. setting, {sampling} points, {generator}, nu = {burgers_chen.nu:g}")
        burgers_chen.sampling = sampling
        model = burgers_chen.build_problem(generator)[0]
        _, _, points = burgers_chen.grid(burgers_chen.N_eval_x, burgers_chen.N_eval_t, cell_centred=True)
        u_ref = cole_hopf(points[:, 0], points[:, 1], burgers_chen.nu)
        E = model.evaluation_matrix("V", points)
        yield (f"Chen et al., {sampling}, nu = {burgers_chen.nu:g}",
               run_strategies(model, field_error(model, E, u_ref), burgers_chen.tol, burgers_chen.max_iter))


def taylor_green_cases(generator):
    X_L, X_B, X_B0 = tg.collocation_points()
    _, xy = tg.spatial_grid(tg.N_eval, cell_centred=True)
    times = np.append(flow_model.cell_centres(tg.domain["t_min"], tg.domain["t_max"], tg.N_eval_t),
                      tg.domain["t_max"])
    X = np.vstack([flow_model.at_time(t, xy) for t in times])
    u_ref = tg.u_exact(X)
    for kernel_name in tg_kernels:
        print(f"\nTaylor--Green, {kernel_name}, {generator}")
        model = tg.build_problem(kernel_name, generator, X_L, X_B, X_B0)

        def error_of(zt):
            model.coeffs = model.K_solver.solve(model.rho(zt))
            return flow_model.relative_error(model.velocity(X), u_ref)

        name = "phi I" if kernel_name == "diagonal" else "Phi_div"
        yield f"Taylor--Green, {name}", run_strategies(model, error_of, tg.tol, tg.max_iter)


CASES = {"burgers": burgers_cases, "chen": chen_cases, "taylor_green": taylor_green_cases}


# ------------------------------------------------------------------ output
def table(rows):
    lines = ["| Case | Generator | full (tol only) | full + merit stop | Armijo | "
             "rel. L2 error full / full+merit / Armijo | max dz to full |",
             "|---|---|---|---|---|---|---|"]
    for case, generator, runs in rows:
        cells = []
        for s in strategies:
            r = runs[s]
            cells.append(f"{r['result'].n_iter} it, {r['time']:.2f} s, {r['result'].termination}")
        errs = " / ".join(f"{runs[s]['error']:.3e}" for s in strategies)
        dz = max(runs[s]["dz"] for s in strategies)
        lines.append(f"| {case} | {generator} | " + " | ".join(cells) + f" | {errs} | {dz:.1e} |")
    return "\n".join(lines)


def run():
    rows = []
    for experiment in experiments:
        for generator in generators:
            for case, runs in CASES[experiment](generator):
                rows.append((case, generator, runs))
    text = table(rows)
    print("\n" + text)
    if write_table:
        with open(TABLE_FILE, "w", encoding="utf-8") as f:
            f.write("# Full Gauss--Newton steps with the merit-based stop\n\n"
                    "Generated by `gn_merit_stop_comparison.py`. All runs start at z~ = 0; "
                    f"merit_rtol = {merit_rtol:g}. 'it' = accepted steps, times include the "
                    "per-iterate error evaluation. dz = |z~ - z~_full| / |z~_full|.\n\n")
            f.write(text + "\n")
        print(f"\nTable written to {TABLE_FILE}")
    return rows


if __name__ == "__main__":
    run()
