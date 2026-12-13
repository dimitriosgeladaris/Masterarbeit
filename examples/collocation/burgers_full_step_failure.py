"""
Side experiment: search for Burgers problems where full Gauss--Newton steps fail
but Armijo backtracking converges.

Problem of burgers_1d.py with a scaled initial value u(0, x) = -A sin(pi x) on
[-1, 1] x [0, 1], u(t, +-1) = 0. Scanned: amplitude A, viscosity nu, grid size
and generator (shape parameters of burgers_1d.py). For each case "full" and
"armijo" (both from z~^(0) = 0, core solver ``optimal_recovery.gauss_newton``)
are run on the same assembled problem.

Reference: if u solves Burgers with viscosity nu / A and u(0, x) = -sin(pi x),
then v(t, x) = A u(A t, x) solves it with viscosity nu and v(0, x) = -A sin(pi x),
so the Cole--Hopf solution of burgers_reference.py is reused.

A case is reported as a "full-step failure" if full steps do not converge
(max_iter / nonfinite / exception) or end with a relative error > 2x that of
Armijo, while Armijo converges.

Run with:  python burgers_full_step_failure.py
"""

import _paths  # noqa: F401  (examples/common and src on sys.path)

from time import perf_counter

import numpy as np

import flow_model
import burgers_1d
from burgers_reference import cole_hopf
from flow_model import grids, NavierStokesRecovery
from optimal_recovery import gauss_newton

# ============================== settings =================================
amplitudes = [1.0, 2.0, 4.0]
viscosities = [0.1, 0.02, 0.005]
grid_sizes = [(31, 15), (16, 8)]          # (n_space, n_time)
generators = ["Gaussian", "Matern"]
shape_parameters = burgers_1d.shape_parameters
tol = 1e-8
max_iter = 500
N_eval_x, N_eval_t = 100, 20
# =========================================================================

domain = burgers_1d.domain


def reference(T, X, amplitude, nu):
    return amplitude * cole_hopf(amplitude * T, X, nu / amplitude)


def build_problem(amplitude, nu, generator, n_space, n_time):
    X_L, X_B, X_B0 = grids.space_time_cylinder([domain["x_min"]], [domain["x_max"]], n_space, n_time,
                                               domain["t_max"], t_min=domain["t_min"])
    kernel = flow_model.build_kernel("diagonal", 1, nu=nu, pressure=False, generator=generator,
                                     **shape_parameters[generator])
    u0 = lambda X: -amplitude * np.sin(np.pi * X[:, 1:2])  # noqa: E731
    zero = lambda X: np.zeros((len(X), 1))  # noqa: E731
    return NavierStokesRecovery(kernel, zero, zero, u0, X_L, X_B, X_B0).assemble()


def run_case(amplitude, nu, generator, n_space, n_time):
    model = build_problem(amplitude, nu, generator, n_space, n_time)
    t = flow_model.cell_centres(domain["t_min"], domain["t_max"], N_eval_t)
    x = flow_model.cell_centres(domain["x_min"], domain["x_max"], N_eval_x)
    T, X = np.meshgrid(t, x, indexing="ij")
    points = np.column_stack([T.ravel(), X.ravel()])
    u_ref = reference(T, X, amplitude, nu).ravel()
    E = model.evaluation_matrix("V", points)
    out = {}
    for mode in ("full", "armijo"):
        start = perf_counter()
        try:
            r = gauss_newton(model, mode=mode, tol=tol, max_iter=max_iter)
            u = E @ r.coeffs
            err = flow_model.relative_error(u, u_ref) if np.all(np.isfinite(u)) else np.inf
            out[mode] = dict(term=r.termination, it=r.n_iter, err=err, ok=r.converged,
                             max_phi=float(np.nanmax(r.merits)), time=perf_counter() - start)
        except Exception as exc:  # e.g. Cholesky failure of a linearized system
            out[mode] = dict(term=f"error: {type(exc).__name__}", it=-1, err=np.inf, ok=False,
                             max_phi=np.nan, time=perf_counter() - start)
    return out


def is_full_failure(out):
    f, a = out["full"], out["armijo"]
    return a["ok"] and (not f["ok"] or f["err"] > 2 * a["err"])


def run():
    rows = []
    print(f"{'A':>4} {'nu':>6} {'grid':>7} {'gen':<9} | {'full':<34} | {'armijo':<34} | flag")
    for generator in generators:
        for (n_space, n_time) in grid_sizes:
            for amplitude in amplitudes:
                for nu in viscosities:
                    out = run_case(amplitude, nu, generator, n_space, n_time)
                    flag = "FULL FAILS" if is_full_failure(out) else ""
                    cell = lambda r: f"{r['term'][:16]:<16} {r['it']:>4} it e={r['err']:.2e}"  # noqa: E731
                    print(f"{amplitude:>4g} {nu:>6g} {n_space:>3}x{n_time:<3} {generator:<9} | "
                          f"{cell(out['full']):<34} | {cell(out['armijo']):<34} | {flag}", flush=True)
                    rows.append((amplitude, nu, n_space, n_time, generator, out))
    return rows


if __name__ == "__main__":
    run()
