"""
Shared driver for the Stokes, Burgers and Navier--Stokes example scripts.

Every example in this folder is a thin, editable script: it fixes the
problem (domain, viscosity, data functions, exact or reference solution) and
a small block of settings (kernel, shape parameters, point counts), then uses
the functions in this module to

    kernel = flow_model.build_kernel(...)          # joint velocity--pressure kernel
    result = flow_model.run_gauss_newton(...)      # nonlinear problems only
    flow_model.relative_error(...), flow_model.pressure_error(...)

Errors are measured on an evaluation grid that is independent of the
collocation points. The pressure is only determined up to an additive constant
(a function of time for unsteady problems), so pressure errors are computed
after removing the spatial mean of the pressure difference.

Plotting and videos are in ``flow_plots.py``.
"""

import os
import sys
from time import time

import numpy as np

# Make the core package in ../../src importable (examples/common -> repository root -> src).
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import kernels  # noqa: E402
import grids  # noqa: E402
from stokes import StokesCollocation  # noqa: E402
from navier_stokes import NavierStokesRecovery  # noqa: E402


GENERATORS = ("Gaussian", "Matern")      # radial generators of the thesis (kernels.PROFILE_CLASSES)

GAUSS_NEWTON_LABEL = {
    "full": "full steps alpha = 1, z~^(0) = 0",
    "armijo": "Armijo backtracking, z~^(0) = 0",
    "armijo_linear": "Armijo backtracking, z~^(0) = linear recovery",
}


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_kernel(velocity_kernel, dim, ep_space, nu, ep_pressure=None, pressure=True,
                 ep_time=None, generator="Gaussian"):
    """Joint kernel K = psi(t - t') diag(W(x - x'), varphi_p(x - x')) for velocity and pressure.

    velocity_kernel : "diagonal" (componentwise, W = varphi_u I_d) or
                      "divfree" (projected divergence-free kernel, W = Phi_div).
    dim             : spatial dimension d.
    ep_space        : shape parameter of the velocity generator varphi_u.
    nu              : viscosity.
    ep_pressure     : shape parameter of the pressure kernel varphi_p (default: ep_space).
    pressure        : if False, there is no pressure unknown (Burgers).
    ep_time         : shape parameter of the temporal factor psi; None for stationary problems.
    generator       : "Gaussian" or "Matern" (minimal order tau = (d+5)/2 of the thesis); the
                      same family is used for varphi_u, varphi_p and psi (dimension 1).
    """
    if ep_pressure is None:
        ep_pressure = ep_space
    velocity = kernels.make_velocity_kernel(velocity_kernel, kernels.make_profile(generator, dim, ep_space))
    pressure_kernel = None
    if pressure:
        pressure_kernel = kernels.RadialScalarKernel(kernels.make_profile(generator, dim, ep_pressure))
    time_kernel = None
    if ep_time is not None:
        time_kernel = kernels.make_profile(generator, 1, ep_time)
    return kernels.VelocityPressureKernel(velocity, pressure_kernel, time_kernel, nu=nu)


def cell_centres(lo, hi, n):
    """Centres of n equal cells of [lo, hi] (never on a collocation grid line)."""
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n


def at_time(t, X):
    """Space--time points (t, x) for a fixed time t and spatial points X."""
    return np.column_stack([np.full(len(X), t), X])


def evaluate_in_chunks(func, X, chunk=2000):
    """func(X) evaluated in chunks of rows (keeps the kernel blocks small)."""
    X = np.asarray(X)
    return np.concatenate([func(X[i:i + chunk]) for i in range(0, len(X), chunk)], axis=0)


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
def run_gauss_newton(model, strategy, tol, max_iter, callback=None):
    """Solve a nonlinear recovery problem by Gauss--Newton and report the run.

    strategy : "full"          full Gauss--Newton steps (alpha = 1) from z~^(0) = 0,
               "armijo"        Armijo backtracking on the merit function Phi from z~^(0) = 0,
               "armijo_linear" Armijo backtracking started at the linear recovery
                               (the first full Gauss--Newton iterate z~^(1)).
    tol      : epsilon in the stopping test ||Delta_k|| <= epsilon (1 + ||z~^(k)||).
    max_iter : maximal number of iterations k_max.
    callback : optional callback(k, z~^(k)), called for every iterate.
    Returns (result, elapsed seconds).
    """
    start = time()
    if strategy == "armijo_linear":
        zt0 = model.first_linear_solve()[1]
        result = model.solve(mode="armijo", zt0=zt0, tol=tol, max_iter=max_iter, callback=callback)
    else:
        result = model.solve(mode=strategy, tol=tol, max_iter=max_iter, callback=callback)
    elapsed = time() - start
    print(f"Gauss--Newton ({GAUSS_NEWTON_LABEL[strategy]}): {result.termination} after "
          f"{result.n_iter} iterations ({result.backtracks} backtracking steps), "
          f"took {elapsed:.2f} seconds.")
    return result, elapsed


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
def relative_error(U, U_ref):
    """Relative L2 error ||U - U_ref|| / ||U_ref|| over all entries."""
    return float(np.linalg.norm(U - U_ref) / np.linalg.norm(U_ref))


def pressure_error(p, p_ref, groups=None):
    """Relative L2 pressure error after removing the mean of p - p_ref.

    groups: optional list of index arrays (one per evaluation time); the mean
    is then removed separately in every group.
    """
    p, p_ref = np.ravel(p), np.ravel(p_ref)
    if groups is None:
        groups = [np.arange(p.size)]
    err_sq, ref_sq = 0.0, 0.0
    for idx in groups:
        dp = p[idx] - p_ref[idx]
        dp = dp - dp.mean()
        pr = p_ref[idx] - p_ref[idx].mean()
        err_sq += dp @ dp
        ref_sq += pr @ pr
    return float(np.sqrt(err_sq / ref_sq))


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def print_points(**counts):
    """Print the number of collocation points per class."""
    total = sum(counts.values())
    parts = ", ".join(f"{name.replace('_', ' ').capitalize()} points: {n}" for name, n in counts.items())
    print(f"Total number of collocation points created: {total}")
    print(parts)


def print_iterations(result, errors=None):
    """Table of the Gauss--Newton iterations (first 6 and last 4 if there are more than 12)."""
    history = result.history
    if len(history) > 12:
        history = history[:6] + history[-4:]
    header = f"  {'k':>4} {'Phi(z~^(k))':>18} {'||Delta_k||':>11} {'alpha':>10}"
    print(header + (f" {'rel. error':>10}" if errors is not None else ""))
    for h in history:
        row = f"  {h['iter']:>4} {h['merit']:>18.10e} {h['step_norm']:>11.3e} {h['alpha']:>10.3e}"
        if errors is not None:
            row += f" {errors[h['iter']]:>10.3e}"
        print(row)


def print_residuals(residuals):
    """Max-norm residuals of the collocation conditions at the collocation points."""
    print("Collocation residuals (max abs): "
          + ", ".join(f"{name} {value:.2e}" for name, value in residuals.items()))
