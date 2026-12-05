r"""
Minimum-norm (symmetric) kernel collocation for the Stokes equations.

Stationary problem (thesis Section "Optimal Recovery for the Stokes Equations"):
    -nu Delta u + grad p = f   in Omega,
                 div u = 0     in Omega,
                     u = g     on dOmega.
Unsteady problem (the linear part of the Navier--Stokes collocation):
    d_t u - nu Delta u + grad p = f in Omega_T,  div u = 0,  u = g on Sigma_T,  u(0) = u0.

Functional family Lambda = (Lambda_L, Lambda_B, [Lambda_B0], [Lambda_D]); the
divergence rows are only used for the componentwise (diagonal) velocity kernel,
since every divergence functional vanishes for the divergence-free kernel.
Momentum and divergence points may coincide.
"""

import numpy as np

import kernels
from optimal_recovery import FunctionalGroup, SPDSolver, assemble_gram, evaluate_expansion


def _values(func, X, d):
    return np.asarray(func(X), dtype=float).reshape(len(X), d)


class KernelExpansionModel:
    """Common evaluation interface for fitted velocity--pressure expansions."""

    kernel: kernels.VelocityPressureKernel
    groups: list
    coeffs: np.ndarray

    def _check_fitted(self):
        if self.coeffs is None:
            raise ValueError("Model is not fitted yet.")

    def apply(self, ftype, X):
        """Apply a functional type ('L', 'V', 'D', 'G', 'P') at points X to the fitted field."""
        self._check_fitted()
        return evaluate_expansion(self.kernel, ftype, X, self.groups, self.coeffs)

    def evaluation_matrix(self, ftype, X):
        """Matrix E with apply(ftype, X) = E @ coeffs (rows by point, then component).

        Useful to evaluate many coefficient vectors (e.g. Gauss--Newton iterates)
        at the same points.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.hstack([self.kernel.block(ftype, X, g.ftype, g.points, col_mask=g.mask)
                          for g in self.groups if g.size > 0])

    def velocity(self, X):
        return self.apply("V", X).reshape(-1, self.kernel.dim)

    def pressure(self, X):
        return self.apply("P", X)

    def divergence(self, X):
        return self.apply("D", X)

    def gradient(self, X):
        """Velocity Jacobian, shape (N, d, d) with entry [i, k] = d_k u_i."""
        d = self.kernel.dim
        return self.apply("G", X).reshape(-1, d, d)

    def momentum(self, X):
        """Linear momentum operator (d_t) u - nu Delta u + grad p, shape (N, d)."""
        return self.apply("L", X).reshape(-1, self.kernel.dim)


class StokesCollocation(KernelExpansionModel):
    """Generalized interpolation for the stationary or unsteady Stokes problem.

    kernel            : kernels.VelocityPressureKernel (time_kernel=None: stationary).
    f_func, g_func    : forcing and boundary velocity, X -> (N, d).
    momentum_points   : X_L (interior points, rows x or (t, x)).
    boundary_points   : X_B (spatial boundary / lateral boundary).
    divergence_points : X_D (only for the diagonal kernel; may coincide with X_L).
    initial_points, u0_func : X_B0 and initial velocity (unsteady only).
    nugget            : optional relative regularization of the Cholesky factorization.
    """

    def __init__(self, kernel, f_func, g_func, momentum_points, boundary_points,
                 divergence_points=None, initial_points=None, u0_func=None, nugget=0.0):
        self.kernel = kernel
        self.f_func, self.g_func, self.u0_func = f_func, g_func, u0_func
        self.nugget = nugget
        if kernel.divergence_free and divergence_points is not None and len(divergence_points):
            raise ValueError("Divergence functionals vanish for the divergence-free kernel; "
                             "pass divergence_points=None (N_D = 0).")
        if kernel.has_time and (initial_points is None or u0_func is None):
            raise ValueError("The unsteady problem needs initial_points and u0_func.")
        groups = [FunctionalGroup("L", momentum_points, "L"),
                  FunctionalGroup("V", boundary_points, "B")]
        if kernel.has_time:
            groups.append(FunctionalGroup("V", initial_points, "B0"))
        if divergence_points is not None and len(divergence_points):
            groups.append(FunctionalGroup("D", divergence_points, "D"))
        self.groups = groups
        self.coeffs = None
        self.K = None
        self.solver = None

    def group(self, name):
        for g in self.groups:
            if g.name == name:
                return g
        return None

    def data_vector(self):
        """Right-hand side b = (f(X_L), g(X_B), [u0(X_B0)], [0]) in functional order."""
        d = self.kernel.dim
        parts = []
        for g in self.groups:
            if g.name == "L":
                parts.append(_values(self.f_func, g.points, d).ravel())
            elif g.name == "B":
                parts.append(_values(self.g_func, g.points, d).ravel())
            elif g.name == "B0":
                parts.append(_values(self.u0_func, g.points, d).ravel())
            elif g.name == "D":
                parts.append(np.zeros(len(g.points)))
        return np.concatenate(parts)

    def fit(self):
        self.K = assemble_gram(self.kernel, self.groups)
        self.b = self.data_vector()
        self.solver = SPDSolver(self.K, nugget=self.nugget)
        self.coeffs = self.solver.solve(self.b)
        return self

    def collocation_residuals(self):
        """Max-norm residuals of the collocation conditions at the collocation points."""
        self._check_fitted()
        d = self.kernel.dim
        res = {}
        for g in self.groups:
            if g.name == "L":
                res["momentum"] = np.abs(self.momentum(g.points) - _values(self.f_func, g.points, d)).max()
            elif g.name == "B":
                res["boundary"] = np.abs(self.velocity(g.points) - _values(self.g_func, g.points, d)).max()
            elif g.name == "B0":
                res["initial"] = np.abs(self.velocity(g.points) - _values(self.u0_func, g.points, d)).max()
            elif g.name == "D":
                res["divergence"] = np.abs(self.divergence(g.points)).max()
        return res
