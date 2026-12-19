r"""
Minimum-norm kernel collocation for the Stokes equations (thesis Section sec:stokes).

Idea
----
The stationary Stokes problem (eqs. stokes_momentum - stokes_boundary)

    -nu Delta u + grad p = f   in Omega,
                 div u = 0     in Omega,
                     u = g     on dOmega,

is imposed at collocation points X_L, X_B, X_D by the functionals of
eq. stokes_functionals, collected in the ordered family (eq. stokes_functional_family)

    Lambda_M = (Lambda_L, Lambda_B, Lambda_D),   ordered by type, then point, then component.

The recovery (eq. stokes_recovery) is linear: the minimum-norm s_M with lambda(s_M) = b_lambda
is the generalized interpolant (eqs. stokes_generalized_system, stokes_explicit_interpolant)

    s_M = sum_j alpha_j lambda_j^y K(., y),   K_Lambda alpha = b_lambda   (Theorem gi_minimum),

with the joint velocity--pressure kernel K = diag(K_u, k_p) (eq. stokes_joint_kernel). So
this module only assembles K_Lambda and b_lambda and solves one s.p.d. system; the Gram
blocks (eqs. stokes_block_system, stokes_block_entries) come from kernels.py.

Divergence functionals: for the componentwise kernel K_u = varphi_u I_d
(Section subsec:stokes_diagonal) they impose div u = 0 at X_D; X_D may coincide with X_L.
For the divergence-free kernel (Section subsec:stokes_divfree) div u = 0 holds on the whole
native space, so N_D = 0 and Lambda_D is omitted (eq. stokes_divfree_block_system).

Structure
---------
1. KernelExpansionModel: evaluates a fitted expansion s = sum_j alpha_j v_{lambda_j}
   (velocity, pressure, divergence, gradient, linear momentum). Shared with
   navier_stokes.NavierStokesRecovery.
2. StokesCollocation: family Lambda_M, data b_lambda, Gram matrix and solve.

Notation (code -> thesis)
-------------------------
groups 'L', 'B', 'D' -> Lambda_L, Lambda_B, Lambda_D;  K -> K_Lambda;  b -> b_lambda;
coeffs -> alpha;  ftype 'L' -> momentum functional -nu Delta u_i + d_i p (eq. stokes_functionals).

Additions to the thesis
-----------------------
* Unsteady Stokes (space--time kernel, extra group 'B0' for u(0) = u0):
      d_t u - nu Delta u + grad p = f in Omega_T,  div u = 0,  u = g on Sigma_T,  u(0) = u0.
  It is the linear part of the Navier--Stokes collocation, with the functionals of
  eq. ns_collocation_functionals and the order (Lt, B, B0, D) of eq. ns_functional_family.
  It equals the first Gauss--Newton solve from z~ = 0 (after eq. ns_newton_collocation).
* An optional nugget in the Cholesky factorization (zero by default, see SPDSolver).
* No pressure normalization is imposed: the minimum-norm interpolant is unique without it
  (Remark stokes_pressure).

Dimitrios Geladaris 12/2026
"""

import numpy as np

import kernels
from optimal_recovery import FunctionalGroup, SPDSolver, assemble_gram, evaluate_expansion, setup_groups


def _values(func, X, d):
    """Evaluate data f, g or u0 at the rows of X as an array (N, d)."""
    return np.asarray(func(X), dtype=float).reshape(len(X), d)


# =============================================================================
# 1. Evaluation of a fitted kernel expansion
# =============================================================================
class KernelExpansionModel:
    """Common evaluation interface for fitted velocity--pressure expansions.

    For s = sum_j alpha_j v_{lambda_j} and a functional mu at a point x,
    mu(s) = sum_j alpha_j mu^x lambda_j^y K(x, y) (Proposition riesz_matrix), i.e. one Gram
    block between mu and Lambda times alpha (optimal_recovery.evaluate_expansion).
    For the Stokes interpolant this is eq. stokes_explicit_interpolant and its derivatives.
    """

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
        """Velocity s_u(x), shape (N, d)."""
        return self.apply("V", X).reshape(-1, self.kernel.dim)

    def pressure(self, X):
        """Pressure s_p(x), shape (N,)."""
        return self.apply("P", X)

    def divergence(self, X):
        """div s_u(x), shape (N,)."""
        return self.apply("D", X)

    def gradient(self, X):
        """Velocity Jacobian, shape (N, d, d) with entry [i, k] = d_k u_i."""
        d = self.kernel.dim
        return self.apply("G", X).reshape(-1, d, d)

    def momentum(self, X):
        """Linear momentum operator (d_t) u - nu Delta u + grad p, shape (N, d)."""
        return self.apply("L", X).reshape(-1, self.kernel.dim)


# =============================================================================
# 2. Stokes collocation (Section sec:stokes_collocation)
# =============================================================================
class StokesCollocation(KernelExpansionModel):
    """Generalized interpolation for the stationary or unsteady Stokes problem.

    kernel            : kernels.VelocityPressureKernel (time_kernel=None: stationary).
    f_func, g_func    : forcing and boundary velocity, X -> (N, d).
    momentum_points   : X_L (interior points, rows x or (t, x)).
    boundary_points   : X_B (spatial boundary / lateral boundary).
    divergence_points : X_D (only for the componentwise kernel; may coincide with X_L).
    initial_points, u0_func : X_B0 and initial velocity (unsteady only).
    nugget            : optional regularization K_Lambda + nugget I (absolute) of the Cholesky
                        factorization (not in the thesis; zero by default).
    """

    def __init__(self, kernel, f_func, g_func, momentum_points, boundary_points,
                 divergence_points=None, initial_points=None, u0_func=None, nugget=0.0):
        self.kernel = kernel
        self.f_func, self.g_func, self.u0_func = f_func, g_func, u0_func
        self.nugget = nugget
        # For the divergence-free kernel every divergence functional is zero on the native
        # space; including it would make K_Lambda singular (Section subsec:stokes_interpolation).
        if kernel.divergence_free and divergence_points is not None and len(divergence_points):
            raise ValueError("Divergence functionals vanish for the divergence-free kernel; "
                             "pass divergence_points=None (N_D = 0).")
        if kernel.has_time and (initial_points is None or u0_func is None):
            raise ValueError("The unsteady problem needs initial_points and u0_func.")
        # Ordered family Lambda_M (eq. stokes_functional_family); unsteady: (Lt, B, B0, D).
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
        """The functional group with thesis label ``name`` ('L', 'B', 'B0', 'D'), or None."""
        for g in self.groups:
            if g.name == name:
                return g
        return None

    def data_vector(self):
        """Data b_lambda = (f(X_L), g(X_B), [u0(X_B0)], [0]) in functional order."""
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

    def fit(self, gram=None, solver=None):
        """Solve K_Lambda alpha = b_lambda (eq. stokes_generalized_system, Theorem gi_minimum).

        By default K_Lambda is assembled and factorized here. The greedy methods pass the
        Gram matrix (``gram``, in the order of ``self.groups``) and/or an existing
        factorization (``solver``, e.g. optimal_recovery.FactorSolver) instead.
        """
        if gram is None:
            self.K = assemble_gram(self.kernel, self.groups)
        else:
            setup_groups(self.kernel, self.groups)      # offsets and sizes of the groups
            self.K = gram
        self.b = self.data_vector()
        self.solver = SPDSolver(self.K, nugget=self.nugget) if solver is None else solver
        self.coeffs = self.solver.solve(self.b)
        return self

    def collocation_residuals(self):
        """Max-norm residuals of the collocation conditions at the collocation points.

        The interpolant satisfies them exactly, so these only measure round-off
        (a check of the linear solve).
        """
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
