"""
Generalized interpolation and nonlinear optimal recovery (thesis Section
sec:generalized_recovery), shared by the Stokes, Navier--Stokes and Burgers solvers.

Idea
----
For an ordered family Lambda = (lambda_1, ..., lambda_M) of linearly independent
functionals, the generalized Gram matrix (eq. gi_gramian)

    K_Lambda = ( lambda_i^x lambda_j^y K(x, y) )_{i,j=1..M}

is s.p.d., and the minimum-norm interpolant of data z in R^M is (Theorem gi_minimum)

    s_z = sum_j a_j v_{lambda_j},   v_lambda = lambda^y K(., y),   K_Lambda a = z,
    ||s_z||^2_{H_K} = z^T K_Lambda^{-1} z.

Linear problems (Stokes, Section sec:stokes) only need this. Nonlinear constraints of the
partially affine form p(z) = z_0 + p~(z~) = r (eq. partially_affine) are eliminated by
z_0 = r - p~(z~) (eq. elimination), which leaves the unconstrained problem (eq. reduced)

    min_{z~}  Phi(z~) = ||rho(z~)||^2_{K_Lambda^{-1}},   rho(z~) = ( r - p~(z~), z~ ).

It is solved by Gauss--Newton with Armijo backtracking (Algorithm alg:gn_recovery). Each
step is itself a linear recovery with the linearized functionals A Lambda, A = [I_n  J_p~]
(Theorem gn_linear, Remark gn_comp). Hence K_Lambda is assembled and factorized once, and
every iteration only forms the n x n congruence A K_Lambda A^T (eq. congruence).

Structure
---------
1. Functional families and Gram matrices (Section subsec:generalized_interpolant_intro):
   FunctionalGroup, assemble_gram (K_Lambda) and evaluate_expansion (s = sum_j a_j v_j).
   Functionals, points and components are selected exclusively through
   kernels.VelocityPressureKernel.block.
2. SPDSolver: Cholesky factorization of K_Lambda (merit, final coefficients) and of
   A K_Lambda A^T (Gauss--Newton step). FactorSolver: the same interface for an inverse
   Cholesky factor that already exists in another ordering (the incremental factor of the
   greedy methods).
3. ReducedRecoveryProblem: rho, Phi, A K_Lambda A^T and z~_GN (Section
   sec:abstract_non_linear_recovery). Problem classes supply p~ and J_p~, e.g.
   navier_stokes.NavierStokesRecovery with p~ = P~ (eq. ns_reduced_recovery).
4. gauss_newton_step / gauss_newton: Algorithm alg:gn_recovery.

Notation (code -> thesis)
-------------------------
K -> K_Lambda,  P_tilde -> p~ (P~ in the Navier--Stokes section),  jacobian -> J_p~,
zt -> z~,  delta -> Delta z~,  b -> b^old (eq. lambda_lin),  c -> solution of
K^lin c = b^old,  dderiv -> d_k = grad Phi(z~)^T Delta z~ (left-hand side of eq. descent),
coeffs -> a = K_Lambda^{-1} rho(z~_out).

Additions to the thesis (numerical, not part of the theory)
-----------------------------------------------------------
* mode='full': step-length alpha = 1, i.e. the full update z~^GN after eq.
  gn_subproblem. Only used to compare with the Armijo variant of Algorithm alg:gn_recovery.
* Safeguards in gauss_newton: the stop 'converged_merit', a maximal number of
  backtracking steps and checks for non-finite values (see there).
* SPDSolver: symmetric diagonal scaling (does not change any result) and an optional
  nugget (changes the problem; zero by default).
* Nugget (not in the thesis): the problem classes put the regularized Gram matrix
  K_Lambda + eta I (absolute, eps of the Forschungsarbeit) into ``self.K``. Merit, linearized
  systems A (K_Lambda + eta I) A^T and z~^GN all use this one matrix, i.e. the iteration is
  Algorithm alg:gn_recovery for the kernel matrix K_Lambda + eta I, and Lemma gn_descent (the
  directional derivative used by the Armijo test) holds exactly. No second nugget is needed:
  A A^T = I + J J^T >= I gives A (K + eta I) A^T >= eta I.

Dimitrios Geladaris 12/2026
"""

from time import perf_counter
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp


# =============================================================================
# 1. Functional families and Gram matrices
# =============================================================================
# The thesis orders all functionals into one family Lambda = (lambda_1, ..., lambda_M).
# Here Lambda is a list of groups, each holding all functionals of one type (momentum,
# boundary values, divergence, ...) at a set of points. Its order fixes the order of
# the rows of K_Lambda, of the data z and of the coefficients a.


@dataclass
class FunctionalGroup:
    """A block of functionals of one type at a set of points.

    ftype : functional type of ``VelocityPressureKernel`` ('L', 'V', 'D', 'G', 'P').
    points: array (N, dim) or (N, 1 + dim) for space--time points (t, x).
    mask  : optional boolean array (N, q) of retained components (gradient sets J_j
            of Section subsec:ns_collocation).
    name  : thesis label of the family (e.g. 'Lt', 'B', 'B0', 'D', 'U', 'G').
    offset, size: position of the group in Lambda, set by ``setup_groups``.
    """

    ftype: str
    points: np.ndarray
    name: str = ""
    mask: np.ndarray = None
    offset: int = 0
    size: int = 0

    @property
    def slice(self):
        """Indices of the group in Lambda (rows of K_Lambda, entries of z and a)."""
        return slice(self.offset, self.offset + self.size)


def setup_groups(kernel, groups):
    """Compute sizes and offsets of an ordered family of functional groups.

    A group with q components per point contributes N q functionals, or only the
    retained ones if a mask is given. Returns M, the total number of functionals.
    """
    offset = 0
    for g in groups:
        g.points = np.atleast_2d(np.asarray(g.points, dtype=float))
        q = kernel.n_components(g.ftype)
        if g.mask is not None:
            g.mask = np.asarray(g.mask, dtype=bool).reshape(len(g.points), q)
            g.size = int(g.mask.sum())
        else:
            g.size = len(g.points) * q
        g.offset = offset
        offset += g.size
    return offset


def gram_block(kernel, g_row, g_col):
    """Gram block (lambda_i^x mu_j^y K(x, y))_{i,j} between two functional groups."""
    return kernel.block(g_row.ftype, g_row.points, g_col.ftype, g_col.points,
                        row_mask=g_row.mask, col_mask=g_col.mask)


def assemble_gram(kernel, groups, symmetric_fill=True):
    """Generalized Gram matrix K_Lambda of an ordered family of groups (eq. gi_gramian).

    K_Lambda is symmetric (Corollary gi_gramian). With ``symmetric_fill`` only the upper
    block triangle is evaluated and the lower part is filled by K_CA = K_AC^T.
    """
    M = setup_groups(kernel, groups)
    K = np.zeros((M, M))
    for a, ga in enumerate(groups):
        for c, gc in enumerate(groups):
            if symmetric_fill and c < a:
                continue
            B = gram_block(kernel, ga, gc)
            K[ga.slice, gc.slice] = B
            if symmetric_fill and c > a:
                K[gc.slice, ga.slice] = B.T
    return K


def evaluate_expansion(kernel, ftype, X, groups, coeffs):
    """Apply functionals of type ``ftype`` at points X to s = sum_j a_j v_{lambda_j}.

    Since v_{lambda_j} = lambda_j^y K(., y) (Proposition riesz_matrix), mu(s) is the row
    (mu^x lambda_j^y K(x, y))_j times a, i.e. a Gram block between mu and Lambda.
    This evaluates the interpolant of eq. gi_solution and its derivatives.
    Returns a flat vector ordered by point and component.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = np.zeros(len(X) * kernel.n_components(ftype))
    for g in groups:
        if g.size == 0:
            continue
        out += kernel.block(ftype, X, g.ftype, g.points, col_mask=g.mask) @ coeffs[g.slice]
    return out


# =============================================================================
# 2. Cholesky factorization of s.p.d. Gram matrices
# =============================================================================
class SPDSolver:
    """Cholesky factorization of an s.p.d. matrix with symmetric diagonal scaling.

    Used for K_Lambda (positive definite by Corollary gi_gramian) and for
    K^lin = A K_Lambda A^T (positive definite by Remark gn_comp).

    Relation to the thesis. Algorithm alg:gn_recovery factorizes K_Lambda = L L^T. Here the
    scaled matrix S K S = L L^T with S = diag(K)^{-1/2} is factorized instead, i.e.
    K = S^{-1} L L^T S^{-1}. Solutions and the quadratic form b^T K^{-1} b = ||L^{-1} S b||^2
    are the same, but the scaling removes the large differences in magnitude between
    value, gradient and momentum functionals.

    ``nugget`` adds nugget * I to K (absolute, eps of the Forschungsarbeit), before the
    scaling: the factor is that of K + nugget I. This is a regularization that is not part of
    the thesis; it is zero by default.

    K must be symmetric (only one triangle is used). One copy of K is made, which is scaled and
    factorized in place; K itself is not changed.
    """

    def __init__(self, K, nugget=0.0):
        K = np.asarray(K, dtype=float)
        self.n = K.shape[0]
        diag = np.diag(K) + nugget
        if np.any(diag <= 0):
            raise np.linalg.LinAlgError("Matrix has nonpositive diagonal entries.")
        self.scale = 1.0 / np.sqrt(diag)
        Ks = np.array(K.T, order="F")               # K = K^T in the column-major layout of LAPACK
        Ks[np.diag_indices(self.n)] = diag
        Ks *= self.scale[:, None]
        Ks *= self.scale[None, :]
        self.nugget = nugget
        try:
            self.L = sla.cholesky(Ks, lower=True, overwrite_a=True, check_finite=True)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                f"Cholesky factorization failed for a {self.n}x{self.n} Gram matrix "
                f"(nugget={nugget:g}). The matrix is numerically singular; increase the "
                "shape parameters, coarsen the points or pass a small nugget.") from exc
        dL = np.diag(self.L)
        # Lower bound for the condition number of the scaled matrix:
        # cond(L L^T) = cond(L)^2 >= (max L_ii / min L_ii)^2.
        self.cond_estimate = float((dL.max() / dL.min()) ** 2)

    def solve(self, b):
        """K^{-1} b = S (L L^T)^{-1} S b for a vector or a matrix of right-hand sides."""
        b = np.asarray(b, dtype=float)
        sb = self.scale[:, None] * b if b.ndim == 2 else self.scale * b
        x = sla.cho_solve((self.L, True), sb, check_finite=False)
        return self.scale[:, None] * x if b.ndim == 2 else self.scale * x

    def forward(self, b):
        """L^{-1} S b (vector or matrix), so that a^T K^{-1} b = forward(a)^T forward(b)."""
        b = np.asarray(b, dtype=float)
        sb = self.scale[:, None] * b if b.ndim == 2 else self.scale * b
        return sla.solve_triangular(self.L, sb, lower=True, check_finite=False)

    def backward(self, w):
        """S L^{-T} w for a vector w, i.e. K^{-1} b = backward(forward(b))."""
        return self.scale * sla.solve_triangular(self.L, w, lower=True, trans="T", check_finite=False)

    def inv_quadratic(self, b):
        """b^T K^{-1} b = ||L^{-1} S b||_2^2 (one forward substitution).

        For b = rho(z~) this is the merit Phi(z~) in the form of Remark armijo.
        """
        w = sla.solve_triangular(self.L, self.scale * np.asarray(b, dtype=float), lower=True,
                                 check_finite=False)
        return float(w @ w)

    def inv_inner(self, a, b):
        """a^T K^{-1} b = (L^{-1} S a)^T (L^{-1} S b) (two forward substitutions).

        The same factorized form as ``inv_quadratic``, so that the directional derivative of the
        merit is evaluated consistently with Phi itself.
        """
        w = sla.solve_triangular(self.L, np.column_stack([self.scale * np.asarray(a, dtype=float),
                                                          self.scale * np.asarray(b, dtype=float)]),
                                 lower=True, check_finite=False)
        return float(w[:, 0] @ w[:, 1])


class FactorSolver(SPDSolver):
    """SPDSolver built from an existing inverse Cholesky factor, possibly in another ordering.

    Used by the greedy methods (src/greedy.py), which extend the inverse Cholesky factor of
    K_Lambda row by row in selection order instead of factorizing K_Lambda (as the f-greedy of the
    Forschungsarbeit). The factor satisfies
        K_f + nugget I = L L^T,   C = L^{-1},   (K_f + nugget I)^{-1} = C^T C,
    where K_f is K_Lambda in *factor order* (no scaling; the nugget is absolute, as in
    SPDSolver). The solver classes (StokesCollocation, NavierStokesRecovery) group the
    functionals by type (solver order). ``perm`` maps the two:
        b_factor = b_solver[perm],   i.e. factor row f is the solver functional perm[f].
    solve and inv_quadratic take and return vectors in solver order, exactly as SPDSolver
    does for the matrix K_solver = K_f permuted back.
    """

    def __init__(self, C, perm=None, nugget=0.0):
        self.C = np.asarray(C, dtype=float)
        self.n = self.C.shape[0]
        self.perm = np.arange(self.n) if perm is None else np.asarray(perm, dtype=int)
        if self.perm.shape != (self.n,):
            raise ValueError("C and perm must have matching sizes.")
        self.nugget = float(nugget)
        # diag(L) = 1 / diag(C): the lower bound of SPDSolver, here for the unscaled matrix.
        dC = np.diag(self.C)
        self.cond_estimate = float((dC.max() / dC.min()) ** 2) if self.n else 1.0

    def solve(self, b):
        """K^{-1} b = C^T (C b) (alpha = C^T C rhs in the Forschungsarbeit)."""
        b = np.asarray(b, dtype=float)
        x = self.C.T @ (self.C @ b[self.perm])
        out = np.empty_like(x)
        out[self.perm] = x
        return out

    def inv_quadratic(self, b):
        """b^T K^{-1} b = ||C b||_2^2."""
        w = self.C @ np.asarray(b, dtype=float)[self.perm]
        return float(w @ w)

    def inv_inner(self, a, b):
        """a^T K^{-1} b = (C a)^T (C b)."""
        w = self.C @ np.column_stack([np.asarray(a, dtype=float)[self.perm],
                                      np.asarray(b, dtype=float)[self.perm]])
        return float(w[:, 0] @ w[:, 1])


# =============================================================================
# 3. The reduced nonlinear recovery problem (Section sec:abstract_non_linear_recovery)
# =============================================================================
class ReducedRecoveryProblem:
    """Reduced problem (eq. reduced): min_z~ Phi(z~) = ||rho(z~)||^2_{K^{-1}}.

    The functionals are ordered as Lambda = (lambda_0, lambda~) with n constrained
    functionals lambda_0 first, and the constraint map is p(z) = z_0 + p~(z~)
    (eq. partially_affine), z = (z_0, z~), z_0 in R^n.

    Subclasses set ``self.K`` (K_Lambda, M x M, including a nugget if any: every quantity of
    the iteration uses this matrix), ``self.K_solver`` (a factorization of exactly self.K),
    ``self.r`` (n,), ``self.n``, ``self.M`` and implement ``P_tilde`` (p~) and
    ``jacobian`` (J_p~, n x (M - n), dense or sparse).
    The default ``linearized_system`` forms A K A^T densely; problem classes may
    override it with a structured assembly (e.g. eqs. ns_linearized_cross_blocks and
    ns_linearized_momentum_block in navier_stokes.py), and ``solve_linearized`` with a solve
    that does not form the full matrix.
    """

    n: int
    M: int
    r: np.ndarray
    K: np.ndarray
    K_solver: SPDSolver

    def P_tilde(self, zt):
        """p~(z~) in R^n."""
        raise NotImplementedError

    def jacobian(self, zt):
        """J_p~(z~) in R^{n x (M - n)}."""
        raise NotImplementedError

    def rho(self, zt):
        """rho(z~) = (r - p~(z~), z~): the feasible data vector, p(rho(z~)) = r (eq. elimination)."""
        return np.concatenate([self.r - self.P_tilde(zt), zt])

    def merit(self, zt):
        """Phi(z~) = rho(z~)^T K^{-1} rho(z~) (eq. merit), via the Cholesky factor of K.

        Phi(z~) is the squared RKHS norm of the interpolant s_{rho(z~)} (Theorem gi_minimum).
        """
        return self.K_solver.inv_quadratic(self.rho(zt))

    def directional_derivative(self, zt, delta, J):
        """d = grad Phi(z~)^T Delta = 2 rho(z~)^T K^{-1} J_rho(z~) Delta (left-hand side of eq. descent).

        J_rho = [-J_p~; I] (after eq. gn_subproblem), so J_rho Delta = (-J_p~ Delta, Delta).
        Evaluated with the factor of K as (L^{-1} rho)^T (L^{-1} J_rho Delta), the form of the merit
        itself. In exact arithmetic it equals -2 (Phi - b^T c) (Lemma gn_descent), but that form
        subtracts two numbers of size Phi, and b^T c carries the round-off of the solve with K^lin;
        near a minimizer the difference is then dominated by round-off and can have the wrong
        sign. The left-hand side is the derivative along the computed Delta, which is what the
        Armijo test compares with.
        """
        Jrho_delta = np.concatenate([-(J @ delta), delta])
        return 2.0 * self.K_solver.inv_inner(self.rho(zt), Jrho_delta)

    def A_matrix(self, J):
        """A = [I_n  J] (eq. A_factorisation) as a dense array (for checks; never needed by the iteration)."""
        J = J.toarray() if sp.issparse(J) else np.asarray(J)
        return np.hstack([np.eye(self.n), J])

    def linearized_system(self, zt, J):
        """Return K^lin = A K A^T for A = [I_n  J] (eq. congruence, dense reference implementation).

        With the blocks K = [[K_00, K_0~], [K_~0, K_~~]] of the partition (lambda_0, lambda~):
            A K A^T = K_00 + K_0~ J^T + J K_~0 + J K_~~ J^T.
        It is the Gram matrix of the linearized functionals mu = A lambda (eq. lambda_lin).
        """
        n = self.n
        K = self.K
        KJt = K[:, n:] @ (J.T.toarray() if sp.issparse(J) else J.T)       # K[:, free] J^T
        top = K[:n, :n] + KJt[:n]                                          # (K A^T)[:n]
        Klin = top + (J @ (K[n:, :n] + KJt[n:]))                           # + J (K A^T)[n:]
        return 0.5 * (Klin + Klin.T)

    def gn_free_data(self, c, J):
        """z~^GN: the last M - n entries of lambda(s^GN) = K A^T c (eq. gn_datavector).

        Only the rows K[n:, :] are needed: z~^GN = K[n:, :n] c + K[n:, n:] J^T c.
        """
        n = self.n
        return self.K[n:, :n] @ c + self.K[n:, n:] @ (J.T @ c)

    def solve_linearized(self, zt, J, b):
        """Solve (A K A^T) c = b and return c and z~^GN (Remark gn_comp).

        Reference implementation with the full n x n matrix; problem classes may override it with an
        equivalent elimination (navier_stokes.NavierStokesRecovery).
        """
        c = SPDSolver(self.linearized_system(zt, J)).solve(b)
        return c, self.gn_free_data(c, J)


# =============================================================================
# 4. Gauss--Newton iteration (Algorithm alg:gn_recovery)
# =============================================================================
@dataclass
class GaussNewtonResult:
    """Output of ``gauss_newton``.

    z_tilde     : final free data z~^out.
    z, coeffs   : feasible data z^out = rho(z~^out) and the coefficients a = K^{-1} z^out
                  of the recovered field s = sum_j a_j v_{lambda_j} (Remark armijo).
    termination : reason for stopping (see ``gauss_newton``).
    n_iter      : number of accepted steps.
    history     : one dict per iteration (iter, merit, step_norm, alpha, backtracks, ...).
    """

    z_tilde: np.ndarray
    z: np.ndarray
    coeffs: np.ndarray
    termination: str
    n_iter: int
    history: list = field(default_factory=list)

    @property
    def converged(self):
        return self.termination in ("converged", "converged_merit")

    @property
    def backtracks(self):
        """Total number of Armijo backtracking steps."""
        return sum(h["backtracks"] for h in self.history)

    @property
    def merits(self):
        """Merit Phi at the iterates z~_0, z~_1, ... (one value per callback call)."""
        merits = [h["merit"] for h in self.history]
        if self.history and self.history[-1]["alpha"] > 0:
            merits.append(self.history[-1]["merit_new"])
        return np.array(merits)


def gauss_newton_step(problem, zt):
    """One linearized recovery solve at z~ (Theorem gn_linear, Remark gn_comp).

    Lines 4-10 of Algorithm alg:gn_recovery:
        J = J_p~(z~),  b = r - p~(z~) + J z~  (eq. lambda_lin),
        (A K A^T) c = b                       (Cholesky, n x n),
        z~^GN = (K A^T c)[n:]                  (eq. gn_datavector),
        Delta = z~^GN - z~.
    Returns Delta together with c, b (for the directional derivative, eq. descent) and J.
    """
    J = problem.jacobian(zt)
    b = problem.r - problem.P_tilde(zt) + J @ zt
    c, zt_gn = problem.solve_linearized(zt, J, b)
    return zt_gn - zt, c, b, J


def gauss_newton(problem, zt0=None, mode="armijo", tol=1e-8, max_iter=50,
                 sigma=1e-4, beta=0.5, max_backtracks=40, merit_rtol=1e-12, verbose=False,
                 callback=None):
    """Gauss--Newton iteration for the reduced recovery problem (Algorithm alg:gn_recovery).

    mode='armijo' : Algorithm alg:gn_recovery. The step length alpha in {1, beta, beta^2, ...}
                    is the largest one with the Armijo condition (eq. armijo)
                        Phi(z~ + alpha Delta) <= Phi(z~) + sigma alpha d,
                    where d = grad Phi(z~)^T Delta = 2 rho^T K^{-1} J_rho Delta < 0 is the
                    directional derivative of Phi along Delta (left-hand side of eq.
                    descent, ReducedRecoveryProblem.directional_derivative).
    mode='full'   : full Gauss--Newton steps, alpha = 1 (the update z~^GN after eq.
                    gn_subproblem). Not part of the algorithm; kept for comparison.

    Initial guess: z~^(0) = 0 unless ``zt0`` is given (tol = epsilon, max_iter = k_max).

    Termination reasons:
      'converged'          ||Delta|| <= tol (1 + ||z~||), as in Algorithm alg:gn_recovery.
      'converged_merit'    (armijo only, not in the thesis) -d <= merit_rtol max(Phi, 1):
                           the predicted decrease is below the floating-point resolution
                           of Phi, so the Armijo test would be decided by round-off. This
                           includes d >= 0: the computed Delta is not a descent direction
                           to working accuracy (in exact arithmetic d < 0, Lemma gn_descent).
      'max_iter'           k_max steps without convergence.
      'line_search_failed' (not in the thesis) no alpha >= beta^max_backtracks accepted.
                           In exact arithmetic the backtracking terminates (Remark armijo).
      'nonfinite'          (not in the thesis) Delta or Phi is not finite.

    In every case the field is recovered from the feasible data rho(z~_out), so it
    satisfies the nonlinear constraints exactly (Remark armijo).

    ``callback(k, z~)``, if given, is called for the initial iterate (k = 0) and after
    every accepted step (k = 1, 2, ...); history entries also carry the elapsed
    wall-clock time ``time`` (seconds since the start, at the end of the iteration).
    """
    if mode not in ("full", "armijo"):
        raise ValueError("mode must be 'full' or 'armijo'.")
    # Algorithm alg:gn_recovery, lines 1-2 (the factor of K_Lambda is problem.K_solver).
    zt = np.zeros(problem.M - problem.n) if zt0 is None else np.array(zt0, dtype=float)
    phi = problem.merit(zt)
    history = []
    termination = "max_iter"
    t_start = perf_counter()
    if callback is not None:
        callback(0, zt)
    for k in range(max_iter):
        # Lines 4-10: search direction from the linearized recovery problem.
        delta, c, b, J = gauss_newton_step(problem, zt)
        step_norm = float(np.linalg.norm(delta))
        if not np.isfinite(step_norm):
            termination = "nonfinite"
            break
        # Lines 11-13: stop on a small step.
        if step_norm <= tol * (1.0 + np.linalg.norm(zt)):
            history.append(dict(iter=k, merit=phi, step_norm=step_norm, alpha=0.0,
                                backtracks=0, merit_new=phi, time=perf_counter() - t_start))
            termination = "converged"
            break
        alpha, n_bt = 1.0, 0
        # Line 14: directional derivative of Phi along delta, from the left-hand side of eq. descent
        # (not -2 (Phi - b^T c): cancellation near a minimizer, see directional_derivative).
        dderiv = problem.directional_derivative(zt, delta, J)
        if mode == "armijo" and -dderiv <= merit_rtol * max(phi, 1.0):
            # Safeguard (not in the thesis): the predicted decrease is below the precision
            # with which Phi (and the Armijo test) can be evaluated, or the computed delta is
            # no descent direction (d >= 0), so z~ is stationary to working accuracy.
            history.append(dict(iter=k, merit=phi, step_norm=step_norm, alpha=0.0,
                                backtracks=0, merit_new=phi, dderiv=dderiv,
                                time=perf_counter() - t_start))
            termination = "converged_merit"
            break
        # Line 15: trial with the full step alpha = 1.
        phi_trial = problem.merit(zt + delta)
        if mode == "armijo":
            # Lines 16-19: backtracking alpha <- beta alpha until the Armijo condition holds.
            # Non-finite trial values are rejected; at most max_backtracks reductions.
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
        # Line 20: accept the step (mode='full': always alpha = 1).
        zt = zt + alpha * delta
        history.append(dict(iter=k, merit=phi, step_norm=step_norm, alpha=alpha,
                            backtracks=n_bt, merit_new=phi_trial, dderiv=dderiv,
                            time=perf_counter() - t_start))
        if callback is not None:
            callback(k + 1, zt)
        if verbose:
            print(f"  GN it {k:2d}: Phi = {phi:.6e}, ||D|| = {step_norm:.3e}, alpha = {alpha:.4f}")
        phi = phi_trial
        if not np.isfinite(phi):
            termination = "nonfinite"
            break
    # Lines 22-23: feasible data z^out = rho(z~^out) and coefficients a = K_Lambda^{-1} z^out.
    z = problem.rho(zt)
    coeffs = problem.K_solver.solve(z)
    n_iter = len([h for h in history if h["alpha"] > 0])
    return GaussNewtonResult(z_tilde=zt, z=z, coeffs=coeffs, termination=termination,
                             n_iter=n_iter, history=history)
