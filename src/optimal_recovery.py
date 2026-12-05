"""
Generalized interpolation and reduced nonlinear optimal recovery.

Shared building blocks for the Stokes, Navier--Stokes and Burgers solvers
(thesis Section "Generalized Interpolation and Nonlinear Optimal Recovery"):

* ``FunctionalGroup`` / ``assemble_gram`` / ``evaluate_expansion``: ordered
  families of collocation functionals, their generalized Gram matrix K_Lambda
  and the evaluation of kernel expansions sum_j a_j lambda_j^y K(., y).
  Functionals, points and components are selected exclusively through
  ``kernels.VelocityPressureKernel.block``.
* ``SPDSolver``: Cholesky factorization with symmetric diagonal scaling, used
  for K_Lambda, the merit function and the linearized systems.
* ``ReducedRecoveryProblem`` / ``gauss_newton``: Algorithm "Gauss--Newton
  iteration with Armijo backtracking for the reduced recovery problem" with the
  two modes 'full' (alpha = 1) and 'armijo'.
"""

from time import perf_counter
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Functional families and Gram matrices
# ---------------------------------------------------------------------------
@dataclass
class FunctionalGroup:
    """A block of functionals of one type at a set of points.

    ftype : functional type of ``VelocityPressureKernel`` ('L', 'V', 'D', 'G', 'P').
    points: array (N, dim) or (N, 1 + dim).
    mask  : optional boolean array (N, q) of retained components (gradient sets J_j).
    name  : thesis label of the family (e.g. 'Lt', 'B', 'B0', 'D', 'U', 'G').
    """

    ftype: str
    points: np.ndarray
    name: str = ""
    mask: np.ndarray = None
    offset: int = 0
    size: int = 0

    @property
    def slice(self):
        return slice(self.offset, self.offset + self.size)


def setup_groups(kernel, groups):
    """Compute sizes and offsets of an ordered family of functional groups."""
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
    """Gram block between two functional groups."""
    return kernel.block(g_row.ftype, g_row.points, g_col.ftype, g_col.points,
                        row_mask=g_row.mask, col_mask=g_col.mask)


def assemble_gram(kernel, groups, symmetric_fill=True):
    """Generalized Gram matrix K_Lambda of an ordered family of groups.

    With ``symmetric_fill`` only the upper block triangle is evaluated and the
    lower part is filled by K_CA = K_AC^T (block-transpose symmetry).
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
    """Apply a functional of type ``ftype`` at points X to s = sum_j a_j lambda_j^y K(., y).

    Returns a flat vector ordered by point and component.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = np.zeros(len(X) * kernel.n_components(ftype))
    for g in groups:
        if g.size == 0:
            continue
        out += kernel.block(ftype, X, g.ftype, g.points, col_mask=g.mask) @ coeffs[g.slice]
    return out


# ---------------------------------------------------------------------------
# Factorizations
# ---------------------------------------------------------------------------
class SPDSolver:
    """Cholesky factorization of an s.p.d. matrix with symmetric diagonal scaling.

    K is factorized as S^{-1} (L L^T) S^{-1} with S = diag(K)^{-1/2}. The scaling
    does not change the solution or the quadratic form b^T K^{-1} b, but it
    removes the large scale differences between value, gradient and
    momentum functionals. ``nugget`` adds nugget * I to the scaled matrix
    (relative to the unit diagonal); it is a regularization and is zero by default.
    """

    def __init__(self, K, nugget=0.0):
        K = np.asarray(K, dtype=float)
        diag = np.diag(K).copy()
        if np.any(diag <= 0):
            raise np.linalg.LinAlgError("Matrix has nonpositive diagonal entries.")
        self.n = K.shape[0]
        self.scale = 1.0 / np.sqrt(diag)
        Ks = K * self.scale[:, None] * self.scale[None, :]
        Ks = 0.5 * (Ks + Ks.T)
        if nugget:
            Ks[np.diag_indices_from(Ks)] += nugget
        self.nugget = nugget
        try:
            self.L = sla.cholesky(Ks, lower=True, check_finite=True)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                f"Cholesky factorization failed for a {self.n}x{self.n} Gram matrix "
                f"(nugget={nugget:g}). The matrix is numerically singular; increase the "
                "shape parameters, coarsen the points or pass a small nugget.") from exc
        dL = np.diag(self.L)
        # Cheap lower bound for the condition number of the scaled matrix.
        self.cond_estimate = float((dL.max() / dL.min()) ** 2)

    def solve(self, b):
        b = np.asarray(b, dtype=float)
        sb = self.scale[:, None] * b if b.ndim == 2 else self.scale * b
        x = sla.cho_solve((self.L, True), sb, check_finite=False)
        return self.scale[:, None] * x if b.ndim == 2 else self.scale * x

    def inv_quadratic(self, b):
        """b^T K^{-1} b = ||L^{-1} S b||_2^2 (one forward substitution)."""
        w = sla.solve_triangular(self.L, self.scale * np.asarray(b, dtype=float), lower=True,
                                 check_finite=False)
        return float(w @ w)


# ---------------------------------------------------------------------------
# Reduced nonlinear optimal recovery and Gauss--Newton
# ---------------------------------------------------------------------------
class ReducedRecoveryProblem:
    """Reduced problem min_z~ ||rho(z~)||^2_{K^{-1}}, rho(z~) = (r - P~(z~), z~).

    The constraint map is P(z) = z_0 + P~(z~) with z = (z_0, z~), z_0 in R^n.
    Subclasses set ``self.K`` (M x M), ``self.K_solver`` (SPDSolver of K),
    ``self.r`` (n,), ``self.n`` and implement ``P_tilde`` and ``jacobian``.
    The default ``linearized_system`` forms A K A^T densely with A = [I_n  J];
    problem classes may override it with a structured assembly.
    """

    n: int
    M: int
    r: np.ndarray
    K: np.ndarray
    K_solver: SPDSolver
    lin_nugget: float = 0.0

    def P_tilde(self, zt):
        raise NotImplementedError

    def jacobian(self, zt):
        raise NotImplementedError

    def rho(self, zt):
        return np.concatenate([self.r - self.P_tilde(zt), zt])

    def merit(self, zt):
        """Phi(z~) = rho(z~)^T K^{-1} rho(z~), via the Cholesky factor of K."""
        return self.K_solver.inv_quadratic(self.rho(zt))

    def A_matrix(self, J):
        """A = [I_n  J] as a dense array (for checks; never needed by the iteration)."""
        J = J.toarray() if sp.issparse(J) else np.asarray(J)
        return np.hstack([np.eye(self.n), J])

    def linearized_system(self, zt, J):
        """Return K_lin = A K A^T for A = [I_n  J] (dense reference implementation)."""
        n = self.n
        K = self.K
        KJt = K[:, n:] @ (J.T.toarray() if sp.issparse(J) else J.T)       # K[:, free] J^T
        top = K[:n, :n] + KJt[:n]                                          # (K A^T)[:n]
        Klin = top + (J @ (K[n:, :n] + KJt[n:]))                           # + J (K A^T)[n:]
        return 0.5 * (Klin + Klin.T)

    def gn_free_data(self, c, J):
        """Free coordinates of K A^T c, i.e. z~_GN = K[n:, :n] c + K[n:, n:] J^T c."""
        n = self.n
        return self.K[n:, :n] @ c + self.K[n:, n:] @ (J.T @ c)


@dataclass
class GaussNewtonResult:
    """Output of ``gauss_newton``.

    z_tilde     : final free data z~.
    z, coeffs   : feasible data z = rho(z~) and the coefficients K^{-1} z of the field.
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
    """One linearized recovery solve at z~ (Remark "Computational formulation").

    Evaluates J = DP~(z~), forms A K A^T, solves (A K A^T) c = r - P~(z~) + J z~
    by Cholesky and returns the search direction Delta = z~_GN - z~ together
    with c and b (needed for the Armijo directional derivative).
    """
    J = problem.jacobian(zt)
    b = problem.r - problem.P_tilde(zt) + J @ zt
    Klin = problem.linearized_system(zt, J)
    c = SPDSolver(Klin, nugget=problem.lin_nugget).solve(b)
    zt_gn = problem.gn_free_data(c, J)
    return zt_gn - zt, c, b, J


def gauss_newton(problem, zt0=None, mode="armijo", tol=1e-8, max_iter=50,
                 sigma=1e-4, beta=0.5, max_backtracks=40, merit_rtol=1e-12, verbose=False,
                 callback=None):
    """Gauss--Newton iteration for the reduced recovery problem.

    mode='full'   : full Gauss--Newton steps, alpha = 1.
    mode='armijo' : backtracking on Phi(z~) = rho^T K^{-1} rho with the Armijo
                    condition Phi(z~ + a D) <= Phi(z~) + sigma a d,
                    d = -2 (Phi(z~) - b^T c) (Lemma "Descent property").
    Termination reasons:
      'converged'          ||D|| <= tol (1 + ||z~||)  (Algorithm 1),
      'converged_merit'    (armijo) -d <= merit_rtol max(Phi, 1): the predicted
                           decrease is below the floating-point resolution of Phi,
                           where the Armijo test is decided by round-off,
      'max_iter', 'line_search_failed' (no alpha >= beta^max_backtracks accepted),
      'nonfinite'.
    The feasible field is always recovered from rho(z~_out).
    ``callback(k, z~)``, if given, is called for the initial iterate (k = 0) and after
    every accepted step (k = 1, 2, ...); history entries also carry the elapsed
    wall-clock time ``time`` (seconds since the start, at the end of the iteration).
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
        # Directional derivative of Phi along delta (Lemma "Descent property").
        dderiv = -2.0 * (phi - float(b @ c))
        if mode == "armijo" and -dderiv <= merit_rtol * max(phi, 1.0):
            # The predicted decrease is below the precision with which Phi (and the
            # Armijo test) can be evaluated: z~ is stationary to working accuracy.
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
        if verbose:
            print(f"  GN it {k:2d}: Phi = {phi:.6e}, ||D|| = {step_norm:.3e}, alpha = {alpha:.4f}")
        phi = phi_trial
        if not np.isfinite(phi):
            termination = "nonfinite"
            break
    z = problem.rho(zt)
    coeffs = problem.K_solver.solve(z)
    n_iter = len([h for h in history if h["alpha"] > 0])
    return GaussNewtonResult(z_tilde=zt, z=z, coeffs=coeffs, termination=termination,
                             n_iter=n_iter, history=history)
