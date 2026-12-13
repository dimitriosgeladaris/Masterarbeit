r"""
Cyclic greedy functional selection for kernel collocation (thesis Section
subsec:ns_cyclic_greedy, Algorithm alg:ns_cyclic_greedy, Definition def:geometric_greedy).

Background (Section subsec:f_greedy)
------------------------------------
Full collocation assembles and factorizes K_Lambda for all candidate functionals. The greedy
methods instead start from X_0 = {} and s_0 = 0 and enlarge the collocation point set one
point at a time (eq. f_greedy_rule),

    x_{k+1} in argmax_{x in Omega_G \ X_k} eta_{s_k}(x),     X_{k+1} = X_k u {x_{k+1}},

where s_k is the optimal recovery on X_k and eta_{s_k}(x) = ||r_x - p_x(lambda_x(s_k))||_2 is
the pointwise residual (eq. f_greedy_residual). Only the functionals of the selected points
enter the recovery; the remaining candidates are used to evaluate the residual. Since s_k
satisfies the collocation conditions at X_k exactly, eta_{s_k} = 0 on X_k (in the nonlinear
case independently of the convergence of Gauss--Newton, Remark armijo).

Idea: the cyclic version (Section subsec:ns_cyclic_greedy)
----------------------------------------------------------
Every collocation condition A (momentum, divergence, boundary, initial, ...) has its own
ordered candidate grid Omega_{G,A} and residual R_A (eq. ns_greedy_residuals). Taking the
largest residual over all grids would give little control over how many functionals each
condition receives, so the conditions are visited in a fixed cycle pi = (pi_1, ..., pi_m)
(eq. ns_greedy_cycles) and the greedy rule is applied within one grid at a time. In the first
eligible entry of the cycle, one candidate is selected,

    f-greedy  : argmax_{x in Omega_{G,A} \ X_{A,k}} R_A[s_k](x)     (eq. ns_greedy_discrete),
                an entry is eligible if some remaining residual exceeds eps_G;
    geometric : first grid point on the first visit, then the point farthest from the
                selected points of the same condition (eq. geometric_greedy);
                an entry is eligible if its grid is not exhausted,

and the next scan resumes after the selected entry. The selection adds the scalar functionals
of that point (several per point, e.g. Lambda_{L^t}, Lambda_U, Lambda_G for a momentum point),
the recovery s_{k+1} is computed on the selected sets, and the loop stops when no entry is
eligible, when M_k = M_max or the next proposal would exceed M_max, or when the Cholesky update
fails (the proposal is then discarded and s_k returned).

Steps of Algorithm alg:ns_cyclic_greedy in CyclicGreedy:

    X_{A,0} = {}, s_0 = 0, M_0 = 0, j = 1          reset()
    if M_{k-1} = M_max: return s_{k-1}             run(), termination 'M_max'
    scan at most m entries from j for an           next_entry() with rule.choose()
      eligible one; none: return s_{k-1}           run(), 'tolerance' / 'exhausted'
    j <- 1 + (i mod m)                             run(), self.position (0-based)
    choose (t_k, x_k), X_{A,k} = X_{A,k-1} u {.}   rule.choose(), select()
    M_k > M_max: return s_{k-1}                    select(), 'M_max_exceeded'
    s_k = OptimalRecovery((X_{A,k})_A)             select() -> problem.recover()

Incremental Cholesky factor (after Algorithm alg:ns_cyclic_greedy)
------------------------------------------------------------------
When a selection appends functionals, the previous Gram matrix is a leading principal block
of the enlarged matrix in *selection order*. So K_Lambda is kept in selection order together
with its Cholesky factor, which is extended block by block (one block per selection):

    K_new = [[K, C^T], [C, D]],   L_new = [[L, 0], [L_21, L_22]],
    L_21 = C L^{-T},   L_22 L_22^T = D - L_21 L_21^T   (Schur complement).

Only the cross block C (new functionals x selected functionals) and the small diagonal block D
are evaluated, with the kernel derivatives of kernels.VelocityPressureKernel; neither the Gram
matrix of all candidates nor a refactorization of the growing matrix is needed. This is the
partial Cholesky factorization of the thesis: L factors the block of the selected functionals,
pivoted in selection order.

A selection may also replace a functional in place (Navier--Stokes, componentwise kernel: a
divergence point at an existing momentum point replaces d_d u_d by div u = sum_k d_k u_k).
If the new functional is the old one plus functionals of earlier rows, Lambda' = T Lambda with
T = I + sum_a e_t e_a^T, then K' = T K T^T and L' = T L: the rows a are added to row t, which
stays lower triangular because every a precedes t. The diagonal entry L_tt is unchanged
(the rows a vanish in column t), all other rows are unaffected and M_k = M_{k-1}.

The solver classes (stokes.StokesCollocation, navier_stokes.NavierStokesRecovery) order the
functionals by type (e.g. eq. ns_functional_family). Every factor row carries a key
(family, point index, component) and the solver's ordering is matched to these keys
(``solver_keys``, ``IncrementalGramFactor.permutation``); optimal_recovery.FactorSolver then
solves in solver order with the factor in selection order.

Notation (code -> thesis)
-------------------------
cycle -> pi;  position -> j - 1 (0-based);  candidates[A] -> Omega_{G,A};
selected[A] -> X_{A,k} (indices into Omega_{G,A}, in selection order);  approx -> s_k;
factor.M -> M_k;  factor.K -> K_Lambda (selection order);  residual(A) -> R_A[s_k] on
Omega_{G,A};  record 'res'[A] -> Res_A(s_k),  'res_all' -> Res(s_k) (Section
subsubsec:error_measures);  eps_G -> epsilon_G.

Structure
---------
1. FunctionalSpec, Replacement: the functionals a selection adds or replaces.
2. IncrementalGramFactor: K and its scaled Cholesky factor in selection order.
3. Selection rules: FGreedyRule, GeometricRule.
4. CyclicGreedy: Algorithm alg:ns_cyclic_greedy with diagnostics (GreedyResult).
The problem-specific parts (functionals per condition, recovery, residuals) are supplied by
stokes_greedy.StokesGreedyProblem and navier_stokes_greedy.NavierStokesGreedyProblem.

Additions to the thesis
-----------------------
* The factor is that of the diagonally scaled matrix S K S (as optimal_recovery.SPDSolver).
  The thesis statement "unchanged diagonal" for a replacement refers to the unscaled factor
  S^{-1} L; in the scaled factor the replaced row is renormalized with the new S_tt.
* Optional nugget (problem.nugget, zero by default): the factor of S K S + nugget I, as
  optimal_recovery.SPDSolver(K, nugget); used only to reproduce the Chen et al. setting.
* Breakdown test: a squared pivot of the scaled factor (a value in (0, 1]: the fraction of
  the new functional's norm that is not explained by the earlier ones) below ``pivot_tol``
  or a failing Cholesky factorization of the Schur complement counts as breakdown.
* Termination 'recovery_failed': a recovery with non-finite coefficients is treated like a
  Cholesky breakdown (proposal discarded, s_k returned). 'max_steps' is an optional limit on k.
* The thesis' first stopping criterion is reported as 'exhausted' if every grid is used up and
  as 'tolerance' otherwise.
* f-greedy treats a non-finite residual as +inf (such a candidate is selected first).

Dimitrios Geladaris 12/2026
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import scipy.linalg as sla

from optimal_recovery import FactorSolver, FunctionalGroup, assemble_gram, gram_block


def evaluate_chunked(func, X, chunk=2000):
    """func(X) on chunks of rows (bounds the size of the kernel blocks on large candidate grids)."""
    X = np.asarray(X)
    if len(X) <= chunk:
        return np.asarray(func(X))
    return np.concatenate([np.asarray(func(X[i:i + chunk])) for i in range(0, len(X), chunk)], axis=0)


def point_key(x, decimals=12):
    """Hashable key of a point (rounded as in navier_stokes._point_keys)."""
    return tuple(np.round(np.asarray(x, dtype=float).ravel(), decimals))


# =============================================================================
# 1. Functionals added or replaced by one selection
# =============================================================================
@dataclass
class FunctionalSpec:
    """Functionals of one family at one selected point, appended in this order.

    One selection appends one or several specs, e.g. a Navier--Stokes momentum point gives
    Lambda_{L^t}, Lambda_U and Lambda_G restricted to J_j (table in Section
    subsec:ns_cyclic_greedy); a boundary point gives Lambda_B.

    name  : family label of the solver ordering (e.g. 'Lt', 'U', 'G', 'B', 'B0', 'D' for
            NavierStokesRecovery, 'L', 'B', 'D' for StokesCollocation).
    ftype : functional type of kernels.VelocityPressureKernel ('L', 'V', 'D', 'G').
    point : the point (t, x) or x.
    index : position of the point within the family's point set (solver ordering).
    comps : retained component indices (ascending), e.g. the gradient set J_j.
    """

    name: str
    ftype: str
    point: np.ndarray
    index: int
    comps: np.ndarray

    def keys(self):
        return [(self.name, self.index, int(c)) for c in self.comps]

    def group(self, kernel):
        """The spec as a one-point FunctionalGroup (with mask) for the Gram assembly."""
        q = kernel.n_components(self.ftype)
        mask = np.zeros((1, q), dtype=bool)
        mask[0, self.comps] = True
        return FunctionalGroup(self.ftype, np.atleast_2d(self.point), self.name, mask=mask)


@dataclass
class Replacement:
    """Replace the functional of row ``target`` in place by lambda_target + sum_a lambda_a.

    Used for a divergence point selected at an existing momentum point (componentwise kernel):
    lambda_{G,j}^{(d,d)} + sum_{k<d} lambda_{G,j}^{(k,k)} = lambda_{D,q}, i.e. Lambda' = T Lambda
    (module docstring and the overlap paragraph of Section subsec:ns_cyclic_greedy).

    target, added : keys of the replaced row and of the rows added to it (all before target).
    new_key       : key of the new functional; ftype/point/comp describe it for later blocks.
    """

    target: tuple
    added: list
    new_key: tuple
    ftype: str
    point: np.ndarray
    comp: int = 0


class CholeskyBreakdown(np.linalg.LinAlgError):
    """The incremental Cholesky update failed numerically (the proposal is discarded)."""


class RecoveryFailed(RuntimeError):
    """The recovery on the proposed point sets failed (the proposal is discarded)."""


def solver_keys(kernel, groups):
    """Keys (family, point index, component) of the functionals of a solver, in its order.

    Within a group the order is by point, then component, restricted to the mask
    (optimal_recovery.setup_groups and kernels.VelocityPressureKernel.block).
    """
    keys = []
    for g in groups:
        n_pts = len(np.atleast_2d(g.points)) if np.size(g.points) else 0
        q = kernel.n_components(g.ftype)
        if g.mask is None:
            keys += [(g.name, j, c) for j in range(n_pts) for c in range(q)]
        else:
            rows, cols = np.nonzero(np.asarray(g.mask, bool).reshape(n_pts, q))
            keys += [(g.name, int(j), int(c)) for j, c in zip(rows, cols)]
    return keys


# =============================================================================
# 2. Gram matrix and Cholesky factor in selection order
# =============================================================================
class IncrementalGramFactor:
    """K_Lambda of the selected functionals in selection order and its scaled Cholesky factor.

    S K S = L L^T with S = diag(scale), scale_i = K_ii^(-1/2) (as optimal_recovery.SPDSolver).
    Updates are two-phase: ``propose_*`` computes the new rows without changing the state
    (raises CholeskyBreakdown), ``apply`` writes them, ``undo`` restores the previous state.
    """

    def __init__(self, kernel, pivot_tol=1e-12, capacity=64, nugget=0.0):
        self.kernel = kernel
        self.pivot_tol = float(pivot_tol)
        self.nugget = float(nugget)          # factor of S K S + nugget I (as SPDSolver(K, nugget))
        self.M = 0
        self.keys = []                 # key per row
        self.ftypes = []               # kernel functional type per row
        self.comps = []                # component index per row
        self.pids = []                 # id of the row's point in the point registry
        self._points = []              # point registry (distinct points)
        self._pid_of = {}
        self._row_of = {}              # key -> row
        self._alloc(capacity)

    # ------------------------------------------------------------- storage
    def _alloc(self, capacity):
        self.capacity = int(capacity)
        self._K = np.zeros((capacity, capacity))
        self._L = np.zeros((capacity, capacity))
        self._scale = np.zeros(capacity)

    def _ensure(self, size):
        if size <= self.capacity:
            return
        new = max(size, 2 * self.capacity)
        K, L, s = self._K, self._L, self._scale
        self._alloc(new)
        M = self.M
        self._K[:M, :M], self._L[:M, :M], self._scale[:M] = K[:M, :M], L[:M, :M], s[:M]

    @property
    def K(self):
        """K_Lambda in selection order (unscaled)."""
        return self._K[:self.M, :self.M]

    @property
    def L(self):
        """Lower Cholesky factor of S K S in selection order."""
        return self._L[:self.M, :self.M]

    @property
    def scale(self):
        return self._scale[:self.M]

    def row(self, key):
        return self._row_of[key]

    def _pid(self, x):
        key = point_key(x)
        if key not in self._pid_of:
            self._pid_of[key] = len(self._points)
            self._points.append(np.asarray(x, dtype=float).ravel())
        return self._pid_of[key]

    # --------------------------------------------------------- Gram blocks
    def cross_block(self, groups):
        """Gram block between new one-point groups (rows) and all current rows (columns).

        The current rows are grouped by functional type; for each type one kernel block
        against the distinct points of that type is evaluated, and the columns of the
        retained components are picked out.
        """
        m = sum(g.size for g in groups)
        C = np.zeros((m, self.M))
        if self.M == 0:
            return C
        ftypes = np.array(self.ftypes)
        pids = np.array(self.pids)
        comps = np.array(self.comps)
        for F in np.unique(ftypes):
            rows_F = np.nonzero(ftypes == F)[0]
            upids, local = np.unique(pids[rows_F], return_inverse=True)
            col_group = FunctionalGroup(F, np.array([self._points[p] for p in upids]))
            cols = local * self.kernel.n_components(F) + comps[rows_F]
            C[:, rows_F] = np.vstack([gram_block(self.kernel, g, col_group) for g in groups])[:, cols]
        return C

    # ------------------------------------------------------------- updates
    def propose_append(self, specs):
        """New factor rows for appended functionals (block triangular solve + Schur complement).

        The current K is the leading principal block of K_new (selection order), so only the
        new rows are computed (after Algorithm alg:ns_cyclic_greedy):
            L_21 = C L^{-T}  (forward substitution),   L_22 = chol(D - L_21 L_21^T).
        All blocks are taken in the scaled form S K S (S = diag(scale)).
        """
        groups = [s.group(self.kernel) for s in specs]
        # D: Gram block of the new functionals; C: new functionals x selected functionals.
        D = assemble_gram(self.kernel, groups)          # also sets the group sizes
        C = self.cross_block(groups)
        dD = np.diag(D).copy()
        if not np.all(np.isfinite(D)) or not np.all(np.isfinite(C)) or np.any(dD <= 0):
            raise CholeskyBreakdown("nonpositive or non-finite diagonal of the new Gram block")
        # Scaling of the new rows: unit diagonal of S K S.
        s_new = 1.0 / np.sqrt(dD)
        Ds = D * s_new[:, None] * s_new[None, :]
        Ds = 0.5 * (Ds + Ds.T)
        if self.nugget:
            Ds[np.diag_indices_from(Ds)] += self.nugget
        # L_21 = C L^{-T}, computed as L^{-1} C^T (one triangular solve).
        if self.M:
            Cs = C * s_new[:, None] * self.scale[None, :]
            L21 = sla.solve_triangular(self.L, Cs.T, lower=True, check_finite=False).T
        else:
            L21 = np.zeros((len(dD), 0))
        # Schur complement D - L_21 L_21^T and its Cholesky factor L_22. Failure means the new
        # functionals are (numerically) linearly dependent on the selected ones: the
        # breakdown of the incremental Cholesky update (proposal discarded, s_k returned).
        S = Ds - L21 @ L21.T
        try:
            L22 = sla.cholesky(0.5 * (S + S.T), lower=True, check_finite=True)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise CholeskyBreakdown(f"Schur complement of the {len(dD)} new functionals is not "
                                    f"positive definite ({exc})") from exc
        # Squared pivots in (0, 1]: the part of each new functional's (scaled) norm that is
        # not explained by the functionals before it.
        pivots = np.diag(L22) ** 2
        if not np.all(np.isfinite(L22)) or pivots.min() <= self.pivot_tol:
            raise CholeskyBreakdown(f"squared pivot {pivots.min():.3e} <= pivot_tol = {self.pivot_tol:g}")
        keys = [k for s in specs for k in s.keys()]
        ftypes = [s.ftype for s in specs for _ in s.comps]
        comps = [int(c) for s in specs for c in s.comps]
        points = [s.point for s in specs for _ in s.comps]
        return dict(kind="append", C=C, D=D, L21=L21, L22=L22, scale=s_new, keys=keys,
                    ftypes=ftypes, comps=comps, points=points, min_pivot=float(pivots.min()))

    def propose_replace(self, rep):
        """New row t of L and K for lambda_t <- lambda_t + sum_a lambda_a (Lambda' = T Lambda).

        With T = I + sum_a e_t e_a^T: K' = T K T^T and, for the unscaled factor L_u = S^{-1} L,
        L_u' = T L_u, i.e. the unscaled rows a are added to row t. All other rows of K and L
        are unchanged, and since every a < t, row t of L_u' stays zero right of t and keeps the
        diagonal entry of L_u (thesis: "unchanged diagonal"). The scaled row is then
        renormalized with S_tt' = (K'_tt)^{-1/2}.
        """
        if self.nugget:
            raise ValueError("In-place replacement is exact only without a nugget (T (K + eta S^-2) T^T "
                             "is not the nugget-regularized matrix of T K T^T).")
        t = self._row_of[rep.target]
        added = [self._row_of[k] for k in rep.added]
        if any(a >= t for a in added):
            raise ValueError("The added rows must precede the replaced row.")
        M, L, s = self.M, self.L, self.scale
        rows = [t] + added
        u = sum(L[r] / s[r] for r in rows)                        # row t of T L_u (unscaled)
        K = self.K
        k_row = K[rows].sum(axis=0)                               # row t of T K
        k_tt = k_row[rows].sum()                                  # (T K T^T)_tt
        k_row = k_row.copy()
        k_row[t] = k_tt                                           # row t of T K T^T
        if not np.isfinite(k_tt) or k_tt <= 0:
            raise CholeskyBreakdown("nonpositive diagonal entry of the replaced functional")
        s_t = 1.0 / np.sqrt(k_tt)
        new_row = s_t * u
        pivot = new_row[t] ** 2
        if not np.all(np.isfinite(new_row)) or pivot <= self.pivot_tol:
            raise CholeskyBreakdown(f"squared pivot {pivot:.3e} <= pivot_tol = {self.pivot_tol:g}")
        assert np.all(new_row[t + 1:M] == 0.0)
        return dict(kind="replace", t=t, L_row=new_row, K_row=k_row, scale=s_t, rep=rep,
                    min_pivot=float(pivot),
                    old=dict(L_row=L[t].copy(), K_row=K[t].copy(), scale=s[t], key=self.keys[t],
                             ftype=self.ftypes[t], comp=self.comps[t], pid=self.pids[t]))

    def apply(self, prop):
        """Write a proposal into the factor (returns the proposal as undo token)."""
        if prop["kind"] == "append":
            M, m = self.M, len(prop["keys"])
            self._ensure(M + m)
            self._K[M:M + m, :M] = prop["C"]
            self._K[:M, M:M + m] = prop["C"].T
            self._K[M:M + m, M:M + m] = prop["D"]
            self._L[M:M + m, :M] = prop["L21"]
            self._L[M:M + m, M:M + m] = prop["L22"]
            self._L[:M, M:M + m] = 0.0
            self._scale[M:M + m] = prop["scale"]
            for i, key in enumerate(prop["keys"]):
                self._row_of[key] = M + i
            self.keys += prop["keys"]
            self.ftypes += prop["ftypes"]
            self.comps += prop["comps"]
            self.pids += [self._pid(x) for x in prop["points"]]
            self.M = M + m
        else:
            t, rep = prop["t"], prop["rep"]
            self._L[t, :self.M] = prop["L_row"]
            self._K[t, :self.M] = prop["K_row"]
            self._K[:self.M, t] = prop["K_row"]
            self._scale[t] = prop["scale"]
            del self._row_of[rep.target]
            self._row_of[rep.new_key] = t
            self.keys[t] = rep.new_key
            self.ftypes[t] = rep.ftype
            self.comps[t] = int(rep.comp)
            self.pids[t] = self._pid(rep.point)
        return prop

    def undo(self, prop):
        """Restore the state before ``apply(prop)`` (proposals must be undone in reverse order)."""
        if prop["kind"] == "append":
            m = len(prop["keys"])
            M = self.M - m
            for key in prop["keys"]:
                del self._row_of[key]
            del self.keys[M:], self.ftypes[M:], self.comps[M:], self.pids[M:]
            self.M = M
        else:
            t, old, rep = prop["t"], prop["old"], prop["rep"]
            self._L[t, :self.M] = old["L_row"]
            self._K[t, :self.M] = old["K_row"]
            self._K[:self.M, t] = old["K_row"]
            self._scale[t] = old["scale"]
            del self._row_of[rep.new_key]
            self._row_of[old["key"]] = t
            self.keys[t], self.ftypes[t], self.comps[t], self.pids[t] = (
                old["key"], old["ftype"], old["comp"], old["pid"])

    # ------------------------------------------------- solver-order access
    def permutation(self, keys):
        """perm with b_factor = b_solver[perm] for the solver ordering given by ``keys``."""
        pos = {k: i for i, k in enumerate(keys)}
        if len(pos) != len(keys) or len(keys) != self.M or set(pos) != set(self.keys):
            missing = set(self.keys) ^ set(pos)
            raise RuntimeError(f"Solver functionals and factor rows differ ({len(keys)} vs "
                               f"{self.M}); unmatched keys: {sorted(missing)[:6]}")
        return np.array([pos[k] for k in self.keys], dtype=int)

    def gram(self, perm):
        """K_Lambda in solver order: K_solver[perm[f], perm[g]] = K_factor[f, g]."""
        Ks = np.empty((self.M, self.M))
        Ks[np.ix_(perm, perm)] = self.K
        return Ks

    def solver(self, perm):
        """FactorSolver acting in solver order with the factor in selection order."""
        solver = FactorSolver(np.array(self.L), self.scale.copy(), perm)
        solver.nugget = self.nugget
        return solver

    def groups_in_order(self):
        """One-row FunctionalGroups in selection order (for a direct assembly, e.g. in tests)."""
        out = []
        for key, F, c, p in zip(self.keys, self.ftypes, self.comps, self.pids):
            q = self.kernel.n_components(F)
            mask = np.zeros((1, q), dtype=bool)
            mask[0, c] = True
            out.append(FunctionalGroup(F, self._points[p][None, :], key[0], mask=mask))
        return out


# =============================================================================
# 3. Selection rules
# =============================================================================
class FGreedyRule:
    """f-greedy (eq. ns_greedy_discrete): largest remaining residual, if it exceeds eps_G.

    This is the f-greedy rule eq. f_greedy_rule within the grid of one cycle entry, with the
    pointwise residual R_A of eq. ns_greedy_residuals as selection criterion eta
    (eq. f_greedy_residual). An entry is skipped (choose returns None) if the maximum over
    the remaining candidates is at most eps_G; if every entry is skipped, the algorithm stops
    (first stopping criterion of Section subsec:ns_cyclic_greedy).
    """

    name = "fgreedy"

    def __init__(self, eps_G=1e-6):
        self.eps_G = float(eps_G)

    def reset(self, problem):
        pass

    def choose(self, cond, remaining, residual):
        """``residual()`` returns R_A[s_k] on all candidates of ``cond`` (evaluated on demand).

        ``remaining`` masks Omega_{G,A} \\ X_{A,k}.
        """
        idx = np.nonzero(remaining)[0]
        r = residual()[idx]
        if not np.all(np.isfinite(r)):
            r = np.where(np.isfinite(r), r, np.inf)
        best = int(np.argmax(r))                  # first maximizer: ties by candidate order
        if not r[best] > self.eps_G:              # max R_A <= eps_G: skip this entry
            return None
        return int(idx[best])

    def update(self, cond, point):
        pass


class GeometricRule:
    """Geometric greedy (Definition def:geometric_greedy) on each condition's own grid.

    Benchmark of the experiments ([deMarchi, Section 5]): points are placed independently of the
    data. First visit: the first grid point (x_1 "arbitrary" in the definition). Later visits:
    the remaining point with the largest Euclidean distance (in the problem coordinates, (t, x)
    for space--time grids) to the selected points of the same condition (eq. geometric_greedy),
    the first one in grid order on ties. No residual tolerance: an entry is skipped only when
    its grid is exhausted.
    """

    name = "geometric"

    def reset(self, problem):
        self.candidates = problem.candidates
        # mindist[A][y] = min_{x in X_{A,k}} ||x - y||_2 (inf while X_{A,k} is empty)
        self.mindist = {c: np.full(len(X), np.inf) for c, X in problem.candidates.items()}
        self.visited = {c: False for c in problem.candidates}

    def choose(self, cond, remaining, residual):
        """Geometry only: ``residual`` is not evaluated."""
        if not self.visited[cond]:
            return 0 if remaining[0] else int(np.nonzero(remaining)[0][0])
        idx = np.nonzero(remaining)[0]
        return int(idx[int(np.argmax(self.mindist[cond][idx]))])   # eq. geometric_greedy

    def update(self, cond, point):
        """X_{A,k+1} = X_{A,k} u {point}: update the distances to the selected set."""
        X = self.candidates[cond]
        self.mindist[cond] = np.minimum(self.mindist[cond], np.linalg.norm(X - point[None, :], axis=1))
        self.visited[cond] = True


RULES = {"fgreedy": FGreedyRule, "geometric": GeometricRule}


def make_rule(method, eps_G=1e-6):
    """Selection rule by name: 'fgreedy' (residual) or 'geometric' (benchmark)."""
    if method == "fgreedy":
        return FGreedyRule(eps_G)
    if method == "geometric":
        return GeometricRule()
    raise ValueError(f"Unknown greedy method '{method}'. Available: {', '.join(RULES)}")


# =============================================================================
# 4. Cyclic greedy loop (Algorithm alg:ns_cyclic_greedy)
# =============================================================================
@dataclass
class GreedyResult:
    """Output of CyclicGreedy.run.

    records     : one dict per accepted step k = 0, 1, ... (k = 0: s_0 = 0) with k, M,
                  condition, index, point, n_added, replaced, res (Res_A(s_k): max residual per
                  condition on the full candidate grid, selected points included, Section
                  subsubsec:error_measures), res_all (Res(s_k), their maximum), res_remaining
                  (max over the unselected candidates: the quantity the f-greedy stop compares
                  with eps_G), gn (Gauss--Newton summary), time and, if a monitor was given,
                  its values (e.g. test errors). res, res_all and res_remaining are recorded
                  every ``diagnostics_every`` steps and always at k = 0 and the final step
                  (None in between).
    termination : the two stopping criteria of Section subsec:ns_cyclic_greedy,
                  1. 'tolerance' (no remaining residual > eps_G) or 'exhausted' (all grids used),
                  2. 'M_max' (M_k = M_max) or 'M_max_exceeded' (the next proposal would exceed it),
                  and the Cholesky breakdown described there, 'cholesky_breakdown';
                  additions: 'recovery_failed' and 'max_steps'.
    message     : details for the termination (e.g. the breakdown pivot).
    approximation : the last accepted approximation s_k (fitted solver model, or the zero field).
    """

    method: str
    records: list
    termination: str
    message: str
    selected: dict
    approximation: object
    factor: IncrementalGramFactor
    cycle: tuple
    M_max: int
    eps_G: float
    time: float = 0.0
    proposal: dict = field(default_factory=dict)

    @property
    def k(self):
        return self.records[-1]["k"]

    @property
    def M(self):
        return self.records[-1]["M"]

    def history(self, key):
        """Array of a scalar record entry over the steps (NaN where it is missing)."""
        values = [r.get(key) for r in self.records]
        return np.array([np.nan if v is None else v for v in values], dtype=float)


class CyclicGreedy:
    """Cyclic greedy selection with incremental Cholesky updates.

    problem : a greedy problem (stokes_greedy.StokesGreedyProblem,
              navier_stokes_greedy.NavierStokesGreedyProblem) providing
                kernel, cycle, candidates (dict condition -> ordered points),
                zero_approximation(), residuals(approx, cond),
                propose(cond, idx, selected) -> (list of FunctionalSpec | Replacement, n_new),
                recover(selected, factor, previous) -> approximation (raises RecoveryFailed),
                describe_recovery(approx) -> dict (optional summary of the solve).
    rule    : FGreedyRule or GeometricRule (or a name, see make_rule).
    M_max   : maximal expansion size (number of scalar functionals).
    monitor : optional callable approx -> dict, recorded every ``monitor_every`` steps and at
              the final step (e.g. errors on a test set).
    diagnostics_every : the residual maxima on the full candidate grids are recorded every
              ``diagnostics_every`` steps (and at k = 0 and at the end). Selection evaluates
              residuals only where the scan needs them: f-greedy on the visited conditions,
              geometric greedy not at all; on large candidate grids this dominates the cost.
    """

    def __init__(self, problem, rule="fgreedy", M_max=1000, eps_G=1e-6, pivot_tol=1e-12,
                 monitor=None, monitor_every=1, max_steps=None, verbose=False, diagnostics_every=1):
        self.problem = problem
        self.diagnostics_every = max(1, int(diagnostics_every))
        self.rule = make_rule(rule, eps_G) if isinstance(rule, str) else rule
        self.M_max = int(M_max)
        self.eps_G = float(eps_G)
        self.monitor = monitor
        self.monitor_every = max(1, int(monitor_every))
        self.max_steps = max_steps
        self.verbose = verbose
        self.factor = IncrementalGramFactor(problem.kernel, pivot_tol=pivot_tol,
                                            capacity=min(self.M_max, 4096) or 1,
                                            nugget=getattr(problem, "nugget", 0.0))
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        """Initialization of Algorithm alg:ns_cyclic_greedy: X_{A,0} = {}, s_0 = 0, M_0 = 0, j = 1."""
        p = self.problem
        self.cycle = tuple(p.cycle)                               # pi = (pi_1, ..., pi_m)
        self.conditions = list(dict.fromkeys(self.cycle))         # distinct conditions A
        self.selected = {c: [] for c in self.conditions}          # X_{A,k} (candidate indices)
        self.is_selected = {c: np.zeros(len(p.candidates[c]), dtype=bool) for c in self.conditions}
        self.rule.reset(p)
        self.approx = p.zero_approximation()                      # s_0 = 0
        self._cache = {}
        self.k = 0
        self.position = 0                                         # j - 1 (0-based)
        self.records = [self._record(None, None, 0, False, 0.0, 0.0)]

    def residual(self, cond):
        """R_A[s_k] on all candidates of ``cond`` (eq. ns_greedy_residuals; cached for s_k)."""
        if cond not in self._cache:
            self._cache[cond] = np.asarray(self.problem.residuals(self.approx, cond), dtype=float)
        return self._cache[cond]

    @property
    def residuals(self):
        """All residuals of the current approximation (evaluates every condition)."""
        return {c: self.residual(c) for c in self.conditions}

    def _diagnostics(self):
        res, rem = {}, {}
        for c in self.conditions:
            r = self.residual(c)
            res[c] = float(np.max(r)) if r.size else 0.0
            left = ~self.is_selected[c]
            rem[c] = float(np.max(r[left])) if left.any() else None
        return dict(res=res, res_all=max(res.values()), res_remaining=rem)

    def _record(self, cond, idx, n_added, replaced, t_select, t_recover):
        rec = dict(k=self.k, M=self.factor.M, condition=cond, index=idx,
                   point=None if cond is None else self.problem.candidates[cond][idx].tolist(),
                   n_added=n_added, replaced=replaced, res=None, res_all=None, res_remaining=None,
                   counts={c: len(v) for c, v in self.selected.items()},
                   time_select=t_select, time_recover=t_recover)
        if self.k % self.diagnostics_every == 0:
            rec.update(self._diagnostics())
        if hasattr(self.problem, "describe_recovery"):
            rec["gn"] = self.problem.describe_recovery(self.approx)
        if self.monitor is not None and self.k % self.monitor_every == 0:
            rec.update(self.monitor(self.approx))
        return rec

    # ------------------------------------------------------------ steps
    def next_entry(self):
        """Scan the cycle from the current position; (entry, condition, index) or None.

        Algorithm alg:ns_cyclic_greedy: starting at j, scan at most m entries cyclically for
        the first eligible index i and choose the point of pi_i there. None means that no
        entry is eligible (all remaining residuals <= eps_G, or all grids exhausted).
        """
        m = len(self.cycle)
        for s in range(m):
            i = (self.position + s) % m
            c = self.cycle[i]
            remaining = ~self.is_selected[c]                # Omega_{G,A} \ X_{A,k}
            if not remaining.any():
                continue                                   # exhausted condition
            idx = self.rule.choose(c, remaining, lambda c=c: self.residual(c))
            if idx is not None:
                return i, c, idx
        return None

    def select(self, cond, idx):
        """Try to add candidate ``idx`` of condition ``cond``.

        Returns (status, message): 'ok', 'M_max_exceeded', 'cholesky_breakdown' or
        'recovery_failed'. Only 'ok' changes the state (selected sets, factor, approximation);
        otherwise the proposal is discarded and s_k stays the last accepted approximation.
        """
        if self.is_selected[cond][idx]:
            raise ValueError(f"Candidate {idx} of '{cond}' is already selected.")
        t0 = perf_counter()
        # Functionals of the new point (appended, or one row replaced: n_new = 0).
        change, n_new = self.problem.propose(cond, idx, self.selected)
        # M_k > M_max: return s_{k-1} (the proposed selection exceeds the expansion cap).
        if self.factor.M + n_new > self.M_max:
            return "M_max_exceeded", (f"selecting {cond}[{idx}] would give M = "
                                      f"{self.factor.M + n_new} > M_max = {self.M_max}")
        # Incremental Cholesky update of K_Lambda (only the new rows are computed).
        try:
            if isinstance(change, Replacement):
                prop = self.factor.propose_replace(change)
            else:
                prop = self.factor.propose_append(change)
        except CholeskyBreakdown as exc:
            return "cholesky_breakdown", f"{cond}[{idx}] at M = {self.factor.M}: {exc}"
        assert len(prop.get("keys", [])) == n_new
        self.factor.apply(prop)
        # X_{A,k} = X_{A,k-1} u {x_k}; the other sets are copied.
        tentative = {c: list(v) for c, v in self.selected.items()}
        tentative[cond].append(idx)
        t1 = perf_counter()
        # s_k = OptimalRecovery((X_{A,k})_A) with the updated factor; Navier--Stokes starts
        # Gauss--Newton at z~^(0) = Lambda~_k(s_{k-1}) (``self.approx`` is s_{k-1}).
        try:
            approx = self.problem.recover(tentative, self.factor, self.approx)
        except (RecoveryFailed, np.linalg.LinAlgError, FloatingPointError) as exc:
            self.factor.undo(prop)
            return "recovery_failed", f"{cond}[{idx}] at M = {self.factor.M + n_new}: {exc}"
        except BaseException:
            self.factor.undo(prop)            # keep the state consistent, then re-raise
            raise
        t2 = perf_counter()
        # commit
        self.selected = tentative
        self.is_selected[cond][idx] = True
        self.rule.update(cond, self.problem.candidates[cond][idx])
        self.approx = approx
        self._cache = {}
        self.k += 1
        self.records.append(self._record(cond, idx, n_new, isinstance(change, Replacement),
                                         t1 - t0, t2 - t1))
        self.records[-1]["min_pivot"] = prop["min_pivot"]
        return "ok", ""

    def run(self):
        """Algorithm alg:ns_cyclic_greedy; returns a GreedyResult."""
        start = perf_counter()
        termination, message = None, ""
        while termination is None:                         # for k = 1, 2, ...
            # Second stopping criterion: M_{k-1} = M_max -> return s_{k-1}.
            if self.factor.M >= self.M_max:
                termination = "M_max"
                break
            if self.max_steps is not None and self.k >= self.max_steps:
                termination = "max_steps"
                break
            # First stopping criterion: no entry of the cycle is eligible -> return s_{k-1}.
            entry = self.next_entry()
            if entry is None:
                exhausted = all(m.all() for m in self.is_selected.values())
                termination = "exhausted" if exhausted else "tolerance"
                break
            i, cond, idx = entry
            self.position = (i + 1) % len(self.cycle)      # j <- 1 + (i mod m): resume after i
            # Select, update the factor and recover s_k; a cap overflow, a Cholesky breakdown
            # or a failed recovery discards the proposal and stops.
            status, message = self.select(cond, idx)
            if status != "ok":
                termination = status
                break
            if self.verbose:
                r = self.records[-1]
                print(f"  k = {r['k']:4d}  M = {r['M']:5d}  {cond:>3s}[{idx}]  Res = {r['res_all']:.3e}")
        if self.records[-1]["res"] is None:                # final diagnostics
            self.records[-1].update(self._diagnostics())
        if self.monitor is not None and self.k % self.monitor_every != 0:
            self.records[-1].update(self.monitor(self.approx))
        return GreedyResult(method=self.rule.name, records=self.records, termination=termination,
                            message=message, selected={c: list(v) for c, v in self.selected.items()},
                            approximation=self.approx, factor=self.factor, cycle=self.cycle,
                            M_max=self.M_max, eps_G=self.eps_G, time=perf_counter() - start)


class ZeroApproximation:
    """The zero field s_0 = 0: every evaluation vanishes (velocity, gradient, momentum, ...).

    Its residuals are R_A[0] = ||data||, which drive the first f-greedy selections, and its
    free values give z~^(0) = Lambda~_1(s_0) = 0, so the first Navier--Stokes recovery starts
    from zero (an unsteady Stokes problem in the first Gauss--Newton step).
    """

    def __init__(self, dim):
        self.d = dim

    def velocity(self, X):
        return np.zeros((len(np.atleast_2d(X)), self.d))

    def gradient(self, X):
        return np.zeros((len(np.atleast_2d(X)), self.d, self.d))

    def momentum(self, X):
        return np.zeros((len(np.atleast_2d(X)), self.d))

    nonlinear_momentum = momentum

    def divergence(self, X):
        return np.zeros(len(np.atleast_2d(X)))

    pressure = divergence
