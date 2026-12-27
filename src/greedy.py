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
with its Cholesky factor, which is extended by one row for each appended scalar functional.
As in the f-greedy of the Forschungsarbeit (PDEGreedyWave.fgreedy), the inverse factor
C = L^{-1} of K_Lambda = L L^T is stored, so that K_Lambda^{-1} = C^T C and the coefficients are
alpha = C^T (C b). For a new functional with Gram column KX (against all functionals before it)
and KXX = lambda^x lambda^y K(x, y):

    dm = C KX,   dmm^2 = KXX - dm^T dm,   cmm = 1 / dmm,   cm = -cmm C^T dm,
    C_new = [[C, 0], [cm^T, cmm]].

dmm^2 is the squared power function of the new functional with respect to the previous ones
(dmm = L_nn is the new pivot). Only the Gram entries between the new functionals and the
selected ones are evaluated, with the kernel derivatives of kernels.VelocityPressureKernel;
neither the Gram matrix of all candidates nor a refactorization of the growing matrix is
needed. This is the partial Cholesky factorization of the thesis: L factors the block of the
selected functionals, pivoted in selection order.

A selection may also replace a functional in place (Navier--Stokes, componentwise kernel: a
divergence point at an existing momentum point replaces d_d u_d by div u = sum_k d_k u_k).
If the new functional is the old one plus functionals of earlier rows, Lambda' = T Lambda with
T = I + sum_a e_t e_a^T, then K' = T K T^T and L' = T L: the rows a are added to row t, which
stays lower triangular because every a precedes t. The diagonal entry L_tt is unchanged
(the rows a vanish in column t), all other rows are unaffected and M_k = M_{k-1}. For the
inverse factor, C' = C T^{-1} with T^{-1} = I - sum_a e_t e_a^T: column t of C is subtracted
from the columns a.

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
2. IncrementalGramFactor: K and its inverse Cholesky factor C = L^{-1} in selection order.
3. Selection rules: FGreedyRule, GeometricRule.
4. CyclicGreedy: Algorithm alg:ns_cyclic_greedy with diagnostics (GreedyResult).
The problem-specific parts (functionals per condition, recovery, residuals) are supplied by
stokes_greedy.StokesGreedyProblem and navier_stokes_greedy.NavierStokesGreedyProblem.

Additions to the thesis
-----------------------
* Optional nugget (problem.nugget, zero by default): the factor of
  K + nugget I, i.e. the nugget is added to KXX. Note that optimal_recovery.SPDSolver(K, nugget)
  of the full-collocation solvers adds nugget * diag(K) instead.
* Breakdown test (as in the Forschungsarbeit): dmm^2 <= ``pivot_tol`` (absolute, dmm_tol in the
  Forschungsarbeit) or not finite counts as breakdown.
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

from optimal_recovery import FactorSolver, FunctionalGroup, assemble_gram, gram_block


def evaluate_chunked(func, X, chunk=2000):
    """func(X) on chunks of rows (bounds the size of the kernel blocks on large candidate grids)."""
    X = np.asarray(X)
    if len(X) <= chunk:
        return np.asarray(func(X))
    return np.concatenate([np.asarray(func(X[i:i + chunk])) for i in range(0, len(X), chunk)], axis=0)


class ExpansionColumns:
    r"""Kernel columns of fixed evaluation functionals against the growing expansion, kept over the steps.

    For s_k = sum_j alpha_j lambda_j^y K(., y), the values of the functionals mu_i of type
    ``ftype`` at the points X are mu_i(s_k) = sum_j (mu_i^x lambda_j^y K(x, y)) alpha_j = (G alpha)_i
    (optimal_recovery.evaluate_expansion). The columns of G belong to the selected functionals
    and do not change when the coefficients change; a greedy step only appends functionals.
    As in the f-greedy of the Forschungsarbeit (PDEGreedyWave.fgreedy: G[:, i] = g for the new
    functional, snTemp = G @ alpha), the columns are therefore computed once, when their
    functional is selected: O(N) kernel evaluations per step instead of O(N M_k) for a new
    evaluation of the expansion.

    Space--time product grids. If X = {t_1, ..., t_T} x {x_1, ..., x_S} and the kernel has a temporal
    factor, eq. (ns_radial_product_blocks) separates space and time (A = ftype, C the type of
    lambda_j at (t'_j, x'_j)):
        mu_(m,i)(s_k) = sum_terms sign sum_j K^S_term(x_m, x'_j) alpha_j psi^(e)(t_i - t'_j),
        terms (A, C, e, sign): (A, C, 0, +), [A=L] (V, C, 1, +), [C=L] (A, V, 1, -), [A=C=L] (V, V, 2, -).
    Only the spatial columns K^S_term at the S distinct points are stored, and all time levels
    follow from one matrix product per term: K^S_term @ (alpha_j psi^(e)(t_i - t'_j))_{j,i}.
    Other grids (stationary kernels, one time level, random points) store the columns G themselves.

    The columns are stored per functional group of the model (solver order: by group, within a
    group by point in selection order) and appended when a group has new points. All components of
    a point are stored; the coefficient of a component omitted by the mask is set to zero, so that
    a replacement ((d, d) omitted afterwards) does not change the stored columns. A cached point
    that no longer matches the group, e.g. for another run, drops the columns from that point on,
    so the result always equals approx.apply(ftype, X).

    max_bytes : optional memory limit of the stored columns. Columns that do not fit are not stored
                but evaluated anew every time; the stored ones are kept.
    """

    CHUNK = 256        # points per block when columns beyond the limit are evaluated anew

    def __init__(self, kernel, ftype, X, max_bytes=None):
        self.kernel = kernel
        self.ftype = ftype
        self.X = np.atleast_2d(np.asarray(X, dtype=float))
        self.q = kernel.n_components(ftype)
        self.max_bytes = None if max_bytes is None else float(max_bytes)
        self.direct = False    # True if columns of the last evaluation did not fit
        self._groups = {}      # (name, ftype) -> dict(points, G)
        self._set_product_grid()
        # Rows of the stored blocks of one term.
        self.n_rows = (len(self.X) if self.times is None else len(self.space)) * self.q

    def _set_product_grid(self):
        """times, space and the indices with X[i] = (times[it[i]], space[ix[i]]); times = None if X
        is not a product grid with several time levels."""
        self.times = None
        if not self.kernel.has_time or len(self.X) == 0:
            return
        times, it = np.unique(self.X[:, 0], return_inverse=True)
        space, ix = np.unique(self.X[:, 1:], axis=0, return_inverse=True)
        it, ix = it.ravel(), ix.ravel()
        if (len(times) > 1 and len(times) * len(space) == len(self.X)
                and len(np.unique(ix * len(times) + it)) == len(self.X)):
            self.times, self.space, self.it, self.ix = times, space, it, ix

    def _terms(self, C):
        """Terms (row type, column type, order e of psi^(e), sign) for columns of type C."""
        A = self.ftype
        terms = [(A, C, 0, 1.0)]
        if self.times is not None:
            if A == "L":
                terms.append(("V", C, 1, 1.0))
            if C == "L":
                terms.append((A, "V", 1, -1.0))
            if A == "L" and C == "L":
                terms.append(("V", "V", 2, -1.0))
        return terms

    @property
    def rows_per_column(self):
        """Stored numbers per column (upper bound over the column types), to split a memory limit."""
        return self.n_rows * len(self._terms("L"))

    @property
    def nbytes(self):
        return sum(e["G"].nbytes for e in self._groups.values())

    def _evaluate(self, C, P):
        """New columns of the functionals of type C at the points P, shape (n_terms n_rows, len(P) q_C)."""
        if self.times is None:
            return self.kernel.block(self.ftype, self.X, C, P)
        Z = self.space[:, None, :] - P[None, :, 1:]
        return np.concatenate([self.kernel.spatial_block(a, c, Z).transpose(0, 2, 1, 3).reshape(self.n_rows, -1)
                               for a, c, _, _ in self._terms(C)])

    def _store(self, g, P):
        """Store the columns of the group ``g`` (points P) as far as the memory limit allows;
        returns the storage and the number of leading points it contains."""
        q = self.kernel.n_components(g.ftype)
        n_rows = self.n_rows * len(self._terms(g.ftype))
        e = self._groups.setdefault((g.name, g.ftype), dict(points=P[:0], G=np.zeros((n_rows, 0))))
        # Number of leading cached points that still agree with the group.
        n = min(len(e["points"]), len(P))
        same = np.all(e["points"][:n] == P[:n], axis=1)
        k = n if same.all() else int(np.argmin(same))
        n_new = len(P)
        if n_new * q > e["G"].shape[1]:                        # grow (doubling, up to max_bytes)
            cap = max(n_new * q, 2 * e["G"].shape[1])
            if self.max_bytes is not None:
                room = int((self.max_bytes - (self.nbytes - e["G"].nbytes)) // (8 * max(n_rows, 1)))
                cap = max(min(cap, room), e["G"].shape[1])
                n_new = max(min(n_new, cap // q), k)
            if cap > e["G"].shape[1]:
                G = np.zeros((n_rows, cap))
                G[:, :k * q] = e["G"][:, :k * q]
                e["G"] = G
        if k < n_new:
            e["G"][:, k * q:n_new * q] = self._evaluate(g.ftype, P[k:n_new])
        e["points"] = P[:n_new].copy()
        return e["G"], n_new

    def _product(self, C, G, t, alpha):
        """Values at all space--time points, shape (n_rows, T), from the spatial columns G of the
        functionals of type C at times t with coefficients alpha."""
        psi = self.kernel.temporal_factors(t, self.times)      # psi^(e)(t'_j - t_i)
        q = self.kernel.n_components(C)
        out = 0.0
        for i, (_, _, order, sign) in enumerate(self._terms(C)):
            # psi^(e)(t_i - t'_j) = (-1)^e psi^(e)(t'_j - t_i)
            A = (sign * (-1) ** order) * alpha[:, None] * np.repeat(psi[order], q, axis=0)
            out = out + G[i * self.n_rows:(i + 1) * self.n_rows] @ A
        return out

    def apply(self, model, idx=None):
        """approx.apply(ftype, X[idx]) = sum over the groups of G_group alpha_group (flat, by
        point and component); idx: optional indices into X (all points by default)."""
        product = self.times is not None
        rows = None if idx is None else np.asarray(idx, dtype=int)
        flat = None if rows is None else (rows[:, None] * self.q + np.arange(self.q)).ravel()
        if product:
            out = np.zeros((self.n_rows, len(self.times)))
        else:
            out = np.zeros(self.n_rows if flat is None else len(flat))
        rest = []                                              # parts that are not stored
        for g in model.groups:
            if g.size == 0:
                continue
            P = np.atleast_2d(g.points)
            q = self.kernel.n_components(g.ftype)
            alpha = model.coeffs[g.slice]
            if g.mask is not None:                             # omitted components: coefficient 0
                full = np.zeros(len(P) * q)
                full[np.asarray(g.mask, bool).ravel()] = alpha
                alpha = full
            G, n = self._store(g, P)
            m = n * q
            if product:
                if n:
                    out += self._product(g.ftype, G[:, :m], P[:n, 0], alpha[:m])
                for i in range(n, len(P), self.CHUNK):
                    p = P[i:i + self.CHUNK]
                    out += self._product(g.ftype, self._evaluate(g.ftype, p), p[:, 0],
                                         alpha[i * q:(i + len(p)) * q])
            elif n:
                out += (G[:, :m] if flat is None else G[flat, :m]) @ alpha[:m]
            if n < len(P):
                rest.append((g.ftype, P[n:], alpha[m:]))
        self.direct = bool(rest)
        if product:
            values = out.reshape(len(self.space), self.q, len(self.times))
            it, ix = (self.it, self.ix) if rows is None else (self.it[rows], self.ix[rows])
            return values[ix, :, it].ravel()
        if rest:
            X = self.X if rows is None else self.X[rows]
            out += evaluate_chunked(lambda Y: sum(self.kernel.block(self.ftype, Y, C, p) @ a for C, p, a in rest),
                                    X).ravel()
        return out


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
    """The incremental Cholesky update failed numerically (the proposal is discarded).

    dmm_sq: the squared power function dmm^2 that failed the test (None if not computed).
    """

    def __init__(self, message, dmm_sq=None):
        super().__init__(message)
        self.dmm_sq = dmm_sq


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
# 2. Gram matrix and inverse Cholesky factor in selection order
# =============================================================================
class IncrementalGramFactor:
    """K_Lambda of the selected functionals in selection order and its inverse Cholesky factor.

    K + nugget I = L L^T (no scaling) and C = L^{-1}, lower triangular, as in the f-greedy of the
    Forschungsarbeit. Then (K + nugget I)^{-1} = C^T C.
    Updates are two-phase: ``propose_*`` computes the new entries without changing the state
    (raises CholeskyBreakdown), ``apply`` writes them, ``undo`` restores the previous state.

    pivot_tol : breakdown tolerance for dmm^2 (absolute; dmm_tol in the Forschungsarbeit).
    nugget    : regularization added to KXX (eps in the Forschungsarbeit; zero by default).
    """

    def __init__(self, kernel, pivot_tol=1e-12, capacity=64, nugget=0.0):
        self.kernel = kernel
        self.pivot_tol = float(pivot_tol)
        self.nugget = float(nugget)          # factor of K + nugget I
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
        self._C = np.zeros((capacity, capacity))

    def _ensure(self, size):
        if size <= self.capacity:
            return
        new = max(size, 2 * self.capacity)
        K, C = self._K, self._C
        self._alloc(new)
        M = self.M
        self._K[:M, :M], self._C[:M, :M] = K[:M, :M], C[:M, :M]

    @property
    def K(self):
        """K_Lambda in selection order (without nugget)."""
        return self._K[:self.M, :self.M]

    @property
    def C(self):
        """Inverse Cholesky factor C = L^{-1} of K + nugget I in selection order."""
        return self._C[:self.M, :self.M]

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
        """New rows of K and C for appended functionals, one rank-1 update per scalar functional.

        The current K is the leading principal block of K_new (selection order), so only the
        new rows are computed (after Algorithm alg:ns_cyclic_greedy). For the j-th new functional
        with Gram column KX against all functionals before it (the selected ones and the new
        ones before j), as in the f-greedy of the Forschungsarbeit:
            dm     = C KX,
            dmm^2  = KXX + nugget - dm^T dm      (squared power function),
            cmm    = 1 / dmm,   cm = -cmm C^T dm,   C <- [[C, 0], [cm^T, cmm]].
        dmm^2 <= pivot_tol (or not finite) means that the new functional is (numerically)
        linearly dependent on the previous ones: the breakdown of the incremental Cholesky update
        (proposal discarded, s_k returned).
        """
        groups = [s.group(self.kernel) for s in specs]
        # Kernel blocks: KXX_block between the new functionals, KX_block between the new and the
        # selected functionals.
        KXX_block = assemble_gram(self.kernel, groups)          # also sets the group sizes
        KX_block = self.cross_block(groups)
        M, m = self.M, len(KXX_block)
        # The new rows are computed in the rows M, ..., M + m - 1 of the storage, which are not
        # part of the state until ``apply`` sets M_k = M + m.
        self._ensure(M + m)
        dmm_sq_new = np.zeros(m)
        for j in range(m):
            n = M + j                                   # number of functionals before j
            KX = np.concatenate([KX_block[j], KXX_block[j, :j]])
            KXX = KXX_block[j, j] + self.nugget
            C = self._C[:n, :n]
            # ---- Cholesky update with breakdown detection ----
            dm = C @ KX
            dmm_sq = KXX - dm @ dm
            if (not np.isfinite(dmm_sq)) or dmm_sq <= self.pivot_tol:
                raise CholeskyBreakdown(f"dmm^2 = {dmm_sq:.3e} <= pivot_tol = {self.pivot_tol:g} "
                                        f"(new functional {j + 1} of {m})", dmm_sq=float(dmm_sq))
            dmm = np.sqrt(dmm_sq)
            cmm = 1.0 / dmm
            cm = -(C.T @ dm) * cmm
            self._C[n, :n] = cm
            self._C[n, n] = cmm
            dmm_sq_new[j] = dmm_sq
        keys = [k for s in specs for k in s.keys()]
        ftypes = [s.ftype for s in specs for _ in s.comps]
        comps = [int(c) for s in specs for c in s.comps]
        points = [s.point for s in specs for _ in s.comps]
        return dict(kind="append", KX=KX_block, KXX=KXX_block, C_rows=self._C[M:M + m, :M + m].copy(),
                    keys=keys, ftypes=ftypes, comps=comps, points=points,
                    min_pivot=float(dmm_sq_new.min()))

    def propose_replace(self, rep):
        """Row t of K and columns of C for lambda_t <- lambda_t + sum_a lambda_a (Lambda' = T Lambda).

        With T = I + sum_a e_t e_a^T: K' = T K T^T and L' = T L, i.e. the rows a are added to
        row t of L. Since every a < t, L' stays lower triangular with unchanged diagonal (thesis),
        so dmm_t^2 = L_tt^2 does not change and no new breakdown can occur. For the inverse factor
            C' = L'^{-1} = C T^{-1},   T^{-1} = I - sum_a e_t e_a^T,
        i.e. column t of C is subtracted from the columns a; all other entries are unchanged.
        """
        if self.nugget:
            raise ValueError("In-place replacement is exact only without a nugget (T (K + nugget I) T^T "
                             "is not the nugget-regularized matrix of T K T^T).")
        t = self._row_of[rep.target]
        added = [self._row_of[k] for k in rep.added]
        if any(a >= t for a in added):
            raise ValueError("The added rows must precede the replaced row.")
        rows = [t] + added
        K = self.K
        k_row = K[rows].sum(axis=0)                               # row t of T K
        k_tt = k_row[rows].sum()                                  # (T K T^T)_tt
        k_row = k_row.copy()
        k_row[t] = k_tt                                           # row t of T K T^T
        if not np.isfinite(k_tt) or k_tt <= 0:
            raise CholeskyBreakdown("nonpositive diagonal entry of the replaced functional")
        C = self.C
        C_cols = C[:, added] - C[:, [t]]                          # columns a of C T^{-1}
        return dict(kind="replace", t=t, added=added, C_cols=C_cols, K_row=k_row, rep=rep,
                    min_pivot=float(1.0 / C[t, t] ** 2),
                    old=dict(C_cols=C[:, added].copy(), K_row=K[t].copy(), key=self.keys[t],
                             ftype=self.ftypes[t], comp=self.comps[t], pid=self.pids[t]))

    def apply(self, prop):
        """Write a proposal into the factor (returns the proposal as undo token)."""
        if prop["kind"] == "append":
            M, m = self.M, len(prop["keys"])
            self._ensure(M + m)
            self._K[M:M + m, :M] = prop["KX"]
            self._K[:M, M:M + m] = prop["KX"].T
            self._K[M:M + m, M:M + m] = prop["KXX"]
            self._C[M:M + m, :M + m] = prop["C_rows"]
            for i, key in enumerate(prop["keys"]):
                self._row_of[key] = M + i
            self.keys += prop["keys"]
            self.ftypes += prop["ftypes"]
            self.comps += prop["comps"]
            self.pids += [self._pid(x) for x in prop["points"]]
            self.M = M + m
        else:
            t, rep = prop["t"], prop["rep"]
            self._C[:self.M, prop["added"]] = prop["C_cols"]
            self._K[t, :self.M] = prop["K_row"]
            self._K[:self.M, t] = prop["K_row"]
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
            self._C[:self.M, prop["added"]] = old["C_cols"]
            self._K[t, :self.M] = old["K_row"]
            self._K[:self.M, t] = old["K_row"]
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

    def solver(self, perm, copy=True):
        """FactorSolver acting in solver order with the inverse factor C in selection order.

        copy=False: the solver uses the storage of C itself. Appending functionals does not change
        it, but a replacement does, so it may only be used until the next accepted selection.
        """
        return FactorSolver(np.array(self.C) if copy else self.C, perm, nugget=self.nugget)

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
