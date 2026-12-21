r"""
Cyclic greedy recovery for the Navier--Stokes equations and, with d = 1, the viscous Burgers
equation (thesis Section subsec:ns_cyclic_greedy). Generic machinery: greedy.py; recovery:
navier_stokes.NavierStokesRecovery on the selected point sets.

Conditions, functionals and residuals (table and eq. ns_greedy_residuals)
-------------------------------------------------------------------------
    'Lt' momentum   Lambda_{L^t}, Lambda_U, Lambda_G at the point (2d + |J_j| functionals)
                    R = || u_t - nu Delta u + (u . grad) u + grad p - f ||_2,
                    with the physical velocity gradient of the current approximation;
    'D'  divergence Lambda_D (componentwise kernel only)      R = |div u|;
    'B'  boundary   Lambda_B on the lateral boundary           R = ||u - g||_2;
    'B0' initial    Lambda_{B_0} at t = 0 (closure of Omega)    R = ||u(0, .) - u0||_2.
Burgers (d = 1, no pressure, no divergence) uses the same momentum residual
u_t - nu u_xx + u u_x - f.

The residuals are those of the four blocks of the constraint map P (eq. ns_constraint_map),
i.e. eq. f_greedy_residual. R_{L^t} is the residual of the full momentum equation, with the
convection (u . grad) u = G U computed from the physical gradient. At points of X_{D,k} this
equals the convection with the reconstructed (d, d) entry (eq. ns_omitted_gradient), because
s_k satisfies div u = 0 there; so "the full velocity gradient at candidates outside X_{D,k}"
of the thesis and the physical gradient everywhere give the same residual.

Number of scalar functionals added per selection (M_k - M_{k-1}):
    'Lt': 2d + |J_j| = d(d + 2), or d(d + 2) - 1 if (d, d) is omitted (3 for Burgers);
    'B', 'B0': d;   'D': 1, or 0 if it replaces the (d, d) row of an existing momentum point.

Cycles (eq. ns_greedy_cycles): componentwise (Lt, D, B, Lt, D, B0), divergence-free
(Lt, B, Lt, B0), Burgers (Lt, B, Lt, B0) (Remark "Stokes and Burgers"). The interior
conditions, posed on the (d+1)-dimensional Omega_T, get two entries per cycle; the boundary
and initial conditions on d-dimensional sets get one.

Momentum--divergence overlap (componentwise kernel). A point may be selected for both
conditions (two selections). If the divergence point comes first, the momentum functionals are
appended without the (d, d) gradient. If the momentum point comes first, the divergence
functional replaces the (d, d) gradient in its row of the factor (greedy.Replacement:
div u = d_d u_d + sum_{k<d} d_k u_k, the rows (k, k), k < d, precede (d, d) in the lexicographic
order of J_j); then k increases and M_k does not. NavierStokesRecovery detects the coinciding
point, omits (d, d) from J_j, adds the divergence constraint with target zero and uses the
reconstruction eq. ns_omitted_gradient in P~ at that point. For the divergence-free kernel
(d, d) is omitted at every momentum point and N_D = 0.

Recovery. Algorithm alg:gn_recovery (optimal_recovery.gauss_newton) with the options of the
full-collocation solver (mode 'armijo' or 'full', tol, max_iter, ...), initialized with
z~^(0) = Lambda~_k(s_{k-1}): velocity and retained gradient values of the previous accepted
approximation at all selected momentum points, the new one included (z~^(0) = 0 for k = 1).
K_Lambda and its Cholesky factor come from the incremental factor (greedy.IncrementalGramFactor);
the solver's grouped ordering is matched to the selection order by functional keys.
Every iterate s_{rho(z~)} satisfies the collocation conditions at the selected points exactly
(after Proposition ns_reduction), also if Gauss--Newton stops at max_iter (Remark armijo).
Therefore only a non-finite result discards the proposal ('recovery_failed').

Residual evaluation (greedy.ExpansionColumns). Every residual is a pointwise function of linear
functionals of s_k on the candidate grid: L^t u, u and grad u at Omega_{G,L^t} (the convection
(u . grad) u is formed from the values of u and grad u), div u at Omega_{G,D}, u at Omega_{G,B}
and Omega_{G,B_0}. Their kernel columns against the selected functionals are stored when the
functionals are selected (G of the f-greedy of the Forschungsarbeit), so the values are G alpha.
On the space--time product grids Omega_{G,L^t}, Omega_{G,D}, Omega_{G,B} only the spatial columns at
the distinct spatial points are stored (eq. ns_radial_product_blocks).
The warm start Lambda~_k(s_{k-1}) takes u and grad u at the selected momentum points from the
same columns. ``column_memory`` limits the stored columns (split over the grids by their storage
per column); columns beyond it are evaluated anew for every residual.

Notation (code -> thesis)
-------------------------
'Lt', 'B', 'B0', 'D' -> L^t, B, B_0, D;  candidates[A] -> Omega_{G,A};  selected[A] -> X_{A,k};
FunctionalSpec 'Lt', 'U', 'G', 'B', 'B0', 'D' -> Lambda_{L^t}, Lambda_U, Lambda_G, Lambda_B,
Lambda_{B_0}, Lambda_D;  gradient component c = i*d + k (0-based) -> (i+1, k+1) in J_j,
so c = d*d - 1 is (d, d) and c = k*d + k are the diagonal entries.

Dimitrios Geladaris 12/2026
"""

import numpy as np

from greedy import (ExpansionColumns, FunctionalSpec, RecoveryFailed, Replacement, ZeroApproximation,
                    point_key, solver_keys)
from navier_stokes import NavierStokesRecovery
from stokes import _values

CYCLES = {"componentwise": ("Lt", "D", "B", "Lt", "D", "B0"),
          "divfree": ("Lt", "B", "Lt", "B0"),
          "burgers": ("Lt", "B", "Lt", "B0")}

CONDITION_LABEL = {"Lt": "momentum", "D": "divergence", "B": "boundary", "B0": "initial"}

# Functionals applied to s_k in the residual R_A: L^t u, u and grad u for the momentum residual
# (the convection is formed pointwise from u and grad u), div u, and u on the boundary grids.
RESIDUAL_FTYPES = {"Lt": ("L", "V", "G"), "D": ("D",), "B": ("V",), "B0": ("V",)}


def _points(X, idx, dim):
    """Selected rows X[idx] as an array of shape (len(idx), dim), also when idx is empty."""
    return np.asarray(X, float)[list(idx)].reshape(len(idx), dim)


class NavierStokesGreedyProblem:
    """Greedy problem for greedy.CyclicGreedy (Navier--Stokes for d >= 2, Burgers for d = 1).

    kernel            : space--time kernels.VelocityPressureKernel (pressure=None for Burgers).
    f_func, g_func, u0_func : forcing, lateral boundary velocity, initial velocity (X -> (N, d)).
    momentum_candidates, boundary_candidates, initial_candidates : ordered candidate grids
                        Omega_{G,L^t}, Omega_{G,B}, Omega_{G,B_0} with rows (t, x); pairwise
                        disjoint (the boundary at t = 0 belongs to the initial grid only).
    divergence_candidates : Omega_{G,D} (componentwise kernel, d >= 2; default: the momentum
                        candidates, so both conditions can select the same space--time point).
    gn_options        : options of NavierStokesRecovery.solve (mode, tol, max_iter, sigma, ...).
    cycle             : optional cycle; default by kernel (CYCLES).
    column_memory     : memory limit in bytes of the stored residual columns (default 1 GiB,
                        None: no limit); see the module docstring.
    nugget            : optional regularization K_Lambda + nugget I (zero by default; absolute,
                        eps of the Forschungsarbeit, as in NavierStokesRecovery). It is added to
                        the diagonal in the incremental factor, and Gauss--Newton uses the same
                        regularized matrix throughout. A nugget excludes the in-place replacement,
                        i.e. it is for kernels without divergence functionals at momentum points.
    """

    def __init__(self, kernel, f_func, g_func, u0_func, momentum_candidates, boundary_candidates,
                 initial_candidates, divergence_candidates=None, gn_options=None, cycle=None,
                 nugget=0.0, column_memory=2 ** 30):
        if not kernel.has_time:
            raise ValueError("NavierStokesGreedyProblem needs a space--time kernel.")
        self.kernel = kernel
        self.d = d = kernel.dim
        self.f_func, self.g_func, self.u0_func = f_func, g_func, u0_func
        self.gn_options = dict(gn_options or {})
        self.nugget = float(nugget)
        self.componentwise = d >= 2 and not kernel.divergence_free
        D = 1 + d
        self.candidates = {"Lt": np.asarray(momentum_candidates, float).reshape(-1, D),
                           "B": np.asarray(boundary_candidates, float).reshape(-1, D),
                           "B0": np.asarray(initial_candidates, float).reshape(-1, D)}
        if self.componentwise:
            XD = momentum_candidates if divergence_candidates is None else divergence_candidates
            self.candidates["D"] = np.asarray(XD, float).reshape(-1, D)
        elif divergence_candidates is not None:
            raise ValueError("Divergence candidates are only used for the componentwise kernel (d >= 2).")
        kind = "burgers" if d == 1 else ("componentwise" if self.componentwise else "divfree")
        self.cycle = tuple(cycle) if cycle is not None else CYCLES[kind]
        self.kind = kind
        # Data on the candidate grids (evaluated once).
        self.targets = {"Lt": _values(f_func, self.candidates["Lt"], d),
                        "B": _values(g_func, self.candidates["B"], d),
                        "B0": _values(u0_func, self.candidates["B0"], d)}
        self.keys = {c: [point_key(x) for x in X] for c, X in self.candidates.items()}
        # Kernel columns of the residual functionals on the candidate grids (module docstring);
        # the memory limit is split over the stores in proportion to their storage per column.
        self.columns = {(c, f): ExpansionColumns(kernel, f, self.candidates[c])
                        for c in self.candidates for f in RESIDUAL_FTYPES[c]}
        if column_memory is not None:
            total = max(sum(store.rows_per_column for store in self.columns.values()), 1)
            for store in self.columns.values():
                store.max_bytes = column_memory * store.rows_per_column / total

    # --------------------------------------------------------- functionals
    def omit_dd(self, point, selected):
        """(d, d) is omitted at a momentum point for the divergence-free kernel or if the point
        is a selected divergence point (set J_j of Section subsec:ns_collocation)."""
        if self.d < 2:
            return False
        if not self.componentwise:
            return True
        key = point_key(point)
        return any(self.keys["D"][q] == key for q in selected.get("D", []))

    def propose(self, cond, idx, selected):
        """Functionals added by selecting candidate ``idx`` of ``cond`` and their number.

        The new point gets index j = |X_{A,k}| in its family (selection order), which is its
        position in the corresponding group of NavierStokesRecovery.
        """
        d = self.d
        x = self.candidates[cond][idx]
        j = len(selected[cond])
        if cond == "Lt":
            # Lambda_{L^t} (d), Lambda_U (d) and Lambda_G on J_j (lexicographic, eq.
            # ns_functional_family); (d, d) omitted for the divergence-free kernel or if the
            # point is already a divergence point (divergence selected first).
            gcomps = np.arange(d * d)
            if self.omit_dd(x, selected):
                gcomps = gcomps[:-1]
            specs = [FunctionalSpec("Lt", "L", x, j, np.arange(d)),
                     FunctionalSpec("U", "V", x, j, np.arange(d)),
                     FunctionalSpec("G", "G", x, j, gcomps)]
            return specs, 2 * d + len(gcomps)
        if cond in ("B", "B0"):
            # Lambda_B / Lambda_{B_0}: the d velocity values at (t, x) or (0, x).
            return [FunctionalSpec(cond, "V", x, j, np.arange(d))], d
        if cond == "D":
            key = point_key(x)
            for jm, im in enumerate(selected["Lt"]):
                if self.keys["Lt"][im] == key:
                    # Momentum point selected first: replace lambda_G^(d,d) in place by
                    # lambda_D = lambda_G^(d,d) + sum_{k<d} lambda_G^(k,k); the rows (k, k),
                    # k < d, precede (d, d) in the lexicographic order of J_j. M_k = M_{k-1}.
                    rep = Replacement(target=("G", jm, d * d - 1),
                                      added=[("G", jm, k * d + k) for k in range(d - 1)],
                                      new_key=("D", j, 0), ftype="D", point=x)
                    return rep, 0
            # Otherwise Lambda_D is appended (one functional).
            return [FunctionalSpec("D", "D", x, j, np.array([0]))], 1
        raise ValueError(f"Unknown condition '{cond}'.")

    # ------------------------------------------------------------ recovery
    def build_model(self, selected):
        """NavierStokesRecovery on the selected point sets (each in selection order)."""
        D = 1 + self.d
        XL = _points(self.candidates["Lt"], selected.get("Lt", []), D)
        XB = _points(self.candidates["B"], selected.get("B", []), D)
        XB0 = _points(self.candidates["B0"], selected.get("B0", []), D)
        XD = None
        if self.componentwise and selected.get("D"):
            XD = _points(self.candidates["D"], selected["D"], D)
        return NavierStokesRecovery(self.kernel, self.f_func, self.g_func, self.u0_func,
                                    XL, XB, XB0, divergence_points=XD, nugget=self.nugget)

    def recover(self, selected, factor, previous):
        """Gauss--Newton on the selected sets with the incremental factor and the warm start
        z~^(0) = Lambda~_k(previous).

        This is OptimalRecovery((X_{A,k})_A) of Algorithm alg:ns_cyclic_greedy: the problem
        eq. ns_nlor on the selected point sets, solved by Algorithm alg:gn_recovery. K_Lambda
        is not reassembled or refactorized; its factor in selection order is mapped to the
        ordering eq. ns_functional_family of the solver by the permutation of the keys. The model
        reads K_Lambda and the factor from the storage of ``factor`` (no copies), which is valid
        until the next accepted selection; then ``previous`` gives up its reference.
        """
        model = self.build_model(selected)
        perm = factor.permutation(solver_keys(self.kernel, model.groups))
        model.assemble(gram=factor.K, solver=factor.solver(perm, copy=False), rows=np.argsort(perm))
        # z~^(0) = Lambda~_k(s_{k-1}): velocity and retained gradient values of the previous
        # approximation at all momentum points of step k (zero for k = 1, s_0 = 0), taken from
        # the stored columns (the selected momentum points are candidates of Omega_{G,L^t}).
        field = previous
        if not isinstance(previous, ZeroApproximation):
            field = _CandidateValues(self, previous, selected.get("Lt", []))
        zt0 = model.free_values(field)
        result = model.solve(zt0=zt0, **self.gn_options)
        # The iterates are feasible regardless of convergence (Remark armijo); only a
        # non-finite result discards the proposal.
        if result.termination == "nonfinite" or not np.all(np.isfinite(result.coeffs)):
            raise RecoveryFailed(f"Gauss--Newton ended with '{result.termination}'")
        model.warm_start = zt0
        if not isinstance(previous, ZeroApproximation):
            previous.release_gram()
        return model

    def describe_recovery(self, approx):
        res = getattr(approx, "result", None)
        if res is None:
            return None
        return dict(termination=res.termination, n_iter=res.n_iter, backtracks=res.backtracks,
                    merit=float(res.merits[-1]) if len(res.merits) else None)

    def zero_approximation(self):
        return ZeroApproximation(self.d)

    # ------------------------------------------------------------ residuals
    def values(self, approx, cond, ftype, idx=None):
        """Functionals of type ``ftype`` applied to approx at the candidates of ``cond`` (or at
        the candidates idx), shape (N, q), from the stored columns."""
        X = self.candidates[cond]
        n = len(X) if idx is None else len(idx)
        q = self.kernel.n_components(ftype)
        if isinstance(approx, ZeroApproximation) or n == 0:
            return np.zeros((n, q))
        return self.columns[cond, ftype].apply(approx, idx).reshape(n, q)

    def residuals(self, approx, cond):
        """Pointwise residual R_A[approx] on all candidates of ``cond`` (eq. ns_greedy_residuals)."""
        X = self.candidates[cond]
        if len(X) == 0:
            return np.zeros(0)
        d = self.d
        if cond == "Lt":
            # R_{L^t} = ||L^t v + Q(v) - f||_2 with the physical gradient (module docstring),
            # as NavierStokesRecovery.nonlinear_momentum: L^t u + (grad u) u
            U = self.values(approx, cond, "V")
            G = self.values(approx, cond, "G").reshape(len(X), d, d)
            r = self.values(approx, cond, "L") + np.einsum("jik,jk->ji", G, U) - self.targets["Lt"]
            return np.linalg.norm(r, axis=1)
        if cond == "D":
            # R_D = |D v| = |div u|
            return np.abs(self.values(approx, cond, "D").ravel())
        # R_B = ||u - g||_2 on Sigma_T, R_{B_0} = ||u(0, .) - u0||_2
        r = self.values(approx, cond, "V") - self.targets[cond]
        return np.linalg.norm(r, axis=1)


class _CandidateValues:
    """Velocity and gradient of a fitted approximation at the selected momentum points, from the
    stored columns of the momentum grid (for NavierStokesRecovery.free_values)."""

    def __init__(self, problem, approx, idx):
        self.problem, self.approx = problem, approx
        self.idx = np.asarray(list(idx), dtype=int)
        self.X = problem.candidates["Lt"][self.idx]

    def _at(self, X, ftype):
        if not np.array_equal(np.atleast_2d(X), self.X):
            raise ValueError("Points differ from the selected momentum points.")
        return self.problem.values(self.approx, "Lt", ftype, self.idx)

    def velocity(self, X):
        return self._at(X, "V")

    def gradient(self, X):
        d = self.problem.d
        return self._at(X, "G").reshape(-1, d, d)
