r"""
Cyclic greedy recovery for the stationary Stokes problem (thesis Section subsec:ns_cyclic_greedy,
Remark "Stokes and Burgers"). Generic machinery: greedy.py; recovery: stokes.StokesCollocation
(linear generalized interpolation) on the selected point sets.

Conditions, functionals and residuals
-------------------------------------
    'L' momentum   Lambda_L (d functionals)   R = || -nu Delta u + grad p - f ||_2;
    'D' divergence Lambda_D (componentwise kernel only)   R = |div u|;
    'B' boundary   Lambda_B (d functionals)   R = || u - g ||_2.
As in the remark, L^t is replaced by L, R_L(x) = ||(L v)(x) - f(x)||_2, and the boundary and
divergence residuals are evaluated on their spatial candidate sets.
Cycles: the Navier--Stokes cycles eq. ns_greedy_cycles without the initial entry,
componentwise (L, D, B, L, D), divergence-free (L, B, L). A momentum and a divergence point
may coincide; the Stokes family has no gradient functionals, so both are simply appended
(no greedy.Replacement).

Recovery. The problem is linear (p = id), so OptimalRecovery is the generalized interpolation
K_Lambda alpha = b_lambda (eq. stokes_generalized_system, Theorem gi_minimum), solved with the
incremental factor in selection order. The interpolant satisfies the collocation conditions
at the selected points, so R_A[s_k] = 0 on X_{A,k} up to round-off.

Dimitrios Geladaris 12/2026
"""

import numpy as np

from greedy import ExpansionColumns, FunctionalSpec, RecoveryFailed, ZeroApproximation, solver_keys
from stokes import StokesCollocation, _values

CYCLES = {"componentwise": ("L", "D", "B", "L", "D"),
          "divfree": ("L", "B", "L")}

CONDITION_LABEL = {"L": "momentum", "D": "divergence", "B": "boundary"}
RESIDUAL_FTYPE = {"L": "L", "D": "D", "B": "V"}     # functional applied to s_k in R_A


class StokesGreedyProblem:
    """Greedy problem for greedy.CyclicGreedy (stationary Stokes).

    kernel              : stationary kernels.VelocityPressureKernel.
    f_func, g_func      : forcing and boundary velocity (X -> (N, d)).
    momentum_candidates, boundary_candidates : ordered grids Omega_{G,L} (interior), Omega_{G,B}.
    divergence_candidates : Omega_{G,D} (componentwise kernel; default: the momentum candidates).
    cycle               : optional cycle; default by kernel (CYCLES).
    """

    def __init__(self, kernel, f_func, g_func, momentum_candidates, boundary_candidates,
                 divergence_candidates=None, cycle=None):
        if kernel.has_time:
            raise ValueError("StokesGreedyProblem is for the stationary problem.")
        self.kernel = kernel
        self.d = d = kernel.dim
        self.f_func, self.g_func = f_func, g_func
        self.componentwise = not kernel.divergence_free
        self.candidates = {"L": np.asarray(momentum_candidates, float).reshape(-1, d),
                           "B": np.asarray(boundary_candidates, float).reshape(-1, d)}
        if self.componentwise:
            XD = momentum_candidates if divergence_candidates is None else divergence_candidates
            self.candidates["D"] = np.asarray(XD, float).reshape(-1, d)
        elif divergence_candidates is not None:
            raise ValueError("Divergence candidates are only used for the componentwise kernel.")
        self.kind = "componentwise" if self.componentwise else "divfree"
        self.cycle = tuple(cycle) if cycle is not None else CYCLES[self.kind]
        self.targets = {"L": _values(f_func, self.candidates["L"], d),
                        "B": _values(g_func, self.candidates["B"], d)}
        # Kernel columns of the residual functionals on each candidate grid against the selected
        # functionals (G of the Forschungsarbeit f-greedy): L u at Omega_{G,L}, div u at Omega_{G,D},
        # u at Omega_{G,B}.
        self.columns = {c: ExpansionColumns(kernel, RESIDUAL_FTYPE[c], X) for c, X in self.candidates.items()}

    def propose(self, cond, idx, selected):
        """Functionals added by selecting candidate ``idx`` of ``cond`` and their number:
        Lambda_L (d), Lambda_B (d) or Lambda_D (1) at the point, with index j = |X_{A,k}|."""
        d = self.d
        x = self.candidates[cond][idx]
        j = len(selected[cond])
        if cond == "L":
            return [FunctionalSpec("L", "L", x, j, np.arange(d))], d
        if cond == "B":
            return [FunctionalSpec("B", "V", x, j, np.arange(d))], d
        if cond == "D":
            return [FunctionalSpec("D", "D", x, j, np.array([0]))], 1
        raise ValueError(f"Unknown condition '{cond}'.")

    def build_model(self, selected):
        """StokesCollocation on the selected point sets X_{L,k}, X_{B,k}, X_{D,k} (selection order)."""
        d = self.d
        pts = lambda c: self.candidates[c][list(selected.get(c, []))].reshape(-1, d)
        XD = pts("D") if self.componentwise and selected.get("D") else None
        return StokesCollocation(self.kernel, self.f_func, self.g_func, pts("L"), pts("B"),
                                 divergence_points=XD)

    def recover(self, selected, factor, previous):
        """Generalized interpolation K_Lambda alpha = b with the incremental factor."""
        model = self.build_model(selected)
        perm = factor.permutation(solver_keys(self.kernel, model.groups))
        model.fit(gram=factor.gram(perm), solver=factor.solver(perm))
        if not np.all(np.isfinite(model.coeffs)):
            raise RecoveryFailed("non-finite coefficients")
        return model

    def describe_recovery(self, approx):
        return None

    def zero_approximation(self):
        return ZeroApproximation(self.d)

    def residuals(self, approx, cond):
        """Pointwise residual R_A[approx] on all candidates of ``cond`` (Remark "Stokes and Burgers").

        The values of the fitted expansion are G alpha with the stored kernel columns
        (ExpansionColumns): only the columns of newly selected functionals are evaluated.
        """
        X = self.candidates[cond]
        if len(X) == 0:
            return np.zeros(0)
        if isinstance(approx, ZeroApproximation):
            values = np.zeros(len(X) * (1 if cond == "D" else self.d))
        else:
            values = self.columns[cond].apply(approx)
        if cond == "D":
            # R_D = |div u|
            return np.abs(values)
        # R_L = ||-nu Delta u + grad p - f||_2,  R_B = ||u - g||_2
        r = values.reshape(len(X), self.d) - self.targets[cond]
        return np.linalg.norm(r, axis=1)
