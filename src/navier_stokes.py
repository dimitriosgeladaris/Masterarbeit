r"""
Nonlinear optimal recovery for the incompressible Navier--Stokes equations
(thesis Section sec:navier_stokes).

Idea
----
The problem (eqs. ns_momentum - ns_initial)

    d_t u - nu Delta u + (u . grad) u + grad p = f  in Omega_T,
                                      div u = 0  in Omega_T,
                                          u = g  on Sigma_T,
                                     u(0,.) = u0 in Omega,

is collocated with the linear functionals of eq. ns_collocation_functionals plus the
velocity values and gradients at the momentum points (eq. ns_convection_functionals),
which express the convection term through functional values (eq. ns_convection_values).
This is a nonlinear optimal recovery problem (Definition nlor, eq. ns_nlor) of the partially
affine form p(z) = z_0 + P~(z~) of eq. partially_affine, so the general solver of
optimal_recovery.py applies with:

    Lambda = (Lambda_Lt, Lambda_B, Lambda_B0, Lambda_D | Lambda_U, Lambda_G)   (eq. ns_functional_family)
              \_______________ z_0, n entries ______/   \_ z~, M - n entries _/
    P~(z~)  = convection G_j U_j at the momentum points, 0 elsewhere      (eqs. ns_P_tilde,
    r       = (f(X_Lt), g(X_B), u0(X_B0), 0)                                ns_constraint_map)
    rho(z~) = (r - P~(z~), z~)                                             (eq. ns_feasible_data)

and the reduced problem min_z~ ||rho(z~)||^2_{K_Lambda^{-1}} (eq. ns_reduced_recovery,
Proposition ns_reduction) is solved by optimal_recovery.gauss_newton (Algorithm alg:gn_recovery).

Gradient sets J_j (Section subsec:ns_collocation). The entry d_d u_d is omitted from
Lambda_G
  * at every momentum point for the divergence-free kernel,
  * at momentum points that coincide with a divergence point for the componentwise kernel,
since otherwise the rows of K_Lambda would be linearly dependent. Inside P~ and its Jacobian
the omitted entry is reconstructed as -sum_{k<d} d_k u_k (eq. ns_omitted_gradient). The same
per-point index table ``grad_pos`` is used for the Gram assembly, P~ and its Jacobian.

Gauss--Newton step (Section subsubsec:ns_gauss_newton). J = J_P~ is block diagonal over the
momentum points (eq. ns_jacobian). The step is a linearized collocation problem
(eqs. ns_linearized_problem, ns_newton_collocation) with the Gram matrix
K^lin = A K_Lambda A^T (eq. ns_linearized_system). It is assembled blockwise from the fixed
blocks of K_Lambda (eqs. ns_linearized_cross_blocks, ns_linearized_momentum_block); only
the rows and columns of the linearized momentum functionals mu depend on the iterate.

Burgers. With d = 1, no pressure and no divergence constraint, the same class solves the
viscous Burgers equation d_t u + u d_s u - nu d_s^2 u = f (Remark "Stokes and Burgers"
in the experiments): Lambda = (Lambda_Lt, Lambda_B, Lambda_B0 | Lambda_U, Lambda_G).

Structure
---------
NavierStokesRecovery (a ReducedRecoveryProblem and a KernelExpansionModel):
1. __init__ / _build_reconstruction: Lambda, the sets J_j and the reconstruction matrix R.
2. assemble: K_Lambda, its Cholesky factor and r.
3. split_free, convection, P_tilde: the constraint map P~.
4. jacobian_blocks, jacobian: J = [J_U  J_G] in the momentum rows.
5. linearized_system: A K_Lambda A^T.
6. solve, first_linear_solve: Gauss--Newton.
7. nonlinear_momentum, collocation_residuals: evaluation of the recovered field.

Notation (code -> thesis)
-------------------------
groups 'Lt', 'B', 'B0', 'D', 'U', 'G' -> Lambda_{L^t}, Lambda_B, Lambda_{B_0}, Lambda_D,
Lambda_U, Lambda_G;  U[j], G[j] -> U_j, G_j (incl. reconstructed (d, d), i.e. G^_j);
grad_mask[j] -> J_j;  P_tilde -> P~;  J_U, J_G -> J_U, J_G (eq. ns_linearized_cross_blocks).

Additions to the thesis
-----------------------
* nugget: optional regularization K_Lambda + eta I (absolute, eps of the Forschungsarbeit;
  zero by default). self.K holds the regularized matrix, so merit, linearized systems and
  Gauss--Newton updates all belong to the same problem (see optimal_recovery).
* first_linear_solve: the first Gauss--Newton solve from z~ = 0 (an unsteady Stokes problem,
  after eq. ns_newton_collocation), for tests and as an optional initial guess.
* Coinciding points are detected after rounding to 12 decimals (``_point_keys``).

Dimitrios Geladaris 12/2026
"""

import numpy as np
import scipy.sparse as sp

from optimal_recovery import (FunctionalGroup, ReducedRecoveryProblem, SPDSolver,
                              assemble_gram, gauss_newton, setup_groups)
from stokes import KernelExpansionModel, _values


def _point_keys(X, decimals=12):
    """Hashable keys of the rows of X (rounded) to detect coinciding collocation points."""
    return [tuple(np.round(row, decimals)) for row in np.atleast_2d(X)]


class NavierStokesRecovery(ReducedRecoveryProblem, KernelExpansionModel):
    """Navier--Stokes (d >= 2) or Burgers (d = 1, pressure=None) recovery.

    kernel            : time-dependent kernels.VelocityPressureKernel (eq. ns_product_kernel).
    f_func, g_func, u0_func : forcing, lateral boundary velocity and initial velocity,
                        each X -> (N, d) for rows X = (t, x).
    momentum_points   : X_Lt (rows (t, x), t > 0, x in Omega).
    boundary_points   : X_B on the lateral boundary (t > 0).
    initial_points    : X_B0 at t = 0 (closure of Omega).
    divergence_points : X_D (componentwise kernel only; may coincide with momentum points).
    nugget            : optional regularization eta: K_Lambda + eta I (absolute, not in the
                        thesis; zero by default). Used by every step of Gauss--Newton.
    """

    # -------------------------------------------- 1. functional family
    def __init__(self, kernel, f_func, g_func, u0_func, momentum_points, boundary_points,
                 initial_points, divergence_points=None, nugget=0.0):
        if not kernel.has_time:
            raise ValueError("NavierStokesRecovery needs a space--time kernel (time_kernel set).")
        d = kernel.dim
        self.kernel = kernel
        self.d = d
        self.f_func, self.g_func, self.u0_func = f_func, g_func, u0_func
        self.nugget = float(nugget)
        XL = np.atleast_2d(np.asarray(momentum_points, float))
        XB = np.atleast_2d(np.asarray(boundary_points, float))
        XB0 = np.atleast_2d(np.asarray(initial_points, float))
        XD = None if divergence_points is None else np.atleast_2d(np.asarray(divergence_points, float))
        if XD is not None and len(XD) == 0:
            XD = None
        # Divergence-free kernel: div u = 0 on the native space, so N_D = 0.
        if kernel.divergence_free and XD is not None:
            raise ValueError("N_D = 0 is required for the divergence-free kernel.")
        # X_Lt, X_B, X_B0 are pairwise disjoint (Section subsec:ns_collocation), so no
        # velocity value is prescribed twice.
        keys = [set(_point_keys(X)) for X in (XL, XB, XB0)]
        if keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]:
            raise ValueError("Momentum, lateral and initial point sets must be pairwise disjoint.")

        # Retained gradient indices J_j (lexicographic (i, k), flat index i*d + k).
        # (d, d) is omitted where lambda_D = sum_k lambda_G^(k,k) would make Lambda dependent.
        NL = len(XL)
        omit = np.zeros(NL, dtype=bool)
        if d >= 2:
            if kernel.divergence_free:
                omit[:] = True
            elif XD is not None:
                dkeys = set(_point_keys(XD))
                omit = np.array([k in dkeys for k in _point_keys(XL)])
        grad_mask = np.ones((NL, d * d), dtype=bool)
        grad_mask[omit, d * d - 1] = False
        self.grad_mask = grad_mask
        self.omitted = omit
        # grad_pos[j, i, k] = position of z_G entry (j, i, k) in z_G, or -1 if omitted.
        grad_pos = -np.ones(NL * d * d, dtype=int)
        grad_pos[grad_mask.ravel()] = np.arange(int(grad_mask.sum()))
        self.grad_pos = grad_pos.reshape(NL, d, d)

        # Ordered family Lambda (eq. ns_functional_family): constrained part z_0 first,
        # then the free part z~ = (z_U, z_G).
        groups = [FunctionalGroup("L", XL, "Lt"),
                  FunctionalGroup("V", XB, "B"),
                  FunctionalGroup("V", XB0, "B0")]
        if XD is not None:
            groups.append(FunctionalGroup("D", XD, "D"))
        groups += [FunctionalGroup("V", XL, "U"),
                   FunctionalGroup("G", XL, "G", mask=grad_mask)]
        self.M = setup_groups(kernel, groups)
        self.groups = groups
        self.g = {grp.name: grp for grp in groups}
        self.n = self.g["U"].offset           # n = d N_Lt + d N_B + d N_B0 + N_D
        self.NL = NL
        self.nG = self.g["G"].size
        self.K = None
        self.coeffs = None
        self.result = None
        self._build_reconstruction()

    def _build_reconstruction(self):
        """Sparse R with G_hat_flat = R z_G: the full d x d gradients G^_j of
        Section subsubsec:ns_gauss_newton, with omitted (d, d) entries reconstructed by
        eq. ns_omitted_gradient. R is linear and constant, so it enters P~ and J alike."""
        d, NL = self.d, self.NL
        rows, cols, vals = [], [], []
        for j in range(NL):
            for i in range(d):
                for k in range(d):
                    flat = (j * d + i) * d + k
                    pos = self.grad_pos[j, i, k]
                    if pos >= 0:                # retained entry: copied from z_G
                        rows.append(flat)
                        cols.append(pos)
                        vals.append(1.0)
                    else:                       # omitted (d, d) = -sum_{l<d} (l, l)
                        for l in range(d - 1):
                            rows.append(flat)
                            cols.append(self.grad_pos[j, l, l])
                            vals.append(-1.0)
        self.R = sp.csr_matrix((vals, (rows, cols)), shape=(NL * d * d, self.nG))

    # -------------------------------------------------- 2. assembly
    def assemble(self, gram=None, solver=None):
        """Assemble K_Lambda once, its Cholesky factor and the target vector r
        (eq. ns_constraint_map). K_Lambda does not change during the iteration.

        The greedy methods pass K_Lambda (``gram``, in the order of ``self.groups``, without
        nugget) and/or an existing factorization of K_Lambda + nugget I (``solver``, e.g.
        optimal_recovery.FactorSolver) instead.

        self.K is the regularized matrix K_Lambda + nugget I, the one matrix of the merit, the
        linearized systems and the Gauss--Newton updates.
        """
        K = assemble_gram(self.kernel, self.groups) if gram is None else np.asarray(gram, float)
        if self.nugget:
            K = K + self.nugget * np.eye(K.shape[0])
        self.K = K
        self.K_solver = SPDSolver(self.K) if solver is None else solver
        d = self.d
        parts = [_values(self.f_func, self.g["Lt"].points, d).ravel(),
                 _values(self.g_func, self.g["B"].points, d).ravel(),
                 _values(self.u0_func, self.g["B0"].points, d).ravel()]
        if "D" in self.g:
            parts.append(np.zeros(len(self.g["D"].points)))
        self.r = np.concatenate(parts)
        assert self.r.size == self.n
        return self

    # ------------------------------------------- 3. constraint map P~
    def split_free(self, zt):
        """z~ -> (U (NL, d), G_hat (NL, d, d)) with reconstructed omitted entries.

        U[j] = z_U at (t_j, x_j) (velocity U_j), G_hat[j] = gradient G^_j with
        [i, k] = d_k u_i.
        """
        d, NL = self.d, self.NL
        U = zt[:NL * d].reshape(NL, d)
        G = (self.R @ zt[NL * d:]).reshape(NL, d, d)
        return U, G

    def convection(self, zt):
        """Convection values (G_j U_j)_i at the momentum points, shape (NL, d) (eq. ns_P_tilde).

        With the reconstructed (d, d) entry, G^_j U_j covers both cases of eq. ns_P_tilde.
        """
        U, G = self.split_free(zt)
        return np.einsum("jik,jk->ji", G, U)

    def P_tilde(self, zt):
        """P~(z~) = (P~_Lt(z~), 0, 0, 0) in R^n (eq. ns_constraint_map)."""
        out = np.zeros(self.n)
        out[:self.NL * self.d] = self.convection(zt).ravel()
        return out

    # --------------------------------------------- 4. Jacobian of P~
    def jacobian_blocks(self, zt):
        """J_U (d NL x d NL) and J_G (d NL x n_G), block diagonal over momentum points (eq. ns_jacobian).

        Product rule on G^_j U_j:
            J_U = blockdiag(G^_j)          (vary the velocity, gradient fixed),
            J_G = S_U R,  (S_U)_{(j,i),(j,i,k)} = (U_j)_k   (vary the gradient, velocity fixed).
        """
        d, NL = self.d, self.NL
        U, G = self.split_free(zt)
        J_U = sp.block_diag(list(G), format="csr") if NL else sp.csr_matrix((0, 0))
        # S_U: row (j, i), column (j, i, k) -> U_jk ; J_G = S_U R
        rows = np.repeat(np.arange(NL * d), d)
        cols = np.arange(NL * d * d)
        vals = np.repeat(U, d, axis=0).ravel()          # (j, i, k) -> U[j, k]
        S_U = sp.csr_matrix((vals, (rows, cols)), shape=(NL * d, NL * d * d))
        J_G = (S_U @ self.R).tocsr()
        return J_U, J_G

    def jacobian(self, zt):
        """Full J = DP~(z~), shape (n, M - n); nonzero only in the momentum rows."""
        J_U, J_G = self.jacobian_blocks(zt)
        J_L = sp.hstack([J_U, J_G], format="csr")
        pad = sp.csr_matrix((self.n - J_L.shape[0], J_L.shape[1]))
        return sp.vstack([J_L, pad], format="csr")

    # ------------------------------------- 5. linearized Gram matrix
    def linearized_system(self, zt, J=None):
        """K^lin = A K_Lambda A^T (eq. ns_linearized_system) from the fixed blocks of K_Lambda.

        With A = [[I, 0, 0, 0, J_U, J_G], [0, I, 0, 0, 0, 0], ...]:
            K_{mu X}  = K_{Lt X} + J_U K_{U X} + J_G K_{G X}     (eq. ns_linearized_cross_blocks),
            K_{mu mu} = K_{mu Lt} + K_{mu U} J_U^T + K_{mu G} J_G^T (eq. ns_linearized_momentum_block),
        and the (B, B0, D) x (B, B0, D) block is copied from K_Lambda. Overrides the dense
        reference implementation of ReducedRecoveryProblem; ``J`` is not used.
        """
        K = self.K
        sL, sU, sG = self.g["Lt"].slice, self.g["U"].slice, self.g["G"].slice
        nL = sL.stop
        J_U, J_G = self.jacobian_blocks(zt)
        # K_{mu X} for all original families X at once
        K_mu = K[sL, :] + J_U @ K[sU, :] + J_G @ K[sG, :]
        K_mumu = K_mu[:, sL] + (J_U @ K_mu[:, sU].T).T + (J_G @ K_mu[:, sG].T).T
        Klin = np.empty((self.n, self.n))
        Klin[:nL, :nL] = 0.5 * (K_mumu + K_mumu.T)
        Klin[:nL, nL:] = K_mu[:, nL:self.n]
        Klin[nL:, :nL] = K_mu[:, nL:self.n].T
        Klin[nL:, nL:] = K[nL:self.n, nL:self.n]
        return Klin

    # ------------------------------------------------- 6. Gauss--Newton
    def solve(self, mode="armijo", zt0=None, **options):
        """Run Gauss--Newton ('full' or 'armijo'); the field is s_{rho(z~_out)}.

        By construction it satisfies the nonlinear collocation conditions
        eq. ns_collocation_conditions exactly (after Proposition ns_reduction).
        ``options`` are passed on to ``optimal_recovery.gauss_newton`` (tol, max_iter,
        callback, sigma, beta, ...).
        """
        if self.K is None:
            self.assemble()
        self.result = gauss_newton(self, zt0=zt0, mode=mode, **options)
        self.coeffs = self.result.coeffs
        return self.result

    def free_values(self, field):
        """Lambda~(v): the retained free functionals (z_U, z_G) of a field v, in the order of z~.

        ``field`` is any object with velocity(X) and gradient(X) (e.g. a fitted model of other
        point sets). The greedy methods use Lambda~_k(s_{k-1}) as the Gauss--Newton initial
        guess (Section subsec:ns_cyclic_greedy). Omitted (d, d) entries are not part of z~.
        """
        if self.NL == 0:
            return np.zeros(0)
        XL = self.g["U"].points
        U = np.asarray(field.velocity(XL), float).reshape(self.NL, self.d)
        G = np.asarray(field.gradient(XL), float).reshape(self.NL, self.d * self.d)
        return np.concatenate([U.ravel(), G[self.grad_mask]])

    def first_linear_solve(self):
        """Data z~_GN of the first Gauss--Newton solve from z~ = 0 (for verification).

        At z~ = 0, U_j = G_j = 0, so this is the unsteady Stokes collocation problem
        (after eq. ns_newton_collocation).
        """
        zt = np.zeros(self.M - self.n)
        J = self.jacobian(zt)
        Klin = self.linearized_system(zt, J)
        b = self.r - self.P_tilde(zt) + J @ zt
        c = SPDSolver(Klin).solve(b)
        return c, self.gn_free_data(c, J)

    # ---------------------------------------------------- 7. evaluation
    def nonlinear_momentum(self, X):
        """d_t u - nu Delta u + grad p + (u . grad) u at points X, shape (N, d)."""
        u = self.velocity(X)
        G = self.gradient(X)
        return self.momentum(X) + np.einsum("jik,jk->ji", G, u)

    def collocation_residuals(self):
        """Max-norm residuals of all collocation conditions, evaluated from the final field.

        The field s_{rho(z~_out)} satisfies them exactly, so these only measure round-off.
        The momentum residual uses the true d_d u_d; it equals the reconstructed entry
        where the divergence condition holds (eq. ns_omitted_gradient).
        """
        self._check_fitted()
        d = self.d
        res = {}
        XL = self.g["Lt"].points
        res["momentum"] = np.abs(self.nonlinear_momentum(XL) - _values(self.f_func, XL, d)).max()
        XB = self.g["B"].points
        res["boundary"] = np.abs(self.velocity(XB) - _values(self.g_func, XB, d)).max()
        XB0 = self.g["B0"].points
        res["initial"] = np.abs(self.velocity(XB0) - _values(self.u0_func, XB0, d)).max()
        if "D" in self.g:
            res["divergence"] = np.abs(self.divergence(self.g["D"].points)).max()
        return res

    def describe(self):
        """One-line summary of M, n and the functional groups."""
        sizes = ", ".join(f"{g.name}:{g.size}" for g in self.groups)
        return (f"M = {self.M} functionals (n = {self.n} constraints, {self.M - self.n} free), "
                f"blocks [{sizes}], omitted d_d u_d at {int(self.omitted.sum())}/{self.NL} momentum points")
