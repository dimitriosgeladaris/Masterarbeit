r"""
Nonlinear optimal recovery for the incompressible Navier--Stokes equations
(thesis Section "Nonlinear Optimal Recovery for the Navier--Stokes Equations")

    d_t u - nu Delta u + (u . grad) u + grad p = f  in Omega_T,
                                      div u = 0  in Omega_T,
                                          u = g  on Sigma_T,
                                     u(0,.) = u0 in Omega,

and, with d = 1, no pressure and no divergence constraint, for the viscous
Burgers equation  d_t u + u d_s u - nu d_s^2 u = f.

Functional family (eq. ns_functional_family)
    Lambda = (Lambda_Lt, Lambda_B, Lambda_B0, Lambda_D, Lambda_U, Lambda_G),
with Lambda_U, Lambda_G the velocity values and retained gradients d_k u_i at the
momentum points. The retained gradient set J_j omits (d, d)
  * at every momentum point for the divergence-free kernel,
  * at momentum points that coincide with a divergence point for the diagonal kernel,
and the omitted entry is reconstructed as -sum_{k<d} d_k u_k (zero trace).
The same per-point index table ``grad_pos`` is used for the Gram assembly, the
convection map P~ and its Jacobian.

The reduced problem min_z~ rho(z~)^T K^{-1} rho(z~), rho(z~) = (r - P~(z~), z~), is
solved by ``optimal_recovery.gauss_newton``. The linearized Gram matrix
A K A^T is assembled blockwise from the fixed blocks of K_Lambda
(eqs. ns_linearized_cross_blocks, ns_linearized_momentum_block); only the
blocks of the linearized momentum functionals mu depend on the iterate.
"""

import numpy as np
import scipy.sparse as sp

from optimal_recovery import (FunctionalGroup, ReducedRecoveryProblem, SPDSolver,
                              assemble_gram, gauss_newton, setup_groups)
from stokes import KernelExpansionModel, _values


def _point_keys(X, decimals=12):
    return [tuple(np.round(row, decimals)) for row in np.atleast_2d(X)]


class NavierStokesRecovery(ReducedRecoveryProblem, KernelExpansionModel):
    """Navier--Stokes (d >= 2) or Burgers (d = 1, pressure=None) recovery.

    kernel            : time-dependent kernels.VelocityPressureKernel.
    f_func, g_func, u0_func : forcing, lateral boundary velocity and initial velocity,
                        each X -> (N, d) for rows X = (t, x).
    momentum_points   : X_Lt (rows (t, x), t > 0, x in Omega).
    boundary_points   : X_B on the lateral boundary (t > 0).
    initial_points    : X_B0 at t = 0 (closure of Omega).
    divergence_points : X_D (diagonal kernel only; may coincide with momentum points).
    nugget            : optional relative regularization of the Cholesky factor of K_Lambda.
    """

    def __init__(self, kernel, f_func, g_func, u0_func, momentum_points, boundary_points,
                 initial_points, divergence_points=None, nugget=0.0, lin_nugget=0.0):
        if not kernel.has_time:
            raise ValueError("NavierStokesRecovery needs a space--time kernel (time_kernel set).")
        d = kernel.dim
        self.kernel = kernel
        self.d = d
        self.f_func, self.g_func, self.u0_func = f_func, g_func, u0_func
        self.nugget, self.lin_nugget = nugget, lin_nugget
        XL = np.atleast_2d(np.asarray(momentum_points, float))
        XB = np.atleast_2d(np.asarray(boundary_points, float))
        XB0 = np.atleast_2d(np.asarray(initial_points, float))
        XD = None if divergence_points is None else np.atleast_2d(np.asarray(divergence_points, float))
        if XD is not None and len(XD) == 0:
            XD = None
        if kernel.divergence_free and XD is not None:
            raise ValueError("N_D = 0 is required for the divergence-free kernel.")
        keys = [set(_point_keys(X)) for X in (XL, XB, XB0)]
        if keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]:
            raise ValueError("Momentum, lateral and initial point sets must be pairwise disjoint.")

        # Retained gradient indices J_j (lexicographic (i, k), flat index i*d + k).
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
        self.n = self.g["U"].offset
        self.NL = NL
        self.nG = self.g["G"].size
        self.K = None
        self.coeffs = None
        self.result = None
        self._build_reconstruction()

    # ----------------------------------------------------------- assembly
    def _build_reconstruction(self):
        """Sparse R with G_hat_flat = R z_G (full d x d gradients incl. reconstructed (d, d))."""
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

    def assemble(self):
        """Assemble K_Lambda once, its Cholesky factor and the target vector r."""
        self.K = assemble_gram(self.kernel, self.groups)
        self.K_solver = SPDSolver(self.K, nugget=self.nugget)
        d = self.d
        parts = [_values(self.f_func, self.g["Lt"].points, d).ravel(),
                 _values(self.g_func, self.g["B"].points, d).ravel(),
                 _values(self.u0_func, self.g["B0"].points, d).ravel()]
        if "D" in self.g:
            parts.append(np.zeros(len(self.g["D"].points)))
        self.r = np.concatenate(parts)
        assert self.r.size == self.n
        return self

    # ------------------------------------------------- constraint map P~
    def split_free(self, zt):
        """z~ -> (U (NL, d), G_hat (NL, d, d)) with reconstructed omitted entries."""
        d, NL = self.d, self.NL
        U = zt[:NL * d].reshape(NL, d)
        G = (self.R @ zt[NL * d:]).reshape(NL, d, d)
        return U, G

    def convection(self, zt):
        """Convection values (G_j U_j)_i at the momentum points, shape (NL, d) (eq. ns_P_tilde)."""
        U, G = self.split_free(zt)
        return np.einsum("jik,jk->ji", G, U)

    def P_tilde(self, zt):
        out = np.zeros(self.n)
        out[:self.NL * self.d] = self.convection(zt).ravel()
        return out

    def jacobian_blocks(self, zt):
        """J_U (d NL x d NL) and J_G (d NL x n_G), block diagonal over momentum points (eq. ns_jacobian)."""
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

    # ------------------------------------------- linearized Gram matrix
    def linearized_system(self, zt, J=None):
        """A K A^T from the fixed blocks of K_Lambda (eqs. ns_linearized_cross_blocks,
        ns_linearized_momentum_block). Only the mu-rows/columns depend on z~."""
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

    # ---------------------------------------------------------- solve
    def solve(self, mode="armijo", zt0=None, **options):
        """Run Gauss--Newton ('full' or 'armijo'); the field is s_{rho(z~_out)}.

        ``options`` are passed on to ``optimal_recovery.gauss_newton`` (tol, max_iter,
        callback, sigma, beta, ...).
        """
        if self.K is None:
            self.assemble()
        self.result = gauss_newton(self, zt0=zt0, mode=mode, **options)
        self.coeffs = self.result.coeffs
        return self.result

    def first_linear_solve(self):
        """Data z~_GN of the first Gauss--Newton solve from z~ = 0 (for verification)."""
        zt = np.zeros(self.M - self.n)
        J = self.jacobian(zt)
        Klin = self.linearized_system(zt, J)
        b = self.r - self.P_tilde(zt) + J @ zt
        c = SPDSolver(Klin).solve(b)
        return c, self.gn_free_data(c, J)

    # ------------------------------------------------------ evaluation
    def nonlinear_momentum(self, X):
        """d_t u - nu Delta u + grad p + (u . grad) u at points X, shape (N, d)."""
        u = self.velocity(X)
        G = self.gradient(X)
        return self.momentum(X) + np.einsum("jik,jk->ji", G, u)

    def collocation_residuals(self):
        """Max-norm residuals of all collocation conditions, evaluated from the final field."""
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
        sizes = ", ".join(f"{g.name}:{g.size}" for g in self.groups)
        return (f"M = {self.M} functionals (n = {self.n} constraints, {self.M - self.n} free), "
                f"blocks [{sizes}], omitted d_d u_d at {int(self.omitted.sum())}/{self.NL} momentum points")
