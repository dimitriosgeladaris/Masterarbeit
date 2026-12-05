"""
Reference solution for the viscous Burgers equation

    u_t + u u_x - nu u_xx = 0,   x in [-1, 1],  t in [0, 1],
    u(t, -1) = u(t, 1) = 0,  u(0, x) = -sin(pi x).

Cole--Hopf: u = -2 nu phi_x / phi with the heat equation phi_t = nu phi_xx and
phi(0, x) = exp(-cos(pi x) / (2 pi nu)) (up to a constant factor). Since the
initial value is 2-periodic and odd, the whole-line heat solution gives

    u(t, x) = - int sin(pi (x - eta)) F(x - eta) G_t(eta) d eta / int F(x - eta) G_t(eta) d eta,
    F(y) = exp(-(cos(pi y) + 1) / (2 pi nu)),  G_t = heat kernel with variance 2 nu t,

and u(t, +-1) = 0 automatically. With eta = sqrt(4 nu t) w both integrals carry
the Gauss--Hermite weight exp(-w^2).

The accuracy of the reference is checked in two ways:
  (1) quadrature convergence: n_quad versus n_quad + 60 Hermite nodes,
  (2) an independent solution by the method of lines (4th-order central
      differences on a fine grid, integrated with solve_ivp, BDF, rtol = atol = 1e-11).

Run with:  python burgers_reference.py     (accuracy check only)
"""

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

# ============================== settings =================================
nu = 0.1                 # viscosity of the accuracy check
n_quad = 120             # number of Gauss--Hermite nodes
# =========================================================================


def cole_hopf(t, x, nu, n_quad=120):
    """Cole--Hopf solution u(t, x) for arrays t, x (broadcast); exact initial value at t = 0."""
    t, x = np.broadcast_arrays(np.asarray(t, float), np.asarray(x, float))
    u = -np.sin(np.pi * x)
    positive = t > 0
    if np.any(positive):
        w, weights = np.polynomial.hermite.hermgauss(n_quad)
        sigma = np.sqrt(4.0 * nu * t[positive])[:, None]
        y = x[positive][:, None] - sigma * w[None, :]
        F = np.exp(-(np.cos(np.pi * y) + 1.0) / (2.0 * np.pi * nu))   # scaled to avoid overflow
        numerator = (weights * np.sin(np.pi * y) * F).sum(axis=1)
        denominator = (weights * F).sum(axis=1)
        u[positive] = -numerator / denominator
    return u


def method_of_lines(nu, t_eval, x_eval, n_grid=2001):
    """Independent fine-grid solution u[it, ix]: 4th-order differences in x, BDF in time."""
    x = np.linspace(-1.0, 1.0, n_grid)
    h = x[1] - x[0]

    def rhs(_, u_inner):
        u = np.concatenate([[0.0], u_inner, [0.0]])
        # two ghost points per side by odd reflection (u is odd about x = +-1)
        ue = np.concatenate([[-u[2], -u[1]], u, [-u[-2], -u[-3]]])
        u_xx = (-ue[4:] + 16 * ue[3:-1] - 30 * ue[2:-2] + 16 * ue[1:-3] - ue[:-4]) / (12 * h * h)
        u_x = (-ue[4:] + 8 * ue[3:-1] - 8 * ue[1:-3] + ue[:-4]) / (12 * h)
        return (nu * u_xx - u * u_x)[1:-1]

    m = n_grid - 2
    sparsity = sp.diags([np.ones(m - abs(k)) for k in range(-2, 3)], list(range(-2, 3)))
    times = np.sort(np.unique(t_eval))
    sol = solve_ivp(rhs, (0.0, times[-1]), -np.sin(np.pi * x[1:-1]), method="BDF", t_eval=times,
                    rtol=1e-11, atol=1e-11, jac_sparsity=sparsity)
    U = np.zeros((len(sol.t), n_grid))
    U[:, 1:-1] = sol.y.T
    return np.array([np.interp(x_eval, x, U[np.searchsorted(sol.t, t)]) for t in t_eval])


def check_reference(nu, n_quad=120):
    """Print and return (quadrature difference, max difference to the method of lines)."""
    t = np.linspace(0.05, 1.0, 20)
    x = np.linspace(-1, 1, 101)
    T, X = np.meshgrid(t, x, indexing="ij")
    u = cole_hopf(T, X, nu, n_quad)
    diff_quad = np.abs(u - cole_hopf(T, X, nu, n_quad + 60)).max()
    diff_mol = np.abs(u - method_of_lines(nu, t, x)).max()
    print(f"Cole--Hopf reference (nu = {nu:g}): max |CH(n={n_quad}) - CH(n={n_quad + 60})| = "
          f"{diff_quad:.2e}, max |CH - method of lines| = {diff_mol:.2e}")
    return diff_quad, diff_mol


if __name__ == "__main__":
    check_reference(nu, n_quad)
