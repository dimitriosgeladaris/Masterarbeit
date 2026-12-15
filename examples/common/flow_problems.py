"""
Problem definitions shared by the full-collocation experiments (examples/collocation/<pde>/) and
the greedy experiments (examples/greedy/<pde>/): domain, viscosity, data, exact or reference
solution, collocation / candidate grids and the test meshes of the error measures.

The test meshes (``test_set``) are those of the greedy TestMonitors, so that full collocation and
the greedy methods are measured on the same points (src/error_measures.TestSet).
"""

import numpy as np

import flow_model  # noqa: F401  (puts ../../src on sys.path)
import grids
from burgers_reference import cole_hopf
from error_measures import TestSet


class StokesPolynomial:
    """2D stationary Stokes flow on [0, 1]^2 with nu = 1 (collocation/stokes, greedy/stokes).

        -nu Delta u + grad p = 0,  div u = 0,  u = exact velocity on the boundary,
        u = (20 x y^3, 5 x^4 - 5 y^4),  p = 60 x^2 y - 20 y^3 + const.
    """

    name = "stokes_2d"
    dim = 2
    nu = 1.0
    domain = dict(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)

    @property
    def lows(self):
        return [self.domain["x_min"], self.domain["y_min"]]

    @property
    def highs(self):
        return [self.domain["x_max"], self.domain["y_max"]]

    @staticmethod
    def u_exact(X):
        x, y = X[:, 0], X[:, 1]
        return np.column_stack([20 * x * y ** 3, 5 * x ** 4 - 5 * y ** 4])

    @staticmethod
    def p_exact(X):
        x, y = X[:, 0], X[:, 1]
        return 60 * x ** 2 * y - 20 * y ** 3

    @staticmethod
    def f_func(X):
        return np.zeros((len(X), 2))

    def collocation_points(self, n):
        """Interior points X_L and boundary points X_B of the n x n grid."""
        return grids.box_interior_grid(self.lows, self.highs, n), grids.box_boundary_grid(self.lows, self.highs, n)

    def test_set(self, n_test):
        """X_test = n_test x n_test closure grid (boundary included; greedy/stokes TestMonitor)."""
        return TestSet(X=grids.box_closure_grid(self.lows, self.highs, n_test), n_boundary=4 * (n_test - 1))


class BurgersSine:
    """1D viscous Burgers equation of Chen et al., Section 3.5.2 (collocation/burgers, greedy/burgers).

        u_t + u u_x - nu u_xx = 0,  x in [-1, 1],  t in [0, 1],
        u(t, -1) = u(t, 1) = 0,  u(0, x) = -sin(pi x);  reference: Cole--Hopf.
    """

    name = "burgers_1d"
    dim = 1
    domain = dict(t_min=0.0, t_max=1.0, x_min=-1.0, x_max=1.0)

    @staticmethod
    def u0_func(X):
        return -np.sin(np.pi * X[:, 1:2])

    @staticmethod
    def zero(X):
        return np.zeros((len(X), 1))

    @staticmethod
    def reference(t_pred, x_pred, nu):
        """Cole--Hopf solution for viscosity nu on the grid (t_pred, x_pred), array [it, ix]."""
        T, X = np.meshgrid(t_pred, x_pred, indexing="ij")
        return cole_hopf(T, X, nu)

    @staticmethod
    def reference_at(X, nu):
        """Cole--Hopf solution at points with rows (t, x), shape (N,)."""
        return cole_hopf(X[:, 0], X[:, 1], nu)

    def collocation_points(self, n_space, n_time):
        """X_{L^t}, X_B and X_{B_0} with rows (t, x)."""
        d = self.domain
        return grids.space_time_cylinder([d["x_min"]], [d["x_max"]], n_space, n_time,
                                         d["t_max"], t_min=d["t_min"])

    def random_points(self, M_interior, M_boundary, seed):
        """Random collocation points of Chen et al. (collocation/burgers, sampling = "random").

        M_interior points uniform in [-1, 1] x (0, 1] (no interior point on t = 0) and M_boundary
        points uniform by arc length on {t = 0} u {x = -1} u {x = 1}. Returns X_{L^t}, X_B, X_{B_0}.
        """
        d = self.domain
        rng = np.random.default_rng(seed)
        (t0, t1), (x0, x1) = (d["t_min"], d["t_max"]), (d["x_min"], d["x_max"])
        X_L = np.column_stack([t1 - rng.uniform(0.0, t1 - t0, M_interior), rng.uniform(x0, x1, M_interior)])
        # Arc length on the boundary: [0, x1 - x0) bottom, then the left and the right side.
        s = rng.uniform(0.0, (x1 - x0) + 2 * (t1 - t0), M_boundary)
        bottom = s < x1 - x0
        X_B0 = np.column_stack([np.full(bottom.sum(), t0), x0 + s[bottom]])
        s = s[~bottom] - (x1 - x0)
        left = s < t1 - t0
        X_B = np.column_stack([t0 + np.where(left, s, s - (t1 - t0)), np.where(left, x0, x1)])
        return X_L, X_B, X_B0

    def test_set(self, n_test, n_test_t):
        """T_test x X_test: n_test equidistant points on [-1, 1] (x = +-1 included) at n_test_t
        equidistant times (0 and T included). 60 x 60 is the test grid of Chen et al. (their code,
        NonLinPDEs-GPsolver: linspace(0, 1, 60) x linspace(-1, 1, 60)); greedy/burgers TestMonitor."""
        d = self.domain
        X = grids.box_closure_grid([d["x_min"]], [d["x_max"]], n_test)
        return TestSet(X=X, times=np.linspace(d["t_min"], d["t_max"], n_test_t), n_boundary=2)


class TaylorGreen:
    """2D decaying Taylor--Green vortex on [0, 1]^2, t in [0, 1] (collocation/taylor_green,
    greedy/taylor_green).

    With k = n_cells pi and E(t) = exp(-2 nu k^2 t):
        u = E (sin(k x) cos(k y), -cos(k x) sin(k y)),  p = E^2 (cos(2 k x) + cos(2 k y)) / 4,
    f = 0, boundary and initial velocity from the exact solution.
    """

    name = "taylor_green"
    dim = 2
    domain = dict(t_min=0.0, t_max=1.0, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)

    def __init__(self, nu=0.025, n_cells=2):
        self.nu = nu                    # 2 nu k^2 ~ 2: E(1) ~ 0.14
        self.n_cells = n_cells
        self.k = n_cells * np.pi

    @property
    def lows(self):
        return [self.domain["x_min"], self.domain["y_min"]]

    @property
    def highs(self):
        return [self.domain["x_max"], self.domain["y_max"]]

    def u_exact(self, X):
        t, x, y = X[:, 0], X[:, 1], X[:, 2]
        E = np.exp(-2 * self.nu * self.k ** 2 * t)
        return np.column_stack([E * np.sin(self.k * x) * np.cos(self.k * y),
                                -E * np.cos(self.k * x) * np.sin(self.k * y)])

    def p_exact(self, X):
        t, x, y = X[:, 0], X[:, 1], X[:, 2]
        E = np.exp(-2 * self.nu * self.k ** 2 * t)
        return E ** 2 * (np.cos(2 * self.k * x) + np.cos(2 * self.k * y)) / 4

    @staticmethod
    def f_func(X):
        return np.zeros((len(X), 2))

    def collocation_points(self, n_space, n_time):
        """X_{L^t}, X_B and X_{B_0} with rows (t, x, y)."""
        d = self.domain
        return grids.space_time_cylinder(self.lows, self.highs, n_space, n_time, d["t_max"],
                                         t_min=d["t_min"])

    def test_set(self, n_test, n_test_t):
        """T_test x X_test: n_test x n_test closure grid at n_test_t equidistant times (0 and T
        included); greedy/taylor_green TestMonitor."""
        d = self.domain
        return TestSet(X=grids.box_closure_grid(self.lows, self.highs, n_test),
                       times=np.linspace(d["t_min"], d["t_max"], n_test_t), n_boundary=4 * (n_test - 1))
