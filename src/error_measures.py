r"""
Error measures of the numerical experiments (thesis Section subsubsec:error_measures).

Residual on the training set
----------------------------
For the approximation s_k after k selections and the cycle pi = (pi_1, ..., pi_m),

    Res_A(s_k) = max_{(t,x) in Omega_{G,A}} R_A[s_k](t, x),     Res(s_k) = max_i Res_{pi_i}(s_k),

with the residuals R_A of eq. ns_greedy_residuals (Stokes and Burgers: Remark "Stokes and
Burgers"). The maxima run over the full candidate grids, selected points included; the f-greedy
stop compares eps_G only with the remaining candidates. ``training_residuals`` computes
Res_A and Res for any approximation of a greedy problem; greedy.CyclicGreedy records the same
values per step ('res', 'res_all'). Res is the criterion of the shape-parameter search
(shape_parameters.py).

Error on the test set
---------------------
T_test contains 0 and T, the other test times are uniform in (0, T); X_test has uniform
interior points of Omega and points on the boundary. The test set
Omega_test = T_test x X_test is fixed throughout a comparison, every point has equal weight,

    ||w||_test = ( 1/|Omega_test| sum_{(t,x) in Omega_test} ||w(t,x)||_2^2 )^(1/2),

and the pressure is compared after removing its discrete spatial mean at every test time,
q°(t, x) = q(t, x) - 1/|X_test| sum_{y in X_test} q(t, y). The relative errors are

    Err_u = ||s_u - u*||_test / ||u*||_test,     Err_p = ||s_p° - (p*)°||_test / ||(p*)°||_test,

reported as the absolute numerator if the reference norm vanishes, and, for the componentwise
velocity kernel, Err_div = max_{Omega_test} |div s_u| (absolute). Stationary Stokes: no time
variable, one spatial mean. Burgers: Err_u is the relative error of the scalar solution and
there is no pressure.

Notation (code -> thesis)
-------------------------
TestSet.X -> X_test;  TestSet.times -> T_test;  TestSet.points -> Omega_test (rows (t, x),
time-major: all of X_test at the first time, then at the second, ...; rows x if stationary);
test_norm -> ||.||_test;  mean_free -> q°;  TestErrors -> Err_u, Err_p, Err_div;
training_residuals -> Res_A, Res.

Additions to the thesis
-----------------------
* Boundary test points: for d >= 2 uniform on the boundary of the box w.r.t. surface measure
  (a face is chosen with probability proportional to its area, then a uniform point on it); for
  d = 1 the boundary is {x_min, x_max}, so at most two boundary points (taken in this order).
* The draws use a seeded numpy Generator, so a test set is reproducible from its arguments.

Dimitrios Geladaris 12/2026
"""

from dataclasses import dataclass

import numpy as np

from greedy import evaluate_chunked


# =============================================================================
# 1. Test set Omega_test = T_test x X_test
# =============================================================================
@dataclass
class TestSet:
    """Test set of one comparison.

    X          : X_test, shape (n_space, d); the interior points first, then the boundary ones.
    times      : T_test (ascending, 0 and T included), or None for a stationary problem.
    n_boundary : |X_test cap boundary| (the last n_boundary rows of X).
    """

    __test__ = False          # not a pytest test class

    X: np.ndarray
    times: np.ndarray = None
    n_boundary: int = 0

    @property
    def dim(self):
        return self.X.shape[1]

    @property
    def n_space(self):
        """|X_test|."""
        return len(self.X)

    @property
    def n_times(self):
        """|T_test| (1 for a stationary problem)."""
        return 1 if self.times is None else len(self.times)

    @property
    def stationary(self):
        return self.times is None

    @property
    def points(self):
        """Omega_test: rows x (stationary) or (t, x), time-major (|T_test| blocks of |X_test| rows)."""
        if self.times is None:
            return self.X
        T = np.repeat(self.times, self.n_space)
        return np.column_stack([T, np.tile(self.X, (self.n_times, 1))])

    def __len__(self):
        """|Omega_test|."""
        return self.n_times * self.n_space

    def by_time(self, values):
        """Values on ``points`` reshaped to (|T_test|, |X_test|, ...)."""
        values = np.asarray(values)
        return values.reshape((self.n_times, self.n_space) + values.shape[1:])

    def describe(self):
        s = f"|X_test| = {self.n_space} ({self.n_boundary} on the boundary)"
        return s if self.times is None else s + f", |T_test| = {self.n_times}"


def box_boundary_points(lows, highs, n, rng):
    """n points on the boundary of the box prod_i [lows_i, highs_i].

    d = 1: the end points x_min, x_max (in this order, n <= 2). d >= 2: uniform w.r.t. surface
    measure; face {x_i = lows_i or highs_i} has area prod_{j != i} (highs_j - lows_j).
    """
    lows, highs = np.atleast_1d(np.asarray(lows, float)), np.atleast_1d(np.asarray(highs, float))
    d = lows.size
    n = int(n)
    if d == 1:
        if n > 2:
            raise ValueError("The boundary of an interval has only two points (n_boundary <= 2).")
        return np.array([lows, highs])[:n].reshape(n, 1)
    widths = highs - lows
    areas = np.array([np.prod(np.delete(widths, i)) for i in range(d)])
    axis = rng.choice(d, size=n, p=areas / areas.sum())         # face normal direction
    upper = rng.random(n) < 0.5                                 # x_i = highs_i or lows_i
    P = rng.uniform(lows, highs, size=(n, d))
    P[np.arange(n), axis] = np.where(upper, highs[axis], lows[axis])
    return P


def box_test_set(lows, highs, n_space, n_boundary, n_times=None, t_max=None, t_min=0.0, seed=0):
    """Random test set on the box Omega = prod_i (lows_i, highs_i) (and [t_min, t_max]).

    n_space    : |X_test| (interior and boundary points).
    n_boundary : |X_test cap boundary|; the other n_space - n_boundary points are uniform in Omega.
    n_times    : |T_test| >= 2 for a time-dependent problem: t_min and t_max plus n_times - 2
                 uniform times in (t_min, t_max). None: stationary (no time variable).
    seed       : seed of the generator (the same arguments give the same test set).
    """
    lows, highs = np.atleast_1d(np.asarray(lows, float)), np.atleast_1d(np.asarray(highs, float))
    n_space, n_boundary = int(n_space), int(n_boundary)
    if not 0 <= n_boundary <= n_space:
        raise ValueError("Need 0 <= n_boundary <= n_space.")
    rng = np.random.default_rng(seed)
    interior = rng.uniform(lows, highs, size=(n_space - n_boundary, lows.size))
    X = np.vstack([interior, box_boundary_points(lows, highs, n_boundary, rng)])
    times = None
    if n_times is not None:
        if t_max is None or int(n_times) < 2:
            raise ValueError("A time-dependent test set needs t_max and n_times >= 2 (0 and T included).")
        inner = np.sort(rng.uniform(t_min, t_max, size=int(n_times) - 2))
        times = np.concatenate([[t_min], inner, [t_max]])
    return TestSet(X=X, times=times, n_boundary=n_boundary)


# =============================================================================
# 2. Discrete norm, mean-free pressure and relative errors
# =============================================================================
def test_norm(w):
    """||w||_test: root mean square of ||w(t, x)||_2 over the test points (rows of w)."""
    w = np.asarray(w, float)
    w = w.reshape(len(w), -1)
    return float(np.sqrt(np.mean(np.sum(w ** 2, axis=1)))) if len(w) else 0.0


test_norm.__test__ = False    # not a pytest test function


def mean_free(q, test_set):
    """q°: q on ``test_set.points`` minus its spatial mean over X_test at every test time."""
    Q = test_set.by_time(np.ravel(q))
    return (Q - Q.mean(axis=1, keepdims=True)).ravel()


def relative_or_absolute(error_norm, reference_norm):
    """(error, relative?): error_norm / reference_norm, or error_norm if the reference vanishes."""
    if reference_norm > 0:
        return error_norm / reference_norm, True
    return error_norm, False


def _reference_values(ref, points, test_set, n_comp):
    """Reference values on the test points from a callable (points -> values) or an array."""
    values = ref(points) if callable(ref) else ref
    values = np.asarray(values, float)
    if values.size != len(points) * n_comp:
        raise ValueError(f"Reference has {values.size} values, expected {len(points)} x {n_comp}.")
    return values.reshape(len(points), n_comp)


# =============================================================================
# 3. Test errors Err_u, Err_p, Err_div (usable as CyclicGreedy monitor)
# =============================================================================
class TestErrors:
    """Err_u, Err_p and Err_div of approximations on a fixed test set.

    test_set   : TestSet (Omega_test).
    u_ref      : reference velocity u*: callable on ``test_set.points`` (shape (N, d) or (N,)) or
                 its values there; evaluated once.
    p_ref      : reference pressure p* (callable or values), None if there is no pressure (Burgers).
    divergence : report Err_div; default: for the componentwise velocity kernel only (d >= 2), as
                 in the thesis (it vanishes in exact arithmetic for the divergence-free kernel).
                 Needs ``kernel`` (or an explicit True/False).
    kernel     : the kernels.VelocityPressureKernel of the experiment (only for the default above).

    Calling the object on an approximation (anything with velocity(X), pressure(X),
    divergence(X), e.g. a fitted solver model or greedy.ZeroApproximation) returns
    dict(err_u=..., err_p=..., err_div=...) plus err_u_relative / err_p_relative (False where the
    reference norm vanishes and the absolute error is reported). Entries that do not apply are
    left out, so the object can be passed as ``monitor`` to greedy.CyclicGreedy, which stores
    them in its records (GreedyResult.history('err_u'), ...).
    """

    __test__ = False          # not a pytest test class

    def __init__(self, test_set, u_ref, p_ref=None, divergence=None, kernel=None):
        self.test_set = test_set
        self.points = test_set.points
        if divergence is None:
            if kernel is None:
                raise ValueError("Pass the kernel (or divergence=True/False) to decide whether Err_div is reported.")
            divergence = kernel.dim >= 2 and not kernel.divergence_free
        self.divergence = bool(divergence)
        u = np.asarray(u_ref(self.points) if callable(u_ref) else u_ref, float)
        self.n_comp = u.size // len(self.points) if len(self.points) else 1
        self.u_ref = _reference_values(u, self.points, test_set, self.n_comp)
        self.u_ref_norm = test_norm(self.u_ref)
        self.has_pressure = p_ref is not None
        if self.has_pressure:
            p = _reference_values(p_ref, self.points, test_set, 1).ravel()
            self.p_ref_mean_free = mean_free(p, test_set)
            self.p_ref_norm = test_norm(self.p_ref_mean_free)

    def velocity_error(self, approx):
        """Err_u(s) and whether it is relative."""
        su = evaluate_chunked(approx.velocity, self.points).reshape(len(self.points), self.n_comp)
        return relative_or_absolute(test_norm(su - self.u_ref), self.u_ref_norm)

    def pressure_error(self, approx):
        """Err_p(s) (mean-free pressures) and whether it is relative."""
        sp = mean_free(evaluate_chunked(approx.pressure, self.points).ravel(), self.test_set)
        return relative_or_absolute(test_norm(sp - self.p_ref_mean_free), self.p_ref_norm)

    def divergence_error(self, approx):
        """Err_div(s) = max over Omega_test of |div s_u| (absolute)."""
        div = evaluate_chunked(approx.divergence, self.points).ravel()
        return float(np.max(np.abs(div))) if div.size else 0.0

    def __call__(self, approx):
        out = {}
        out["err_u"], out["err_u_relative"] = self.velocity_error(approx)
        if self.has_pressure:
            out["err_p"], out["err_p_relative"] = self.pressure_error(approx)
        if self.divergence:
            out["err_div"] = self.divergence_error(approx)
        return out


# =============================================================================
# 4. Residual on the training set Res_A, Res
# =============================================================================
def training_residuals(problem, approx, conditions=None):
    """Res_A(s) for every condition of the cycle and Res(s) = max_A Res_A(s).

    problem    : greedy problem (stokes_greedy.StokesGreedyProblem,
                 navier_stokes_greedy.NavierStokesGreedyProblem); R_A from problem.residuals
                 on the full candidate grids Omega_{G,A} (selected points included).
    conditions : default: the distinct conditions of problem.cycle.
    Returns dict(res={A: Res_A}, res_all=Res), as greedy.CyclicGreedy records them.
    """
    conds = list(dict.fromkeys(problem.cycle if conditions is None else conditions))
    res = {}
    for c in conds:
        r = np.asarray(problem.residuals(approx, c), float)
        res[c] = float(np.max(r)) if r.size else 0.0
    return dict(res=res, res_all=max(res.values()) if res else 0.0)
