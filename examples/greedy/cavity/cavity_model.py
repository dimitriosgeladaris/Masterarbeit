r"""
Driver for the greedy experiment on the regularized lid-driven cavity (2D Navier--Stokes).

    u_t - nu Delta u + (u . grad) u + grad p = 0,   div u = 0    in (0, 1]x(0,1)^2,
    u = r(t) g on the lateral boundary,   u(0, .) = 0,
    g = (16 x^2 (1-x)^2, 0) on the lid y = 1,   g = 0 on the other sides  (Shen 1991),
    r(t) = 1 - exp(-(t / ramp_time)^2)   (smooth start of the lid; ramp_time = 0: r = 1, impulsive start).

There is no exact solution. The errors are measured against the finite element solution exported by
fem/cavity.py (one .npz file); the greedy method itself uses only nu, f = 0, r g and u0 = 0. If there is
no reference for the chosen nu, ramp_time and T, everything runs without it and the errors are NaN.

Kernels, cycles, recovery and figures are those of the Taylor--Green experiment
(../taylor_green/model.py, imported as ``driver``). Different here:
* RegularizedCavity: problem data and the reference solution;
* CavityMonitor: the pressure is compared at the test times t > 0 only. The reference has
  no pressure at t = 0 (for ramp_time = 0 the data do not match there and p is unbounded as t -> 0);
* solve, search_parameters: as in the driver, with g and u0 given separately from the reference;
* write_video: greedy solution next to the reference.
"""

import os
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter
from scipy.interpolate import RectBivariateSpline

import grids
import model as driver
import plot_style as ps
import shape_parameters as SP
from error_measures import mean_free, test_norm
from greedy import CyclicGreedy, ZeroApproximation, evaluate_chunked
from navier_stokes_greedy import NavierStokesGreedyProblem


class RegularizedCavity:
    """Data and finite element reference of the regularized cavity on [0, 1]^2 x [0, T].

    nu            : viscosity (Re = 1 / nu).
    ramp_time     : smooth start of the lid; 0: impulsive start.
    T             : final time.
    reference_dir : folder with the files of fem/cavity.py. The file is found by its name
                    cavity[_ramp<ramp_time>]_Re<Re>_T<T>.npz; without it has_reference is False.

    u_exact, p_exact evaluate the reference: cubic spline interpolation in space, no interpolation in
    time, so only the exported times are allowed (test and plot times must be among them). u_exact
    at t = 0 is the initial value 0 (also on the lid); p_exact at t = 0 is NaN. Without a reference
    both are NaN everywhere.
    """

    name = "regularized_cavity"
    dim = 2
    lows, highs = [0.0, 0.0], [1.0, 1.0]

    def __init__(self, nu, ramp_time, T, reference_dir):
        self.nu, self.ramp_time = float(nu), float(ramp_time)
        self.domain = dict(t_min=0.0, t_max=float(T), x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)
        self.times = np.linspace(0.0, T, 41)                                # video times without a reference
        self.reference = os.path.join(reference_dir, f"cavity_{self.prefix}Re{1 / self.nu:g}_T{T:g}.npz")
        self.has_reference = os.path.exists(self.reference)
        if self.has_reference:
            self._load_reference()

    def _load_reference(self):
        with np.load(self.reference) as data:
            self.times = data["t"]
            stored = [float(data["nu"]), float(data["ramp_time"]) if "ramp_time" in data else 0.0, self.times[-1]]
            if not np.allclose(stored, [self.nu, self.ramp_time, self.domain["t_max"]], rtol=1e-9, atol=0.0):
                raise ValueError(f"{self.reference} has nu, ramp_time, T = {stored}, not those of the experiment.")
            m = round(np.sqrt(len(data["X"])))
            self._axis = np.linspace(0.0, 1.0, m)
            if not np.allclose(data["X"], grids.box_closure_grid(self.lows, self.highs, m)):
                raise ValueError("The reference must be given on an equidistant grid of [0, 1]^2.")
            self._u = data["u"].reshape(len(self.times), m, m, 2)           # [it, ix, iy, component]
            self._p = data["p"].reshape(len(self.times), m, m)
        self._splines = {}

    @property
    def prefix(self):
        """Prefix of the output names, "" for the impulsive start."""
        return f"ramp{self.ramp_time:g}_" if self.ramp_time else ""

    # ------------------------------------------------------------- data of the problem
    @staticmethod
    def f_func(X):
        return np.zeros((len(X), 2))

    def g_func(self, X):
        """Boundary velocity r(t) g at rows (t, x, y) of the lateral boundary."""
        g = np.zeros((len(X), 2))
        lid = np.isclose(X[:, 2], 1.0)
        g[lid, 0] = 16.0 * X[lid, 1] ** 2 * (1.0 - X[lid, 1]) ** 2
        if self.ramp_time > 0:
            g *= -np.expm1(-(X[:, :1] / self.ramp_time) ** 2)
        return g

    @staticmethod
    def u0_func(X):
        return np.zeros((len(X), 2))

    def collocation_points(self, n_space, n_time):
        """X_{L^t}, X_B and X_{B_0} with rows (t, x, y)."""
        return grids.space_time_cylinder(self.lows, self.highs, n_space, n_time, self.domain["t_max"])

    # ------------------------------------------------------------- reference solution
    def _interpolate(self, X, name, field):
        """Values of field[it, ix, iy] at the rows (t, x, y)."""
        it = np.abs(X[:, :1] - self.times[None, :]).argmin(axis=1)
        if not np.allclose(self.times[it], X[:, 0], atol=1e-9):
            raise ValueError("The reference exists only at the exported times (n_times in fem/cavity.py).")
        out = np.empty(len(X))
        for i in np.unique(it):
            rows = it == i
            if (name, i) not in self._splines:
                self._splines[name, i] = RectBivariateSpline(self._axis, self._axis, field[i])
            out[rows] = self._splines[name, i].ev(X[rows, 1], X[rows, 2])
        return out

    def u_exact(self, X):
        if not self.has_reference:
            return np.full((len(X), 2), np.nan)
        return np.column_stack([self._interpolate(X, f"u{c}", self._u[..., c]) for c in range(2)])

    def p_exact(self, X):
        p = np.full(len(X), np.nan)
        if not self.has_reference:
            return p
        later = X[:, 0] > 0
        p[later] = self._interpolate(X[later], "p", self._p)
        return p


class CavityMonitor(driver.TestMonitor):
    """Err_u on T_test x X_test as in the driver, Err_p on the test times t > 0 only."""

    def __init__(self, problem, n_test, n_test_t):
        super().__init__(problem, n_test, n_test_t)
        self.later = self.points[:, 0] > 0
        self.p_norm = test_norm(self.P0[self.later])

    def __call__(self, approx):
        u = self._eval(approx, "V", 2)
        p = mean_free(self._eval(approx, "P", 1).ravel(), self.test_set)
        return dict(err_u=test_norm(u - self.U) / self.u_norm,
                    err_p=test_norm((p - self.P0)[self.later]) / self.p_norm,
                    div_max=float(np.abs(self._eval(approx, "D", 1)).max()))


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
def greedy_problem(problem, kernel, points, **options):
    """NavierStokesGreedyProblem of the cavity; points = (momentum, lateral boundary, initial)."""
    return NavierStokesGreedyProblem(kernel, problem.f_func, problem.g_func, problem.u0_func, *points, **options)


def solve(problem, rule, kernel, family, eps, n_space, n_time, M_max, eps_G=1e-6, pivot_tol=1e-12,
          gn_options=None, n_test=18, n_test_t=21, monitor_every=25):
    """Cyclic greedy with one selection rule; arguments as driver.solve, eps = (eps_u, eps_p, eps_t)."""
    points = problem.collocation_points(n_space, n_time)
    greedy = CyclicGreedy(
        greedy_problem(problem, driver.build_kernel(kernel, family, *eps, problem.nu), points,
                       gn_options=gn_options),
        rule, M_max=M_max, eps_G=eps_G, pivot_tol=pivot_tol, monitor=CavityMonitor(problem, n_test, n_test_t),
        monitor_every=monitor_every, diagnostics_every=monitor_every)
    start = perf_counter()
    result = greedy.run()
    result.time_levels = np.unique(np.concatenate([points[2][:, 0], points[0][:, 0]]))      # for the plots
    print(f"{kernel}, {family}, {driver.RULE_LABEL[rule]}: {result.termination} at M = {result.M} "
          f"(k = {result.k}) in {perf_counter() - start:.1f} s", flush=True)
    if result.termination in SP.BREAKDOWN:
        print(f"  {result.message}")
    return result


def search_parameters(problem, kernel, family, grid, n_space, n_time, M_max, rule, eps_G, pivot_tol,
                      gn_options, validation, cache_dir):
    """Shape parameters with the smallest final validation residual Res_V (validation = None: training
    residual Res), as driver.search_parameters; needs no reference solution. Stored in cache_dir."""
    points = problem.collocation_points(n_space, n_time)
    make_validation = None
    if validation is not None:
        random_points = grids.random_space_time_cylinder(problem.lows, problem.highs,
                                                         t_max=problem.domain["t_max"], **validation)
        make_validation = lambda k: greedy_problem(problem, k, random_points, column_memory=0)
    name = (f"{problem.prefix}{kernel}_{family}_{rule}_Re{1 / problem.nu:g}_T{problem.domain['t_max']:g}"
            f"_n{n_space}x{n_time}_M{M_max}"
            f"{'' if validation is None else '_val'}.json")
    choice = SP.resolve_kernel(
        SP.KernelSpec(kernel, family, search=grid), 2, problem.nu,
        make_problem=lambda k: greedy_problem(problem, k, points, gn_options=gn_options),
        M_max=M_max, rule=rule, eps_G=eps_G, greedy_options=dict(pivot_tol=pivot_tol),
        cache=os.path.join(cache_dir, name),
        cache_key=dict(problem=problem.name, ramp_time=problem.ramp_time, T=problem.domain["t_max"],
                       n_space=n_space, n_time=n_time, gn_options=gn_options),
        build_kernel=lambda e: driver.build_kernel(kernel, family, e["u"], e["p"], e["t"], problem.nu),
        make_validation=make_validation, validation_key=validation)
    print(choice.search.table())
    print(choice.describe())
    return choice.eps["u"], choice.eps["p"], choice.eps["t"]


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------
def write_video(path, result, problem, title, n_plot=61, fps=8, speed_min=5e-3):
    """Speed with streamlines and pressure over the exported times t > 0: reference (top), greedy
    (bottom); only the greedy row without a reference. One fixed color scale per column, taken from the
    first row; the pressure scale from the second half of the times, since p is unbounded as t -> 0
    (larger values are cut off). No streamlines where the speed is below speed_min (maximal lid speed: 1): they show
    only the direction, which at such speeds, e.g. at the start, is dominated by the approximation error."""
    approx = result.approximation
    if isinstance(approx, ZeroApproximation):
        return None
    x, xy = driver._spatial_grid(problem, n_plot)

    def fields(u, p):
        U = u.reshape(n_plot, n_plot, 2)                                       # [iy, ix, component]
        return U, (p - p.mean()).reshape(n_plot, n_plot)

    names = ["reference (FEM)"] * problem.has_reference + [rf"approximation $s_k$, $M_k = {result.M}$"]
    frames = []
    for t in problem.times[1:]:
        X = driver._at_time(t, xy)
        rows = [fields(problem.u_exact(X), problem.p_exact(X))] if problem.has_reference else []
        rows.append(fields(evaluate_chunked(approx.velocity, X), evaluate_chunked(approx.pressure, X).ravel()))
        frames.append((t, *rows))
    late = np.array([frame[1][1] for frame in frames[len(frames) // 2:]])
    scales = ((0.0, 1.0, "velocity magnitude"), (late.min(), late.max(), "pressure (mean-free)"))

    ps.apply()
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 4.75 * len(names)), squeeze=False)
    for row in axes:
        for ax, (low, high, label) in zip(row, scales):
            fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(low, high), cmap=ps.FIELD_CMAP), ax=ax,
                         label=label, extend="both")
    if FFMpegWriter.isAvailable():
        writer, path = FFMpegWriter(fps=fps, bitrate=4000), path + ".mp4"
    else:
        writer, path = PillowWriter(fps=fps), path + ".gif"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Without the tight bounding box of the template: all frames need the same size.
    with plt.rc_context({"savefig.bbox": None}), writer.saving(fig, path, dpi=120):
        for t, *rows in frames:
            for row, (U, P), name in zip(axes, rows, names):
                for ax, F, (low, high, _) in zip(row, (np.linalg.norm(U, axis=-1), P), scales):
                    ax.clear()
                    ax.pcolormesh(x, x, F, shading="auto", cmap=ps.FIELD_CMAP, vmin=low, vmax=high)
                    ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", aspect="equal", xlim=(0, 1), ylim=(0, 1), title=name)
                slow = np.linalg.norm(U, axis=-1) < speed_min
                row[0].streamplot(x, x, *(np.ma.array(U[..., c], mask=slow) for c in range(2)),
                                  color="white", linewidth=0.6, density=1.0)
            fig.suptitle(f"{title}, $t = {t:.3f}$")
            writer.grab_frame()
    plt.close(fig)
    return path
