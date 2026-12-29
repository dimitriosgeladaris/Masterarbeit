r"""
Regularized lid-driven cavity: finite element solver (FEniCSx / DOLFINx, no PETSc needed).

    d_t u - nu Delta u + (u . grad) u + grad p = 0,   div u = 0    in (0, T) x (0, 1)^2,
    u = r(t) g on the boundary,   u(0, .) = 0,   int p dx = 0 for all t,
    g = (16 x^2 (1 - x)^2, 0) on the lid y = 1,   g = 0 on the other sides
(J. Shen, Hopf bifurcation of the unsteady regularized driven cavity flow, J. Comput. Phys. 95, 1991).
Smooth start of the lid: r(t) = 1 - exp(-(t / ramp_time)^2);  ramp_time = 0: r = 1 (impulsive start).
The lid has maximal speed 1 and length 1, so Re = 1 / nu.

Discretization
--------------
Space: Taylor--Hood elements P_k / P_{k-1} (continuous pressure) on n x n squares, each cut into four
       triangles by its diagonals ("crossed" mesh: no triangle has all its vertices on the boundary).
Time:  BDF2 with constant step dt, first step backward Euler; fully implicit and fully coupled:
           (3 u^m - 4 u^{m-1} + u^{m-2}) / (2 dt) - nu Delta u^m + (u^m . grad) u^m + grad p^m = 0.
Each step is solved by Newton's method. The sparse LU factors of the Jacobian are kept over many
iterations and time steps and renewed only if an increment shrinks by less than a factor of 10.
The pressure increment is fixed at one vertex; after each step the integral mean of p is removed.

Initial time
------------
With the ramp, r(0) = r'(0) = 0 and the data match at t = 0. For ramp_time = 0 they do not: u(0, .) = 0,
but g != 0 on the lid. The flow then starts impulsively with a boundary layer of width ~ sqrt(nu t) below
the lid, the pressure is unbounded as t -> 0, and small times need a fine mesh and small steps. The time
stepping computes no pressure at t = 0.

Reference file
--------------
save_reference writes output/cavity[_ramp<ramp_time>]_Re<Re>_T<T>.npz, the reference of the greedy experiment
(examples/greedy/cavity), readable with NumPy only. Content (N = n_space^2 points, K = n_times times):
    t  (K,)         equidistant times, 0 and T included
    X  (N, 2)       points (x, y) of the equidistant n_space x n_space grid on [0, 1]^2, boundary
                    included, y running fastest: f[k].reshape(n_space, n_space)[ix, iy]
    u  (K, N, 2)    velocity (initial value 0 at t = 0)
    p  (K, N)       pressure with integral mean zero; NaN at t = 0
    nu, n, degree, dt, ramp_time   viscosity, discretization and ramp

Run with:  python cavity.py     (in .venv-fenics; serial)
"""

import os

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem, geometry, mesh
from mpi4py import MPI
from scipy.sparse.linalg import splu

# ============================== settings =================================
nu = 0.1                # viscosity (Re = 1 / nu)
ramp_time = 0.3          # smooth start of the lid: r(0.1) = 0.63, r(0.2) = 0.98; 0: impulsive start
T = 1.0                  # final time
n = 128                   # n x n squares, 4 n^2 triangles
degree = 2               # velocity degree k of P_k / P_{k-1}
n_steps = 1600           # number of time steps, dt = T / n_steps

save_reference = True    # True: output/cavity_*.npz, the reference of the greedy experiment
n_space = 81             # its grid n_space x n_space
n_times = 41             # its times 0, T/(n_times-1), ..., T (n_steps must be a multiple of n_times - 1)

n_plot = 101             # plot grid n_plot x n_plot
save_figures = True     # True: output/cavity_*.png instead of showing the figures
save_video = True        # True: output/cavity_video.mp4 (.gif without ffmpeg)
n_frames = 100           # approximate number of video frames, equidistant in (0, T]
fps = 20                 # frames per second
# =========================================================================


def lid_velocity(x):
    """Boundary data g at points x (shape (3, N) or (2, N)), shape (2, N)."""
    g = np.zeros((2, x.shape[1]))
    on_lid = np.isclose(x[1], 1.0)
    g[0, on_lid] = 16.0 * x[0, on_lid] ** 2 * (1.0 - x[0, on_lid]) ** 2
    return g


def ramp(t, ramp_time):
    """r(t) = 1 - exp(-(t / ramp_time)^2); 1 for ramp_time = 0."""
    return 1.0 if ramp_time == 0 else -np.expm1(-(t / ramp_time) ** 2)


class CavitySolver:
    """Taylor--Hood / BDF2 solver; the state after the last step is in ``self.w`` = (u, p).

    nu     : viscosity
    n      : n x n squares, each cut into four triangles
    degree : velocity degree k >= 2 (pressure degree k - 1)
    tol    : Newton stops when the largest coefficient of the increment is below tol
    ramp_time : the boundary velocity is r(t) g (see ramp); 0: g for all t > 0
    """

    def __init__(self, nu, n, degree=2, tol=1e-10, max_iter=25, ramp_time=0.0):
        self.nu, self.n, self.degree = float(nu), int(n), int(degree)
        self.tol, self.max_iter = tol, max_iter
        self.ramp_time = float(ramp_time)

        self.mesh = mesh.create_unit_square(MPI.COMM_SELF, self.n, self.n,
                                            diagonal=mesh.DiagonalType.crossed)
        cell = self.mesh.basix_cell()
        W = fem.functionspace(self.mesh, mixed_element([element("Lagrange", cell, degree, shape=(2,)),
                                                        element("Lagrange", cell, degree - 1)]))
        V, V_to_W = W.sub(0).collapse()
        Q, Q_to_W = W.sub(1).collapse()
        self._V_to_W, self._Q_to_W = np.ravel(V_to_W), np.ravel(Q_to_W)      # (0.12 returns lists)
        self.n_dofs = len(self._V_to_W) + len(self._Q_to_W)
        self._u, self._p = fem.Function(V), fem.Function(Q)      # copies of the state, for evaluation
        self.w, self._w1, self._w2 = (fem.Function(W) for _ in range(3))     # steps m, m-1, m-2

        self._boundary_conditions(W, V, Q)
        self._forms(W)
        self._lu = None
        self.n_factorizations = 0

    def _boundary_conditions(self, W, V, Q):
        """u = g on the whole boundary; pressure fixed at the vertex (0, 0)."""
        self.mesh.topology.create_connectivity(1, 2)
        facets = mesh.exterior_facet_indices(self.mesh.topology)
        g = fem.Function(V)
        g.interpolate(lid_velocity)
        dofs_u = fem.locate_dofs_topological((W.sub(0), V), 1, facets)
        dofs_p = fem.locate_dofs_geometrical((W.sub(1), Q),
                                             lambda x: np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0))
        self._bcs = [fem.dirichletbc(g, dofs_u, W.sub(0)),
                     fem.dirichletbc(fem.Function(Q), dofs_p, W.sub(1))]
        self._boundary_dofs, self._boundary_values = dofs_u[0], g.x.array[dofs_u[1]]
        self._fixed_dofs = np.concatenate([dofs_u[0], dofs_p[0]])

    def _forms(self, W):
        u, p = ufl.split(self.w)
        u1, u2 = ufl.split(self._w1)[0], ufl.split(self._w2)[0]
        v, q = ufl.TestFunctions(W)
        dx = ufl.dx
        self._bdf = fem.Constant(self.mesh, np.zeros(3))         # d_t u ~ b0 u^m + b1 u^{m-1} + b2 u^{m-2}
        b = self._bdf
        viscosity = fem.Constant(self.mesh, self.nu)             # a Constant: no recompilation for a new nu
        residual = (ufl.inner(b[0] * u + b[1] * u1 + b[2] * u2, v) * dx
                    + viscosity * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
                    + ufl.inner(ufl.dot(ufl.grad(u), u), v) * dx
                    - p * ufl.div(v) * dx - q * ufl.div(u) * dx)
        self._residual = fem.form(residual)
        self._jacobian = fem.form(ufl.derivative(residual, self.w))
        self._mean_p = fem.assemble_vector(fem.form(q * dx)).array.copy()    # w -> int p dx
        self._energy = fem.form(0.5 * ufl.inner(u, u) * dx)
        self._divergence = fem.form(ufl.div(u) ** 2 * dx)

    # ------------------------------------------------------------------ time stepping
    def _newton(self, t):
        """Solve the time step to time t, starting from the values in self.w."""
        w = self.w.x.array
        w[self._boundary_dofs] = ramp(t, self.ramp_time) * self._boundary_values
        previous = np.inf
        for _ in range(self.max_iter):
            if self._lu is None:
                A = fem.assemble_matrix(self._jacobian, bcs=self._bcs).to_scipy()
                self._lu = splu(A.tocsc())
                self.n_factorizations += 1
            r = fem.assemble_vector(self._residual).array
            r[self._fixed_dofs] = 0.0                            # the increment vanishes there
            increment = self._lu.solve(r)
            w -= increment
            size = np.abs(increment).max()
            if not np.isfinite(size):
                break
            if size <= self.tol:
                w[self._Q_to_W] -= self._mean_p @ w              # |Omega| = 1
                return
            if size > 0.1 * previous:
                self._lu = None                                  # outdated Jacobian
            previous = size
        raise RuntimeError("Newton's method did not converge; use a smaller time step.")

    def run(self, T, n_steps, every=1):
        """Integrate from u(0, .) = 0 to T with n_steps steps.

        Generator: yields t after every ``every``-th step; the solution at time t is then available
        through evaluate(X), kinetic_energy() and divergence_norm().
        """
        dt = T / n_steps
        for f in (self.w, self._w1, self._w2):
            f.x.array[:] = 0.0
        for m in range(1, n_steps + 1):
            if m <= 2:                                           # backward Euler, then BDF2
                self._bdf.value[:] = np.array([1.0, -1.0, 0.0] if m == 1 else [1.5, -2.0, 0.5]) / dt
                self._lu = None
            self._w2.x.array[:] = self._w1.x.array
            self._w1.x.array[:] = self.w.x.array
            if m > 2:                                            # initial guess: extrapolation
                self.w.x.array[:] = 2.0 * self._w1.x.array - self._w2.x.array
            self._newton(m * dt)
            if m % every == 0:
                yield m * dt

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, X):
        """Velocity (N, 2) and mean-free pressure (N,) at the points X (N, 2) of the closed square."""
        X = np.asarray(X, float)
        points = np.column_stack([X, np.zeros(len(X))])
        tree = geometry.bb_tree(self.mesh, 2)
        cells = geometry.compute_colliding_cells(
            self.mesh, geometry.compute_collisions_points(tree, points), points)
        first = cells.offsets[:-1]
        if np.any(first == cells.offsets[1:]):
            raise ValueError("All points must lie in the closed unit square.")
        cells = cells.array[first]
        self._u.x.array[:] = self.w.x.array[self._V_to_W]
        self._p.x.array[:] = self.w.x.array[self._Q_to_W]
        return (self._u.eval(points, cells).reshape(-1, 2), self._p.eval(points, cells).reshape(-1))

    def kinetic_energy(self):
        """1/2 int |u|^2 dx."""
        return fem.assemble_scalar(self._energy)

    def divergence_norm(self):
        """L2 norm of div u (zero only in the weak sense for Taylor--Hood elements)."""
        return np.sqrt(fem.assemble_scalar(self._divergence))


def plot_grid(m):
    """m x m grid of the closed unit square: x, y (1D) and the points X (m^2, 2), y running fastest."""
    s = np.linspace(0.0, 1.0, m)
    return s, s, np.column_stack([c.ravel() for c in np.meshgrid(s, s, indexing="ij")])


def plot_solution(solver, t, m=101):
    """Speed with streamlines and pressure at the current time t."""
    x, y, X = plot_grid(m)
    u, p = solver.evaluate(X)
    U, V, P = (a.reshape(m, m).T for a in (u[:, 0], u[:, 1], p))               # [iy, ix]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))                             # printed at \textwidth
    for ax, F, label in ((axes[0], np.hypot(U, V), r"$\|u\|_2$"), (axes[1], P, r"$p$")):
        im = ax.pcolormesh(x, y, F, shading="auto", cmap="viridis", rasterized=True)
        fig.colorbar(im, ax=ax, label=label)
        ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", aspect="equal", xlim=(0, 1), ylim=(0, 1))
    axes[0].streamplot(x, y, U, V, color="white", linewidth=0.6, density=1.2, arrowsize=0.7)
    for ax, title in zip(axes, ("Velocity", "Pressure")):
        ax.set_title(title)
    fig.suptitle(f"FEM solution at $t = {t:g}$: Regularized cavity, Re = {1 / solver.nu:g}", fontsize=11)
    fig.tight_layout()
    return fig


def write_video(path, frames, reynolds, m=101, fps=20):
    """Speed with streamlines and pressure over time; frames = list of (t, u, p) on plot_grid(m).

    The color scales are fixed. The pressure scale is taken from the second half of the video, since p
    is unbounded as t -> 0; larger values at small times are cut off (pointed ends of the colorbar).
    """
    x, y, _ = plot_grid(m)
    late = np.array([p for _, _, p in frames[len(frames) // 2:]])
    scales = ((0.0, 1.0, r"$\|u\|_2$", "neither"), (late.min(), late.max(), r"$p$", "both"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (low, high, label, extend) in zip(axes, scales):
        colors = plt.cm.ScalarMappable(plt.Normalize(low, high), cmap="viridis")
        fig.colorbar(colors, ax=ax, label=label, extend=extend)
    if FFMpegWriter.isAvailable():
        writer, path = FFMpegWriter(fps=fps, bitrate=4000), path + ".mp4"
    else:
        writer, path = PillowWriter(fps=fps), path + ".gif"
    with writer.saving(fig, path, dpi=120):
        for t, u, p in frames:
            U, V, P = (a.reshape(m, m).T for a in (u[:, 0], u[:, 1], p))       # [iy, ix]
            for ax, F, (low, high, _, _) in zip(axes, (np.hypot(U, V), P), scales):
                ax.clear()
                ax.pcolormesh(x, y, F, shading="auto", cmap="viridis", vmin=low, vmax=high)
                ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", aspect="equal", xlim=(0, 1), ylim=(0, 1))
            axes[0].streamplot(x, y, U, V, color="white", linewidth=0.6, density=1.2, arrowsize=0.7)
            fig.suptitle(f"Regularized cavity, Re = {reynolds:g}, t = {t:.2f}")
            writer.grab_frame()
    plt.close(fig)
    return path


def main():
    if save_reference and n_steps % (n_times - 1):
        raise ValueError("n_steps must be a multiple of n_times - 1.")
    solver = CavitySolver(nu, n, degree, ramp_time=ramp_time)
    print(f"P{degree}/P{degree - 1}, n = {n}, {solver.n_dofs} unknowns, dt = {T / n_steps:g}, Re = {1 / nu:g}, "
          f"ramp time {ramp_time:g}")
    times, energy = [0.0], [0.0]
    frames, X_plot, every = [], plot_grid(n_plot)[2], max(1, n_steps // n_frames)
    X_ref, reference = plot_grid(n_space)[2], []
    for t in solver.run(T, n_steps):
        times.append(t)
        energy.append(solver.kinetic_energy())
        if save_video and (len(times) - 1) % every == 0:
            frames.append((t, *solver.evaluate(X_plot)))
        if save_reference and (len(times) - 1) % (n_steps // (n_times - 1)) == 0:
            reference.append(solver.evaluate(X_ref))
        if len(times) % max(1, n_steps // 10) == 1:
            print(f"t = {t:7.3f}   E_kin = {energy[-1]:.8e}   ||div u|| = {solver.divergence_norm():.2e}", flush=True)
    print(f"{solver.n_factorizations} LU factorizations in {n_steps} steps")

    fields = plot_solution(solver, T, n_plot)
    curve, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot(times, energy)
    ax.set(xlabel="time $t$", ylabel=r"kinetic energy $\frac{1}{2}\,\|u(t,\cdot)\|^2_{L^2(\Omega)}$")
    ax.grid(True, linestyle=":", linewidth=0.8)
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(folder, exist_ok=True)
    if save_reference:
        u0, p0 = np.zeros((len(X_ref), 2)), np.full(len(X_ref), np.nan)
        u, p = (np.array(a) for a in zip((u0, p0), *reference))
        start = f"_ramp{ramp_time:g}" if ramp_time else ""
        path = os.path.join(folder, f"cavity{start}_Re{1 / nu:g}_T{T:g}.npz")
        np.savez_compressed(path, t=np.linspace(0.0, T, n_times), X=X_ref, u=u, p=p, nu=nu, n=n,
                            degree=degree, dt=T / n_steps, ramp_time=ramp_time)
        print("written:", path)
    if save_video:
        print("writing the video ...", flush=True)
        print("written:", write_video(os.path.join(folder, "cavity_video"), frames, 1 / nu, n_plot, fps))
    if save_figures:
        fields.savefig(os.path.join(folder, "cavity_fields.png"), dpi=200, bbox_inches="tight")
        curve.savefig(os.path.join(folder, "cavity_energy.png"), dpi=200, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
