r"""
Accuracy checks of the cavity solver (cavity.py).

"benchmark"  The flow is integrated to its steady state and compared with the published values of
             Syrakos, Efthimiou, Bartzis, Goulas, "Numerical experiments on the efficiency of local
             grid refinement based on truncation error estimates", arXiv:1508.02345, Tables 1 and 2
             (finite volumes, Richardson extrapolation from 1024^2 and 2048^2 cells) for the same lid
             velocity. Their lid moves to the left, so with (u', v', p') from the paper
                 u(x, y) = -u'(1 - x, y),  v(x, y) = v'(1 - x, y),  p(x, y) = p'(1 - x, y),
             and p'(1/2, 1/2) = 0. The points are used as printed (4 digits): they are not the exact
             multiples of 1/128, which would change u near the lid by up to 5e-4.
"space"      Transient flow on [0, T] with a fixed time step: meshes n against the finest one.
"time"       Transient flow on [0, T] on a fixed mesh: numbers of steps against the largest one.

The last two are self-convergence tests: each isolates one error source. The errors are relative root
mean squares over a grid of points, one velocity and one pressure value per output time.

Run with:  python convergence.py     (in .venv-fenics)
"""

import numpy as np

from cavity import CavitySolver, plot_grid

# ============================== settings =================================
studies = ("benchmark", "space", "time")
nu = 1.0 / 100.0         # viscosity of the space and time studies
T = 1.0                  # final time of the space and time studies
degree = 2               # velocity degree of P_k / P_{k-1}
output_times = 10        # errors at T/10, 2T/10, ..., T (every n_steps below is a multiple of this)

space_meshes = (8, 16, 32, 64)      # the last one is the reference
space_steps = 100
time_steps = (50, 100, 200, 800)    # the last one is the reference
time_mesh = 32

benchmark_reynolds = (100, 1000)    # tabulated: 100, 1000
benchmark_meshes = (16, 32)
benchmark_dt = 0.05
steady_tol = 1e-7                   # steady if |u^m - u^{m-1}| / dt is below this at all table points
steady_t_max = 1000.0

n_points = 73                       # error grid n_points x n_points
# =========================================================================

# Vertical centreline x = 1/2: y, and (u', p') for Re = 100 and 1000
_Y = np.array([0, .0547, .0625, .0703, .1016, .1719, .2813, .4531, .5, .6172, .7344, .8516, .9531, .9609,
               .9688, .9766, 1])
_VERTICAL = {
    100: ([0, .0306724, .0345378, .0383053, .0525963, .0815204, .1222629, .1630748, .1612522, .1165433,
           .0140787, -.1591120, -.5752639, -.6336426, -.6980380, -.7668059, -1],
          [.0250098, .0250583, .0250546, .0250475, .0249789, .0244648, .0217104, .0070318, 0, -.0211446,
           -.0389617, -.0426021, -.0250529, -.0223860, -.0194587, -.0163600, -.0063047]),
    1000: ([0, .1054923, .1184943, .1312872, .1813140, .2668322, .2303403, .0873616, .0519093, -.0397520,
            -.1399778, -.2387008, -.3131419, -.3464474, -.4019992, -.4880689, -1],
           [.0607925, .0605163, .0603569, .0601478, .0586509, .0496716, .0257505, .0028316, 0, -.0010470,
            .0063314, .0201424, .0304935, .0310851, .0317165, .0324146, .0353790])}
# Horizontal centreline y = 1/2: x', and (v', p')
_X = np.array([0, .0312, .0391, .0469, .0547, .0937, .1406, .1953, .5, .7656, .7734, .8437, .9062, .9219,
               .9297, .9375, 1])
_HORIZONTAL = {
    100: ([0, -.0522265, -.0648647, -.0770068, -.0887644, -.1401717, -.1809713, -.1951736, .0501305,
           .1382907, .1375760, .1216119, .0900690, .0789643, .0729086, .0664792, 0],
          [.0194764, .0225569, .0232348, .0238568, .0244285, .0264122, .0265146, .0233699, 0, .0082429,
           .0084751, .0102571, .0115459, .0118740, .0120435, .0122188, .0139673]),
    1000: ([0, -.1460808, -.1877457, -.2277794, -.2651327, -.3742712, -.3396911, -.2491894, .0276485,
            .2488983, .2527025, .2558328, .2121234, .1947518, .1846614, .1732839, 0],
           [.0422581, .0432335, .0432677, .0431372, .0428066, .0378014, .0280398, .0186821, 0, .0295021,
            .0309354, .0427657, .0493963, .0503543, .0507312, .0510457, .0518188])}


def benchmark(reynolds, n):
    """March to the steady state; returns its time and the largest deviations in u, v and p."""
    half = np.full(len(_Y), 0.5)
    X = np.vstack([np.column_stack([half, _Y]), np.column_stack([1.0 - _X, half]), [[0.5, 0.5]]])
    solver = CavitySolver(1.0 / reynolds, n, degree)
    old = np.zeros((len(X), 2))
    for t in solver.run(steady_t_max, round(steady_t_max / benchmark_dt)):
        u, p = solver.evaluate(X)
        if np.abs(u - old).max() <= steady_tol * benchmark_dt:
            break
        old = u
    else:
        print(f"    not steady at t = {steady_t_max:g}")
    p = p - p[-1]                                                # p(1/2, 1/2) = 0 as in the paper
    m = len(_Y)
    (u_ref, p_vertical), (v_ref, p_horizontal) = _VERTICAL[reynolds], _HORIZONTAL[reynolds]
    return (t, np.abs(u[:m, 0] + np.array(u_ref)).max(), np.abs(u[m:2 * m, 1] - np.array(v_ref)).max(),
            max(np.abs(p[:m] - p_vertical).max(), np.abs(p[m:2 * m] - p_horizontal).max()))


def transient(n, n_steps):
    """Velocity (times, points, 2) and pressure (times, points) at the output times."""
    X = plot_grid(n_points)[2]
    solver = CavitySolver(nu, n, degree)
    values = [solver.evaluate(X) for _ in solver.run(T, n_steps, every=n_steps // output_times)]
    return tuple(np.array(a) for a in zip(*values))


def relative_errors(solution, reference):
    """Relative root mean square error per output time, for velocity and pressure."""
    errors = []
    for a, b in zip(solution, reference):
        a, b = a.reshape(output_times, -1), b.reshape(output_times, -1)
        errors.append(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1))
    return errors


def self_convergence(name, parameters, solve):
    """Table of errors against the last parameter; rates from the errors at t = T."""
    print(f"\n{name}: reference {parameters[-1]}, Re = {1 / nu:g}, P{degree}/P{degree - 1}")
    print(f"{'':>6} | {'u, t = T/10':>11} {'u, t = T':>10} {'rate':>5} | "
          f"{'p, t = T/10':>11} {'p, t = T':>10} {'rate':>5}")
    reference = solve(parameters[-1])
    last = None
    for k, parameter in enumerate(parameters[:-1]):
        e_u, e_p = relative_errors(solve(parameter), reference)
        rates = ["", ""]
        if last is not None:
            step = np.log(parameter / parameters[k - 1])
            rates = [f"{np.log(old / new) / step:.2f}" for old, new in zip(last, (e_u[-1], e_p[-1]))]
        last = (e_u[-1], e_p[-1])
        print(f"{parameter:>6} | {e_u[0]:11.2e} {e_u[-1]:10.2e} {rates[0]:>5} | "
              f"{e_p[0]:11.2e} {e_p[-1]:10.2e} {rates[1]:>5}", flush=True)


def main():
    if "benchmark" in studies:
        print("Steady state against Syrakos et al., arXiv:1508.02345, largest absolute deviation")
        print(f"{'Re':>5} {'n':>4} {'t_steady':>9} {'u(1/2, y)':>10} {'v(x, 1/2)':>10} {'p':>10}")
        for reynolds in benchmark_reynolds:
            for n in benchmark_meshes:
                t, e_u, e_v, e_p = benchmark(reynolds, n)
                print(f"{reynolds:>5} {n:>4} {t:9.2f} {e_u:10.2e} {e_v:10.2e} {e_p:10.2e}", flush=True)
    if "space" in studies:
        self_convergence("Meshes n", space_meshes, lambda n: transient(n, space_steps))
    if "time" in studies:
        self_convergence("Time steps", time_steps, lambda m: transient(time_mesh, m))


if __name__ == "__main__":
    main()
