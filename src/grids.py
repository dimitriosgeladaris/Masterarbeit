"""
Point sets on boxes and space--time cylinders: equidistant collocation grids (section 1) and
random point sets (section 2: validation sets of the shape-parameter search, the random
collocation points of examples/collocation/burgers, the boundary of the random test sets).

Stationary problems use rows x (shape (N, d)) while time-dependent problems use
rows (t, x) (shape (N, 1 + d)). The random sets are drawn from np.random.default_rng(seed),
so the same arguments give the same points.
"""

import numpy as np


def _as_list(v, d):
    v = np.atleast_1d(v)
    return list(np.broadcast_to(v, (d,)))


def box_closure_grid(lows, highs, n):
    """Tensor grid with n equidistant points per axis on the closed box (boundary included)."""
    lows, highs = np.atleast_1d(np.asarray(lows, float)), np.atleast_1d(np.asarray(highs, float))
    d = lows.size
    axes = [np.linspace(lo, hi, int(k)) for lo, hi, k in zip(lows, highs, _as_list(n, d))]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh])


# =============================================================================
# 1. Equidistant grids
# =============================================================================
def _on_box_boundary(P, lows, highs, tol=1e-12):
    lows, highs = np.atleast_1d(lows), np.atleast_1d(highs)
    return np.any(np.isclose(P, lows[None, :], atol=tol) | np.isclose(P, highs[None, :], atol=tol), axis=1)


def box_interior_grid(lows, highs, n):
    """Interior points of the closure grid with n points per axis ((n-2)^d points)."""
    P = box_closure_grid(lows, highs, n)
    return P[~_on_box_boundary(P, lows, highs)]


def box_boundary_grid(lows, highs, n):
    """Boundary points of the closure grid with n points per axis (each corner once).

    For an interval these are the two end points; for a rectangle 4(n-1) points.
    """
    P = box_closure_grid(lows, highs, n)
    return P[_on_box_boundary(P, lows, highs)]


def space_time_cylinder(lows, highs, n_space, n_time, t_max, t_min=0.0, n_boundary=None):
    """Collocation sets on the cylinder [t_min, t_max] x box.

    Returns (momentum, lateral, initial) with rows (t, x):
      momentum : interior spatial grid x times t_k = t_min + k (t_max - t_min)/n_time, k = 1..n_time
      lateral  : boundary spatial grid x the same times (t > t_min)
      initial  : closure spatial grid at t = t_min (boundary points included)
    The three sets are pairwise disjoint, so every velocity value is prescribed once.
    """
    times = np.linspace(t_min, t_max, int(n_time) + 1)[1:]
    interior = box_interior_grid(lows, highs, n_space)
    boundary = box_boundary_grid(lows, highs, n_space if n_boundary is None else n_boundary)
    closure = box_closure_grid(lows, highs, n_space if n_boundary is None else n_boundary)

    def cross(ts, xs):
        T = np.repeat(ts, len(xs))
        Xs = np.tile(xs, (len(ts), 1))
        return np.column_stack([T, Xs])

    momentum = cross(times, interior)
    lateral = cross(times, boundary)
    initial = np.column_stack([np.full(len(closure), t_min), closure])
    return momentum, lateral, initial


# =============================================================================
# 2. Random point sets
# =============================================================================
def _box(lows, highs):
    return np.atleast_1d(np.asarray(lows, float)), np.atleast_1d(np.asarray(highs, float))


def box_boundary_points(lows, highs, n, rng):
    """n points on the boundary of the box prod_i [lows_i, highs_i].

    d = 1: the end points x_min, x_max (in this order, n <= 2). d >= 2: uniform w.r.t. surface
    measure; face {x_i = lows_i or highs_i} has area prod_{j != i} (highs_j - lows_j).
    """
    lows, highs = _box(lows, highs)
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


def _random_boundary(lows, highs, n, rng):
    """n random boundary points; d = 1: each point is x_min or x_max with probability 1/2."""
    if lows.size == 1:
        return np.where(rng.random(n) < 0.5, lows[0], highs[0]).reshape(n, 1)
    return box_boundary_points(lows, highs, n, rng)


def random_box(lows, highs, n_interior, n_boundary, seed=1):
    """Random counterpart of (box_interior_grid, box_boundary_grid) on Omega = prod_i (lows_i, highs_i).

    Returns (X_L, X_B): n_interior points uniform in Omega and n_boundary points on its boundary
    (box_boundary_points; for d = 1 each point is x_min or x_max with probability 1/2).
    """
    lows, highs = _box(lows, highs)
    rng = np.random.default_rng(seed)
    X_L = rng.uniform(lows, highs, size=(int(n_interior), lows.size))
    return X_L, _random_boundary(lows, highs, int(n_boundary), rng)


def random_space_time_cylinder(lows, highs, n_interior, n_boundary, n_initial, t_max, t_min=0.0, seed=1):
    """Random counterpart of space_time_cylinder on (t_min, t_max] x Omega, rows (t, x).

    Returns (momentum, lateral, initial):
      momentum : n_interior points, t uniform in (t_min, t_max], x uniform in Omega
      lateral  : n_boundary points, t uniform in (t_min, t_max], x on the boundary of Omega
                 (as in random_box)
      initial  : n_initial points, t = t_min, x uniform in Omega
    The numbers of points per set are prescribed (random_space_time_by_length: by arc length).
    """
    lows, highs = _box(lows, highs)
    d = lows.size
    rng = np.random.default_rng(seed)

    def times(n):                                           # uniform in (t_min, t_max]
        return (t_max - rng.uniform(0.0, t_max - t_min, size=n)).reshape(-1, 1)

    n_interior, n_boundary, n_initial = int(n_interior), int(n_boundary), int(n_initial)
    momentum = np.hstack([times(n_interior), rng.uniform(lows, highs, size=(n_interior, d))])
    lateral = np.hstack([times(n_boundary), _random_boundary(lows, highs, n_boundary, rng)])
    initial = np.hstack([np.full((n_initial, 1), float(t_min)), rng.uniform(lows, highs, size=(n_initial, d))])
    return momentum, lateral, initial


def random_space_time_by_length(lows, highs, n_interior, n_boundary, t_max, t_min=0.0, seed=0):
    """Random collocation points of Chen, Hosseini, Owhadi & Stuart (2021), Section 3.5.2, on
    (t_min, t_max] x (x_min, x_max) (d = 1 only).

    n_interior points with t uniform in (t_min, t_max] and x uniform in (x_min, x_max), and
    n_boundary points uniform by arc length on {t = t_min} u {x = x_min} u {x = x_max}, so the split
    between the initial and the lateral points is random.
    Returns (momentum, lateral, initial) as space_time_cylinder.
    """
    lows, highs = _box(lows, highs)
    if lows.size != 1:
        raise ValueError("random_space_time_by_length is implemented for d = 1 only.")
    rng = np.random.default_rng(seed)
    (t0, t1), (x0, x1) = (float(t_min), float(t_max)), (lows[0], highs[0])
    momentum = np.column_stack([t1 - rng.uniform(0.0, t1 - t0, n_interior), rng.uniform(x0, x1, n_interior)])
    # Arc length on the boundary: [0, x1 - x0) bottom, then the left and the right side.
    s = rng.uniform(0.0, (x1 - x0) + 2 * (t1 - t0), n_boundary)
    bottom = s < x1 - x0
    initial = np.column_stack([np.full(bottom.sum(), t0), x0 + s[bottom]])
    s = s[~bottom] - (x1 - x0)
    left = s < t1 - t0
    lateral = np.column_stack([t0 + np.where(left, s, s - (t1 - t0)), np.where(left, x0, x1)])
    return momentum, lateral, initial
