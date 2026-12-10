"""
Equidistant collocation grids on boxes and space--time cylinders.

Stationary problems use rows x (shape (N, d)) while time-dependent problems use
rows (t, x) (shape (N, 1 + d)).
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
