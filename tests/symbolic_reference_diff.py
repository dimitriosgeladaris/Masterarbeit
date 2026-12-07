"""Independent symbolic reference for src/differential_kernel.py (copy of symbolic_reference.py
extended by the differential kernel and the functionals A, Q).

The kernel K((t,x),(t',x')) = psi(t-t') diag(W(x-x'), phi_p(x-x')) is written in
the variables (t, x) and (t', y) and each functional is applied *literally* to
the first or second argument with sympy, i.e. without the z = x - x' sign rules
or the s-derivative representation used in src/kernels.py. The divergence-free
W uses the thesis' closed form (Proposition "Projected kernel for radial
functions" with h from Table "div_free_radial_h"):
    W = (phi - h) I + (d h - phi) z z^T / r^2.
The differential kernel (Wendland 2009) is differentiated literally:
    W = (-Delta I + grad grad^T) phi.
The generators are those of symbolic_reference.py: 'gauss' or 'matern' (minimal order
(d+5)/2), plus 'matern_diff': the velocity generator is the Matern function of order (d+7)/2,
    phi(r) = c_tau sqrt(pi/2) exp(-r) (r^3 + 6 r^2 + 15 r + 15),   c_tau = 2^(1-tau) / Gamma(tau),
while the pressure and the temporal factor stay 'matern' (as in differential_kernel.build_kernel).
"""

import functools

import mpmath
import numpy as np
import sympy as sp

from symbolic_reference import Radius, generator, radial_average, _rational, _MODULES


def velocity_generator(gen, ep, s, r, d):
    """phi_u: 'matern_diff' is the Matern function of order (d+7)/2, else symbolic_reference.generator."""
    if gen == "matern_diff":
        tau = sp.Rational(d + 7, 2)
        u = _rational(ep) * r
        const = 2 ** (1 - tau) / sp.gamma(tau) * sp.sqrt(sp.pi / 2)
        return const * sp.exp(-u) * (u ** 3 + 6 * u ** 2 + 15 * u + 15)
    return generator(gen, ep, s, r, d)


def _family(gen):
    """Generator of phi_p and psi: 'matern_diff' -> 'matern'."""
    return "matern" if gen == "matern_diff" else gen


@functools.lru_cache(maxsize=None)
def reference(d, kind, ep_u, ep_p, ep_t, nu, pressure=True, gen="gauss"):
    """Return a function entry(A, X_row, C, X_col) -> dense block computed symbolically."""
    t, tp = sp.symbols("t tp", real=True)
    x = sp.symbols(f"x1:{d + 1}", real=True)
    y = sp.symbols(f"y1:{d + 1}", real=True)
    z = [x[i] - y[i] for i in range(d)]
    s = sum(zi ** 2 for zi in z)
    r = Radius(*z)
    phi = velocity_generator(gen, ep_u, s, r, d)
    if kind == "diagonal":
        W = [[phi if i == l else sp.Integer(0) for l in range(d)] for i in range(d)]
    elif kind == "divfree_diff":
        lap_phi = sum(sp.diff(sp.diff(phi, x[k]), x[k]) for k in range(d))
        W = [[sp.diff(sp.diff(phi, x[i]), x[l]) - (lap_phi if i == l else 0) for l in range(d)] for i in range(d)]
    else:
        h = radial_average(gen, ep_u, s, r, d)
        W = [[(phi - h) * (1 if i == l else 0) + (d * h - phi) * z[i] * z[l] / s for l in range(d)]
             for i in range(d)]
    has_time = ep_t is not None
    psi = generator(_family(gen), ep_t, (t - tp) ** 2, Radius(t - tp), 1) if has_time else sp.Integer(1)
    Kv = [[psi * W[i][l] for l in range(d)] for i in range(d)]
    Kp = psi * generator(_family(gen), ep_p, s, r, d) if pressure else None
    nu_s = _rational(nu)

    def ops(ftype, first):
        """List of (coef, ('u', i) | ('p',), derivative operator) for a functional."""
        tv, xv = (t, x) if first else (tp, y)
        lap = lambda e: sum(sp.diff(sp.diff(e, xv[k]), xv[k]) for k in range(d))
        out = []
        if ftype == "V":
            return [[(1, ("u", i), lambda e: e)] for i in range(d)]
        if ftype == "P":
            return [[(1, ("p",), lambda e: e)]]
        if ftype == "G":
            return [[(1, ("u", i), (lambda k: lambda e: sp.diff(e, xv[k]))(k))]
                    for i in range(d) for k in range(d)]
        if ftype == "A":
            return [[(1, ("u", i), lap)] for i in range(d)]
        if ftype == "Q":
            return [[(1, ("p",), (lambda i: lambda e: sp.diff(e, xv[i]))(i))] for i in range(d)]
        if ftype == "D":
            return [[(1, ("u", i), (lambda i: lambda e: sp.diff(e, xv[i]))(i)) for i in range(d)]]
        if ftype == "L":
            for i in range(d):
                terms = [(-nu_s, ("u", i), lap)]
                if has_time:
                    terms.append((1, ("u", i), lambda e: sp.diff(e, tv)))
                if pressure:
                    terms.append((1, ("p",), (lambda i: lambda e: sp.diff(e, xv[i]))(i)))
                out.append(terms)
            return out
        raise ValueError(ftype)

    def component(cr, cc):
        if cr[0] == "u" and cc[0] == "u":
            return Kv[cr[1]][cc[1]]
        if cr[0] == "p" and cc[0] == "p":
            return Kp
        return sp.Integer(0)

    cache = {}
    args = (t, *x, tp, *y)

    def compiled(A, C):
        if (A, C) not in cache:
            rows, cols = ops(A, True), ops(C, False)
            exprs = []
            for rterms in rows:
                for cterms in cols:
                    e = sp.Integer(0)
                    for (cr_, comp_r, op_r) in rterms:
                        for (cc_, comp_c, op_c) in cterms:
                            base = component(comp_r, comp_c)
                            if base == 0:
                                continue
                            e += cr_ * cc_ * op_r(op_c(base))
                    exprs.append(e)
            cache[(A, C)] = (len(rows), len(cols), sp.lambdify(args, exprs, _MODULES, cse=True))
        return cache[(A, C)]

    def entry(A, X_row, C, X_col):
        nr, nc, fn = compiled(A, C)
        X_row, X_col = np.atleast_2d(X_row), np.atleast_2d(X_col)
        out = np.zeros((len(X_row) * nr, len(X_col) * nc))
        for j, pr in enumerate(X_row):
            for q, pc in enumerate(X_col):
                trow, xrow = (pr[0], pr[1:]) if has_time else (0.0, pr)
                tcol, xcol = (pc[0], pc[1:]) if has_time else (0.0, pc)
                with mpmath.workdps(40):
                    vals = fn(*[mpmath.mpf(float(v)) for v in (trow, *xrow, tcol, *xcol)])
                    vals = np.array([float(v) for v in vals], dtype=float).reshape(nr, nc)
                out[j * nr:(j + 1) * nr, q * nc:(q + 1) * nc] = vals
        return out

    return entry
