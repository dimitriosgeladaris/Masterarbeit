"""Independent symbolic reference for src/differential_kernel.py (copy of symbolic_reference.py
extended by the differential kernel, Wendland generators and the functionals A, Q).

The kernel K((t,x),(t',x')) = psi(t-t') diag(W(x-x'), phi_p(x-x')) is written in
the variables (t, x) and (t', y) and each functional is applied *literally* to
the first or second argument with sympy, i.e. without the z = x - x' sign rules
or the s-derivative representation used in src/kernels.py. The divergence-free
W uses the thesis' closed form (Proposition "Projected kernel for radial
functions" with h from Table "div_free_radial_h"):
    W = (phi - h) I + (d h - phi) z z^T / r^2.
The differential kernel (Wendland 2009) is differentiated literally:
    W = (-Delta I + grad grad^T) phi.
The generator is the Gaussian or a Wendland function phi_{l,k} (polynomial in
r = sqrt(s) inside the support; points must then lie within the support).
"""

import functools

import numpy as np
import sympy as sp


def _gauss_h(d, a, s):
    """Radial average h for phi = exp(-a s), s = r^2 (thesis table, scaled)."""
    if d == 2:
        return (1 - sp.exp(-a * s)) / (2 * a * s)
    if d == 3:
        r = sp.sqrt(a * s)
        return sp.sqrt(sp.pi) * sp.erf(r) / (4 * r ** 3) - sp.exp(-r ** 2) / (2 * r ** 2)
    raise ValueError("closed form h only for d = 2, 3")


def _generator(name, a, s, d):
    """phi(s) for 'gauss' (a = ep^2) or ('wendland', k) (a = ep^2, inside the support)."""
    if name == "gauss":
        return sp.exp(-a * s)
    _, k = name
    l = d // 2 + k + 1
    r = sp.symbols("r")
    p = (1 - r) ** l
    for _ in range(k):
        t = sp.symbols("t")
        p = sp.integrate(t * p.subs(r, t), (t, r, 1))
    p = sp.expand(p / p.subs(r, 0))
    return p.subs(r, sp.sqrt(a * s))


@functools.lru_cache(maxsize=None)
def reference(d, kind, ep_u, ep_p, ep_t, nu, pressure=True, generator="gauss"):
    """Return a function entry(A, X_row, C, X_col) -> dense block computed symbolically."""
    t, tp = sp.symbols("t tp", real=True)
    x = sp.symbols(f"x1:{d + 1}", real=True)
    y = sp.symbols(f"y1:{d + 1}", real=True)
    z = [x[i] - y[i] for i in range(d)]
    s = sum(zi ** 2 for zi in z)
    au, ap = sp.Rational(ep_u).limit_denominator(10 ** 6) ** 2, sp.Rational(ep_p).limit_denominator(10 ** 6) ** 2
    phi = _generator(generator, au, s, d)
    if kind == "diagonal":
        W = [[phi if i == l else sp.Integer(0) for l in range(d)] for i in range(d)]
    elif kind == "divfree_diff":
        lap_phi = sum(sp.diff(phi, x[k], 2) for k in range(d))
        W = [[sp.diff(phi, x[i], x[l]) - (lap_phi if i == l else 0) for l in range(d)] for i in range(d)]
    else:
        assert generator == "gauss", "closed-form h only for the Gaussian"
        h = _gauss_h(d, au, s)
        W = [[(phi - h) * (1 if i == l else 0) + (d * h - phi) * z[i] * z[l] / s for l in range(d)]
             for i in range(d)]
    has_time = ep_t is not None
    psi = sp.exp(-sp.Rational(ep_t).limit_denominator(10 ** 6) ** 2 * (t - tp) ** 2) if has_time else sp.Integer(1)
    Kv = [[psi * W[i][l] for l in range(d)] for i in range(d)]
    Kp = psi * _generator(generator, ap, s, d) if pressure else None
    nu_s = sp.Rational(nu).limit_denominator(10 ** 6)

    def ops(ftype, first):
        """List of (coef, ('u', i) | ('p',), derivative operator) for a functional."""
        tv, xv = (t, x) if first else (tp, y)
        lap = lambda e: sum(sp.diff(e, xv[k], 2) for k in range(d))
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
            cache[(A, C)] = (len(rows), len(cols), sp.lambdify(args, exprs, "numpy", cse=True))
        return cache[(A, C)]

    def entry(A, X_row, C, X_col):
        nr, nc, fn = compiled(A, C)
        X_row, X_col = np.atleast_2d(X_row), np.atleast_2d(X_col)
        out = np.zeros((len(X_row) * nr, len(X_col) * nc))
        for j, pr in enumerate(X_row):
            for q, pc in enumerate(X_col):
                trow, xrow = (pr[0], pr[1:]) if has_time else (0.0, pr)
                tcol, xcol = (pc[0], pc[1:]) if has_time else (0.0, pc)
                vals = np.array(fn(trow, *xrow, tcol, *xcol), dtype=float).reshape(nr, nc)
                out[j * nr:(j + 1) * nr, q * nc:(q + 1) * nc] = vals
        return out

    return entry
