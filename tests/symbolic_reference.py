"""Independent symbolic reference for the velocity--pressure kernel functionals.

The kernel K((t,x),(t',x')) = psi(t-t') diag(W(x-x'), phi_p(x-x')) is written in
the variables (t, x) and (t', y) and each functional is applied *literally* to
the first or second argument with sympy, i.e. without the z = x - x' sign rules
or the s-derivative representation used in src/kernels.py. The divergence-free
W uses the thesis' closed form (Proposition "Projected kernel for radial
functions" with h from Table "div_free_radial_h"):
    W = (phi - h) I + (d h - phi) z z^T / r^2.
Generators (for phi_u, phi_p and the temporal factor psi, as in the thesis):
    'gauss'  : phi(r) = exp(-(ep r)^2),
    'matern' : phi(r) = c_tau sqrt(pi/2) exp(-ep r) ((ep r)^2 + 3 ep r + 3), tau = (d+5)/2
               (Lemma div_free_matern, Example div_free_matern; d = 1 for psi).
"""

import functools

import mpmath
import numpy as np
import sympy as sp

# c_tau sqrt(pi/2) for tau = (d+5)/2: d = 1: 1/8 sqrt(pi/2), d = 2: 1/15, d = 3: 1/48 sqrt(pi/2).
_MATERN_CONSTANT = {1: sp.sqrt(sp.pi / 2) / 8, 2: sp.Rational(1, 15), 3: sp.sqrt(sp.pi / 2) / 48}


class Radius(sp.Function):
    """r = sqrt(a_1^2 + ... + a_n^2) of the arguments, with d r / d a_k = a_k / r (chain rule).

    Same derivatives as sqrt(sum a_k^2) without sympy's simplification of nested powers
    (much faster for the Matern generator), and r(t - t') = |t - t'| without DiracDelta.
    """

    def fdiff(self, argindex=1):
        return self.args[argindex - 1] / self


# Evaluated in 40-digit arithmetic (mpmath): the closed forms of h cancel at small r.
_MODULES = [{"Radius": lambda *a: mpmath.sqrt(mpmath.fsum(v * v for v in a))}, "mpmath"]


def _rational(v):
    return sp.Rational(v).limit_denominator(10 ** 6)


def generator(name, ep, s, r, d):
    """phi with shape parameter ep, given s = |z|^2 and r = |z| (sympy expressions)."""
    if name == "gauss":
        return sp.exp(-_rational(ep) ** 2 * s)
    if name == "matern":
        u = _rational(ep) * r
        return _MATERN_CONSTANT[d] * sp.exp(-u) * (u ** 2 + 3 * u + 3)
    raise ValueError(name)


def radial_average(name, ep, s, r, d):
    """h of eq. (div_free_radial_h) from Table "div_free_radial_h" (r replaced by ep r)."""
    u = _rational(ep) * r
    if name == "gauss" and d == 2:
        return (1 - sp.exp(-_rational(ep) ** 2 * s)) / (2 * _rational(ep) ** 2 * s)
    if name == "gauss" and d == 3:
        return sp.sqrt(sp.pi) * sp.erf(u) / (4 * u ** 3) - sp.exp(-u ** 2) / (2 * u ** 2)
    g = sp.lowergamma                                # Table div_free_radial_h, eq. (div_free_matern_gamma)
    if name == "matern" and d == 2:
        return (3 * g(2, u) + 3 * g(3, u) + g(4, u)) / (15 * u ** 2)
    if name == "matern" and d == 3:
        return sp.sqrt(sp.pi / 2) * (3 * g(3, u) + 3 * g(4, u) + g(5, u)) / (48 * u ** 3)
    raise ValueError("closed form h only for d = 2, 3")


@functools.lru_cache(maxsize=None)
def reference(d, kind, ep_u, ep_p, ep_t, nu, pressure=True, gen="gauss"):
    """Return a function entry(A, X_row, C, X_col) -> dense block computed symbolically."""
    t, tp = sp.symbols("t tp", real=True)
    x = sp.symbols(f"x1:{d + 1}", real=True)
    y = sp.symbols(f"y1:{d + 1}", real=True)
    z = [x[i] - y[i] for i in range(d)]
    s = sum(zi ** 2 for zi in z)
    r = Radius(*z)
    phi = generator(gen, ep_u, s, r, d)
    if kind == "diagonal":
        W = [[phi if i == l else sp.Integer(0) for l in range(d)] for i in range(d)]
    else:
        h = radial_average(gen, ep_u, s, r, d)
        W = [[(phi - h) * (1 if i == l else 0) + (d * h - phi) * z[i] * z[l] / s for l in range(d)]
             for i in range(d)]
    has_time = ep_t is not None
    psi = generator(gen, ep_t, (t - tp) ** 2, Radius(t - tp), 1) if has_time else sp.Integer(1)
    Kv = [[psi * W[i][l] for l in range(d)] for i in range(d)]
    Kp = psi * generator(gen, ep_p, s, r, d) if pressure else None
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
