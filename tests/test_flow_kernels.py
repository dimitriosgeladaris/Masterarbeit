"""Tests for the velocity--pressure kernels in src/kernels.py.

* independent symbolic differentiation (sympy) of every functional pair at
  distinct points, stationary and space--time, both velocity kernels;
* the thesis' explicit radial block formulas (r > 0) and coincident-point limits;
* block-transpose symmetry, the Fourier definition of Phi_div and its native-space weight.
"""

import numpy as np
import pytest

import kernels as K
from symbolic_reference import reference

TYPES = "LVDGP"
RNG = np.random.default_rng(7)


def make_kernel(kind, d=2, eu=1.3, ep=1.1, et=0.9, nu=0.7, pressure=True):
    vk = K.make_velocity_kernel(kind, K.GaussianProfile(d, eu))
    pk = K.RadialScalarKernel(K.GaussianProfile(d, ep)) if pressure else None
    tk = K.Gaussian(dim=1, ep=et) if et is not None else None
    return K.VelocityPressureKernel(vk, pk, tk, nu=nu)


# ---------------------------------------------------------------------------
# Independent differentiation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["diagonal", "divfree"])
@pytest.mark.parametrize("time_dependent", [False, True])
def test_blocks_match_symbolic_differentiation(kind, time_dependent):
    et = 0.9 if time_dependent else None
    ker = make_kernel(kind, et=et)
    ref = reference(2, kind, 1.3, 1.1, et, 0.7)
    cols = 3 if time_dependent else 2
    X = RNG.uniform(0, 1, (2, cols))
    Y = RNG.uniform(0, 1, (3, cols))
    for A in TYPES:
        for C in TYPES:
            R = ref(A, X, C, Y)
            B = ker.block(A, X, C, Y)
            assert B.shape == R.shape
            assert np.abs(R - B).max() <= 1e-10 * max(1.0, np.abs(R).max()), (A, C)


def test_burgers_kernel_matches_symbolic_differentiation():
    """d = 1, diagonal velocity kernel, no pressure (Burgers)."""
    ker = make_kernel("diagonal", d=1, pressure=False)
    ref = reference(1, "diagonal", 1.3, 1.1, 0.9, 0.7, pressure=False)
    X = RNG.uniform(-1, 1, (3, 2))
    Y = RNG.uniform(-1, 1, (2, 2))
    for A in "LVDG":
        for C in "LVDG":
            R, B = ref(A, X, C, Y), ker.block(A, X, C, Y)
            assert np.abs(R - B).max() <= 1e-11 * max(1.0, np.abs(R).max()), (A, C)
    with pytest.raises(ValueError):
        ker.block("P", X, "L", Y)


def test_divfree_requires_two_dimensions():
    with pytest.raises(ValueError):
        K.make_velocity_kernel("divfree", K.GaussianProfile(1, 1.0))


def test_tensor_finite_differences_d3():
    """d = 3: dW, d2W, dlapW against central differences of lower-order tensors."""
    for kind in ("diagonal", "divfree"):
        W = K.make_velocity_kernel(kind, K.GaussianProfile(3, 1.4))
        Z = RNG.normal(size=(4, 3, 3)) * 0.5
        T = W.tensors(Z, ("W", "dW", "d2W", "lapW", "dlapW", "lap2W"))
        h = 1e-5
        for m in range(3):
            E = np.zeros(3)
            E[m] = h
            P, M = W.tensors(Z + E, ("W", "dW", "lapW")), W.tensors(Z - E, ("W", "dW", "lapW"))
            assert np.allclose((P["W"] - M["W"]) / (2 * h), T["dW"][..., m], atol=1e-8)
            assert np.allclose((P["dW"] - M["dW"]) / (2 * h), T["d2W"][..., m], atol=1e-7)
            assert np.allclose((P["lapW"] - M["lapW"]) / (2 * h), T["dlapW"][..., m], atol=1e-7)
        assert np.allclose(np.einsum("...ilkk->...il", T["d2W"]), T["lapW"], atol=1e-12)
        if kind == "divfree":   # columns are divergence-free
            assert np.abs(np.einsum("...ili->...l", T["dW"])).max() < 1e-13


# ---------------------------------------------------------------------------
# Thesis radial formulas (r > 0), Gaussian generator, d = 2
# ---------------------------------------------------------------------------
def gauss_radial(eps, r):
    a = eps ** 2
    e = np.exp(-a * r * r)
    return (e, -2 * a * r * e, (4 * a * a * r * r - 2 * a) * e, (-8 * a ** 3 * r ** 3 + 12 * a * a * r) * e,
            (16 * a ** 4 * r ** 4 - 48 * a ** 3 * r * r + 12 * a * a) * e)


def thesis_quantities(eu, ep, d, r):
    p0, p1, p2, p3, p4 = gauss_radial(eu, r)
    q0, q1, q2, _, _ = gauss_radial(ep, r)
    lap = p2 + (d - 1) / r * p1                                                # radial_laplacian
    dlap = p3 + (d - 1) * (p2 / r - p1 / r ** 2)                               # radial_third
    lap2 = p4 + 2 * (d - 1) / r * p3 + (d - 1) * (d - 3) / r ** 2 * p2 - (d - 1) * (d - 3) / r ** 3 * p1
    a = eu ** 2
    h = (1 - np.exp(-a * r * r)) / (2 * a * r * r)                             # table, d = 2
    return dict(p=(p0, p1, p2, p3, p4), q=(q0, q1, q2), lap=lap, dlap=dlap, lap2=lap2, h=h)


def test_thesis_stokes_radial_blocks():
    d, eu, ep, nu = 2, 1.3, 1.1, 0.7
    x, y = np.array([[0.31, 0.72]]), np.array([[0.05, 0.27]])
    z = (x - y)[0]
    r = np.linalg.norm(z)
    zz = np.outer(z, z) / r ** 2
    I = np.eye(2)
    Q = thesis_quantities(eu, ep, d, r)
    p0, p1, p2, p3, p4 = Q["p"]
    q0, q1, q2 = Q["q"]
    # diagonal kernel, eq. (stokes_diagonal_radial_blocks)
    ker = make_kernel("diagonal", et=None, eu=eu, ep=ep, nu=nu)
    expected = {
        ("L", "L"): (nu ** 2 * Q["lap2"] - q1 / r) * I - (q2 - q1 / r) * zz,
        ("L", "V"): -nu * Q["lap"] * I,
        ("L", "D"): (nu * Q["dlap"] * z / r)[:, None],
        ("V", "V"): p0 * I,
        ("V", "D"): (-p1 * z / r)[:, None],
        ("D", "D"): np.array([[-Q["lap"]]]),
        ("P", "L"): (-q1 / r * z)[None, :],              # pressure part of the interpolant
    }
    for (A, C), E in expected.items():
        assert np.allclose(ker.block(A, x, C, y), E, rtol=1e-11, atol=1e-12), (A, C)
    # divergence-free kernel, eq. (stokes_divfree_explicit_radial_blocks)
    a0 = p2 + (d - 2) * p1 / r
    b0 = p2 - p1 / r
    a1 = p4 + (2 * d - 3) / r * p3 + (d - 1) * (d - 4) / r ** 2 * p2 - (d - 1) * (d - 4) / r ** 3 * p1
    b1 = p4 + (d - 2) / r * p3 - 3 * (d - 1) / r ** 2 * p2 + 3 * (d - 1) / r ** 3 * p1
    h = Q["h"]
    ker = make_kernel("divfree", et=None, eu=eu, ep=ep, nu=nu)
    expected = {
        ("L", "L"): (nu ** 2 * a1 - q1 / r) * I - (nu ** 2 * b1 + q2 - q1 / r) * zz,
        ("L", "V"): -nu * a0 * I + nu * b0 * zz,
        ("V", "V"): (p0 - h) * I + (d * h - p0) * zz,
    }
    for (A, C), E in expected.items():
        assert np.allclose(ker.block(A, x, C, y), E, rtol=1e-11, atol=1e-12), (A, C)


def test_thesis_navier_stokes_gradient_blocks():
    d, eu, ep, et, nu = 2, 1.3, 1.1, 0.9, 0.7
    X, Y = np.array([[0.6, 0.31, 0.72]]), np.array([[0.2, 0.05, 0.27]])
    theta = X[0, 0] - Y[0, 0]
    z = X[0, 1:] - Y[0, 1:]
    r = np.linalg.norm(z)
    I = np.eye(d)
    bt = et ** 2
    psi = np.exp(-bt * theta ** 2)
    dpsi, ddpsi = -2 * bt * theta * psi, (4 * bt * bt * theta ** 2 - 2 * bt) * psi
    Q = thesis_quantities(eu, ep, d, r)
    p0, p1, p2, p3, p4 = Q["p"]

    # time composition, eq. (ns_radial_product_blocks)
    for kind in ("diagonal", "divfree"):
        ker = make_kernel(kind, eu=eu, ep=ep, et=et, nu=nu)
        stat = make_kernel(kind, eu=eu, ep=ep, et=None, nu=nu)
        KS = lambda A, C: stat.block(A, X[:, 1:], C, Y[:, 1:])
        assert np.allclose(ker.block("L", X, "L", Y), psi * KS("L", "L") - ddpsi * KS("V", "V"))
        assert np.allclose(ker.block("L", X, "V", Y), psi * KS("L", "V") + dpsi * KS("V", "V"))
        assert np.allclose(ker.block("V", X, "V", Y), psi * KS("V", "V"))

    # diagonal kernel, eq. (ns_componentwise_gradient_blocks)
    ker = make_kernel("diagonal", eu=eu, ep=ep, et=et, nu=nu)
    LG = np.zeros((d, d * d)); BG = np.zeros((d, d * d)); GG = np.zeros((d * d, d * d))
    for i in range(d):
        for l in range(d):
            for m in range(d):
                LG[i, l * d + m] = (i == l) * (nu * psi * Q["dlap"] - dpsi * p1) * z[m] / r
                BG[i, l * d + m] = -(i == l) * psi * p1 * z[m] / r
                for k in range(d):
                    GG[i * d + k, l * d + m] = -(i == l) * psi * (p1 / r * (k == m) + (p2 - p1 / r) * z[k] * z[m] / r ** 2)
    assert np.allclose(ker.block("L", X, "G", Y), LG, atol=1e-12)
    assert np.allclose(ker.block("V", X, "G", Y), BG, atol=1e-12)
    assert np.allclose(ker.block("G", X, "G", Y), GG, atol=1e-12)
    # K_DG = -psi Hess varphi_u (sum of the diagonal gradient rows)
    hess = p1 / r * I + (p2 - p1 / r) * np.outer(z, z) / r ** 2
    assert np.allclose(ker.block("D", X, "G", Y), -psi * hess.reshape(1, -1), atol=1e-12)

    # divergence-free kernel, formulas below eq. (ns_radial_gradient_blocks)
    h = Q["h"]
    A_ = p0 - h
    B_ = (d * h - p0) / r ** 2
    dB = (-(d + 2) * B_ - p1 / r) / r
    dA = p1 + r * B_
    b0 = p2 - p1 / r
    ddB = (-(d + 3) * dB - b0 / r) / r
    ddA = p2 + B_ + r * dB
    da0 = p3 + (d - 2) * b0 / r
    db0 = p3 - b0 / r
    ker = make_kernel("divfree", eu=eu, ep=ep, et=et, nu=nu)
    LG = np.zeros((d, d * d)); BG = np.zeros((d, d * d)); GG = np.zeros((d * d, d * d))
    dl = lambda a, b: float(a == b)
    for i in range(d):
        for l in range(d):
            for m in range(d):
                sym = dl(i, m) * z[l] + dl(l, m) * z[i]
                BG[i, l * d + m] = -psi * (dA * z[m] / r * dl(i, l) + dB * z[m] / r * z[i] * z[l] + B_ * sym)
                LG[i, l * d + m] = ((nu * psi * da0 - dpsi * dA) * z[m] / r * dl(i, l)
                                    - (dpsi * dB + nu * psi * (db0 / r ** 2 - 2 * b0 / r ** 3)) * z[m] / r * z[i] * z[l]
                                    - (dpsi * B_ + nu * psi * b0 / r ** 2) * sym)
                for k in range(d):
                    GG[i * d + k, l * d + m] = -psi * (
                        (dA / r * dl(k, m) + (ddA - dA / r) * z[k] * z[m] / r ** 2) * dl(i, l)
                        + (dB / r * dl(k, m) + (ddB - dB / r) * z[k] * z[m] / r ** 2) * z[i] * z[l]
                        + dB * z[k] / r * (dl(i, m) * z[l] + dl(l, m) * z[i])
                        + dB * z[m] / r * (dl(i, k) * z[l] + dl(l, k) * z[i])
                        + B_ * (dl(i, m) * dl(l, k) + dl(i, k) * dl(l, m)))
    assert np.allclose(ker.block("V", X, "G", Y), BG, atol=1e-11)
    assert np.allclose(ker.block("L", X, "G", Y), LG, atol=1e-11)
    assert np.allclose(ker.block("G", X, "G", Y), GG, atol=1e-11)


# ---------------------------------------------------------------------------
# Coincident points (exact limits, also for t != t')
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d", [2, 3])
def test_coincident_point_limits(d):
    eu, ep, et, nu = 1.3, 1.1, 0.9, 0.7
    I = np.eye(d)
    phi0 = 1.0
    phi2 = -2 * eu ** 2                     # phi_u''(0)
    phi4 = 12 * eu ** 4                     # phi_u''''(0)
    pp2 = -2 * ep ** 2                      # phi_p''(0)
    x = np.full((1, d), 0.4)
    # stationary, eqs. (stokes_diagonal_origin_blocks), (stokes_divfree_origin_blocks)
    k = make_kernel("diagonal", d=d, eu=eu, ep=ep, et=None, nu=nu)
    assert np.allclose(k.block("L", x, "L", x), (nu ** 2 * d * (d + 2) / 3 * phi4 - pp2) * I)
    assert np.allclose(k.block("L", x, "V", x), -nu * d * phi2 * I)
    assert np.allclose(k.block("L", x, "D", x), 0)
    assert np.allclose(k.block("V", x, "V", x), phi0 * I)
    assert np.allclose(k.block("V", x, "D", x), 0)
    assert np.allclose(k.block("D", x, "D", x), -d * phi2)
    k = make_kernel("divfree", d=d, eu=eu, ep=ep, et=None, nu=nu)
    assert np.allclose(k.block("L", x, "L", x), (nu ** 2 * (d - 1) * (d + 2) / 3 * phi4 - pp2) * I)
    assert np.allclose(k.block("L", x, "V", x), -nu * (d - 1) * phi2 * I)
    assert np.allclose(k.block("V", x, "V", x), (d - 1) / d * phi0 * I)
    # space--time with x = x' but t != t'
    X, Y = np.hstack([[[0.7]], x]), np.hstack([[[0.25]], x])
    theta = 0.45
    psi = np.exp(-et ** 2 * theta ** 2)
    for kind in ("diagonal", "divfree"):
        k = make_kernel(kind, d=d, eu=eu, ep=ep, et=et, nu=nu)
        assert np.allclose(k.block("L", X, "G", Y), 0, atol=1e-14)
        assert np.allclose(k.block("V", X, "G", Y), 0, atol=1e-14)
        GG = k.block("G", X, "G", Y).reshape(d, d, d, d)          # [i, k, l, m]
        dl = np.eye(d)
        if kind == "diagonal":
            E = -psi * phi2 * np.einsum("il,km->iklm", dl, dl)
        else:
            E = -psi * phi2 / (d + 2) * ((d + 1) * np.einsum("il,km->iklm", dl, dl)
                                         - np.einsum("ik,lm->iklm", dl, dl) - np.einsum("im,kl->iklm", dl, dl))
        assert np.allclose(GG, E, atol=1e-13), kind


# ---------------------------------------------------------------------------
# Symmetry, Fourier definition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["diagonal", "divfree"])
def test_block_transpose_symmetry(kind):
    ker = make_kernel(kind)
    X = RNG.uniform(0, 1, (4, 3))
    Y = np.vstack([RNG.uniform(0, 1, (3, 3)), X[:1]])           # includes a coincident point
    for A in TYPES:
        for C in TYPES:
            assert np.allclose(ker.block(A, X, C, Y), ker.block(C, Y, A, X).T, atol=1e-13), (A, C)
    mask = np.ones((len(X), 4), bool)
    mask[::2, 3] = False
    assert np.allclose(ker.block("G", X, "L", Y, row_mask=mask), ker.block("L", Y, "G", X, col_mask=mask).T)


def test_divfree_kernel_is_the_fourier_projection():
    """Phi_div = F^{-1}[hat(varphi) P(omega)] (eq. Phi_div): projected, not differential.

    The differential kernel (-Delta I + grad grad^T) varphi has Fourier weight
    ||omega||^2 hat(varphi) P and, e.g., value -(d-1) phi''(0) I at the origin,
    whereas the projected kernel has (d-1)/d phi(0) I.
    """
    eps = 1.2
    vk = K.make_velocity_kernel("divfree", K.GaussianProfile(2, eps))
    L, N = 16.0, 400
    w = (np.arange(N) + 0.5) * (2 * L / N) - L                   # midpoint rule, avoids omega = 0
    dw = w[1] - w[0]
    W1, W2 = np.meshgrid(w, w, indexing="ij")
    n2 = W1 ** 2 + W2 ** 2
    hat = np.exp(-n2 / (4 * eps ** 2)) / (2 * eps ** 2)        # hat of exp(-eps^2 r^2), d = 2
    P = [[1 - W1 * W1 / n2, -W1 * W2 / n2], [-W2 * W1 / n2, 1 - W2 * W2 / n2]]
    for z in ([0.0, 0.0], [0.3, -0.7], [1.1, 0.4]):
        ph = np.cos(W1 * z[0] + W2 * z[1])
        F = np.array([[(hat * P[a][b] * ph).sum() * dw * dw / (2 * np.pi) for b in range(2)] for a in range(2)])
        T = vk.tensors(np.array([[z]], float), ("W",))["W"][0, 0]
        assert np.allclose(F, T, atol=2e-3), z
    W0 = vk.tensors(np.zeros((1, 1, 2)), ("W", "lapW"))
    assert np.allclose(W0["W"][0, 0], 0.5 * np.eye(2))                       # (d-1)/d phi(0)
    # -Delta Phi_div(0) = Phi_diff(0) = -(d-1) phi''(0) I  (eq. div_free_projected_laplacian)
    assert np.allclose(-W0["lapW"][0, 0], -(2 - 1) * (-2 * eps ** 2) * np.eye(2))
