"""Tests for the velocity--pressure kernels in src/kernels.py, for both generators of the
thesis (Gaussian and Matern of minimal order (d+5)/2):

* independent symbolic differentiation (sympy) of every functional pair at
  distinct points, stationary and space--time, both velocity kernels;
* the thesis' explicit radial block formulas (r > 0) and coincident-point limits;
* the Matern profiles, radial averages and origin values of Lemma div_free_matern and
  Example div_free_matern (Table div_free_radial_h);
* block-transpose symmetry, the Fourier definition of Phi_div and its native-space weight.
"""

import numpy as np
import pytest

import kernels as K
from symbolic_reference import reference

TYPES = "LVDGP"
RNG = np.random.default_rng(7)
GENERATORS = {"gauss": "Gaussian", "matern": "Matern"}


def make_kernel(kind, d=2, eu=1.3, ep=1.1, et=0.9, nu=0.7, pressure=True, gen="gauss"):
    name = GENERATORS[gen]
    vk = K.make_velocity_kernel(kind, K.make_profile(name, d, eu))
    pk = K.RadialScalarKernel(K.make_profile(name, d, ep)) if pressure else None
    tk = K.make_profile(name, 1, et) if et is not None else None
    return K.VelocityPressureKernel(vk, pk, tk, nu=nu)


def matern_constant(d):
    """c_tau sqrt(pi/2), tau = (d+5)/2: phi(r) = c exp(-r) (r^2 + 3r + 3)."""
    return {1: np.sqrt(np.pi / 2) / 8, 2: 1 / 15, 3: np.sqrt(np.pi / 2) / 48}[d]


# ---------------------------------------------------------------------------
# Independent differentiation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gen", ["gauss", "matern"])
@pytest.mark.parametrize("kind", ["diagonal", "divfree"])
@pytest.mark.parametrize("time_dependent", [False, True])
def test_blocks_match_symbolic_differentiation(kind, time_dependent, gen):
    et = 0.9 if time_dependent else None
    ker = make_kernel(kind, et=et, gen=gen)
    ref = reference(2, kind, 1.3, 1.1, et, 0.7, gen=gen)
    cols = 3 if time_dependent else 2
    X = RNG.uniform(0, 1, (2, cols))
    Y = RNG.uniform(0, 1, (3, cols))
    for A in TYPES:
        for C in TYPES:
            R = ref(A, X, C, Y)
            B = ker.block(A, X, C, Y)
            assert B.shape == R.shape
            assert np.abs(R - B).max() <= 1e-10 * max(1.0, np.abs(R).max()), (A, C)


@pytest.mark.parametrize("gen", ["gauss", "matern"])
def test_burgers_kernel_matches_symbolic_differentiation(gen):
    """d = 1, diagonal velocity kernel, no pressure (Burgers)."""
    ker = make_kernel("diagonal", d=1, pressure=False, gen=gen)
    ref = reference(1, "diagonal", 1.3, 1.1, 0.9, 0.7, pressure=False, gen=gen)
    X = RNG.uniform(-1, 1, (3, 2))
    Y = RNG.uniform(-1, 1, (2, 2))
    for A in "LVDG":
        for C in "LVDG":
            R, B = ref(A, X, C, Y), ker.block(A, X, C, Y)
            assert np.abs(R - B).max() <= 1e-11 * max(1.0, np.abs(R).max()), (A, C)
    with pytest.raises(ValueError):
        ker.block("P", X, "L", Y)


def test_divfree_requires_two_dimensions():
    for name in GENERATORS.values():
        with pytest.raises(ValueError):
            K.make_velocity_kernel("divfree", K.make_profile(name, 1, 1.0))


def test_only_thesis_generators():
    with pytest.raises(ValueError):
        K.make_profile("Wendland_C6", 2, 1.0)


@pytest.mark.parametrize("gen", ["gauss", "matern"])
def test_tensor_finite_differences_d3(gen):
    """d = 3: dW, d2W, dlapW against central differences of lower-order tensors."""
    for kind in ("diagonal", "divfree"):
        W = K.make_velocity_kernel(kind, K.make_profile(GENERATORS[gen], 3, 1.4))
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
# Thesis radial formulas (r > 0), d = 2
# ---------------------------------------------------------------------------
def radial(gen, eps, r, d=2):
    """phi(r), ..., phi''''(r) of the generator with shape parameter eps (closed forms)."""
    if gen == "gauss":
        a = eps ** 2
        e = np.exp(-a * r * r)
        return (e, -2 * a * r * e, (4 * a * a * r * r - 2 * a) * e, (-8 * a ** 3 * r ** 3 + 12 * a * a * r) * e,
                (16 * a ** 4 * r ** 4 - 48 * a ** 3 * r * r + 12 * a * a) * e)
    u = eps * r                                  # phi = c exp(-u) (u^2 + 3u + 3)
    e = matern_constant(d) * np.exp(-u)
    return (e * (u * u + 3 * u + 3), -eps * e * u * (u + 1), eps ** 2 * e * (u * u - u - 1),
            eps ** 3 * e * (3 * u - u * u), eps ** 4 * e * (u * u - 5 * u + 3))


def radial_average_2d(gen, eps, r):
    """h of Table "div_free_radial_h", d = 2, with r replaced by eps r."""
    u = eps * r
    if gen == "gauss":
        return (1 - np.exp(-u * u)) / (2 * u * u)
    return (3 * lower_gamma(2, u) + 3 * lower_gamma(3, u) + lower_gamma(4, u)) / (15 * u ** 2)


def lower_gamma(a, x):
    """Lower incomplete gamma function gamma(a, x) (not regularized)."""
    from scipy.special import gammainc, gamma
    return gamma(a) * gammainc(a, x)


def thesis_quantities(eu, ep, d, r, gen="gauss"):
    p0, p1, p2, p3, p4 = radial(gen, eu, r, d)
    q0, q1, q2, _, _ = radial(gen, ep, r, d)
    lap = p2 + (d - 1) / r * p1                                                # radial_laplacian
    dlap = p3 + (d - 1) * (p2 / r - p1 / r ** 2)                               # radial_third
    lap2 = p4 + 2 * (d - 1) / r * p3 + (d - 1) * (d - 3) / r ** 2 * p2 - (d - 1) * (d - 3) / r ** 3 * p1
    h = radial_average_2d(gen, eu, r)                                          # table, d = 2
    return dict(p=(p0, p1, p2, p3, p4), q=(q0, q1, q2), lap=lap, dlap=dlap, lap2=lap2, h=h)


@pytest.mark.parametrize("gen", ["gauss", "matern"])
def test_thesis_stokes_radial_blocks(gen):
    d, eu, ep, nu = 2, 1.3, 1.1, 0.7
    x, y = np.array([[0.31, 0.72]]), np.array([[0.05, 0.27]])
    z = (x - y)[0]
    r = np.linalg.norm(z)
    zz = np.outer(z, z) / r ** 2
    I = np.eye(2)
    Q = thesis_quantities(eu, ep, d, r, gen)
    p0, p1, p2, p3, p4 = Q["p"]
    q0, q1, q2 = Q["q"]
    # diagonal kernel, eq. (stokes_diagonal_radial_blocks)
    ker = make_kernel("diagonal", et=None, eu=eu, ep=ep, nu=nu, gen=gen)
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
    ker = make_kernel("divfree", et=None, eu=eu, ep=ep, nu=nu, gen=gen)
    expected = {
        ("L", "L"): (nu ** 2 * a1 - q1 / r) * I - (nu ** 2 * b1 + q2 - q1 / r) * zz,
        ("L", "V"): -nu * a0 * I + nu * b0 * zz,
        ("V", "V"): (p0 - h) * I + (d * h - p0) * zz,
    }
    for (A, C), E in expected.items():
        assert np.allclose(ker.block(A, x, C, y), E, rtol=1e-11, atol=1e-12), (A, C)


@pytest.mark.parametrize("gen", ["gauss", "matern"])
def test_thesis_navier_stokes_gradient_blocks(gen):
    d, eu, ep, et, nu = 2, 1.3, 1.1, 0.9, 0.7
    X, Y = np.array([[0.6, 0.31, 0.72]]), np.array([[0.2, 0.05, 0.27]])
    theta = X[0, 0] - Y[0, 0]                     # > 0, so psi' = d/dr psi(r) at r = theta
    z = X[0, 1:] - Y[0, 1:]
    r = np.linalg.norm(z)
    I = np.eye(d)
    psi, dpsi, ddpsi = radial(gen, et, theta, d=1)[:3]
    Q = thesis_quantities(eu, ep, d, r, gen)
    p0, p1, p2, p3, p4 = Q["p"]

    # time composition, eq. (ns_radial_product_blocks)
    for kind in ("diagonal", "divfree"):
        ker = make_kernel(kind, eu=eu, ep=ep, et=et, nu=nu, gen=gen)
        stat = make_kernel(kind, eu=eu, ep=ep, et=None, nu=nu, gen=gen)
        KS = lambda A, C: stat.block(A, X[:, 1:], C, Y[:, 1:])
        assert np.allclose(ker.block("L", X, "L", Y), psi * KS("L", "L") - ddpsi * KS("V", "V"))
        assert np.allclose(ker.block("L", X, "V", Y), psi * KS("L", "V") + dpsi * KS("V", "V"))
        assert np.allclose(ker.block("V", X, "V", Y), psi * KS("V", "V"))

    # diagonal kernel, eq. (ns_componentwise_gradient_blocks)
    ker = make_kernel("diagonal", eu=eu, ep=ep, et=et, nu=nu, gen=gen)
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
    ker = make_kernel("divfree", eu=eu, ep=ep, et=et, nu=nu, gen=gen)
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
@pytest.mark.parametrize("gen", ["gauss", "matern"])
@pytest.mark.parametrize("d", [2, 3])
def test_coincident_point_limits(d, gen):
    eu, ep, et, nu = 1.3, 1.1, 0.9, 0.7
    I = np.eye(d)
    # phi_u(0), phi_u''(0), phi_u''''(0), phi_p''(0) from the Taylor expansions at r = 0:
    # Gaussian 1 - (ep r)^2 + (ep r)^4 / 2, Matern c (3 - (ep r)^2 / 2 + (ep r)^4 / 8 - (ep r)^5 / 15).
    if gen == "gauss":
        phi0, phi2, phi4, pp2 = 1.0, -2 * eu ** 2, 12 * eu ** 4, -2 * ep ** 2
    else:
        c = matern_constant(d)
        phi0, phi2, phi4, pp2 = 3 * c, -c * eu ** 2, 3 * c * eu ** 4, -c * ep ** 2
    x = np.full((1, d), 0.4)
    # stationary, eqs. (stokes_diagonal_origin_blocks), (stokes_divfree_origin_blocks)
    k = make_kernel("diagonal", d=d, eu=eu, ep=ep, et=None, nu=nu, gen=gen)
    assert np.allclose(k.block("L", x, "L", x), (nu ** 2 * d * (d + 2) / 3 * phi4 - pp2) * I)
    assert np.allclose(k.block("L", x, "V", x), -nu * d * phi2 * I)
    assert np.allclose(k.block("L", x, "D", x), 0)
    assert np.allclose(k.block("V", x, "V", x), phi0 * I)
    assert np.allclose(k.block("V", x, "D", x), 0)
    assert np.allclose(k.block("D", x, "D", x), -d * phi2)
    k = make_kernel("divfree", d=d, eu=eu, ep=ep, et=None, nu=nu, gen=gen)
    assert np.allclose(k.block("L", x, "L", x), (nu ** 2 * (d - 1) * (d + 2) / 3 * phi4 - pp2) * I)
    assert np.allclose(k.block("L", x, "V", x), -nu * (d - 1) * phi2 * I)
    assert np.allclose(k.block("V", x, "V", x), (d - 1) / d * phi0 * I)
    # space--time with x = x' but t != t'
    X, Y = np.hstack([[[0.7]], x]), np.hstack([[[0.25]], x])
    theta = 0.45
    psi = radial(gen, et, theta, d=1)[0]
    for kind in ("diagonal", "divfree"):
        k = make_kernel(kind, d=d, eu=eu, ep=ep, et=et, nu=nu, gen=gen)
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
    # the limits are those of nearby distinct points (continuity, also for the C^4 Matern)
    y = x + 1e-6 * np.linspace(1, 2, d)
    for kind in ("diagonal", "divfree"):
        k = make_kernel(kind, d=d, eu=eu, ep=ep, et=None, nu=nu, gen=gen)
        scale = np.abs(k.block("L", x, "L", x)).max()
        for A, C in (("L", "L"), ("L", "V"), ("V", "V"), ("D", "D"), ("L", "D"), ("D", "L")):
            K0, K1 = k.block(A, x, C, x), k.block(A, x, C, y)
            assert np.abs(K0 - K1).max() < 1e-4 * scale, (kind, A, C)


# ---------------------------------------------------------------------------
# Matern profiles of minimal order (Lemma div_free_matern, Example div_free_matern)
# ---------------------------------------------------------------------------
def test_matern_profiles_match_thesis():
    from scipy.integrate import quad
    r = np.array([0.2, 0.7, 1.5, 4.0])
    e = np.exp(-r)
    g = lower_gamma
    thesis_phi = {1: np.sqrt(np.pi / 2) * e / 8 * (r * r + 3 * r + 3),     # Example div_free_matern, tau = 3
                  2: e / 15 * (r * r + 3 * r + 3),                         # phi_{7/2}
                  3: np.sqrt(np.pi / 2) * e / 48 * (r * r + 3 * r + 3)}    # phi_4
    # Table div_free_radial_h (eq. div_free_matern_gamma with P_2 = r^2 + 3r + 3)
    thesis_h = {2: (3 * g(2, r) + 3 * g(3, r) + g(4, r)) / (15 * r ** 2),
                3: np.sqrt(np.pi / 2) * (3 * g(3, r) + 3 * g(4, r) + g(5, r)) / (48 * r ** 3)}
    for d in (1, 2, 3):
        prof = K.MaternProfile(d, 1.0)
        assert prof.tau == (d + 5) / 2
        assert np.allclose(prof.phi(r), thesis_phi[d], rtol=1e-14)
        if d in thesis_h:
            assert np.allclose(prof.h_radial(r), thesis_h[d], rtol=1e-12)
        assert np.isclose(prof.h_radial(0.0), prof.phi(0.0) / d)            # h(0) = phi(0)/d
        # h(r) = int_0^1 t^(d-1) phi(r t) dt (eq. div_free_radial_h), with a shape parameter
        prof = K.MaternProfile(d, 1.7)
        for rr in (1e-3, 0.3, 2.0, 9.0):
            hq = quad(lambda t: t ** (d - 1) * prof.phi(rr * t), 0, 1, epsabs=0, epsrel=1e-13)[0]
            assert np.isclose(prof.h_radial(rr), hq, rtol=1e-12), (d, rr)
        # s-derivatives: f^(k) by finite differences of f^(k-1), q^(k) likewise
        S, ds = np.array([0.05, 0.4, 2.0]), 1e-7
        for k in range(1, 5):
            for g in (prof.f, prof.h):
                fd = (g(S + ds, k - 1) - g(S - ds, k - 1)) / (2 * ds)
                assert np.allclose(fd, g(S, k), rtol=1e-6), (d, k, g)
    # origin values of the projected kernel: Phi_div(0) = I / 10 (d = 2), sqrt(pi/2) / 24 I (d = 3)
    for d, value in ((2, 0.1), (3, np.sqrt(np.pi / 2) / 24)):
        W0 = K.make_velocity_kernel("divfree", K.MaternProfile(d, 1.0)).tensors(np.zeros((1, 1, d)), ("W",))
        assert np.allclose(W0["W"][0, 0], value * np.eye(d), rtol=1e-14)


def test_matern_temporal_factor():
    """psi(theta) = phi_3(ep |theta|) and its derivatives (d = 1), exact at theta = 0."""
    et = 1.4
    ker = make_kernel("divfree", et=et, gen="matern")
    t = np.array([0.0, 0.3, 1.0])
    psi, dpsi, ddpsi = ker.temporal_factors(t, np.array([0.3]))
    theta = t - 0.3
    p0, p1, p2 = radial("matern", et, np.abs(theta), d=1)[:3]
    assert np.allclose(psi[:, 0], p0) and np.allclose(ddpsi[:, 0], p2)
    assert np.allclose(dpsi[:, 0], np.sign(theta) * p1)
    assert dpsi[1, 0] == 0 and np.isclose(ddpsi[1, 0], -matern_constant(1) * et ** 2)


def test_matern_smoothness_is_enforced():
    """The C^4 Matern generator supports every tensor of phi I_d and Phi_div at z = 0."""
    W = K.make_velocity_kernel("divfree", K.MaternProfile(2, 1.0))
    T = W.tensors(np.zeros((1, 1, 2)), tuple(W.ORDER))
    assert all(np.all(np.isfinite(v)) for v in T.values())
    assert K.MaternProfile(2, 1.0).smoothness == 4


# ---------------------------------------------------------------------------
# Symmetry, Fourier definition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gen", ["gauss", "matern"])
@pytest.mark.parametrize("kind", ["diagonal", "divfree"])
def test_block_transpose_symmetry(kind, gen):
    ker = make_kernel(kind, gen=gen)
    X = RNG.uniform(0, 1, (4, 3))
    Y = np.vstack([RNG.uniform(0, 1, (3, 3)), X[:1]])           # includes a coincident point
    for A in TYPES:
        for C in TYPES:
            assert np.allclose(ker.block(A, X, C, Y), ker.block(C, Y, A, X).T, atol=1e-13), (A, C)
    mask = np.ones((len(X), 4), bool)
    mask[::2, 3] = False
    assert np.allclose(ker.block("G", X, "L", Y, row_mask=mask), ker.block("L", Y, "G", X, col_mask=mask).T)


@pytest.mark.parametrize("gen", ["gauss", "matern"])
def test_divfree_kernel_is_the_fourier_projection(gen):
    """Phi_div = F^{-1}[hat(varphi) P(omega)] (eq. Phi_div): projected, not differential.

    The differential kernel (-Delta I + grad grad^T) varphi has Fourier weight
    ||omega||^2 hat(varphi) P and, e.g., value -(d-1) phi''(0) I at the origin,
    whereas the projected kernel has (d-1)/d phi(0) I.
    Fourier transforms (d = 2, scaled by eps): Gaussian 2^(-d/2) exp(-||omega||^2 / 4)
    (Example "Gaussian"), Matern (1 + ||omega||^2)^(-tau), tau = 7/2 (eq. div_free_matern_function).
    """
    eps = 1.2
    vk = K.make_velocity_kernel("divfree", K.make_profile(GENERATORS[gen], 2, eps))
    L, N = 24.0, 600
    w = (np.arange(N) + 0.5) * (2 * L / N) - L                   # midpoint rule, avoids omega = 0
    dw = w[1] - w[0]
    W1, W2 = np.meshgrid(w, w, indexing="ij")
    n2 = W1 ** 2 + W2 ** 2
    if gen == "gauss":
        hat = np.exp(-n2 / (4 * eps ** 2)) / (2 * eps ** 2)
    else:
        hat = (1 + n2 / eps ** 2) ** (-3.5) / eps ** 2
    P = [[1 - W1 * W1 / n2, -W1 * W2 / n2], [-W2 * W1 / n2, 1 - W2 * W2 / n2]]
    phi0 = vk.profile.phi(0.0)
    for z in ([0.0, 0.0], [0.3, -0.7], [1.1, 0.4]):
        ph = np.cos(W1 * z[0] + W2 * z[1])
        F = np.array([[(hat * P[a][b] * ph).sum() * dw * dw / (2 * np.pi) for b in range(2)] for a in range(2)])
        T = vk.tensors(np.array([[z]], float), ("W",))["W"][0, 0]
        assert np.allclose(F, T, atol=2e-3 * phi0), z
    W0 = vk.tensors(np.zeros((1, 1, 2)), ("W", "lapW"))
    assert np.allclose(W0["W"][0, 0], 0.5 * phi0 * np.eye(2))                # (d-1)/d phi(0)
    # -Delta Phi_div(0) = Phi_diff(0) = -(d-1) phi''(0) I  (eq. div_free_projected_laplacian)
    phi2 = -2 * eps ** 2 if gen == "gauss" else -eps ** 2 / 15
    assert np.allclose(-W0["lapW"][0, 0], -(2 - 1) * phi2 * np.eye(2))
