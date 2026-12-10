"""Tests for src/differential_kernel.py (Wendland's differential kernel built from the thesis
generators, evaluation functionals A = Delta u and Q = grad p).

* independent symbolic differentiation (sympy) of all functional pairs, Gaussian, Matern of
  minimal order (d+5)/2 and Matern of order (d+7)/2 ('matern_diff', the generator of Phi_diff
  in the Matern comparison), stationary and space--time;
* the (d+7)/2 Matern profile against the Bessel-function definition;
* Phi_diff[varphi] = -Delta Phi_div[varphi], divergence-freeness, exact coincident-point
  limits (all blocks for the C^6 Matern generator), and the refusal of the blocks that are
  unbounded for the C^4 Matern generator;
* the algebraic tail of Phi_div vs. the fast decay of Phi_diff;
* the decomposition L = -nu A + Q for all three velocity kernels.
"""

import numpy as np
import pytest

import kernels as K
import differential_kernel as DK
from symbolic_reference_diff import reference

TYPES = "LVDGPAQ"
RNG = np.random.default_rng(11)
GENERATORS = {"gauss": "Gaussian", "matern": "Matern", "matern_diff": "Matern"}


def profile(gen, d, ep):
    """Velocity generator: 'matern_diff' is the Matern function of order (d+7)/2."""
    if gen == "matern_diff":
        return DK.DifferentialMaternProfile(d, ep)
    return K.make_profile(GENERATORS[gen], d, ep)


def make_kernel(kind, gen="gauss", d=2, eu=1.3, ep=1.1, et=None, nu=0.7):
    """Pressure and temporal factor: Gaussian or Matern (d+5)/2 (also for 'matern_diff')."""
    name = GENERATORS[gen]
    tk = K.make_profile(name, 1, et) if et is not None else None
    vk = DK.VELOCITY_KERNELS[kind](profile(gen, d, eu))
    return DK.ExtendedVelocityPressureKernel(vk, K.RadialScalarKernel(K.make_profile(name, d, ep)), tk, nu=nu)


# ---------------------------------------------------------------------------
# The Matern generator of order (d+7)/2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d", [1, 2, 3])
def test_differential_matern_profile_is_the_bessel_matern_function(d):
    """phi = c_tau r^(tau - d/2) K_(tau - d/2)(r) with tau = (d+7)/2 (eq. div_free_matern_function),
    e.g. exp(-r) (r^3 + 6r^2 + 15r + 15) / 105 for d = 2; f^(k) by finite differences."""
    from scipy.special import kv, gamma
    prof = DK.DifferentialMaternProfile(d, 1.0)
    tau = (d + 7) / 2
    assert prof.tau == tau and prof.smoothness == 6
    r = np.array([0.03, 0.4, 1.7, 5.0, 11.0])
    ref = 2 ** (1 - tau) / gamma(tau) * r ** 3.5 * kv(3.5, r)
    assert np.allclose(prof.phi(r), ref, rtol=1e-13, atol=0)
    if d == 2:
        assert np.allclose(prof.phi(r), np.exp(-r) * (r ** 3 + 6 * r ** 2 + 15 * r + 15) / 105, rtol=1e-13)
        assert np.isclose(prof.phi(np.array(0.0)), 1 / 7)
    prof = DK.DifferentialMaternProfile(d, 1.4)
    s, h = np.array([0.3, 1.1, 4.0]), 1e-6
    for k in range(6):
        fd = (prof.f(s + h, k) - prof.f(s - h, k)) / (2 * h)
        assert np.allclose(fd, prof.f(s, k + 1), rtol=1e-7, atol=0), k


def test_differential_matern_profile_is_C6_not_C8():
    """D^k phi = 2^k f^(k) is a polynomial times exp(-r) for k <= 3 and singular for k = 4."""
    assert all(j >= 0 for k in range(4) for j, _ in K._matern_derivative_coefficients(k, 3))
    assert min(j for j, _ in K._matern_derivative_coefficients(4, 3)) < 0
    assert K._matern_derivative_coefficients(0, 3) == [(0, 15.0), (1, 15.0), (2, 6.0), (3, 1.0)]     # P_3
    assert K._matern_derivative_coefficients(0) == [(0, 3.0), (1, 3.0), (2, 1.0)]                    # P_2


# ---------------------------------------------------------------------------
# Symbolic differentiation (distinct points)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind, gen", [("diagonal", "gauss"), ("diagonal", "matern"),
                                       ("divfree_diff", "gauss"), ("divfree_diff", "matern"),
                                       ("divfree_diff", "matern_diff")])
@pytest.mark.parametrize("time_dependent", [False, True])
def test_blocks_match_symbolic_differentiation(kind, time_dependent, gen):
    et = 0.9 if time_dependent else None
    ker = make_kernel(kind, gen, et=et)
    ref = reference(2, kind, 1.3, 1.1, et, 0.7, gen=gen)
    cols = 3 if time_dependent else 2
    X, Y = RNG.uniform(0, 1, (2, cols)), RNG.uniform(0, 1, (3, cols))
    for A in TYPES:
        for C in TYPES:
            R, B = ref(A, X, C, Y), ker.block(A, X, C, Y)
            assert B.shape == R.shape
            assert np.abs(R - B).max() <= 1e-10 * max(1.0, np.abs(R).max()), (A, C)


@pytest.mark.parametrize("gen", ["gauss", "matern"])
@pytest.mark.parametrize("kind", ["diagonal", "divfree", "divfree_diff"])
def test_momentum_is_minus_nu_laplacian_plus_pressure_gradient(kind, gen):
    """L = -nu A + Q in rows and columns; two viscosities determine A and Q uniquely,
    which checks the new functionals also for the projected kernel."""
    X, Y = RNG.uniform(0, 1, (3, 2)), RNG.uniform(0, 1, (2, 2))
    for nu in (0.7, 1.9):
        ker = make_kernel(kind, gen, nu=nu)
        for C in "VDGPAQ":
            assert np.allclose(ker.block("L", X, C, Y),
                               -nu * ker.block("A", X, C, Y) + ker.block("Q", X, C, Y), atol=1e-12), C
            assert np.allclose(ker.block(C, Y, "L", X),
                               -nu * ker.block(C, Y, "A", X) + ker.block(C, Y, "Q", X), atol=1e-12), C
        LL = ker.block("L", X, "L", Y)
        parts = (nu ** 2 * ker.block("A", X, "A", Y) - nu * ker.block("A", X, "Q", Y)
                 - nu * ker.block("Q", X, "A", Y) + ker.block("Q", X, "Q", Y))
        assert np.allclose(LL, parts, atol=1e-11)


@pytest.mark.parametrize("kind, gen", [("divfree", "gauss"), ("divfree_diff", "gauss"), ("divfree", "matern"),
                                       ("divfree_diff", "matern_diff")])
def test_block_transpose_symmetry(kind, gen):
    ker = make_kernel(kind, gen, et=0.9)
    X = RNG.uniform(0, 1, (4, 3))
    Y = np.vstack([RNG.uniform(0, 1, (3, 3)), X[:1]])               # includes a coincident point
    for A in TYPES:
        for C in TYPES:
            assert np.allclose(ker.block(A, X, C, Y), ker.block(C, Y, A, X).T, atol=1e-12), (A, C)


# ---------------------------------------------------------------------------
# Structure of the differential kernel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gen", ["gauss", "matern", "matern_diff"])
@pytest.mark.parametrize("d", [2, 3])
def test_differential_kernel_is_minus_laplacian_of_projected(d, gen):
    """Phi_diff[varphi] = -Delta Phi_div[varphi] (eq. div_free_projected_laplacian)."""
    prof = profile(gen, d, 1.3)
    div = K.DivergenceFreeVelocityKernel(prof).tensors
    diff = DK.DifferentialDivergenceFreeVelocityKernel(prof).tensors
    Z = RNG.normal(size=(4, 3, d)) * 0.6
    Z[0, 0] = 0.0
    A = div(Z, ("lapW", "dlapW", "lap2W"))
    B = diff(Z, ("W", "dW", "d2W", "lapW"))
    scale = np.abs(A["lap2W"]).max()
    assert np.abs(B["W"] + A["lapW"]).max() < 1e-13 * scale
    assert np.abs(B["dW"] + A["dlapW"]).max() < 1e-13 * scale
    assert np.abs(B["lapW"] + A["lap2W"]).max() < 1e-13 * scale
    assert np.abs(np.einsum("...ili->...l", B["dW"])).max() < 1e-13 * scale      # divergence-free
    assert np.abs(np.einsum("...ilkk->...il", B["d2W"]) - B["lapW"]).max() < 1e-13 * scale


@pytest.mark.parametrize("gen", ["gauss", "matern", "matern_diff"])
def test_tensor_finite_differences_d3(gen):
    W = DK.DifferentialDivergenceFreeVelocityKernel(profile(gen, 3, 1.4))
    Z = RNG.normal(size=(4, 3, 3)) * 0.5
    T = W.tensors(Z, ("W", "dW", "d2W", "lapW", "dlapW", "lap2W"))
    h = 1e-5
    for m in range(3):
        E = np.zeros(3)
        E[m] = h
        P, M = W.tensors(Z + E, ("W", "dW", "lapW")), W.tensors(Z - E, ("W", "dW", "lapW"))
        sc = lambda key: max(1.0, np.abs(T[key]).max())
        assert np.allclose((P["W"] - M["W"]) / (2 * h), T["dW"][..., m], atol=1e-7 * sc("dW"))
        assert np.allclose((P["dW"] - M["dW"]) / (2 * h), T["d2W"][..., m], atol=1e-7 * sc("d2W"))
        assert np.allclose((P["lapW"] - M["lapW"]) / (2 * h), T["dlapW"][..., m], atol=1e-7 * sc("dlapW"))


def test_differential_kernel_coincident_points():
    d, eu, ep, nu = 2, 1.3, 1.1, 0.7
    x = np.array([[0.4, 0.3]])
    # Gaussian: the symbolic expressions (in s = |z|^2) have no removable singularity, evaluate at x = x'
    ker = make_kernel("divfree_diff", "gauss", eu=eu, ep=ep, nu=nu)
    ref = reference(2, "divfree_diff", eu, ep, None, nu)
    for A in "LVAQG":
        for C in "LVAQG":
            assert np.allclose(ker.block(A, x, C, x), ref(A, x, C, x), rtol=1e-12, atol=1e-10), (A, C)
    y = x + np.array([[2e-7, -1e-7]])
    assert np.allclose(ker.block("V", x, "V", x), (d - 1) * 2 * eu ** 2 * np.eye(d))   # -(d-1) phi''(0) I
    # Matern (C^4): blocks with at most four derivatives of varphi are exact limits ...
    ker = make_kernel("divfree_diff", "matern", eu=eu, ep=ep, nu=nu)
    scale = np.abs(ker.block("L", x, "V", x)).max()
    for A, C in (("V", "V"), ("V", "G"), ("G", "G"), ("L", "V"), ("A", "V"), ("V", "A"), ("Q", "Q"), ("D", "V")):
        K0, K1 = ker.block(A, x, C, x), ker.block(A, x, C, y)
        assert np.all(np.isfinite(K0))
        assert np.abs(K0 - K1).max() < 1e-4 * scale, (A, C)
    assert np.allclose(ker.block("V", x, "V", x), (d - 1) * eu ** 2 / 15 * np.eye(d))  # phi''(0) = -ep^2/15
    # ... those with five or six (L x G, L x L, A x A) are unbounded at x = x' and refused
    for A, C in (("L", "L"), ("A", "A"), ("L", "G"), ("G", "L"), ("L", "A")):
        with pytest.raises(ValueError, match="only C\\^4"):
            ker.block(A, x, C, x)
        assert np.all(np.isfinite(ker.block(A, x, C, y)))                     # fine for x != x'
    # Matern (d+7)/2 (C^6): all blocks, including L x L with Delta^3 varphi, are exact limits
    ker = make_kernel("divfree_diff", "matern_diff", eu=eu, ep=ep, nu=nu)
    scale = np.abs(ker.block("L", x, "L", x)).max()
    for A in "LVAQGD":
        for C in "LVAQGD":
            K0, K1 = ker.block(A, x, C, x), ker.block(A, x, C, y)
            assert np.all(np.isfinite(K0))
            assert np.abs(K0 - K1).max() < 1e-4 * scale, (A, C)
    assert np.allclose(ker.block("V", x, "V", x), (d - 1) * eu ** 2 / 35 * np.eye(d))  # phi''(0) = -ep^2/35


@pytest.mark.parametrize("gen", ["gauss", "matern"])
def test_tails_of_the_two_divergence_free_kernels(gen):
    """Phi_div[varphi] has the algebraic tail c_u / r^d (d zz^T / r^2 - I) with
    c_u = int_0^infty t^(d-1) phi(t) dt (h(r) -> c_u / r^d, thesis Remark "Loss of compact
    support"); Phi_diff[varphi] consists of derivatives of varphi and decays like varphi."""
    from scipy.integrate import quad
    prof = K.make_profile(GENERATORS[gen], 2, 1.0)
    c_u = quad(lambda t: t * prof.phi(np.array(t)), 0, np.inf)[0]
    Z = np.array([[[60.0, 24.0], [0.0, 80.0]]])
    W_div = K.DivergenceFreeVelocityKernel(prof).tensors(Z, ("W",))["W"][0]
    W_diff = DK.DifferentialDivergenceFreeVelocityKernel(prof).tensors(Z, ("W",))["W"][0]
    for z, Wz, Wd in zip(Z[0], W_div, W_diff):
        r = np.linalg.norm(z)
        assert np.allclose(Wz, c_u / r ** 2 * (2 * np.outer(z, z) / r ** 2 - np.eye(2)), rtol=1e-10, atol=0)
        assert np.abs(Wd).max() < 1e-9 * np.abs(Wz).max()


@pytest.mark.parametrize("kind", ["diagonal", "divfree", "divfree_diff"])
def test_build_kernel_generators(kind):
    """Matern: varphi_u of order 7/2, except 9/2 for Phi_diff; varphi_p and psi always 7/2.
    Gaussian: Gaussians everywhere."""
    ker = DK.build_kernel(kind, 2, 2.0, 1.0, generator="Matern", ep_pressure=0.5, ep_time=1.5)
    vel = ker.velocity.profile
    if kind == "divfree_diff":
        assert isinstance(vel, DK.DifferentialMaternProfile) and vel.tau == 4.5
    else:
        assert type(vel) is K.MaternProfile and vel.tau == 3.5
    assert vel.ep == 2.0
    assert type(ker.pressure.profile) is K.MaternProfile and ker.pressure.profile.tau == 3.5
    assert ker.pressure.profile.ep == 0.5
    assert type(ker.time_kernel) is K.MaternProfile and ker.time_kernel.dim == 1
    ker = DK.build_kernel(kind, 2, 2.0, 1.0, generator="Gaussian", ep_time=1.5)
    assert all(type(p) is K.GaussianProfile for p in (ker.velocity.profile, ker.pressure.profile, ker.time_kernel))
    with pytest.raises(ValueError):
        DK.build_kernel(kind, 2, 2.0, 1.0, generator="Wendland_C8")


def test_stokes_collocation_with_differential_matern_kernel():
    """Phi_diff[Matern 9/2] can be collocated (the C^4 Matern 7/2 could not) and is divergence-free."""
    from stokes import StokesCollocation
    import grids
    ker = DK.build_kernel("divfree_diff", 2, 3.0, 1.0, generator="Matern")
    u = lambda X: np.column_stack([20 * X[:, 0] * X[:, 1] ** 3, 5 * X[:, 0] ** 4 - 5 * X[:, 1] ** 4])
    f = lambda X: np.zeros((len(X), 2))
    model = StokesCollocation(ker, f, u, grids.box_interior_grid([0, 0], [1, 1], 7),
                              grids.box_boundary_grid([0, 0], [1, 1], 7)).fit()
    P = RNG.uniform(0, 1, (50, 2))
    assert np.abs(model.divergence(P)).max() < 1e-8
    assert np.abs(model.velocity(P) - u(P)).max() < 0.5


# ---------------------------------------------------------------------------
# Example smoke test (reduced configuration)
# ---------------------------------------------------------------------------
def test_stokes_kernel_comparison_example(monkeypatch, tmp_path):
    import flow_plots
    import stokes_kernel_comparison as ex
    monkeypatch.setattr(flow_plots, "FIG_DIR", str(tmp_path))
    monkeypatch.setattr(ex, "studies", {
        "gaussian": dict(title="Gauss", generator="Gaussian", ep=3.0, levels=[4, 6]),
        "matern": dict(title="Matern", generator="Matern", ep=3.0, levels=[4, 6]),
    })
    monkeypatch.setattr(ex, "N_eval", 15)
    monkeypatch.setattr(ex, "N_map", 15)
    monkeypatch.setattr(ex, "map_study", "matern")
    monkeypatch.setattr(ex, "map_level", 4)
    monkeypatch.setattr(ex, "n_workers", 1)
    results = ex.run()
    assert set(results["gaussian"]) == {"divfree_diff", "divfree", "diagonal"}
    assert set(results["matern"]) == {"divfree_diff", "divfree", "diagonal"}
    for name, runs in results.items():
        for variant, rows in runs.items():
            assert all(r["status"] == "ok" for r in rows), (name, variant)
            if variant != "diagonal":
                assert max(r["div_max"] for r in rows) < 1e-7
    for name in ("stokes_kernel_comparison_convergence.png", "stokes_kernel_comparison_kernels.png",
                 "stokes_kernel_comparison_error_maps.png", "stokes_kernel_comparison.md"):
        assert (tmp_path / name).stat().st_size > 0
