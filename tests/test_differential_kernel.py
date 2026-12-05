"""Tests for src/differential_kernel.py (Wendland's differential kernel, Wendland generators,
evaluation functionals A = Delta u and Q = grad p).

* independent symbolic differentiation (sympy) of all functional pairs, Gaussian and
  Wendland generators, stationary and space--time;
* Wendland profiles: coefficients of Wendland (2009), s-derivatives, radial average h;
* Phi_diff[varphi] = -Delta Phi_div[varphi], divergence-freeness, compact support vs. the
  algebraic tail of Phi_div, exact coincident-point limits;
* the decomposition L = -nu A + Q for all three velocity kernels.
"""

import numpy as np
import pytest

import kernels as K
import differential_kernel as DK
from symbolic_reference_diff import reference

TYPES = "LVDGPAQ"
RNG = np.random.default_rng(11)


def gauss_kernel(kind, d=2, eu=1.3, ep=1.1, et=None, nu=0.7):
    tk = K.Gaussian(dim=1, ep=et) if et is not None else None
    vk = DK.VELOCITY_KERNELS[kind](K.GaussianProfile(d, eu))
    return DK.ExtendedVelocityPressureKernel(vk, K.RadialScalarKernel(K.GaussianProfile(d, ep)), tk, nu=nu)


def wendland_kernel(kind, k, d=2, eu=0.6, ep=0.55, nu=0.7):
    vk = DK.VELOCITY_KERNELS[kind](DK.WendlandProfile(d, eu, k=k))
    return DK.ExtendedVelocityPressureKernel(vk, K.RadialScalarKernel(DK.WendlandProfile(d, ep, k=k)), nu=nu)


# ---------------------------------------------------------------------------
# Symbolic differentiation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["diagonal", "divfree_diff"])
@pytest.mark.parametrize("time_dependent", [False, True])
def test_gaussian_blocks_match_symbolic_differentiation(kind, time_dependent):
    et = 0.9 if time_dependent else None
    ker = gauss_kernel(kind, et=et)
    ref = reference(2, kind, 1.3, 1.1, et, 0.7)
    cols = 3 if time_dependent else 2
    X, Y = RNG.uniform(0, 1, (2, cols)), RNG.uniform(0, 1, (3, cols))
    for A in TYPES:
        for C in TYPES:
            R, B = ref(A, X, C, Y), ker.block(A, X, C, Y)
            assert B.shape == R.shape
            assert np.abs(R - B).max() <= 1e-10 * max(1.0, np.abs(R).max()), (A, C)


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize("kind", ["diagonal", "divfree_diff"])
def test_wendland_blocks_match_symbolic_differentiation(kind, k):
    """Stationary blocks, Wendland generators, distinct points inside the support."""
    ker = wendland_kernel(kind, k)
    ref = reference(2, kind, 0.6, 0.55, None, 0.7, generator=("wendland", k))
    X, Y = RNG.uniform(0, 1, (2, 2)), RNG.uniform(0, 1, (2, 2))
    for A in "LVDAQP":
        for C in "LVDAQP":
            R, B = ref(A, X, C, Y), ker.block(A, X, C, Y)
            assert np.abs(R - B).max() <= 1e-9 * max(1.0, np.abs(R).max()), (A, C)


@pytest.mark.parametrize("kind", ["diagonal", "divfree", "divfree_diff"])
def test_momentum_is_minus_nu_laplacian_plus_pressure_gradient(kind):
    """L = -nu A + Q in rows and columns; two viscosities determine A and Q uniquely,
    which checks the new functionals also for the projected kernel."""
    X, Y = RNG.uniform(0, 1, (3, 2)), RNG.uniform(0, 1, (2, 2))
    for nu in (0.7, 1.9):
        ker = gauss_kernel(kind, nu=nu)
        for C in "VDGPAQ":
            assert np.allclose(ker.block("L", X, C, Y),
                               -nu * ker.block("A", X, C, Y) + ker.block("Q", X, C, Y), atol=1e-12), C
            assert np.allclose(ker.block(C, Y, "L", X),
                               -nu * ker.block(C, Y, "A", X) + ker.block(C, Y, "Q", X), atol=1e-12), C
        LL = ker.block("L", X, "L", Y)
        parts = (nu ** 2 * ker.block("A", X, "A", Y) - nu * ker.block("A", X, "Q", Y)
                 - nu * ker.block("Q", X, "A", Y) + ker.block("Q", X, "Q", Y))
        assert np.allclose(LL, parts, atol=1e-11)


@pytest.mark.parametrize("kind", ["divfree", "divfree_diff"])
def test_block_transpose_symmetry(kind):
    ker = gauss_kernel(kind, et=0.9)
    X = RNG.uniform(0, 1, (4, 3))
    Y = np.vstack([RNG.uniform(0, 1, (3, 3)), X[:1]])               # includes a coincident point
    for A in TYPES:
        for C in TYPES:
            assert np.allclose(ker.block(A, X, C, Y), ker.block(C, Y, A, X).T, atol=1e-12), (A, C)


# ---------------------------------------------------------------------------
# Wendland generators
# ---------------------------------------------------------------------------
def test_wendland_profile():
    import sympy as sp
    from scipy.integrate import quad
    r = sp.symbols("r")
    paper = sp.Poly(sp.expand((1 - r) ** 10 * (429 * r ** 4 + 450 * r ** 3 + 210 * r ** 2 + 50 * r + 5) / 5), r)
    prof = DK.make_generator("Wendland_C8", 2, 1.0)
    assert prof.l == 6 and np.allclose(prof.coeffs, [float(c) for c in reversed(paper.all_coeffs())])
    for d, k in ((2, 3), (2, 4), (3, 3)):
        prof = DK.WendlandProfile(d, 0.7, k=k)
        s = sp.symbols("s", positive=True)
        fs = sum(sp.nsimplify(c) * (sp.Rational(7, 10) * sp.sqrt(s)) ** j for j, c in enumerate(prof.coeffs))
        S = np.array([0.01, 0.3, 1.2, 1.9])
        for m in range(7):
            ex = np.array([float(sp.diff(fs, s, m).subs(s, sp.nsimplify(v)).evalf(30)) for v in S])
            # absolute tolerance relative to the scale: cancellation near the support edge
            assert np.allclose(prof.f(S, m), ex, rtol=1e-9, atol=1e-12 * np.abs(ex).max()), (d, k, m)
        assert np.all(prof.f(np.array([1.001 / 0.49, 5.0]), 2) == 0)       # support radius 1/ep
        for rr in (0.0, 0.3, 1.0, 1 / 0.7, 3.0):                            # h(r) = int_0^1 t^(d-1) phi(r t) dt
            hq = quad(lambda t: t ** (d - 1) * prof.phi(np.array(rr * t)), 0, 1, limit=200)[0]
            assert np.isclose(prof.h_radial(rr), hq, rtol=1e-10), (d, k, rr)
        S, e = np.array([0.4, 1.0, 3.0, 8.0]), 1e-6
        for m in range(3):
            assert np.allclose((prof.h(S + e, m) - prof.h(S - e, m)) / (2 * e), prof.h(S, m + 1), rtol=1e-6)
        assert np.allclose(prof.h(np.zeros(1), 2), prof.f(np.zeros(1), 2) / (d + 4))


# ---------------------------------------------------------------------------
# Structure of the differential kernel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d", [2, 3])
def test_differential_kernel_is_minus_laplacian_of_projected(d):
    """Phi_diff[varphi] = -Delta Phi_div[varphi] (eq. div_free_projected_laplacian)."""
    for prof in (K.GaussianProfile(d, 1.3), DK.WendlandProfile(d, 0.6, k=3), DK.WendlandProfile(d, 0.6, k=4)):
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


def test_tensor_finite_differences_d3():
    for prof in (K.GaussianProfile(3, 1.4), DK.WendlandProfile(3, 0.5, k=4)):
        W = DK.DifferentialDivergenceFreeVelocityKernel(prof)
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
    # Gaussian: the symbolic expressions have no removable singularity, evaluate at x = x'
    ker = gauss_kernel("divfree_diff", eu=eu, ep=ep, nu=nu)
    ref = reference(2, "divfree_diff", eu, ep, None, nu)
    for A in "LVAQG":
        for C in "LVAQG":
            assert np.allclose(ker.block(A, x, C, x), ref(A, x, C, x), rtol=1e-12, atol=1e-10), (A, C)
    assert np.allclose(ker.block("V", x, "V", x), (d - 1) * 2 * eu ** 2 * np.eye(d))   # -(d-1) phi''(0) I
    # Wendland: f^(5), f^(6) are singular at s = 0; the limits are still exact (continuity)
    for k in (3, 4):
        ker = wendland_kernel("divfree_diff", k)
        y = x + np.array([[3e-7, -2e-7]])
        for A, C in (("L", "L"), ("L", "V"), ("V", "V"), ("A", "A"), ("G", "G"), ("Q", "Q")):
            K0, K1 = ker.block(A, x, C, x), ker.block(A, x, C, y)
            assert np.all(np.isfinite(K0))
            assert np.abs(K0 - K1).max() < 1e-4 * np.abs(K0).max(), (k, A, C)


def test_support_of_the_two_divergence_free_kernels():
    """Phi_diff of a compactly supported varphi is compactly supported; Phi_div has the
    tail c_u/r^d (d zz^T/r^2 - I) (thesis, Remark "Compactly supported generators")."""
    from scipy.integrate import quad
    prof = DK.WendlandProfile(2, 1.0, k=3)
    Z = np.array([[[1.2, 0.5], [0.0, 2.0]]])
    assert np.all(DK.DifferentialDivergenceFreeVelocityKernel(prof).tensors(Z, ("W",))["W"] == 0)
    W = K.DivergenceFreeVelocityKernel(prof).tensors(Z, ("W",))["W"][0]
    c_u = quad(lambda t: t * prof.phi(np.array(t)), 0, 1)[0]
    for z, Wz in zip(Z[0], W):
        r = np.linalg.norm(z)
        assert np.allclose(Wz, c_u / r ** 2 * (2 * np.outer(z, z) / r ** 2 - np.eye(2)), atol=1e-14)


def test_stokes_collocation_reproduces_wendland_table():
    """Wendland (2009), Section 5, h = 1/8: our errors are within a factor 2 of Table 5.1."""
    from stokes import StokesCollocation
    import grids
    ker = DK.build_kernel("divfree_diff", 2, 0.1, 1.0, generator="Wendland_C8")
    u = lambda X: np.column_stack([20 * X[:, 0] * X[:, 1] ** 3, 5 * X[:, 0] ** 4 - 5 * X[:, 1] ** 4])
    f = lambda X: np.zeros((len(X), 2))
    m = StokesCollocation(ker, f, u, grids.box_interior_grid([0, 0], [1, 1], 9),
                          grids.box_boundary_grid([0, 0], [1, 1], 9)).fit()
    P = grids.box_closure_grid([0, 0], [1, 1], 41)
    e_u = np.abs(m.velocity(P) - u(P)).max()
    gp = np.column_stack([120 * P[:, 0] * P[:, 1], 60 * P[:, 0] ** 2 - 60 * P[:, 1] ** 2])
    e_gp = np.abs(m.apply("Q", P).reshape(-1, 2) - gp).max()
    assert 6.8463e-3 / 2 < e_u < 6.8463e-3 and 4.7894 / 2 < e_gp < 4.7894
    assert np.abs(m.divergence(P)).max() < 1e-8


# ---------------------------------------------------------------------------
# Example smoke test (reduced configuration)
# ---------------------------------------------------------------------------
def test_stokes_kernel_comparison_example(monkeypatch, tmp_path):
    import flow_plots
    import stokes_kernel_comparison as ex
    monkeypatch.setattr(flow_plots, "FIG_DIR", str(tmp_path))
    monkeypatch.setattr(ex, "studies", {
        "wendland_2009": dict(title="Wendland", generator="Wendland_C8", ep=0.1, levels=[4, 8]),
        "gaussian": dict(title="Gauss", generator="Gaussian", ep=3.0, levels=[4, 6]),
    })
    monkeypatch.setattr(ex, "N_eval", 15)
    monkeypatch.setattr(ex, "N_map", 15)
    monkeypatch.setattr(ex, "map_study", "wendland_2009")
    monkeypatch.setattr(ex, "map_level", 4)
    monkeypatch.setattr(ex, "n_workers", 1)
    results = ex.run()
    assert set(results["wendland_2009"]) == {"divfree_diff", "divfree", "divfree_matched", "diagonal"}
    assert set(results["gaussian"]) == {"divfree_diff", "divfree", "diagonal"}
    for name, runs in results.items():
        for variant, rows in runs.items():
            assert all(r["status"] == "ok" for r in rows), (name, variant)
            if variant != "diagonal":
                assert max(r["div_max"] for r in rows) < 1e-7
    rows = results["wendland_2009"]["divfree_diff"]
    assert rows[1]["u_inf"] < 6.8463e-3                  # at least as accurate as Wendland's Table 5.1
    for name in ("stokes_kernel_comparison_convergence.png", "stokes_kernel_comparison_kernels.png",
                 "stokes_kernel_comparison_error_maps.png", "stokes_kernel_comparison.md"):
        assert (tmp_path / name).stat().st_size > 0
