"""Tests for the Stokes collocation and the Navier--Stokes / Burgers recovery
(Gaussian generator, and the Matern generator of minimal order where marked)."""

import numpy as np
import pytest

import grids
import kernels as K
from navier_stokes import NavierStokesRecovery
from optimal_recovery import SPDSolver, assemble_gram, gauss_newton_step
from stokes import StokesCollocation

NU = 0.1


def tg_velocity(X, nu=NU):
    t, x, y = X[:, 0], X[:, 1], X[:, 2]
    E = np.exp(-2 * nu * np.pi ** 2 * t)
    return np.column_stack([E * np.sin(np.pi * x) * np.cos(np.pi * y), -E * np.cos(np.pi * x) * np.sin(np.pi * y)])


def zeros2(X):
    return np.zeros((len(X), 2))


def ns_kernel(kind, ex=3.0, et=2.0, nu=NU, d=2, pressure=True, gen="Gaussian"):
    vk = K.make_velocity_kernel(kind, K.make_profile(gen, d, ex))
    pk = K.RadialScalarKernel(K.make_profile(gen, d, ex)) if pressure else None
    return K.VelocityPressureKernel(vk, pk, K.make_profile(gen, 1, et), nu=nu)


def small_ns(kind, div="all", nx=5, nt=3, gen="Gaussian"):
    XL, XB, X0 = grids.space_time_cylinder([0, 0], [1, 1], nx, nt, 1.0)
    XD = None
    if kind == "diagonal":
        XD = XL if div == "all" else XL[::2]          # 'partial': omission only at every other point
    ker = ns_kernel(kind, gen=gen) if gen == "Gaussian" else ns_kernel(kind, ex=2.0, et=4.0, gen=gen)
    m = NavierStokesRecovery(ker, zeros2, tg_velocity, tg_velocity, XL, XB, X0, divergence_points=XD)
    return m.assemble()


def small_burgers(nx=9, nt=4, gen="Gaussian"):
    XL, XB, X0 = grids.space_time_cylinder([-1], [1], nx, nt, 1.0)
    z1 = lambda X: np.zeros((len(X), 1))
    u0 = lambda X: -np.sin(np.pi * X[:, 1:2])
    ex, et = (4.0, 3.0) if gen == "Gaussian" else (3.0, 6.0)
    ker = ns_kernel("diagonal", ex=ex, et=et, d=1, pressure=False, gen=gen)
    return NavierStokesRecovery(ker, z1, z1, u0, XL, XB, X0).assemble()


CASES = {
    "divfree": lambda: small_ns("divfree"),
    "diagonal_all": lambda: small_ns("diagonal", "all"),
    "diagonal_partial": lambda: small_ns("diagonal", "partial"),
    "burgers": small_burgers,
    "divfree_matern": lambda: small_ns("divfree", gen="Matern"),
    "diagonal_partial_matern": lambda: small_ns("diagonal", "partial", gen="Matern"),
    "burgers_matern": lambda: small_burgers(gen="Matern"),
}


# ---------------------------------------------------------------------------
# Grids and functional families
# ---------------------------------------------------------------------------
def test_space_time_sets_are_disjoint():
    XL, XB, X0 = grids.space_time_cylinder([0, 0], [1, 1], 6, 4, 1.0)
    keys = [set(map(tuple, np.round(X, 12))) for X in (XL, XB, X0)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
    assert len(XL) == 4 * 16 and len(XB) == 4 * 20 and len(X0) == 36
    assert XL[:, 0].min() > 0 and XB[:, 0].min() > 0 and np.all(X0[:, 0] == 0)
    with pytest.raises(ValueError):
        NavierStokesRecovery(ns_kernel("divfree"), zeros2, zeros2, zeros2, XL, XB, np.vstack([X0, XB[:1]]))
    with pytest.raises(ValueError):    # N_D = 0 for the divergence-free kernel
        NavierStokesRecovery(ns_kernel("divfree"), zeros2, zeros2, zeros2, XL, XB, X0, divergence_points=XL)


@pytest.mark.parametrize("case", list(CASES))
def test_dimensions_after_gradient_removal(case):
    m = CASES[case]()
    case = case.removesuffix("_matern")              # the generator does not change the structure
    d, NL = m.d, m.NL
    nB, nB0 = len(m.g["B"].points), len(m.g["B0"].points)
    ND = len(m.g["D"].points) if "D" in m.g else 0
    J_sizes = m.grad_mask.sum(axis=1)
    if case == "divfree":
        assert np.all(J_sizes == 3)
    elif case == "diagonal_all":
        assert np.all(J_sizes == 3)
    elif case == "diagonal_partial":
        assert set(J_sizes) == {3, 4} and np.all(J_sizes[::2] == 3) and np.all(J_sizes[1::2] == 4)
    else:
        assert np.all(J_sizes == 1) and d == 1
    assert m.n == d * NL + d * nB + d * nB0 + ND
    assert m.M == m.n + d * NL + J_sizes.sum()
    assert m.K.shape == (m.M, m.M)
    # (d, d) is the only possibly omitted entry and the ordering is lexicographic
    for j in range(NL):
        pos = m.grad_pos[j].ravel()
        kept = pos[pos >= 0]
        assert np.all(np.diff(kept) == 1)
        assert np.all(pos[:-1] >= 0)


def test_gram_matrix_symmetric_fill_matches_full_evaluation():
    m = small_ns("diagonal", "partial", nx=4, nt=2)
    K_full = assemble_gram(m.kernel, m.groups, symmetric_fill=False)
    assert np.allclose(K_full, m.K, atol=1e-12)
    assert np.allclose(m.K, m.K.T, atol=1e-12)


# ---------------------------------------------------------------------------
# Convection map, Jacobian and linearized Gram matrix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(CASES))
def test_convection_map_and_jacobian(case):
    m = CASES[case]()
    rng = np.random.default_rng(3)
    zt, v = rng.normal(size=m.M - m.n), rng.normal(size=m.M - m.n)
    d, NL = m.d, m.NL
    # direct evaluation of eq. (ns_P_tilde)
    U = zt[:NL * d].reshape(NL, d)
    zG = zt[NL * d:]
    P = np.zeros((NL, d))
    for j in range(NL):
        G = np.zeros((d, d))
        for i in range(d):
            for k in range(d):
                if m.grad_pos[j, i, k] >= 0:
                    G[i, k] = zG[m.grad_pos[j, i, k]]
        if m.grad_pos[j, d - 1, d - 1] < 0:
            P[j] = G @ U[j]
            P[j, d - 1] = sum(U[j, k] * G[d - 1, k] for k in range(d - 1)) - U[j, d - 1] * sum(G[k, k] for k in range(d - 1))
        else:
            P[j] = G @ U[j]
    assert np.allclose(m.P_tilde(zt)[:NL * d], P.ravel())
    assert np.all(m.P_tilde(zt)[NL * d:] == 0)
    # directional finite difference (P~ is quadratic, so central differences are exact up to rounding)
    h = 1e-3
    fd = (m.P_tilde(zt + h * v) - m.P_tilde(zt - h * v)) / (2 * h)
    J = m.jacobian(zt)
    assert np.allclose(J @ v, fd, rtol=1e-9, atol=1e-10)
    # homogeneous quadratic: J z~ = 2 P~(z~)
    assert np.allclose(J @ zt, 2 * m.P_tilde(zt))


@pytest.mark.parametrize("case", list(CASES))
def test_linearized_blocks_match_congruence(case):
    m = CASES[case]()
    rng = np.random.default_rng(4)
    zt = rng.normal(size=m.M - m.n)
    J = m.jacobian(zt)
    A = m.A_matrix(J)
    dense = A @ m.K @ A.T
    blockwise = m.linearized_system(zt, J)
    assert np.abs(blockwise - dense).max() <= 1e-10 * np.abs(dense).max()
    # the blocks not involving mu are the fixed blocks of K_Lambda
    nL = m.g["Lt"].size
    assert np.array_equal(blockwise[nL:, nL:], m.K[nL:m.n, nL:m.n])


@pytest.mark.parametrize("nugget", [0.0, 1e-3])
@pytest.mark.parametrize("case", list(CASES))
def test_elimination_of_the_linear_constraints_matches_the_full_system(case, nugget):
    """c and z~^GN from the reduced system of size d N_Lt equal those of (A K A^T) c = b, also if the
    Gram matrix is passed in another order."""
    m = CASES[case]()
    m.nugget = nugget
    m.assemble()
    rng = np.random.default_rng(6)
    zt = 0.3 * rng.normal(size=m.M - m.n)
    J = m.jacobian(zt)
    b = m.r - m.P_tilde(zt) + J @ zt
    c_ref = SPDSolver(m.linearized_system(zt, J)).solve(b)
    zt_ref = m.gn_free_data(c_ref, J)
    perm = rng.permutation(m.M)                       # row f of the passed matrix = functional perm[f]
    gram = assemble_gram(m.kernel, m.groups)
    K = m.K.copy()
    for rows in (None, np.argsort(perm)):
        m.assemble(gram=gram if rows is None else gram[np.ix_(perm, perm)], solver=m.K_solver, rows=rows)
        assert np.array_equal(m.K, K)
        c, zt_gn = m.solve_linearized(zt, J, b)
        assert np.allclose(zt_gn, zt_ref, rtol=0, atol=1e-7 * np.abs(zt_ref).max())
        assert np.allclose(c, c_ref, rtol=0, atol=1e-6 * np.abs(c_ref).max())


def test_gauss_newton_step_solves_the_subproblem():
    """Theorem 'Gauss--Newton step as linear optimal recovery' and Lemma 'Descent property'."""
    m = small_ns("divfree", nx=4, nt=2)
    rng = np.random.default_rng(5)
    zt = 0.3 * rng.normal(size=m.M - m.n)
    delta, c, b, J = gauss_newton_step(m, zt)
    Jd = J.toarray()
    Jrho = np.vstack([-Jd, np.eye(m.M - m.n)])
    rho = m.rho(zt)
    Kinv = np.linalg.inv(m.K)
    # normal equations of argmin_h ||rho + J_rho h||_{K^{-1}}
    H = Jrho.T @ Kinv @ Jrho
    h = np.linalg.solve(H, -Jrho.T @ Kinv @ rho)
    assert np.allclose(delta, h, rtol=1e-6, atol=1e-7 * np.abs(h).max())
    phi = m.merit(zt)
    # eq. descent: grad Phi^T Delta = -2 ||J_rho Delta||^2_{K^{-1}} = -2 (Phi - b^T c);
    # the iteration uses the left-hand side (directional_derivative)
    dderiv = m.directional_derivative(zt, delta, J)
    gradient = 2 * Jrho.T @ Kinv @ rho
    assert np.isclose(dderiv, gradient @ delta, rtol=1e-6)
    assert np.isclose(dderiv, -2 * m.K_solver.inv_quadratic(Jrho @ delta), rtol=1e-6)
    assert np.isclose(dderiv, -2 * (phi - b @ c), rtol=1e-6)
    assert dderiv < 0
    # central difference of Phi along Delta
    h = 1e-5
    fd = (m.merit(zt + h * delta) - m.merit(zt - h * delta)) / (2 * h)
    assert np.isclose(dderiv, fd, rtol=1e-5)


def test_first_navier_stokes_solve_is_unsteady_stokes():
    for kind, div in (("divfree", None), ("diagonal", "all")):
        m = small_ns(kind, div or "all")
        c, zt_gn = m.first_linear_solve()
        XL, XB, X0 = m.g["Lt"].points, m.g["B"].points, m.g["B0"].points
        st = StokesCollocation(m.kernel, zeros2, tg_velocity, XL, XB,
                               divergence_points=XL if kind == "diagonal" else None,
                               initial_points=X0, u0_func=tg_velocity).fit()
        assert np.allclose(c, st.coeffs, rtol=1e-6, atol=1e-8 * np.abs(st.coeffs).max())
        U = st.velocity(XL).ravel()
        G = st.gradient(XL).reshape(len(XL), -1)[m.grad_mask]
        ref = np.concatenate([U, G])
        assert np.abs(zt_gn - ref).max() <= 1e-7 * np.abs(ref).max()


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["divfree", "diagonal_all", "burgers", "divfree_matern", "burgers_matern"])
def test_full_and_armijo_reach_the_same_feasible_minimizer(case):
    m = CASES[case]()
    res_full = m.solve(mode="full", tol=1e-10, max_iter=60)
    z_full = res_full.z_tilde.copy()
    assert res_full.termination == "converged"
    resid = m.collocation_residuals()
    assert max(resid.values()) < 1e-8
    res_arm = m.solve(mode="armijo", tol=1e-10, max_iter=400)
    assert res_arm.termination in ("converged", "converged_merit")
    merits = [h["merit"] for h in res_arm.history] + [res_arm.history[-1]["merit_new"]]
    assert np.all(np.diff(merits) <= 1e-9 * max(merits))                # monotone decrease
    assert np.linalg.norm(res_arm.z_tilde - z_full) <= 1e-5 * np.linalg.norm(z_full)
    # the recovered data vector is feasible: P(z) = r
    z = m.result.z
    assert np.allclose(z[:m.n] + m.P_tilde(z[m.n:]), m.r)
    assert set(res_arm.history[0]) >= {"merit", "step_norm", "alpha"}


def test_gauss_newton_callback_and_evaluation_matrix():
    """The callback sees z~_0 and every accepted iterate; E @ coeffs reproduces apply()."""
    m = small_burgers()
    seen = []
    res = m.solve(mode="armijo", max_iter=400, callback=lambda k, zt: seen.append((k, zt.copy())))
    accepted = [h for h in res.history if h["alpha"] > 0]
    assert [k for k, _ in seen] == list(range(len(accepted) + 1))
    assert np.allclose(seen[-1][1], res.z_tilde)
    assert all(np.isfinite(h["time"]) for h in res.history)
    X = np.column_stack([np.linspace(0.05, 0.95, 7), np.linspace(-0.9, 0.9, 7)])
    for ftype in ("V", "G", "L"):
        E = m.evaluation_matrix(ftype, X)
        assert E.shape[1] == m.M
        assert np.allclose(E @ m.coeffs, m.apply(ftype, X), atol=1e-12)


def test_burgers_armijo_from_linear_recovery_reaches_the_full_step_minimizer():
    """Armijo started at the first full Gauss--Newton iterate (the linear recovery)."""
    m = small_burgers()
    z_full = m.solve(mode="full", tol=1e-10, max_iter=60).z_tilde.copy()
    zt1 = m.first_linear_solve()[1]
    assert np.allclose(zt1, gauss_newton_step(m, np.zeros(m.M - m.n))[0])
    res = m.solve(mode="armijo", zt0=zt1, tol=1e-10, max_iter=400)
    assert res.termination in ("converged", "converged_merit")
    assert np.linalg.norm(res.z_tilde - z_full) <= 1e-5 * np.linalg.norm(z_full)


def stokes_exact(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([20 * x * y ** 3, 5 * x ** 4 - 5 * y ** 4])


def stokes_pressure(X):
    return 60 * X[:, 0] ** 2 * X[:, 1] - 20 * X[:, 1] ** 3


@pytest.mark.parametrize("gen, ep_u, ep_p", [("Gaussian", 3.0, 3.0), ("Matern", 0.5, 2.0)])
@pytest.mark.parametrize("kind", ["diagonal", "divfree"])
def test_stationary_stokes(kind, gen, ep_u, ep_p):
    vk = K.make_velocity_kernel(kind, K.make_profile(gen, 2, ep_u))
    ker = K.VelocityPressureKernel(vk, K.RadialScalarKernel(K.make_profile(gen, 2, ep_p)), None, nu=1.0)
    XL = grids.box_interior_grid([0, 0], [1, 1], 11)
    XB = grids.box_boundary_grid([0, 0], [1, 1], 11)
    m = StokesCollocation(ker, zeros2, stokes_exact, XL, XB,
                          divergence_points=XL if kind == "diagonal" else None).fit()
    assert max(m.collocation_residuals().values()) < 1e-6
    E = grids.box_closure_grid([0, 0], [1, 1], 23)
    eu = np.linalg.norm(m.velocity(E) - stokes_exact(E)) / np.linalg.norm(stokes_exact(E))
    dp = m.pressure(E) - stokes_pressure(E)
    dp -= dp.mean()
    pe = stokes_pressure(E) - stokes_pressure(E).mean()
    assert eu < 1e-2 and np.linalg.norm(dp) / np.linalg.norm(pe) < 5e-2
    if kind == "divfree":
        assert np.abs(m.divergence(E)).max() < 1e-7
        with pytest.raises(ValueError):      # divergence rows are omitted for Phi_div
            StokesCollocation(ker, zeros2, stokes_exact, XL, XB, divergence_points=XL)


def test_spd_solver_scaling_is_exact():
    rng = np.random.default_rng(0)
    B = rng.normal(size=(6, 6))
    Kmat = B @ B.T + np.diag([1e-3, 1, 1e3, 1e5, 1, 10])
    S = SPDSolver(Kmat)
    b = rng.normal(size=6)
    assert np.allclose(Kmat @ S.solve(b), b)
    assert np.isclose(S.inv_quadratic(b), b @ np.linalg.solve(Kmat, b))
    a = rng.normal(size=6)
    assert np.isclose(S.inv_inner(a, b), a @ np.linalg.solve(Kmat, b))
    assert np.isclose(S.inv_inner(b, b), S.inv_quadratic(b))
