"""Tests of the cyclic greedy methods (src/greedy.py, stokes_greedy.py, navier_stokes_greedy.py)."""

import numpy as np
import pytest

import grids  # noqa: E402
import kernels as K  # noqa: E402
from greedy import CyclicGreedy, IncrementalGramFactor, solver_keys  # noqa: E402
from navier_stokes import NavierStokesRecovery  # noqa: E402
from navier_stokes_greedy import NavierStokesGreedyProblem  # noqa: E402
from optimal_recovery import FactorSolver, SPDSolver, assemble_gram  # noqa: E402
from stokes import StokesCollocation  # noqa: E402
from stokes_greedy import StokesGreedyProblem  # noqa: E402

NU = 0.05
KW = 2.0 * np.pi


def tg_u(X):
    t, x, y = X[:, 0], X[:, 1], X[:, 2]
    E = np.exp(-2 * NU * KW ** 2 * t)
    return np.column_stack([E * np.sin(KW * x) * np.cos(KW * y), -E * np.cos(KW * x) * np.sin(KW * y)])


def zeros(d):
    return lambda X: np.zeros((len(X), d))


def stokes_u(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([20 * x * y ** 3, 5 * x ** 4 - 5 * y ** 4])


def make_kernel(kind, d=2, ex=4.0, ep=4.0, et=3.0, gen="Gaussian", pressure=True, time=True, nu=NU):
    vk = K.make_velocity_kernel(kind, K.make_profile(gen, d, ex))
    pk = K.RadialScalarKernel(K.make_profile(gen, d, ep)) if pressure else None
    tk = K.make_profile(gen, 1, et) if time else None
    return K.VelocityPressureKernel(vk, pk, tk, nu=nu)


def ns_problem(kind, gen="Gaussian", nx=6, nt=3, mode="armijo"):
    XL, XB, X0 = grids.space_time_cylinder([0, 0], [1, 1], nx, nt, 1.0)
    ker = make_kernel(kind, gen=gen) if gen == "Gaussian" else make_kernel(kind, ex=3.0, ep=4.0, et=4.0, gen=gen)
    return NavierStokesGreedyProblem(ker, zeros(2), tg_u, tg_u, XL, XB, X0, gn_options=dict(mode=mode))


def burgers_problem(gen="Gaussian", nx=13, nt=5):
    XL, XB, X0 = grids.space_time_cylinder([-1], [1], nx, nt, 1.0)
    ex, et = (4.0, 3.0) if gen == "Gaussian" else (3.0, 6.0)
    ker = make_kernel("diagonal", d=1, ex=ex, et=et, gen=gen, pressure=False, nu=0.1)
    u0 = lambda X: -np.sin(np.pi * X[:, 1:2])
    return NavierStokesGreedyProblem(ker, zeros(1), zeros(1), u0, XL, XB, X0)


def stokes_problem(kind, gen="Gaussian", n=8):
    XL = grids.box_interior_grid([0, 0], [1, 1], n)
    XB = grids.box_boundary_grid([0, 0], [1, 1], n)
    ex, ep = (2.0, 2.0) if gen == "Gaussian" else (0.5, 2.0)
    ker = make_kernel(kind, ex=ex, ep=ep, gen=gen, time=False, nu=1.0)
    return StokesGreedyProblem(ker, zeros(2), stokes_u, XL, XB)


CASES = {
    "ns_diagonal": lambda: ns_problem("diagonal"),
    "ns_divfree": lambda: ns_problem("divfree"),
    "ns_diagonal_matern": lambda: ns_problem("diagonal", gen="Matern"),
    "burgers": burgers_problem,
    "burgers_matern": lambda: burgers_problem("Matern"),
    "stokes_diagonal": lambda: stokes_problem("diagonal"),
    "stokes_divfree": lambda: stokes_problem("divfree"),
    "stokes_divfree_matern": lambda: stokes_problem("divfree", "Matern"),
}


def assert_factor_matches_direct(factor, rtol=1e-8):
    """K and L in selection order agree with a direct assembly and factorization."""
    K_direct = assemble_gram(factor.kernel, factor.groups_in_order())
    scale = np.max(np.abs(K_direct))
    assert np.allclose(factor.K, K_direct, rtol=0, atol=1e-11 * scale)
    L_direct = SPDSolver(K_direct).L
    assert np.allclose(factor.L, L_direct, rtol=0, atol=rtol * max(1.0, np.abs(L_direct).max()))


def existing_solver(problem, selected):
    """The full-collocation solver on the same sets, with its own assembly and factorization."""
    model = problem.build_model(selected)
    if isinstance(model, StokesCollocation):
        return model.fit()
    return model.assemble()


# ---------------------------------------------------------------------------
# Incremental factor and recovery on fixed sets
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["fgreedy", "geometric"])
@pytest.mark.parametrize("case", list(CASES))
def test_incremental_factor_matches_direct_factorization(case, method):
    problem = CASES[case]()
    result = CyclicGreedy(problem, method, M_max=120).run()
    assert result.k > 3
    assert result.M == result.factor.M <= 120
    assert_factor_matches_direct(result.factor)
    # per-step bookkeeping: M_k is the number of rows of the factor and grows by n_added
    for prev, rec in zip(result.records, result.records[1:]):
        assert rec["k"] == prev["k"] + 1
        assert rec["M"] == prev["M"] + rec["n_added"]


@pytest.mark.parametrize("case", list(CASES))
def test_recovery_on_selected_sets_agrees_with_existing_solver(case):
    problem = CASES[case]()
    result = CyclicGreedy(problem, "fgreedy", M_max=100).run()
    approx = result.approximation
    ref = existing_solver(problem, result.selected)
    perm = result.factor.permutation(solver_keys(problem.kernel, ref.groups))
    assert np.allclose(result.factor.gram(perm), ref.K, atol=1e-11 * np.abs(ref.K).max())
    if isinstance(ref, NavierStokesRecovery):
        # same Gauss--Newton run as the greedy step: same warm start and options
        ref.solve(zt0=approx.warm_start, **problem.gn_options)
        assert ref.result.termination == approx.result.termination
        assert np.allclose(ref.result.z_tilde, approx.result.z_tilde, rtol=1e-6, atol=1e-8)
    X = np.vstack([problem.candidates[c] for c in problem.candidates])
    U, U_ref = approx.velocity(X), ref.velocity(X)
    assert np.allclose(U, U_ref, rtol=1e-6, atol=1e-8 * np.abs(U_ref).max())
    # the constraints hold at the selected points (residual of the full-grid record is 0 there)
    for c, idx in result.selected.items():
        if idx:
            r = problem.residuals(approx, c)[idx]
            assert r.max() < 1e-6 * max(1.0, result.records[0]["res_all"])


def test_factor_solver_permutation_matches_spd_solver():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((9, 9))
    Kf = A @ A.T + 9 * np.eye(9)
    perm = rng.permutation(9)
    Ks = np.empty_like(Kf)
    Ks[np.ix_(perm, perm)] = Kf                # solver order
    ref = SPDSolver(Ks)
    fac = SPDSolver(Kf)
    fs = FactorSolver(fac.L, fac.scale, perm)
    b = rng.standard_normal(9)
    assert np.allclose(fs.solve(b), ref.solve(b))
    assert np.isclose(fs.inv_quadratic(b), ref.inv_quadratic(b))
    B = rng.standard_normal((9, 3))
    assert np.allclose(fs.solve(B), ref.solve(B))


def test_append_then_undo_restores_the_factor():
    problem = ns_problem("diagonal")
    g = CyclicGreedy(problem, "geometric", M_max=200)
    for c, i in [("B", 3), ("Lt", 5), ("B0", 2)]:
        assert g.select(c, i)[0] == "ok"
    F = g.factor
    K0, L0, keys0 = F.K.copy(), F.L.copy(), list(F.keys)
    change, _ = problem.propose("Lt", 9, g.selected)
    prop = F.apply(F.propose_append(change))
    F.undo(prop)
    assert F.keys == keys0 and np.array_equal(F.K, K0) and np.array_equal(F.L, L0)


# ---------------------------------------------------------------------------
# Momentum--divergence overlap (componentwise Navier--Stokes)
# ---------------------------------------------------------------------------
def _start(problem):
    g = CyclicGreedy(problem, "fgreedy", M_max=500)
    for c, i in [("B", 4), ("B0", 7), ("Lt", 2)]:
        assert g.select(c, i)[0] == "ok"
    return g


def _check_overlap_state(problem, g, j_point):
    """The overlapping point is a momentum point with (d, d) omitted and a divergence point."""
    model = g.approx
    d = problem.d
    XL = problem.candidates["Lt"][g.selected["Lt"]]
    j = int(np.nonzero(np.all(np.isclose(XL, problem.candidates["Lt"][j_point]), axis=1))[0][0])
    assert model.omitted[j]
    assert not model.grad_mask[j, d * d - 1] and model.grad_mask[j, :-1].all()
    assert "D" in model.g and len(model.g["D"].points) == len(g.selected["D"])
    assert_factor_matches_direct(g.factor)
    # recovery agrees with the existing solver on the same sets (same warm start)
    ref = existing_solver(problem, g.selected)
    ref.solve(zt0=model.warm_start, **problem.gn_options)
    assert np.allclose(ref.result.z_tilde, model.result.z_tilde, rtol=1e-6, atol=1e-8)
    # divergence imposed exactly, momentum residual (physical gradient) vanishes there
    x = problem.candidates["Lt"][j_point][None, :]
    assert abs(model.divergence(x)[0]) < 1e-7
    assert problem.residuals(model, "Lt")[j_point] < 1e-6
    keys = g.factor.keys
    assert ("D", g.selected["D"].index(j_point), 0) in keys
    assert ("G", j, d * d - 1) not in keys


def test_overlap_momentum_selected_first_replaces_the_gradient_row():
    problem = ns_problem("diagonal")
    g = _start(problem)
    j_point = g.selected["Lt"][0]
    M_before, k_before = g.factor.M, g.k
    row_dd = g.factor.row(("G", 0, 3))
    rows_kk = [g.factor.row(("G", 0, 0))]
    assert rows_kk[0] < row_dd
    assert g.select("D", j_point) == ("ok", "")
    rec = g.records[-1]
    assert g.k == k_before + 1 and g.factor.M == M_before           # k increases, M_k fixed
    assert rec["replaced"] and rec["n_added"] == 0 and rec["M"] == M_before
    assert g.factor.row(("D", 0, 0)) == row_dd                     # the same slot of the factor
    _check_overlap_state(problem, g, j_point)
    # further selections keep working (cross blocks against the new divergence row)
    assert g.select("Lt", 11)[0] == "ok"
    assert_factor_matches_direct(g.factor)


def test_overlap_divergence_selected_first_omits_the_gradient():
    problem = ns_problem("diagonal")
    g = _start(problem)
    j_point = 13
    assert g.select("D", j_point)[0] == "ok"
    assert g.records[-1]["n_added"] == 1
    M_before = g.factor.M
    assert g.select("Lt", j_point)[0] == "ok"
    rec = g.records[-1]
    assert not rec["replaced"] and rec["n_added"] == 2 * 2 + 3 and g.factor.M == M_before + 7
    _check_overlap_state(problem, g, j_point)


def test_overlap_happens_in_a_full_componentwise_run():
    """f-greedy and geometric greedy both produce replacement steps (k up, M_k fixed)."""
    for method in ("fgreedy", "geometric"):
        result = CyclicGreedy(ns_problem("diagonal"), method, M_max=150).run()
        steps = [r for r in result.records if r["replaced"]]
        assert steps, method
        for r in steps:
            prev = result.records[r["k"] - 1]
            assert r["M"] == prev["M"] and r["condition"] == "D"
        assert_factor_matches_direct(result.factor)


# ---------------------------------------------------------------------------
# Selection rules, cycle and termination
# ---------------------------------------------------------------------------
def test_geometric_rule_first_point_then_farthest_point():
    problem = stokes_problem("divfree")
    result = CyclicGreedy(problem, "geometric", M_max=40).run()
    conds = [r["condition"] for r in result.records[1:]]
    cycle = problem.cycle
    assert conds == [cycle[i % len(cycle)] for i in range(len(conds))]      # no tolerance
    for c in problem.cycle:
        sel = result.selected[c]
        X = problem.candidates[c]
        assert sel[0] == 0                                                   # first visit
        if len(sel) > 1:
            dist = np.linalg.norm(X - X[sel[0]], axis=1)
            dist[sel[0]] = -1
            assert sel[1] == int(np.argmax(dist))                            # farthest, first on ties


def test_fgreedy_selects_the_largest_remaining_residual_and_resumes_the_cycle():
    problem = ns_problem("divfree")
    g = CyclicGreedy(problem, "fgreedy", M_max=200)
    # s_0 = 0 and f = 0: the momentum residual vanishes, so the first entry is the boundary
    assert np.allclose(g.residuals["Lt"], 0)
    for _ in range(6):
        pos = g.position
        res = {c: r.copy() for c, r in g.residuals.items()}
        sel = {c: g.is_selected[c].copy() for c in g.is_selected}
        i, c, idx = g.next_entry()
        # every skipped entry was ineligible
        m = len(g.cycle)
        for s in range((i - pos) % m):
            cs = g.cycle[(pos + s) % m]
            assert (~sel[cs]).sum() == 0 or res[cs][~sel[cs]].max() <= g.eps_G
        rem = np.nonzero(~sel[c])[0]
        assert idx == rem[np.argmax(res[c][rem])]
        g.position = (i + 1) % m
        assert g.select(c, idx)[0] == "ok"
    assert g.records[1]["condition"] == "B"


def test_tolerance_stop_with_zero_data():
    XL, XB, X0 = grids.space_time_cylinder([0, 0], [1, 1], 5, 2, 1.0)
    problem = NavierStokesGreedyProblem(make_kernel("divfree"), zeros(2), zeros(2), zeros(2), XL, XB, X0)
    result = CyclicGreedy(problem, "fgreedy", M_max=100).run()
    assert result.termination == "tolerance" and result.k == 0 and result.M == 0


@pytest.mark.parametrize("method", ["fgreedy", "geometric"])
def test_expansion_cap(method):
    problem = ns_problem("diagonal")
    result = CyclicGreedy(problem, method, M_max=37).run()
    assert result.M <= 37
    assert result.termination in ("M_max", "M_max_exceeded")
    if result.termination == "M_max_exceeded":
        assert "M_max" in result.message


def test_cholesky_breakdown_returns_the_last_valid_approximation():
    XL = grids.box_interior_grid([0, 0], [1, 1], 12)
    XB = grids.box_boundary_grid([0, 0], [1, 1], 12)
    ker = make_kernel("diagonal", ex=0.4, ep=0.4, time=False, nu=1.0)     # very flat Gaussian
    problem = StokesGreedyProblem(ker, zeros(2), stokes_u, XL, XB)
    result = CyclicGreedy(problem, "geometric", M_max=400).run()
    assert result.termination == "cholesky_breakdown"
    assert "pivot" in result.message or "positive definite" in result.message
    F = result.factor
    assert F.M == result.M == sum(r["n_added"] for r in result.records)
    assert sum(len(v) for v in result.selected.values()) == result.k
    assert_factor_matches_direct(F, rtol=1e-6)
    ref = existing_solver(problem, result.selected)
    X = problem.candidates["L"]
    U = result.approximation.velocity(X)
    assert np.allclose(U, ref.velocity(X), rtol=1e-4, atol=1e-4 * np.abs(U).max())


# ---------------------------------------------------------------------------
# Nugget (Chen et al. setting)
# ---------------------------------------------------------------------------
def test_factor_with_nugget_matches_spd_solver():
    problem = burgers_problem()
    problem.nugget = 1e-6
    result = CyclicGreedy(problem, "fgreedy", M_max=60).run()
    F = result.factor
    K_direct = assemble_gram(F.kernel, F.groups_in_order())
    assert np.allclose(F.L, SPDSolver(K_direct, nugget=1e-6).L, atol=1e-8)
    p = ns_problem("diagonal")
    p.nugget = 1e-6
    g = _start(p)
    with pytest.raises(ValueError):
        g.select("D", g.selected["Lt"][0])
