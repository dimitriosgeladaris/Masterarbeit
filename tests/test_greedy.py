"""Tests of the cyclic greedy methods (src/greedy.py, stokes_greedy.py, navier_stokes_greedy.py)."""

import numpy as np
import pytest
import scipy.linalg as sla

import grids  # noqa: E402
import kernels as K  # noqa: E402
from greedy import CyclicGreedy, ExpansionColumns, IncrementalGramFactor, solver_keys  # noqa: E402
from navier_stokes import NavierStokesRecovery  # noqa: E402
from navier_stokes_greedy import NavierStokesGreedyProblem  # noqa: E402
from optimal_recovery import FactorSolver, FunctionalGroup, SPDSolver, assemble_gram, setup_groups  # noqa: E402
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


def inverse_factor(K, nugget=0.0):
    """C = L^{-1} for K + nugget I = L L^T (direct factorization and inversion)."""
    L = sla.cholesky(K + nugget * np.eye(len(K)), lower=True)
    return sla.solve_triangular(L, np.eye(len(K)), lower=True)


def assert_factor_matches_direct(factor, rtol=1e-8):
    """K and the inverse factor C in selection order agree with a direct assembly and factorization.

    Both inverse factors carry a round-off error that grows with cond(K). So C is checked by the
    residual C (K + nugget I) C^T - I, which must be as small as for the direct inverse factor,
    and entrywise with a tolerance of rtol or eps * cond(K).
    """
    K_direct = assemble_gram(factor.kernel, factor.groups_in_order())
    scale = np.max(np.abs(K_direct))
    assert np.allclose(factor.K, K_direct, rtol=0, atol=1e-11 * scale)
    Kn = K_direct + factor.nugget * np.eye(len(K_direct))
    C_direct = inverse_factor(K_direct, factor.nugget)
    residual = lambda C: np.abs(C @ Kn @ C.T - np.eye(len(Kn))).max()
    assert residual(factor.C) <= 10 * max(residual(C_direct), 1e-12)
    err = np.abs(factor.C - C_direct).max() / max(1.0, np.abs(C_direct).max())
    assert err <= max(rtol, 1e-14 * np.linalg.cond(Kn))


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
    fs = FactorSolver(inverse_factor(Kf), perm)
    b = rng.standard_normal(9)
    assert np.allclose(fs.solve(b), ref.solve(b))
    assert np.isclose(fs.inv_quadratic(b), ref.inv_quadratic(b))
    a = rng.standard_normal(9)
    assert np.isclose(fs.inv_inner(a, b), ref.inv_inner(a, b))
    B = rng.standard_normal((9, 3))
    assert np.allclose(fs.solve(B), ref.solve(B))


def test_append_then_undo_restores_the_factor():
    problem = ns_problem("diagonal")
    g = CyclicGreedy(problem, "geometric", M_max=200)
    for c, i in [("B", 3), ("Lt", 5), ("B0", 2)]:
        assert g.select(c, i)[0] == "ok"
    F = g.factor
    K0, C0, keys0 = F.K.copy(), F.C.copy(), list(F.keys)
    change, _ = problem.propose("Lt", 9, g.selected)
    prop = F.apply(F.propose_append(change))
    F.undo(prop)
    assert F.keys == keys0 and np.array_equal(F.K, K0) and np.array_equal(F.C, C0)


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
    C_direct = inverse_factor(K_direct, 1e-6)
    assert np.allclose(F.C, C_direct, atol=1e-8 * np.abs(C_direct).max())
    p = ns_problem("diagonal")
    p.nugget = 1e-6
    g = _start(p)
    with pytest.raises(ValueError):
        g.select("D", g.selected["Lt"][0])


# ---------------------------------------------------------------------------
# Stored kernel columns of the residuals (ExpansionColumns)
# ---------------------------------------------------------------------------
def direct_residuals(problem, approx, cond):
    """R_A[approx] from a new evaluation of the expansion (no stored columns)."""
    X = problem.candidates[cond]
    if cond in ("L", "Lt"):
        f = approx.nonlinear_momentum(X) if cond == "Lt" else approx.momentum(X)
        return np.linalg.norm(f - problem.targets[cond], axis=1)
    if cond == "D":
        return np.abs(approx.divergence(X))
    return np.linalg.norm(approx.velocity(X) - problem.targets[cond], axis=1)


def run_and_compare(problem, method, steps, check):
    """Run the greedy step by step and call check(greedy) after every accepted step."""
    greedy = CyclicGreedy(problem, method, M_max=10 ** 4)
    for _ in range(steps):
        entry = greedy.next_entry()
        if entry is None or greedy.select(entry[1], entry[2])[0] != "ok":
            break
        greedy.position = (entry[0] + 1) % len(greedy.cycle)
        check(greedy)
    return greedy


STORED_CASES = ["stokes_diagonal", "stokes_divfree", "ns_diagonal", "ns_divfree", "burgers"]


@pytest.mark.parametrize("method", ["fgreedy", "geometric"])
@pytest.mark.parametrize("case", STORED_CASES)
def test_residuals_from_stored_columns_match_direct_evaluation(case, method):
    """R_A[s_k] from the stored columns (G alpha) equals a new evaluation of s_k at every step."""
    problem = CASES[case]()

    def check(greedy):
        for cond in problem.candidates:
            direct = direct_residuals(problem, greedy.approx, cond)
            stored = problem.residuals(greedy.approx, cond)
            assert np.allclose(stored, direct, rtol=1e-10, atol=1e-10 * max(1.0, np.abs(direct).max()))

    greedy = run_and_compare(problem, method, 25, check)
    assert greedy.k >= 10


def test_ns_warm_start_from_stored_columns_matches_free_values():
    """Lambda~_k(s_{k-1}) from the stored columns equals free_values of s_{k-1} evaluated directly."""
    problem = CASES["ns_diagonal"]()
    previous = [None]
    checked = []

    def check(greedy):
        model = greedy.approx
        if previous[0] is not None:
            assert np.allclose(model.warm_start, model.free_values(previous[0]), rtol=1e-10, atol=1e-10)
            checked.append(True)
        previous[0] = model

    run_and_compare(problem, "fgreedy", 25, check)
    assert len(checked) >= 10


def test_replacement_run_keeps_stored_residuals_exact():
    """A componentwise Navier--Stokes run with replacements (divergence at a momentum point)."""
    XL, XB, X0 = grids.space_time_cylinder([0, 0], [1, 1], 6, 3, 1.0)
    problem = NavierStokesGreedyProblem(make_kernel("diagonal"), zeros(2), tg_u, tg_u, XL, XB, X0,
                                        cycle=("Lt", "D", "B", "B0"))
    replaced = []

    def check(greedy):
        replaced.append(greedy.records[-1]["replaced"])
        for cond in problem.candidates:
            direct = direct_residuals(problem, greedy.approx, cond)
            assert np.allclose(problem.residuals(greedy.approx, cond), direct, rtol=1e-10,
                               atol=1e-10 * max(1.0, np.abs(direct).max()))

    run_and_compare(problem, "geometric", 40, check)
    assert any(replaced)


def test_column_memory_limit_falls_back_to_direct_evaluation():
    """Columns beyond column_memory are evaluated directly, the stored ones are kept."""
    XL, XB, X0 = grids.space_time_cylinder([0, 0], [1, 1], 6, 3, 1.0)
    problem = NavierStokesGreedyProblem(make_kernel("divfree"), zeros(2), tg_u, tg_u, XL, XB, X0,
                                        column_memory=200_000)

    def check(greedy):
        for cond in problem.candidates:
            direct = direct_residuals(problem, greedy.approx, cond)
            assert np.allclose(problem.residuals(greedy.approx, cond), direct, rtol=1e-10,
                               atol=1e-10 * max(1.0, np.abs(direct).max()))
        for store in problem.columns.values():
            assert store.direct or store.nbytes <= store.max_bytes

    run_and_compare(problem, "fgreedy", 30, check)
    assert all(store.direct for store in problem.columns.values())
    assert any(store.nbytes > 0 for store in problem.columns.values())


@pytest.mark.parametrize("max_bytes", [None, 20_000, 0])
@pytest.mark.parametrize("kind", ["diagonal", "divfree"])
def test_space_time_columns_match_direct_evaluation(kind, max_bytes):
    """Product grids store the spatial columns only; all functional types, masks and idx agree with
    the kernel blocks. The order of the points in X is arbitrary."""
    ker = make_kernel(kind)
    rng = np.random.default_rng(2)
    X = grids.space_time_cylinder([0, 0], [1, 1], 5, 4, 1.0)[0]
    X = X[rng.permutation(len(X))]
    P = np.column_stack([rng.random((7, 1)), rng.random((7, 2))])
    mask = np.ones((7, 4), dtype=bool)
    mask[::2, 3] = False
    groups = [FunctionalGroup("L", P, "Lt"), FunctionalGroup("V", P[:4], "B"), FunctionalGroup("G", P, "G", mask=mask)]
    if kind == "diagonal":
        groups.append(FunctionalGroup("D", P[:3], "D"))
    setup_groups(ker, groups)
    m = type("M", (), {})()
    m.groups, m.coeffs = groups, rng.standard_normal(sum(g.size for g in groups))
    idx = np.array([5, 0, 17])
    for ftype in ("L", "V", "G", "D", "P"):
        store = ExpansionColumns(ker, ftype, X, max_bytes)
        assert len(store.times) == 4 and store.n_rows == 9 * store.q
        direct = sum(ker.block(ftype, X, g.ftype, g.points, col_mask=g.mask) @ m.coeffs[g.slice] for g in groups)
        tol = 1e-12 * max(1.0, np.abs(direct).max())
        assert np.allclose(store.apply(m), direct, rtol=0, atol=tol)
        assert np.allclose(store.apply(m, idx), direct.reshape(len(X), -1)[idx].ravel(), rtol=0, atol=tol)
        assert store.direct == (max_bytes is not None) or max_bytes == 20_000
        assert max_bytes is None or store.nbytes <= max_bytes
    # Random points and a single time level are no product grids.
    assert ExpansionColumns(ker, "V", P).times is None
    assert ExpansionColumns(ker, "V", X[X[:, 0] == X[0, 0]]).times is None


def test_recovery_uses_the_storage_of_the_factor():
    """K_Lambda of s_k is read from the factor without a copy and released by the next selection;
    the released approximation can still be evaluated."""
    problem = ns_problem("diagonal")
    g = _start(problem)
    X = problem.candidates["Lt"][:5]
    for c, i in [("D", g.selected["Lt"][0]), ("Lt", 11), ("D", 11), ("B", 1)]:      # with replacements
        previous = g.approx
        U = previous.velocity(X)
        assert g.select(c, i)[0] == "ok"
        assert np.shares_memory(g.approx.K_solver.C, g.factor.C)
        ref = assemble_gram(problem.kernel, g.approx.groups)
        assert np.allclose(g.approx.K, ref, rtol=0, atol=1e-11 * np.abs(ref).max())
        assert previous.K is None and previous.K_solver is None
        assert np.array_equal(previous.velocity(X), U)


def test_expansion_columns_drop_stale_columns():
    """Changed, removed or masked points of a group give the columns of the new group."""
    ker = make_kernel("diagonal", time=False, nu=1.0)
    X = grids.box_interior_grid([0, 0], [1, 1], 6)
    cols = ExpansionColumns(ker, "L", X)
    rng = np.random.default_rng(0)

    def model(points, mask=None):
        g = FunctionalGroup("V", points, "B", mask=mask)
        setup_groups(ker, [g])
        m = type("M", (), {})()
        m.groups, m.coeffs = [g], rng.standard_normal(g.size)
        return m

    P = rng.random((6, 2))
    masks = np.array([[True, False], [True, True], [False, True]])
    for m in (model(P[:3]), model(P[:5]), model(P[[0, 1, 4]]), model(P[:2]),
              model(P[:3], masks), model(P[:3])):
        direct = ker.block("L", X, "V", m.groups[0].points, col_mask=m.groups[0].mask) @ m.coeffs
        assert np.allclose(cols.apply(m), direct, rtol=1e-13, atol=1e-13)
