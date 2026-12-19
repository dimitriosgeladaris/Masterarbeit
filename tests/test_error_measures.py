"""Tests of the error measures, the random point sets and the kernel choice / shape-parameter search
(src/error_measures.py, src/grids.py, src/shape_parameters.py; thesis Section subsubsec:error_measures)."""

import numpy as np
import pytest

import grids  # noqa: E402
import shape_parameters as sp  # noqa: E402
from error_measures import (TestErrors, box_test_set, mean_free, test_norm,  # noqa: E402
                            training_residuals)
from greedy import CyclicGreedy, ZeroApproximation  # noqa: E402
from shape_parameters import KernelSpec, ShapeSearchResult, resolve_kernel  # noqa: E402
from stokes_greedy import StokesGreedyProblem  # noqa: E402


def stokes_u(X):
    x, y = X[:, 0], X[:, 1]
    return np.column_stack([20 * x * y ** 3, 5 * x ** 4 - 5 * y ** 4])


def stokes_p(X):
    x, y = X[:, 0], X[:, 1]
    return 60 * x ** 2 * y - 20 * y ** 3


def zeros(d):
    return lambda X: np.zeros((len(X), d))


def stokes_problem_factory(n=8):
    XL = grids.box_interior_grid([0, 0], [1, 1], n)
    XB = grids.box_boundary_grid([0, 0], [1, 1], n)
    return lambda kernel: StokesGreedyProblem(kernel, zeros(2), stokes_u, XL, XB)


class Field:
    """Analytic stand-in for an approximation (velocity, pressure, divergence)."""

    def __init__(self, u, p, div=None):
        self.velocity, self.pressure = u, p
        self.divergence = div or (lambda X: np.zeros(len(X)))


# ---------------------------------------------------------------------------
# Test set
# ---------------------------------------------------------------------------
def test_space_time_test_set_contains_0_and_T_and_boundary_points():
    ts = box_test_set([0, 0], [1, 2], n_space=50, n_boundary=12, n_times=6, t_max=1.5, seed=3)
    assert ts.X.shape == (50, 2) and ts.n_boundary == 12 and len(ts) == 300
    assert ts.times[0] == 0.0 and ts.times[-1] == 1.5 and np.all(np.diff(ts.times) > 0)
    inner, bnd = ts.X[:38], ts.X[38:]
    assert np.all((inner > [0, 0]) & (inner < [1, 2]))
    on_bnd = np.isclose(bnd, [0, 0]) | np.isclose(bnd, [1, 2])
    assert np.all(on_bnd.any(axis=1)) and np.all((bnd >= [0, 0]) & (bnd <= [1, 2]))
    # Omega_test is time-major: |X_test| rows per test time
    P = ts.points
    assert P.shape == (300, 3)
    assert np.all(ts.by_time(P[:, 0]) == ts.times[:, None])
    assert np.array_equal(ts.by_time(P[:, 1:])[4], ts.X)
    # reproducible
    again = box_test_set([0, 0], [1, 2], n_space=50, n_boundary=12, n_times=6, t_max=1.5, seed=3)
    assert np.array_equal(again.points, P)


def test_interval_and_stationary_test_sets():
    ts = box_test_set([-1], [1], n_space=20, n_boundary=2, n_times=4, t_max=1.0)
    assert np.array_equal(ts.X[-2:, 0], [-1.0, 1.0])
    with pytest.raises(ValueError):
        box_test_set([-1], [1], n_space=20, n_boundary=3)
    st = box_test_set([0, 0], [1, 1], n_space=30, n_boundary=8)
    assert st.stationary and st.points.shape == (30, 2) and len(st) == 30


# ---------------------------------------------------------------------------
# Norm, mean-free pressure, Err_u, Err_p, Err_div
# ---------------------------------------------------------------------------
def test_norm_and_mean_free_pressure():
    w = np.array([[3.0, 4.0], [0.0, 0.0]])
    assert test_norm(w) == pytest.approx(np.sqrt(25 / 2))
    ts = box_test_set([0, 0], [1, 1], n_space=10, n_boundary=4, n_times=3, t_max=1.0)
    q = np.random.default_rng(0).normal(size=len(ts))
    qc = ts.by_time(mean_free(q, ts))
    assert np.allclose(qc.mean(axis=1), 0.0)
    assert np.allclose(qc, ts.by_time(q) - ts.by_time(q).mean(axis=1, keepdims=True))


def test_errors_are_zero_for_the_exact_solution_up_to_a_pressure_function_of_time():
    ts = box_test_set([0, 0], [1, 1], n_space=40, n_boundary=10, n_times=5, t_max=1.0, seed=1)
    u = lambda X: np.column_stack([np.sin(X[:, 1]) * np.exp(-X[:, 0]), X[:, 2] ** 2])
    p = lambda X: np.cos(X[:, 1] + X[:, 2]) * (1 + X[:, 0])
    errors = TestErrors(ts, u, p, divergence=True)
    shifted = Field(u, lambda X: p(X) + 7.0 * X[:, 0] - 2.0)
    out = errors(shifted)
    assert out["err_u"] == pytest.approx(0.0, abs=1e-14)
    assert out["err_p"] == pytest.approx(0.0, abs=1e-13)
    assert out["err_div"] == 0.0 and out["err_u_relative"] and out["err_p_relative"]
    # s = 0 gives relative errors 1
    out0 = errors(ZeroApproximation(2))
    assert out0["err_u"] == pytest.approx(1.0) and out0["err_p"] == pytest.approx(1.0)


def test_errors_match_the_thesis_formulas():
    ts = box_test_set([0, 0], [1, 1], n_space=25, n_boundary=5, n_times=4, t_max=2.0, seed=2)
    P = ts.points
    rng = np.random.default_rng(5)
    u_ref, p_ref = rng.normal(size=(len(P), 2)), rng.normal(size=len(P))
    su, sp_ = rng.normal(size=(len(P), 2)), rng.normal(size=len(P))
    out = TestErrors(ts, u_ref, p_ref, divergence=False)(Field(lambda X: su, lambda X: sp_))
    n = len(P)
    rms = lambda w: np.sqrt(np.sum(w ** 2) / n)
    assert out["err_u"] == pytest.approx(rms(su - u_ref) / rms(u_ref))
    sc = (sp_.reshape(4, 25) - sp_.reshape(4, 25).mean(1, keepdims=True)).ravel()
    pc = (p_ref.reshape(4, 25) - p_ref.reshape(4, 25).mean(1, keepdims=True)).ravel()
    assert out["err_p"] == pytest.approx(rms(sc - pc) / rms(pc))
    assert "err_div" not in out


def test_vanishing_reference_gives_absolute_errors_and_burgers_has_no_pressure():
    ts = box_test_set([-1], [1], n_space=12, n_boundary=2, n_times=3, t_max=1.0)
    errors = TestErrors(ts, lambda X: np.zeros(len(X)), divergence=False)
    out = errors(Field(lambda X: np.full((len(X), 1), 0.5), None))
    assert out["err_u"] == pytest.approx(0.5) and not out["err_u_relative"]
    assert "err_p" not in out


def test_err_div_and_training_residuals_on_a_greedy_run():
    make = stokes_problem_factory()
    ker = KernelSpec("diagonal", "Gaussian", eps=dict(u=2.0, p=2.0)).build(2, 1.0, time=False)
    ts = box_test_set([0, 0], [1, 1], n_space=60, n_boundary=12)
    errors = TestErrors(ts, stokes_u, stokes_p, kernel=ker)
    assert errors.divergence                       # componentwise kernel: Err_div reported
    problem = make(ker)
    result = CyclicGreedy(problem, "fgreedy", M_max=80, monitor=errors).run()
    s = result.approximation
    last = result.records[-1]
    assert last["err_div"] == pytest.approx(np.abs(s.divergence(ts.X)).max())
    assert last["err_u"] < result.records[0]["err_u"] == pytest.approx(1.0)
    assert np.all(np.isfinite(result.history("err_p")))
    # Res_A, Res: maxima over the full candidate grids (selected points included)
    tr = training_residuals(problem, s)
    assert tr["res"] == pytest.approx(last["res"]) and tr["res_all"] == pytest.approx(last["res_all"])
    for c in problem.cycle:
        assert tr["res"][c] == pytest.approx(problem.residuals(s, c).max())
    div_free = KernelSpec("divfree", "Gaussian", eps=dict(u=2.0, p=2.0)).build(2, 1.0, time=False)
    assert not TestErrors(ts, stokes_u, stokes_p, kernel=div_free).divergence


# ---------------------------------------------------------------------------
# Kernel specification
# ---------------------------------------------------------------------------
def test_kernel_spec_builds_the_factors_of_each_problem():
    ns = KernelSpec("divfree", "Matern", eps=dict(u=3.0, p=6.0, t=5.0)).build(2, 0.05)
    assert ns.velocity.profile.ep == 3.0 and ns.pressure.profile.ep == 6.0 and ns.time_kernel.ep == 5.0
    assert ns.velocity.profile.name == ns.pressure.profile.name == ns.time_kernel.name
    burgers = KernelSpec("diagonal", "Gaussian", eps=dict(u=8.0, t=4.0)).build(1, 0.1, pressure=False)
    assert not burgers.has_pressure and burgers.has_time and burgers.dim == 1
    stokes = KernelSpec("diagonal", dict(u="Matern", p="Gaussian"), eps=dict(u=1.0, p=2.0)).build(2, 1.0, time=False)
    assert not stokes.has_time and stokes.velocity.profile.name != stokes.pressure.profile.name
    with pytest.raises(ValueError):
        KernelSpec("diagonal", "Gaussian")                                 # neither eps nor search
    with pytest.raises(ValueError):
        KernelSpec("diagonal", "Gaussian", eps=dict(u=1.0), search=dict(u=[1.0]))
    with pytest.raises(ValueError):
        KernelSpec("diagonal", "Wendland", eps=dict(u=1.0))
    with pytest.raises(ValueError):
        KernelSpec("diagonal", "Gaussian", eps=dict(u=1.0)).build(2, 1.0, time=False)   # eps_p missing
    with pytest.raises(ValueError):
        KernelSpec("diagonal", "Gaussian", eps=dict(u=1.0, x=1.0))                  # unknown factor
    choice = resolve_kernel(KernelSpec("divfree", "Gaussian", eps=dict(u=3, p=4, t=5)), 2, 0.05)
    assert choice.search is None and choice.eps == dict(u=3.0, p=4.0, t=5.0)


# ---------------------------------------------------------------------------
# Shape-parameter search
# ---------------------------------------------------------------------------
def test_search_excludes_breakdowns_and_picks_the_smallest_final_residual(tmp_path, monkeypatch):
    make = stokes_problem_factory(n=12)
    spec = KernelSpec("diagonal", "Gaussian", search=dict(u=[0.4, 2.0, 3.0], p=[2.0]))
    kwargs = dict(make_problem=make, M_max=200, rule="geometric", greedy_options=dict(pivot_tol=1e-12),
                  cache_key=dict(n=12), verbose=False)
    path = tmp_path / "search.json"
    choice = resolve_kernel(spec, 2, 1.0, time=False, cache=str(path), **kwargs)
    search = choice.search
    assert [e.eps["u"] for e in search.entries] == [0.4, 2.0, 3.0]
    flat = search.entries[0]
    assert flat.termination in sp.BREAKDOWN and not flat.admissible   # very flat Gaussian breaks down
    admissible = [e for e in search.entries if e.admissible]
    assert admissible and search.best is min(admissible, key=lambda e: e.res_all)
    assert choice.eps == search.best.eps and choice.kernel.velocity.profile.ep == search.best.eps["u"]
    # final Res of the chosen run is what the search compared
    rerun = CyclicGreedy(make(choice.kernel), "geometric", M_max=200).run()
    assert rerun.records[-1]["res_all"] == pytest.approx(search.best.res_all, rel=1e-8)
    assert "excluded" in search.table() and "*" in search.table()
    # the cache is reused for the same settings and ignored for others
    monkeypatch.setattr(sp, "search_shape_parameters", lambda *a, **k: pytest.fail("search rerun"))
    again = resolve_kernel(spec, 2, 1.0, time=False, cache=str(path), **kwargs)
    assert again.eps == choice.eps and again.search.best.res_all == pytest.approx(search.best.res_all)
    loaded = ShapeSearchResult.load(str(path))
    assert [e.termination for e in loaded.entries] == [e.termination for e in search.entries]
    called = []
    monkeypatch.setattr(sp, "search_shape_parameters", lambda *a, **k: called.append(1) or search)
    resolve_kernel(spec, 2, 1.0, time=False, cache=str(path), **dict(kwargs, M_max=150))
    assert called


def test_search_needs_a_problem_and_raises_if_everything_breaks_down():
    spec = KernelSpec("diagonal", "Gaussian", search=dict(u=[0.4], p=[0.4]))
    with pytest.raises(ValueError):
        resolve_kernel(spec, 2, 1.0, time=False)
    with pytest.raises(RuntimeError):
        resolve_kernel(spec, 2, 1.0, time=False, make_problem=stokes_problem_factory(n=12), M_max=400,
                       rule="geometric", verbose=False)
    with pytest.raises(ValueError):                 # eps_p grid missing
        spec_missing = KernelSpec("diagonal", "Gaussian", search=dict(u=[1.0]))
        resolve_kernel(spec_missing, 2, 1.0, time=False, make_problem=stokes_problem_factory(), M_max=10)


def test_search_with_a_kernel_builder():
    """build_kernel replaces spec.build (e.g. for W = Phi_diff); the spec only gives grids and labels."""
    import differential_kernel as DK
    import kernels

    built = []

    def build(eps):
        built.append(dict(eps))
        velocity = DK.VELOCITY_KERNELS["divfree_diff"](kernels.GaussianProfile(2, eps["u"]))
        pressure = kernels.RadialScalarKernel(kernels.GaussianProfile(2, eps["p"]))
        return kernels.VelocityPressureKernel(velocity, pressure, None, nu=1.0)

    spec = KernelSpec("DIFF", "Gaussian", search=dict(u=[2.0, 3.0], p=[2.0]))
    choice = resolve_kernel(spec, 2, 1.0, time=False, make_problem=stokes_problem_factory(n=10), M_max=40,
                            verbose=False, build_kernel=build)
    assert [e.eps for e in choice.search.entries] == [dict(u=2.0, p=2.0), dict(u=3.0, p=2.0)]
    assert built[-1] == choice.eps and isinstance(choice.kernel.velocity, DK.VELOCITY_KERNELS["divfree_diff"])
    assert choice.search.settings["spec"]["velocity"] == "DIFF"
    fixed = resolve_kernel(KernelSpec("DIFF", "Gaussian", eps=dict(u=2.5, p=2.0)), 2, 1.0, time=False,
                           build_kernel=build)
    assert built[-1] == dict(u=2.5, p=2.0) and fixed.kernel.velocity.profile.ep == 2.5


def test_validation_points_lie_off_the_grid_in_their_regions():
    XL, XB = grids.random_box([0, 0], [1, 1], 50, 20, seed=3)
    assert XL.shape == (50, 2) and XB.shape == (20, 2)
    assert np.all((XL > 0) & (XL < 1))
    assert np.all(np.any((XB == 0) | (XB == 1), axis=1))
    VL, VB, VB0 = grids.random_space_time_cylinder([-1], [1], 40, 10, 15, t_max=2.0, t_min=0.0, seed=3)
    assert VL.shape == (40, 2) and VB.shape == (10, 2) and VB0.shape == (15, 2)
    assert np.all((VL[:, 0] > 0) & (VL[:, 0] <= 2) & (np.abs(VL[:, 1]) < 1))
    assert np.all((VB[:, 0] > 0) & (VB[:, 0] <= 2) & (np.abs(VB[:, 1]) == 1))
    assert np.all(VB0[:, 0] == 0) and np.all(np.abs(VB0[:, 1]) <= 1)
    again = grids.random_space_time_cylinder([-1], [1], 40, 10, 15, t_max=2.0, t_min=0.0, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip((VL, VB, VB0), again))
    # d = 2: lateral points on the boundary of the square
    _, VB2, VB02 = grids.random_space_time_cylinder([0, 0], [1, 1], 5, 30, 7, t_max=1.0, seed=4)
    assert VB2.shape == (30, 3) and VB02.shape == (7, 3)
    assert np.all(np.any((VB2[:, 1:] == 0) | (VB2[:, 1:] == 1), axis=1))


def test_random_points_by_arc_length():
    XL, XB, XB0 = grids.random_space_time_by_length([-1], [1], 300, 120, t_max=1.0, seed=2)
    assert XL.shape == (300, 2) and len(XB) + len(XB0) == 120 and XB.shape[1] == XB0.shape[1] == 2
    assert np.all((XL[:, 0] > 0) & (XL[:, 0] <= 1) & (np.abs(XL[:, 1]) < 1))
    assert np.all((XB[:, 0] >= 0) & (XB[:, 0] <= 1) & (np.abs(XB[:, 1]) == 1))
    assert np.all(XB0[:, 0] == 0) and np.all(np.abs(XB0[:, 1]) <= 1)
    assert 0 < len(XB0) < 120                      # arc lengths 2 (t = 0) and 2 (x = +-1)
    again = grids.random_space_time_by_length([-1], [1], 300, 120, t_max=1.0, seed=2)
    assert all(np.array_equal(a, b) for a, b in zip((XL, XB, XB0), again))
    with pytest.raises(ValueError):
        grids.random_space_time_by_length([0, 0], [1, 1], 10, 10, t_max=1.0)


def test_search_with_a_validation_set_picks_the_smallest_validation_residual(tmp_path, monkeypatch):
    make = stokes_problem_factory(n=10)
    VL, VB = grids.random_box([0, 0], [1, 1], 200, 80, seed=5)
    make_val = lambda kernel: StokesGreedyProblem(kernel, zeros(2), stokes_u, VL, VB)
    spec = KernelSpec("diagonal", "Gaussian", search=dict(u=[2.0, 3.0, 5.0], p=[2.0, 4.0]))
    kwargs = dict(make_problem=make, M_max=120, rule="fgreedy", cache_key=dict(n=10), verbose=False,
                  make_validation=make_val, validation_key=dict(n=[200, 80], seed=5))
    path = tmp_path / "search.json"
    choice = resolve_kernel(spec, 2, 1.0, time=False, cache=str(path), **kwargs)
    search = choice.search
    admissible = [e for e in search.entries if e.admissible]
    assert all(e.validated and np.isfinite(e.res_val_all) for e in admissible)
    assert search.best is min(admissible, key=lambda e: e.res_val_all)
    # Res_V is the training residual of the final s_k on the validation points
    run = CyclicGreedy(make(choice.kernel), "fgreedy", M_max=120).run()
    val = training_residuals(make_val(choice.kernel), run.approximation)
    assert val["res_all"] == pytest.approx(search.best.res_val_all, rel=1e-8)
    assert "Res_V" in search.table() and search.settings["validation"] == dict(n=[200, 80], seed=5)
    # the cache keeps Res_V and is reused only for the same validation set
    monkeypatch.setattr(sp, "search_shape_parameters", lambda *a, **k: pytest.fail("search rerun"))
    again = resolve_kernel(spec, 2, 1.0, time=False, cache=str(path), **kwargs)
    assert again.search.best.res_val_all == pytest.approx(search.best.res_val_all)
    called = []
    monkeypatch.setattr(sp, "search_shape_parameters", lambda *a, **k: called.append(1) or search)
    resolve_kernel(spec, 2, 1.0, time=False, cache=str(path), **dict(kwargs, validation_key=dict(seed=6)))
    resolve_kernel(spec, 2, 1.0, time=False, cache=str(path),
                   **{k: v for k, v in kwargs.items() if k not in ("make_validation", "validation_key")})
    assert len(called) == 2
