"""Smoke tests of the full-collocation experiments (examples/collocation/<pde>/) on reduced settings,
for both generator families: every script runs end to end and writes its figures, and the shared
driver (examples/common/collocation_model.py) agrees with the solvers and error measures of src/."""

import numpy as np
import pytest

import burgers_chen
import burgers_chen_table
import collocation_model as cm
import stokes_collocation
import taylor_green_collocation
from flow_problems import BurgersSine, StokesPolynomial, TaylorGreen

FAMILIES = ["Gaussian", "Matern"]


@pytest.fixture
def configure(monkeypatch, tmp_path):
    """Override settings of an experiment module; figures go to tmp_path."""
    def set_settings(module, **settings):
        settings = dict(save_figures=True, output_dir=str(tmp_path), **settings)
        for name, value in settings.items():
            assert hasattr(module, name), f"{module.__name__} has no setting '{name}'"
            monkeypatch.setattr(module, name, value)
    return set_settings


def figures(tmp_path):
    return sorted(p.name for p in tmp_path.glob("*.png"))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def test_kernels_match_greedy_conventions():
    k = cm.build_kernel(2, "Matern", 1.0, 1.0, "DIFF", eps_p=2.0)
    assert k.velocity.profile.tau == 4.5 and k.pressure.profile.tau == 4.5     # C^6 for Phi_diff
    k = cm.build_kernel(2, "Matern", 1.0, 1.0, "DIV", eps_p=2.0, eps_t=3.0)
    assert k.velocity.profile.tau == 3.5 and k.pressure.profile.tau == 3.5 and k.divergence_free
    assert k.time_kernel.dim == 1 and k.time_kernel.ep == 3.0
    k = cm.build_kernel(1, "Gaussian", 20.0, 0.02, eps_t=3.0)
    assert not k.has_pressure and k.has_time and k.velocity.profile.ep == 20.0
    with pytest.raises(ValueError):
        cm.build_kernel(1, "Gaussian", 1.0, 1.0, "DIV")


def test_test_sets_are_the_greedy_meshes():
    ts = BurgersSine().test_set(60, 60)
    assert ts.points.shape == (3600, 2) and ts.points[:, 0].min() == 0 and ts.points[:, 0].max() == 1
    assert np.allclose(np.unique(ts.points[:, 1]), np.linspace(-1, 1, 60))
    assert StokesPolynomial().test_set(10).points.shape == (100, 2)
    assert TaylorGreen().test_set(5, 3).points.shape == (75, 3)


def test_iterate_errors_equal_model_errors():
    """The Gauss--Newton iterate errors (evaluation matrix) at the last iterate are the final errors;
    the absolute RMS equals Err_u times the reference norm."""
    p = BurgersSine()
    errors = cm.CollocationErrors(p.test_set(20, 10), lambda X: p.reference_at(X, 0.1))
    XL, XB, XB0 = p.collocation_points(12, 6)
    kernel = cm.build_kernel(1, "Matern", 4.0, 0.1, eps_t=8.0)
    for max_bytes in (2 ** 29, 0):                           # matrix and direct evaluation
        errors.max_bytes, errors._model = max_bytes, None
        run = cm.solve_navier_stokes(kernel, p.zero, p.zero, p.u0_func, XL, XB, XB0, errors,
                                     strategies=("full",), max_iter=50)["full"]
        assert run.ok and run.result.converged and run.residual < 1e-8
        for key in ("err_u", "err_rms", "err_max"):
            assert run.history(key)[-1] == pytest.approx(run.errors[key], rel=1e-8)
        assert run.errors["err_rms"] == pytest.approx(run.errors["err_u"] * errors.u_ref_norm)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("sampling", ["random", "uniform"])
def test_burgers_chen(configure, tmp_path, family, sampling):
    eps_u, eps_t = {"Gaussian": (6.0, 5.0), "Matern": (4.0, 8.0)}[family]
    configure(burgers_chen, nu=0.1, family=family, sampling=sampling, M=400, M_interior=330, n_space=16,
              n_time=8, max_iter=60, n_test=20, n_test_t=10, n_plot_x=41, n_plot_t=11,
              eps_u=eps_u, eps_t=eps_t)
    runs = burgers_chen.run()
    assert set(runs) == {"full", "armijo"}
    for r in runs.values():
        assert r.ok and r.errors["err_u"] < 0.1
        assert len(r.iterates) == r.n_iter + 1
    assert np.allclose(runs["full"].model.velocity(runs["full"].points["B"]), 0.0, atol=1e-6)
    assert len(figures(tmp_path)) == 3


def test_burgers_chen_table(configure, tmp_path):
    configure(burgers_chen_table, nu=0.1, M_values=(150, 300), n_draws=2, eps_u=7.0, eps_t=3.0,
              max_iter=60, n_test=20, n_test_t=10)
    table, rows = burgers_chen_table.run()
    assert set(table) == {150, 300} and len(rows) == 4
    assert all(np.isfinite(t["rms"]).all() for t in table.values())
    assert np.mean(table[300]["rms"]) < np.mean(table[150]["rms"])
    assert len(figures(tmp_path)) == 1 and len(list(tmp_path.glob("*.csv"))) == 1


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kernel", ["DIAG", "DIFF", "DIV"])
def test_stokes_collocation(configure, tmp_path, family, kernel):
    configure(stokes_collocation, family=family, kernel=kernel, n=7, n_test=15, n_plot=21,
              eps_u=stokes_collocation.shape_parameters[family, kernel][0],
              eps_p=stokes_collocation.shape_parameters[family, kernel][1])
    run = stokes_collocation.run()
    assert run.ok and run.residual < 1e-6 and run.errors["err_u"] < 0.1
    if kernel != "DIAG":
        assert run.errors["err_div"] < 1e-7
    assert len(figures(tmp_path)) == 1


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kernel", ["DIAG", "DIV"])
@pytest.mark.parametrize("strategy", ["full", "armijo"])
def test_taylor_green_collocation(configure, tmp_path, family, kernel, strategy):
    eps_u, eps_p, eps_t = (3.0, 3.0, 2.0) if family == "Gaussian" else (3.0, 6.0, 4.0)
    configure(taylor_green_collocation, family=family, kernel=kernel, strategy=strategy, eps_u=eps_u,
              eps_p=eps_p, eps_t=eps_t, n_space=5, n_time=3, n_test=6, n_test_t=3, n_curve_t=5, n_plot=15)
    run = taylor_green_collocation.run()
    assert run.ok and run.result.converged and run.residual < 1e-8
    assert len(run.iterates) == run.n_iter + 1
    if kernel == "DIV":
        assert run.errors["err_div"] < 1e-8
    assert len(figures(tmp_path)) == 4
