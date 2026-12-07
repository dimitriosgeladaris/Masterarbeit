"""Smoke tests: every flow example runs end to end (figures and videos) on a reduced configuration,
for both radial generators of the thesis (Gaussian and Matern of minimal order)."""

import os

import pytest

import burgers_1d
import burgers_gn_comparison
import flow_plots
import navier_stokes_2d_taylor_green as tg
import stokes_2d

GENERATORS = ["Gaussian", "Matern"]


@pytest.fixture
def configure(monkeypatch, tmp_path):
    """Override settings of an example module; figures and videos go to tmp_path."""
    monkeypatch.setattr(flow_plots, "FIG_DIR", str(tmp_path))

    def set_settings(module, **settings):
        for name, value in settings.items():
            assert hasattr(module, name), f"{module.__name__} has no setting '{name}'"
            monkeypatch.setattr(module, name, value)

    return set_settings


def written(directory, *names):
    """True if every figure/video exists for every generator (videos may be .mp4 or .gif)."""
    def exists(name):
        if "." in name:
            return os.path.getsize(directory / name) > 0
        return any((directory / f"{name}.{ext}").exists() for ext in ("mp4", "gif"))
    return all(exists(flow_plots.figure_name(base, g) + ext)
               for g in GENERATORS for base, ext in (os.path.splitext(n) for n in names))


SMALL_BURGERS = dict(n_space=16, n_time=8, verify_reference=False, generators=GENERATORS,
                     shape_parameters={"Gaussian": dict(ep_time=5.0, ep_space=6.0),
                                       "Matern": dict(ep_time=8.0, ep_space=4.0)},
                     N_eval_x=30, N_eval_t=6, N_pred_x=41, N_pred_t=11)


def test_stokes_example(configure, tmp_path):
    configure(stokes_2d, n=8, N_eval=15, N_pred=31, generators=GENERATORS,
              shape_parameters={"Gaussian": dict(ep_space=2.0, ep_pressure=2.0),
                                "Matern": dict(ep_space=0.5, ep_pressure=2.0)})
    errors = stokes_2d.run()
    for g in GENERATORS:
        assert errors[g]["divfree"]["divergence_max"] < 1e-7
        assert errors[g]["diagonal"]["velocity"] < 2e-2 and errors[g]["divfree"]["velocity"] < 2e-2
    assert written(tmp_path, "stokes_2d_solution.png", "stokes_2d_errors.png")


def test_burgers_example(configure, tmp_path):
    configure(burgers_1d, **SMALL_BURGERS)
    out = burgers_1d.run()
    for g in GENERATORS:
        assert out[g]["full"]["result"].termination == "converged"
        assert out[g]["armijo"]["result"].converged
        assert out[g]["full"]["error"] < {"Gaussian": 5e-2, "Matern": 1e-1}[g]   # 16 x 8 grid
    assert written(tmp_path, "burgers_1d_solution.png", "burgers_1d_convergence.png",
                   "burgers_1d_solution")


def test_burgers_gn_comparison(configure, tmp_path):
    configure(burgers_1d, **SMALL_BURGERS)
    configure(burgers_gn_comparison, viscosities=[0.1, 0.05], max_iter=200, verify_reference=False)
    studies, linesearches = burgers_gn_comparison.run()
    for g in GENERATORS:
        for nu, runs in studies[g].items():
            assert runs["full"]["result"].termination == "converged"
            if runs["armijo"]["result"].converged:                  # same minimizer as full steps
                assert runs["armijo"]["dz"] < 1e-5
            assert linesearches[g][nu]["ratio"].min() < 1.0          # Delta_0 is a descent direction
    assert written(tmp_path, "burgers_gn_comparison_histories.png", "burgers_gn_comparison_summary.png",
                   "burgers_gn_comparison_solutions")


def test_taylor_green_example(configure, tmp_path):
    configure(tg, n_space=5, n_time=3, generators=GENERATORS,
              shape_parameters={"Gaussian": dict(ep_time=2.0, ep_space=3.0, ep_pressure=3.0),
                                "Matern": dict(ep_time=4.0, ep_space=3.0, ep_pressure=6.0)},
              N_eval=8, N_eval_t=3, N_pred=15, N_pred_t=7)
    out = tg.run()
    for g in GENERATORS:
        for (kernel_name, _), run in out[g].items():
            assert run["result"].converged
            assert max(run["residuals"].values()) < 1e-8
            if kernel_name == "divfree":
                assert run["divergence_max"] < 1e-8
    assert written(tmp_path, "tg_solution.png", "tg_errors_time.png", "tg_error_maps.png",
                   "tg_convergence.png", "tg_solution")
