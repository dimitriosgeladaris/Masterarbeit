"""Smoke test for the Chen et al. Burgers comparison (examples/collocation/burgers_chen.py) on a reduced
configuration, for both radial generators of the thesis."""

import numpy as np
import pytest

import burgers_chen as bc
import flow_plots


@pytest.mark.parametrize("sampling", ["uniform", "random"])
def test_burgers_chen_example(monkeypatch, tmp_path, sampling):
    monkeypatch.setattr(flow_plots, "FIG_DIR", str(tmp_path))
    shapes = {"Gaussian": dict(ep_space=6.0, ep_time=5.0), "Matern": dict(ep_space=4.0, ep_time=8.0)}
    for name, value in dict(nu=0.1, sampling=sampling, n_space=16, n_time=8, M_interior=300,
                            M_boundary=80, generators=["Gaussian", "Matern"], shape_parameters=shapes,
                            max_iter=100, N_eval_x=30, N_eval_t=6, N_pred_x=41, N_pred_t=11,
                            verify_reference=False).items():
        assert hasattr(bc, name)
        monkeypatch.setattr(bc, name, value)
    out = bc.run()
    for generator in ("Gaussian", "Matern"):
        assert set(out[generator]) == {"full", "armijo"}
        assert out[generator]["armijo"]["errors"][-1] < 0.1
        name = flow_plots.figure_name(f"burgers_chen_comparison_{sampling}", generator)
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        name = flow_plots.figure_name(f"burgers_chen_convergence_{sampling}", generator)
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_random_points_on_their_sets(monkeypatch):
    monkeypatch.setattr(bc, "sampling", "random")
    X_L, X_B, X_B0 = bc.collocation_points()
    assert len(X_L) == bc.M_interior and len(X_B) + len(X_B0) == bc.M_boundary
    assert np.all((X_L[:, 0] > 0) & (X_L[:, 0] <= 1) & (np.abs(X_L[:, 1]) <= 1))
    assert np.all(np.abs(X_B[:, 1]) == 1) and np.all((X_B[:, 0] >= 0) & (X_B[:, 0] <= 1))
    assert np.all(X_B0[:, 0] == 0) and np.all(np.abs(X_B0[:, 1]) <= 1)
