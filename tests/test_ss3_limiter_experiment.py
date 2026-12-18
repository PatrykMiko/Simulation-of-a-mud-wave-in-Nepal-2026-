"""Checks for the matched SCIDDICA-SS3 experiment."""
from types import SimpleNamespace

import numpy as np
import pytest

from sciddica_ss3 import limiter_experiment as experiment


def test_square_footprint_masks_unknown_and_release_and_counts_uncovered_pixels():
    # Pixel 0 is excluded. Pixel 3 is mapped but outside the solver grid.
    grid = ({"cellsize": 30}, None, np.array([True, True, True, False]),
            np.array([0, 1, 1, 0]), np.array([False, True, False, True]),
            np.array([False, True, True, True]))
    scores = experiment.footprint(np.array([True, True]), grid)
    assert scores == pytest.approx(dict(iou=1/3, overlap_km2=0.0009,
                                        missed_km2=0.0009, excess_km2=0.0009))


def test_pair_requires_identical_release_scale(tmp_path):
    settings = dict(model_parameters={"limit_transfers": True}, release_scale=1.,
                    simulated_time_s=2.)
    wrong = dict(settings, model_parameters={"limit_transfers": False}, release_scale=1.1)
    for name in ("settings", "diagnostics"):
        experiment.save_json(tmp_path / f"{name}.json", wrong)
    with pytest.raises(ValueError, match="mismatched parameters"):
        experiment.assess(tmp_path, settings, None, None, False)


def test_all_steps_and_saved_frames_are_distinct(tmp_path):
    settings = dict(model_parameters={"limit_transfers": False}, release_scale=1.,
                    simulated_time_s=2.)
    experiment.save_json(tmp_path / "settings.json", settings)
    experiment.save_json(tmp_path / "diagnostics.json", dict(
        settings, square_iou=1., dynamics=[{}], largest_five_step_alternation={},
        max_depth_outside_release_m=0.3, volume_balance={}))
    np.savez(tmp_path / "frames.npz", frame_times=[0., 2.], frame_offsets=[0, 0, 1],
             frame_indices=[0], max_thickness=[0.3, 0.1])
    scene = SimpleNamespace(domain=np.ones(2, dtype=bool))
    grid = ({"cellsize": 30}, None, scene.domain, np.arange(2),
            np.array([True, False]), scene.domain)
    pytest.importorskip("sciddica_ss3_cpp")
    result, times, series = experiment.assess(tmp_path, settings, scene, grid, False)
    np.testing.assert_array_equal(times, [0., 2.])
    np.testing.assert_array_equal(series, [0., 1.])
    assert result["saved_frames"]["iou"] == 1.
    assert result["all_steps"]["iou"] == 0.5
    assert result["flat_bed"]["ring_receiver_m"][1] > 599.


def test_flat_bed_receiver_with_limiter():
    pytest.importorskip("sciddica_ss3_cpp")
    traces = experiment.flat_bed(True)
    np.testing.assert_allclose(traces["pair_receiver_m"][1:], 50.)
    assert traces["ring_receiver_m"][1] == pytest.approx(600 / 7)
