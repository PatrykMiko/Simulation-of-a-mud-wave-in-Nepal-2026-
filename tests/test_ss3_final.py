from types import SimpleNamespace

import numpy as np
import pytest

from sciddica_ss3 import final as g


def test_sampling_at_solver_times_uses_wet_depth_weighted_speed():
    spec = g.objective.load()
    obs = g.FirstWave((np.array([0, 0, 0, 0]), np.arange(4)), spec, 120)
    h = np.array([[0.5, 1., 2., 3.]])
    u = np.array([[50., 5., 10., 20.]])
    model = SimpleNamespace(thickness=h, kinetic_head=u**2 / (2 * g.GRAVITY))
    for model.time in range(0, 13, 2):
        obs(model)
    assert [row[0] for row in obs.rows] == [0, 6, 10]
    _, _, wet, depth, numerator = obs.rows[0]
    assert (wet, depth) == (3, 6)
    assert numerator / depth == pytest.approx(85 / 6)


@pytest.fixture(scope="module")
def reconstruction():
    return g.inputs()


def test_archived_inputs_outputs_and_common_grid_iou(reconstruction):
    settings, scene, geo = reconstruction
    params = settings["model_parameters"]
    assert params["limit_transfers"]
    assert 1.5 * np.sqrt(3) * scene.pc**2 == pytest.approx(900.)
    assert settings["simulated_time_s"] / params["pt"] == 20637
    assert 900 * scene.thickness.sum() * settings["release_scale"] == pytest.approx(150386060, rel=1e-6)
    g.verify(settings, scene, geo)


def test_depth_check_detects_repeated_reversals_between_saved_frames():
    check = g.DepthCheck(SimpleNamespace(domain=np.array([[False, True, True]])))
    for i, h in enumerate([2, 745, 3, 730, 1, 0, 0]):
        depth = np.array([[1000 * (i % 2), 999 * (i == 2), h]])
        check.observe(SimpleNamespace(time=2*i, thickness=depth))
    assert check.worst == dict(gap_m=727, end_s=8, row=0, col=2, depths_m=[2, 745, 3, 730, 1])


def test_first_wave_matches_selected_run(reconstruction, tmp_path):
    pytest.importorskip("sciddica_ss3_cpp")
    settings, scene, geo = reconstruction
    # Covers release, Gyirong arrival and the full 60 s speed window.
    short = dict(settings, simulated_time_s=1200.)
    result = g.repeat(tmp_path, short, scene, geo, render=False)
    wave, = result["dynamics"]
    assert wave["arrival_s"] == pytest.approx(880.5, abs=6.)
    assert wave["speed_m_s"] == pytest.approx(38.75, rel=.05)
    assert result["largest_five_step_alternation"]["gap_m"] < 30
    balance = result["volume_balance"]
    assert abs(balance["residual_m3"]) < 1e-5 * balance["initial_m3"]
    with np.load(g.ARCHIVE / "frames.npz") as saved, np.load(tmp_path / "frames.npz") as replay:
        # A float32 release multiplier changes hundreds of initial depths by
        # one rounding unit and measurably changes the later dynamics.
        first = saved["frame_offsets"][1]
        assert replay["frame_offsets"][1] == first
        for field in ("frame_indices", "frame_depth"):
            np.testing.assert_array_equal(replay[field][:first], saved[field][:first])
        n = len(replay["frame_times"])
        np.testing.assert_array_equal(replay["frame_times"], saved["frame_times"][:n])
        stop = saved["frame_offsets"][n]
        comparison = g.square_comparison_grid(scene, geo, g.SOURCE)
        expected = g.square_frame_iou(scene, comparison, [saved["frame_indices"][:stop]])
        assert result["square_iou"] == pytest.approx(expected, abs=.001)
