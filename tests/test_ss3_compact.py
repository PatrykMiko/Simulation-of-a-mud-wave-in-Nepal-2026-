"""Regression tests for the active-cell backend and cumulative footprint."""
import numpy as np
import pytest

from sciddica_ss3 import ModelParameters, SciddicaSS3



@pytest.mark.parametrize("fp32", [True, False])
def test_compact_matches_dense_across_windows_and_outlets(fp32):
    pytest.importorskip("sciddica_ss3_cpp")
    r, q = np.indices((36, 55))
    altitude = 100. - q * 2. + r * 0.1
    domain = (q < 53) & (r != 16)
    outlet = (q == 53)
    h = np.zeros_like(altitude)
    h[0, 0] = 50
    h[-1, 52] = 80
    h[13:16, 20:23] = 28
    models = [SciddicaSS3(altitude, h, domain * 0.8, ModelParameters(pc=5),
                          use_cpp=True, use_float32=fp32, cpp_threads=1,
                          compact=flag, domain=domain, outlet=outlet, water_level=10.)
              for flag in (False, True)]
    dense, packed = models
    for _ in range(14):
        for model in models:
            model.step()
        for name, array in vars(dense.state).items():
            np.testing.assert_allclose(getattr(packed.state, name), array, rtol=2e-6, atol=1e-8)
        assert packed.mass_lost == pytest.approx(dense.mass_lost, rel=2e-6)
        assert packed.escaped_volume == pytest.approx(dense.escaped_volume, rel=2e-6)
    assert packed.escaped_volume > 0


def test_common_iou_series_counts_repeated_wetting_and_domain_edges_once():
    from sciddica_ss3.outputs import square_iou_series
    # Two mapped pixels share one hexagon. The last mapped pixel is outside
    # the model domain. The first pixel is the excluded source.
    comparison = (None, None, np.array([1, 1, 1, 1, 0], bool), np.array([0, 1, 1, 2, 3]),
                  np.array([1, 1, 1, 0, 1], bool), np.array([0, 1, 1, 1, 1], bool))
    values = square_iou_series(comparison, np.array([0, 1, 1, 2, 3, 5]), [0, 1, 2, 6])
    np.testing.assert_allclose(values, [0, 2/3, 2/4])


def test_packed_depth_check_follows_appended_indices():
    from types import SimpleNamespace
    from sciddica_ss3.final import DepthCheck

    check = DepthCheck(SimpleNamespace(domain=np.ones((1, 3), bool)))
    for i, h in enumerate([99, 1, 80, 2, 100]):
        ids = None if not i else np.array([2, 0, 1][:min(i, 3)])
        check.observe(SimpleNamespace(time=i, thickness=np.array([[0, 0, h]]), active_indices=ids))
    assert check.worst["gap_m"] == 78
    assert check.worst["col"] == 2
