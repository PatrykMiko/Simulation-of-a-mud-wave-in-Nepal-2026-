"""Conservation and synchronous redistribution on high-head, flat terrain."""
import numpy as np
import pytest

from sciddica_ss3 import ModelParameters, SciddicaSS3


def make_model(h, *, cpp, limit=True, domain=None, fp32=False, **kwargs):
    if cpp:
        pytest.importorskip("sciddica_ss3_cpp")
    h = np.asarray(h, dtype=float)
    model = SciddicaSS3(
        kwargs.pop("altitude", np.zeros_like(h)), h, np.zeros_like(h),
        params=ModelParameters(pc=45, limit_transfers=limit),
        domain=domain, use_cpp=cpp, use_numba=False, use_float32=fp32, **kwargs,
    )
    model.kinetic_head[h > 0] = 300
    return model


@pytest.mark.parametrize("cpp", [False, True])
@pytest.mark.parametrize("fp32", [False, True])
def test_two_cells_do_not_swap_contents_at_every_step(cpp, fp32):
    m = make_model([[100, 0]], cpp=cpp, fp32=fp32)
    for _ in range(10):
        m.step()
        np.testing.assert_allclose(m.thickness, [[50, 50]], atol=1e-5)


@pytest.mark.parametrize("cpp", [False, True])
def test_archived_mode_reproduces_oscillation(cpp):
    m = make_model([[100, 0]], cpp=cpp, limit=False)
    m.step()
    assert m.thickness[0, 1] > 99
    m.step()
    assert m.thickness[0, 0] > 99


@pytest.mark.parametrize("cpp", [False, True])
def test_six_donors_share_capacity_of_one_receiver(cpp):
    domain = np.array([[0, 1, 1], [1, 1, 1], [1, 1, 0]], dtype=bool)
    h = domain * 100.
    h[1, 1] = 0
    m = make_model(h, cpp=cpp, domain=domain)
    start = m.total_volume()
    m.step()
    np.testing.assert_allclose(m.thickness[domain], 600 / 7)
    for _ in range(8):
        m.step()
        assert m.total_volume() == pytest.approx(start)
        assert not m.thickness[~domain].any()


@pytest.mark.parametrize("cpp", [False, True])
def test_limited_transfer_counts_only_actual_water_loss(cpp):
    m = make_model([[100, 0]], altitude=np.array([[1., -1.]]), water_level=0., cpp=cpp)
    start = m.total_volume()
    m.step()
    assert m.mass_lost > 0
    assert m.total_volume() + m.mass_lost == pytest.approx(start)
    assert m.thickness[0, 0] + 1 == pytest.approx(m.thickness[0, 1] - 1)
