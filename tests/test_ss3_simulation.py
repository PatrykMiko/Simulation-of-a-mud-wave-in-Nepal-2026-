"""Scene conversion, absorbing outlets, and convergence behavior."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sciddica_ss3 import SciddicaSS3, ModelParameters
from sciddica_ss3 import simulation as o


def scene():
    z = np.ones((5, 6)) * 100
    h = np.zeros_like(z)
    h[2, 2] = .1
    return o.NepalScene(z, h, np.zeros_like(z), np.ones_like(z, dtype=bool),
                       h > 0, 10, None, 10, '')


def test_peak_includes_initial_release_and_ignores_unknown(monkeypatch):
    s = scene()
    evaluation = s.domain.copy()
    evaluation[0, 0] = False
    s = replace(s, evaluation_mask=evaluation)
    def step(m):
        m.thickness[:] = 0
        m.thickness[0, 0] = 1  # Unobserved flow is not a false positive.
        m.time += m.params.pt
        m.steps_completed += 1
    monkeypatch.setattr(SciddicaSS3, 'step', step)
    m = o.run_model(s, ModelParameters(pc=10), steps=1, use_cpp=False, use_numba=False)
    assert not m.thickness[2, 2]
    assert o.score_footprint(s, o.peak_footprint(m)) == 1
    assert m.run_diagnostics['termination_reason'] == 'steps'


def test_internal_redistribution_is_not_convergence(monkeypatch):
    s = scene()
    s.thickness[:] = 1
    def step(m):
        m.thickness[2, 2] = 1.5 if m.steps_completed % 2 == 0 else .5
        m.thickness[2, 3] = 2 - m.thickness[2, 2]
        m.steps_completed += 1
        m.time += m.params.pt
    monkeypatch.setattr(SciddicaSS3, 'step', step)
    m = o.run_model(s, ModelParameters(), max_steps=5, check_every=1, stable_window=2,
                    use_cpp=False, use_numba=False)
    assert m.run_diagnostics['termination_reason'] == 'max_steps'
    assert m.steps_completed == 5
    assert m.run_diagnostics['checks'][-1]['thickness_change'] > 0
    assert m.run_diagnostics['checks'][-1]['mass_change'] == 0


def test_stationary_energy_is_not_rest(monkeypatch):
    s = scene()
    def step(m):
        m.kinetic_head[m.thickness > 0] = 1
        m.steps_completed += 1
        m.time += m.params.pt
    monkeypatch.setattr(SciddicaSS3, 'step', step)
    m = o.run_model(s, ModelParameters(), max_steps=5, check_every=1, stable_window=2,
                    use_cpp=False, use_numba=False)
    assert not m.run_diagnostics['converged']


def test_rest_converges_and_reports_final_partial_interval():
    s = scene()
    s.thickness[:] = 0
    m = o.run_model(s, ModelParameters(), max_steps=10, check_every=2, stable_window=2,
                    use_cpp=False, use_numba=False)
    assert m.steps_completed == 4
    assert m.run_diagnostics['converged']
    m = o.run_model(s, ModelParameters(), steps=3, check_every=2, stable_window=2,
                    use_cpp=False, use_numba=False)
    assert [v['steps'] for v in m.run_diagnostics['checks']] == [2, 3]
    assert m.run_diagnostics['termination_reason'] == 'steps'


@pytest.mark.parametrize('cpp', [False, True])
@pytest.mark.parametrize('shape', [(5, 7), (25, 27)])
def test_outlets_drain_mass_and_closed_cells_cannot_receive(cpp, shape):
    if cpp:
        pytest.importorskip('sciddica_ss3_cpp')
    z = np.zeros(shape); z[:, :3] = 100
    h = np.zeros_like(z); h[2, 2] = 5
    domain = np.zeros_like(z, dtype=bool); domain[:, :3] = True
    outlet = ~domain
    kwargs = dict(params=ModelParameters(pc=1), domain=domain, use_cpp=cpp, use_numba=False, cpp_threads=1)
    m = SciddicaSS3(z, h, np.zeros_like(z), outlet=outlet, **kwargs)
    initial = m.total_volume()
    for _ in range(8):
        m.step()
        assert not m.thickness[outlet].any()
        assert not m.kinetic_head[outlet].any()
    assert m.escaped_volume > 0
    assert m.total_volume() + m.escaped_volume == pytest.approx(initial, rel=1e-6)
    closed = SciddicaSS3(z, h, np.zeros_like(z), **kwargs)
    for _ in range(8):
        closed.step()
    assert not closed.thickness[outlet].any()
    assert closed.total_volume() == pytest.approx(initial, rel=1e-6)


def test_converter_preserves_unknown_mask_and_distinguishes_outlets(tmp_path, monkeypatch):
    from ravaflow_tools import to_ss3 as c
    z = np.ones((9, 9)) * 100
    z[[0, -1], :] = 0; z[:, [0, -1]] = 0
    z[4, 4] = 0  # Interior missing DEM must not become a drain.
    h = np.zeros_like(z); h[2, 2] = 1
    ref = np.zeros_like(z); ref[z == 0] = -1; ref[2, 2] = 1; ref[3, 3] = -1
    arrays = dict(elevation=z, release_height=h, entrainment_height=np.zeros_like(z), reference_extent=ref)
    meta = dict(ncols=9, nrows=9, cellsize=10., xll=0., yll=0., nodata=-9999.)
    for name in arrays:
        (tmp_path / f'{name}.tif').touch()
    monkeypatch.setattr(c.check_inputs, 'check_inputs', lambda *a, **k: SimpleNamespace(ok=True, print=lambda: None))
    monkeypatch.setattr(c.M, 'read_raster', lambda path: (arrays[path.stem], meta.copy()))
    with pytest.raises(ValueError, match='Zero elevations'):
        c.convert(tmp_path, tmp_path / 'ambiguous', pc=3)
    c.convert(tmp_path, tmp_path / 'out', pc=3, fill_value=0, boundary='open', outlet_west_of=10)
    s = o.load_nepal_scene(data_dir=tmp_path / 'out')
    r, q = np.indices(s.domain.shape)
    meta_out = __import__("json").loads((tmp_path / "out" / "ss3_meta.json").read_text())["meta"]
    east = meta_out["origin_e"] + np.sqrt(3) * s.pc * (q + .5*r)
    assert np.all(east[s.outlet] <= 10)
    assert np.any(s.outlet)
    assert np.any(~s.domain & ~s.outlet)
    assert np.any(s.domain & ~s.evaluation_mask)
    assert not np.any(s.reference & ~s.evaluation_mask)
    assert not np.any(s.domain & s.outlet)
    assert np.all(s.altitude[s.domain] == pytest.approx(100))
    c.convert(tmp_path, tmp_path / 'closed', pc=3, fill_value=0)
    closed = o.load_nepal_scene(data_dir=tmp_path / 'closed')
    assert not closed.outlet.any()
    assert np.all(closed.altitude[~closed.domain] > closed.altitude[closed.domain].max())
    with pytest.raises(ValueError, match="does not touch"):
        c.convert(tmp_path, tmp_path / 'bad', pc=3, fill_value=0,
                  boundary='open', outlet_west_of=-100)



@pytest.mark.parametrize('kwargs', [{'check_every': 0}, {'stable_window': 0}, {'max_steps': 0}, {'stable_tolerance': float('nan')}])
def test_invalid_stopping_arguments(kwargs):
    with pytest.raises(ValueError):
        o.run_model(scene(), ModelParameters(), **kwargs)


def test_open_boundary_requires_explicit_outlet(tmp_path):
    from ravaflow_tools.to_ss3 import convert
    with pytest.raises(ValueError, match="explicit finite"):
        convert(tmp_path, tmp_path / 'out', boundary='open')
