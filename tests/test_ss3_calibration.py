"""Calibration contracts, absorbing outlets, and convergence behavior."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import optuna
import pytest

from sciddica_ss3 import SciddicaSS3, ModelParameters
from sciddica_ss3 import optimize as o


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


def test_dry_search_has_no_inactive_water_parameters():
    for wet in (False, True):
        study = optuna.create_study()
        trial = study.ask()
        o.params_from_trial(trial, pc=45, wet=wet)
        assert ('pml' in trial.params) == wet
        assert ('pwr' in trial.params) == wet


def test_local_search_bounds_centered_on_saved_trial(tmp_path, monkeypatch):
    import hashlib
    import json

    s = scene()
    digest = hashlib.sha256()
    for array in (s.altitude, s.thickness, s.soil_depth, s.domain,
                  s.reference, s.evaluation_mask, s.outlet):
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    center = {
        'adh': .018, 'pf': .16, 'pmt': .97, 'per': .18, 'ptd': .225,
        'ped': .333, 'shift_friction': .102, 'release_scale': 1.154,
        'alpha_scale': .263,
    }
    source = tmp_path / 'best_parameters.json'
    source.write_text(json.dumps({
        'sampled_parameters': center,
        'calibration_contract': {'data_sha256': digest.hexdigest()},
    }))
    monkeypatch.setattr(o, 'load_nepal_scene', lambda *a, **k: s)
    study = o.optimize_nepal(
        storage=None, study_name='local-neighborhood', n_trials=0,
        local_search_from=source, output_dir=tmp_path / 'output',
        use_cpp=False, use_numba=False,
    )

    queued = study.trials[0]
    assert queued.state == optuna.trial.TrialState.WAITING
    assert queued.system_attrs['fixed_params'] == center
    contract = study.user_attrs['calibration_contract']
    assert contract['local_search']['center'] == center
    assert contract['local_search']['neighborhood_fraction'] == .1


def test_local_parameter_distribution_uses_requested_bounds():
    trial = optuna.create_study().ask()
    o.params_from_trial(trial, pc=45, local_bounds={'adh': (.017, .019)})
    assert trial.distributions['adh'].low == .017
    assert trial.distributions['adh'].high == .019
    assert trial.distributions['pf'].low == 0
    assert trial.distributions['pf'].high == .5


def test_study_contract_rejects_changed_data_and_legacy_trials(tmp_path, monkeypatch):
    s = scene()
    monkeypatch.setattr(o, 'load_nepal_scene', lambda *a, **k: s)
    storage = 'sqlite:///' + str(tmp_path / 'study.db')
    o.optimize_nepal(storage=storage, n_trials=0)
    s.altitude[0, 0] += 1
    with pytest.raises(ValueError, match='contract'):
        o.optimize_nepal(storage=storage, n_trials=0)
    legacy = optuna.create_study(storage=storage, study_name='legacy')
    legacy.optimize(lambda t: .5, n_trials=1)
    with pytest.raises(ValueError, match='contract'):
        o.optimize_nepal(storage=storage, study_name='legacy', n_trials=0)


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


def test_inertia_search_includes_default_and_zero_inertia():
    study = optuna.create_study()
    trial = study.ask()
    o.params_from_trial(trial, pc=45)
    distribution = trial.distributions['alpha_scale']
    assert distribution.low <= 0.0
    assert distribution.low <= ModelParameters().alpha_scale <= distribution.high


def test_parallel_storage_and_empty_path(tmp_path):
    with pytest.raises(ValueError, match='Parallel trials'):
        o.resolve_storage('sqlite:///' + str(tmp_path / 'study.db'), 2)
    with pytest.raises(ValueError, match='file path'):
        o.resolve_storage('journal://', 2)
    storage = o.resolve_storage('journal://' + str(tmp_path / 'study.journal'), 2)
    assert isinstance(storage, optuna.storages.JournalStorage)


def test_interrupted_simulation_is_not_scored(tmp_path, monkeypatch):
    import threading
    stop = threading.Event()
    def step(model):
        model.steps_completed += 1
        stop.set()
    monkeypatch.setattr(SciddicaSS3, 'step', step)
    objective = o.make_objective(scene(), output_dir=tmp_path, use_cpp=False,
                                use_numba=False, stop_event=stop)
    trial = optuna.create_study().ask()
    with pytest.raises(optuna.TrialPruned):
        objective(trial)
    assert trial.user_attrs['termination_reason'] == 'interrupted'
    assert trial.user_attrs['steps_completed'] == 1
    assert 'iou' not in trial.user_attrs


def test_export_completed_parameters(tmp_path):
    import json
    study = optuna.create_study(direction='maximize')
    trial = study.ask()
    config = o.params_from_trial(trial, pc=10)
    trial.set_user_attr('release_scale', 1.25)
    study.tell(trial, .4)
    study.ask()  # An unfinished trial must not replace the completed best.
    path = o.export_best_parameters(study, scene(), tmp_path, {'version': 'test'})
    payload = json.loads(path.read_text())
    assert payload['trial_number'] == 0
    assert payload['release_scale'] == 1.25
    assert payload['model_parameters']['alpha_scale'] == config.params.alpha_scale
    assert payload['model_parameters']['air']['ptd'] == config.params.air.ptd


def test_cli_optimization_routes_without_constructing_simulation(monkeypatch, tmp_path):
    from sciddica_ss3 import cli
    seen = {}
    def optimize(*args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(trials=[])
    monkeypatch.setattr(o, 'optimize_nepal', optimize)
    monkeypatch.setattr(cli, 'make_albano_like', lambda *a, **k: pytest.fail('unused model'))
    assert cli.main(['--optimize', '--data-dir', str(tmp_path), '--n-jobs', '4',
                     '--n-cores', '2', '--no-early-stop']) == 0
    assert seen['cpp_threads'] == 2
    assert seen['n_jobs'] == 4
    assert seen['max_steps'] == o.DEFAULT_MAX_STEPS == 50000
    assert seen['stable_tolerance'] is None
    assert seen['storage'] == o.DEFAULT_STORAGE


def test_dedicated_cli_options(monkeypatch):
    seen = {}
    def optimize(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(trials=[])
    monkeypatch.setattr(o, 'optimize_nepal', optimize)
    assert o.main(['--n-cores', '3', '--startup-trials', '50', '--stable-window', '7']) == 0
    assert seen['cpp_threads'] == 3
    assert seen['startup_trials'] == 50
    assert seen['stable_window'] == 7
    assert seen['max_steps'] == 50000


def test_graceful_interrupt_restores_handler_and_does_not_score(tmp_path, monkeypatch):
    import signal
    monkeypatch.setattr(o, 'load_nepal_scene', lambda *a, **k: scene())
    def step(model):
        model.steps_completed += 1
        signal.raise_signal(signal.SIGINT)
    monkeypatch.setattr(SciddicaSS3, 'step', step)
    previous = signal.getsignal(signal.SIGINT)
    study = o.optimize_nepal(storage=None, n_trials=3, max_steps=5,
                             output_dir=tmp_path, use_cpp=False, use_numba=False)
    assert signal.getsignal(signal.SIGINT) == previous
    assert len(study.trials) == 1
    assert study.trials[0].state == optuna.trial.TrialState.PRUNED
    assert not (tmp_path / 'best_parameters.json').exists()


def test_resume_rejects_changed_step_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(o, 'load_nepal_scene', lambda *a, **k: scene())
    storage = 'journal://' + str(tmp_path / 'study.journal')
    kwargs = dict(storage=storage, n_trials=0, output_dir=tmp_path,
                  use_cpp=False, use_numba=False)
    o.optimize_nepal(max_steps=50000, **kwargs)
    o.optimize_nepal(max_steps=50000, **kwargs)
    with pytest.raises(ValueError, match='contract'):
        o.optimize_nepal(max_steps=60000, **kwargs)
    with pytest.raises(ValueError, match='contract'):
        o.optimize_nepal(max_steps=50000, stable_window=6, **kwargs)
