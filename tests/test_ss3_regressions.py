"""Behavior, memory-boundary, and concurrent-calibration regressions."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sciddica_ss3 import SciddicaSS3, ModelParameters


def model(n=12, *, cpp=False, f32=False, dense=False, threads=1, numba=False):
    r, q = np.indices((n, n))
    altitude = 100.0 - q * .3 + r * .1
    thickness = np.ones((n, n)) if dense else np.zeros((n, n))
    thickness[n//2, n//2] = 2
    return SciddicaSS3(altitude, thickness, np.ones((n, n))*.2,
                      ModelParameters(pc=10), use_cpp=cpp, use_numba=numba,
                      use_float32=f32, cpp_threads=threads)


@pytest.mark.parametrize('cpp', [False, True])
@pytest.mark.parametrize('f32', [False, True])
@pytest.mark.parametrize('dense', [False, True])
def test_dtype_and_impact(cpp, f32, dense):
    if cpp: pytest.importorskip('sciddica_ss3_cpp')
    m = model(cpp=cpp, f32=f32, dense=dense)
    expected = np.zeros_like(m.thickness, dtype=bool)
    mask = m._inside_uc
    for _ in range(3):
        m.step()
        expected |= m.thickness > .05
        assert m._inside_uc is mask
        assert all(a.dtype == (np.float32 if f32 else np.float64) for a in vars(m.state).values())
        np.testing.assert_array_equal(m._max_impact_mask, expected)


def test_python_path_does_not_call_jit(monkeypatch):
    from sciddica_ss3 import shift
    def fail(*a, **kw): raise AssertionError('unexpected JIT')
    monkeypatch.setattr(shift, '_shift_kernel_jit', fail)
    monkeypatch.setattr(shift, '_circle_segment_jit', fail)
    model(numba=False).step()


@pytest.mark.parametrize('cpp', [False, True])
def test_window_matches_full_grid(cpp):
    if cpp: pytest.importorskip('sciddica_ss3_cpp')
    cropped, full = model(25, cpp=cpp), model(25, cpp=cpp)
    for _ in range(5):
        cropped.step()
        full._step_full()
        full._record_impact()
        for key, a in vars(cropped.state).items():
            np.testing.assert_allclose(a, getattr(full.state, key), rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(cropped._max_impact_mask, full._max_impact_mask)
        assert cropped.time == full.time


@pytest.mark.parametrize('f32', [False, True])
def test_precision_parity(f32):
    pytest.importorskip('sciddica_ss3_cpp')
    a, b = model(cpp=True, f32=f32), model(f32=f32)
    for _ in range(3):
        a.step(); b.step()
    for name, value in vars(a.state).items():
        ref = getattr(b.state, name)
        if f32 and name.startswith('momentum'):
            # Opposing directional momenta cancel: use field norm, not tiny
            # per-cell residuals. Native intermediates are float32; Python's
            # geometric helpers use float64. Measured 3-step norm error <9e-5.
            assert np.linalg.norm(value-ref) <= 1e-4 * max(np.linalg.norm(ref), 1.)
        else:
            np.testing.assert_allclose(value, ref, rtol=3e-4 if f32 else 1e-7, atol=3e-4 if f32 else 1e-8)


def test_concurrent_native_models():
    pytest.importorskip('sciddica_ss3_cpp')
    def run(n):
        m = model(n, cpp=True, dense=True, threads=1 if n % 2 else 2)
        m.run(3, progress=False)
        return tuple(a.copy() for a in vars(m.state).values())
    sizes = [9, 70, 13, 68, 9]
    expected = [run(n) for n in sizes]
    with ThreadPoolExecutor(3) as pool: actual = list(pool.map(run, sizes))
    for a, b in zip(actual, expected):
        for av, bv in zip(a, b): np.testing.assert_array_equal(av, bv)


@pytest.mark.parametrize('bad', [np.ones(3), np.ones((2,2)).T, np.ones((2,2), dtype=np.int64), np.ones((0,2))])
def test_native_rejects_bad_geometry(bad):
    cpp = pytest.importorskip('sciddica_ss3_cpp')
    with pytest.raises((ValueError, TypeError)):
        cpp.shifted(bad, 1, 0, 0.)


@pytest.mark.parametrize('kind', ['readonly', 'alias', 'strided', 'dtype', 'shape', 'mask'])
def test_native_rejects_unsafe_state(kind):
    pytest.importorskip('sciddica_ss3_cpp')
    m = model(cpp=True)
    if kind == 'readonly': m.state.thickness.flags.writeable = False
    elif kind == 'alias': m.state.thickness = m.state.altitude
    elif kind == 'strided': m.state.thickness = m.state.thickness.T
    elif kind == 'dtype': m.state.thickness = m.state.thickness.astype(np.float32)
    elif kind == 'shape': m.state.thickness = m.state.thickness[:, :-1].copy()
    else: m._inside_uc = m._inside_uc.astype(np.int64)
    with pytest.raises((ValueError, TypeError)): m._step_full()


def test_calibration_failures_are_not_scores(monkeypatch):
    import optuna
    from sciddica_ss3 import optimize as o
    m = model()
    scene = o.NepalScene(m.altitude, m.thickness, m.soil_depth, m.thickness>=0,
                        m.thickness>0, 10, None, 10, '')
    def fail(*a, **kw): raise FloatingPointError('numerical failure')
    monkeypatch.setattr(o, 'run_model', fail)
    study = optuna.create_study()
    study.optimize(o.make_objective(scene), n_trials=2, catch=(FloatingPointError,), callbacks=[o._trial_callback])
    assert all(t.state == optuna.trial.TrialState.FAIL for t in study.trials)


def test_calibration_threads_and_release_metadata(monkeypatch):
    import optuna
    from sciddica_ss3 import optimize as o
    m = model()
    scene = o.NepalScene(m.altitude, m.thickness, m.soil_depth, m.thickness>=0,
                        m.thickness>0, 10, None, 10, '')
    seen = []
    actual_run = o.run_model
    def run(*a, **kw):
        seen.append(kw)
        return actual_run(scene, m.params, steps=0, use_cpp=False, use_numba=False)
    monkeypatch.setattr(o, 'run_model', run)
    monkeypatch.setattr(o, 'load_nepal_scene', lambda *a, **k: scene)
    monkeypatch.setattr(o, 'save_best_visualization', lambda *a, **k: None)
    study = o.optimize_nepal(storage=None, n_trials=2, n_jobs=2)
    assert len(seen) == 2 and all(k['cpp_threads'] == 1 for k in seen)
    study2 = optuna.create_study(direction='maximize')
    study2.optimize(o.make_objective(scene, release_scale=1.25), n_trials=1)
    assert study2.best_trial.user_attrs['release_scale'] == 1.25
    assert seen[-1]['cpp_threads'] == 1

@pytest.mark.parametrize('shape', [(1,1),(1,7),(7,1),(3,4)])
@pytest.mark.parametrize('cpp', [False,True])
def test_empty_and_thin_domains(shape, cpp):
    if cpp: pytest.importorskip('sciddica_ss3_cpp')
    a=np.ones(shape)*10
    m=SciddicaSS3(a,np.zeros(shape),np.zeros(shape),use_cpp=cpp,cpp_threads=1)
    m.step()
    assert m.total_volume()==0 and m.steps_completed==1
    assert not m._max_impact_mask.any()
    m.thickness.flat[0]=1
    initial=m.total_volume()
    m.run(3,progress=False)
    assert abs(m.total_volume()-initial)<1e-8
    assert all(np.isfinite(v).all() for v in vars(m.state).values())


def test_native_minimization_infinite_wall():
    cpp=pytest.importorskip('sciddica_ss3_cpp')
    from sciddica_ss3.flow import minimization_algorithm
    mass=np.ones((2,2)); centre=np.zeros_like(mass)
    neighbors=np.zeros((6,2,2)); neighbors[0]=np.inf
    allowed=np.ones_like(neighbors,dtype=bool)
    np.testing.assert_allclose(cpp.minimization_algorithm(mass,centre,neighbors,allowed,1e-9),
                               minimization_algorithm(mass,centre,neighbors,allowed))


def test_explicit_missing_backend(monkeypatch):
    from sciddica_ss3 import dtypes
    monkeypatch.setattr(dtypes, '_cpp_available', lambda: False)
    with pytest.raises(ImportError): model(cpp=True)
    assert not model(cpp=False).use_cpp


def test_thread_limit_is_restored():
    import ctypes
    import ctypes.util
    pytest.importorskip('sciddica_ss3_cpp')
    library = ctypes.util.find_library('gomp')
    if library is None: pytest.skip('OpenMP runtime unavailable')
    runtime = ctypes.CDLL(library)
    before = runtime.omp_get_max_threads()
    model(70, cpp=True, threads=2).step()
    assert runtime.omp_get_max_threads() == before


@pytest.mark.parametrize('water_level', [None, 99.])
def test_erosion_and_water_loss_balance(water_level):
    pytest.importorskip('sciddica_ss3_cpp')
    models=[model(cpp=cpp,dense=True) for cpp in (False,True)]
    for m in models:
        m.water_level=water_level
        m.state.kinetic_head.fill(4.)
        initial=(m.thickness.sum()+m.soil_depth.sum())*m.params.cell_area
        m.run(3,progress=False)
        accounted=(m.thickness.sum()+m.soil_depth.sum())*m.params.cell_area+m.mass_lost
        assert abs(initial-accounted) <= 1e-8*initial
    for key, value in vars(models[0].state).items():
        np.testing.assert_allclose(value,getattr(models[1].state,key),rtol=1e-7,atol=1e-8)


def test_native_rejects_unaligned_input_and_handles_extreme_offsets():
    cpp=pytest.importorskip('sciddica_ss3_cpp')
    data=np.ndarray((2,2), dtype=np.float64, buffer=bytearray(33), offset=1)
    with pytest.raises(ValueError): cpp.shifted(data, 1, 0, 0.)
    good=np.ones((2,2))
    np.testing.assert_array_equal(cpp.shifted(good, -2147483648, 0, 0.),np.zeros_like(good))


def test_native_rejects_zero_itemsize_mask():
    cpp=pytest.importorskip('sciddica_ss3_cpp')
    with pytest.raises((ValueError,TypeError)):
        cpp.record_impact(np.ones((2,2)),np.empty((2,2),dtype='V0'),.05)
