"""A capped shift must not integrate acceleration/drag over discarded travel."""
import numpy as np
import pytest
from sciddica_ss3.constants import GRAVITY, EPS
from sciddica_ss3.state import ModelParameters
from sciddica_ss3.shift import _shift_fraction


def shift(backend, *, head, drop, pc, pt, wet=False, drag=.1, friction=0.):
    params = ModelParameters(pc=pc, pt=pt, pwr=drag)
    a = np.array([[head]], dtype=float)
    src = np.array([[drop]], dtype=float)
    nb = np.zeros((6, 1, 1))
    zeros = np.zeros((1, 1))
    fc = np.full((1, 1), friction)
    sub = np.full((1, 1), wet)
    if backend == 'cpp':
        cpp = pytest.importorskip('sciddica_ss3_cpp')
        result = cpp.shift_fraction(a, src, nb, zeros, zeros, fc, sub,
                                   np.ones((1,1), dtype=bool), params.centre_spacing,
                                   pt, GRAVITY, params.submerged_gravity, drag, EPS)
        return result[1][0,0,0], result[2][0,0,0], params
    if backend == 'numba':
        pytest.importorskip('numba')
    r = _shift_fraction(a, src, nb, zeros, zeros, fc, sub, params,
                        use_numba=backend == 'numba')
    return r.travelled[0,0,0], r.kinetic_head[0,0,0], params


@pytest.mark.parametrize('backend', ['python', 'numba', 'cpp'])
@pytest.mark.parametrize('drop', [100., -10.])
def test_clipped_dry_shift_uses_work_over_actual_distance(backend, drop):
    distance, head, p = shift(backend, head=1000., drop=drop, pc=10., pt=2.)
    acc = GRAVITY*np.sin(np.arctan2(drop, p.centre_spacing))
    assert distance == pytest.approx(p.centre_spacing)
    assert head == pytest.approx(1000. + acc*distance/GRAVITY, rel=1e-12)


@pytest.mark.parametrize('backend', ['python', 'numba', 'cpp'])
def test_clipped_water_shift_uses_drag_over_actual_distance(backend):
    speed0 = 100.
    distance, head, p = shift(backend, head=speed0**2/(2*GRAVITY), drop=0., pc=10., pt=2., wet=True)
    assert distance == pytest.approx(p.centre_spacing)
    # dv/dt=-wr*v and ds/dt=v imply v(s)=v0-wr*s.
    assert head == pytest.approx((speed0-p.pwr*distance)**2/(2*GRAVITY), rel=1e-12)


@pytest.mark.parametrize('backend', ['python', 'numba', 'cpp'])
def test_water_shift_reaching_boundary_before_stopping(backend):
    initial = 100.
    distance, head, p = shift(backend, head=initial, drop=0., pc=1., pt=10., wet=True, drag=.2, friction=.5)
    speed0, speed = np.sqrt(2*GRAVITY*initial), np.sqrt(2*GRAVITY*head)
    acc = -p.submerged_gravity*.5
    arrival = -np.log((speed-acc/p.pwr)/(speed0-acc/p.pwr))/p.pwr
    travelled = speed0*(1-np.exp(-p.pwr*arrival))/p.pwr + acc/p.pwr*(arrival-(1-np.exp(-p.pwr*arrival))/p.pwr)
    assert 0 < arrival < p.pt
    assert distance == pytest.approx(p.centre_spacing)
    assert travelled == pytest.approx(distance, rel=1e-11)


@pytest.mark.parametrize('backend', ['python', 'numba', 'cpp'])
def test_uncapped_shift_retains_existing_integration(backend):
    initial = .1
    distance, head, p = shift(backend, head=initial, drop=10., pc=100., pt=.1)
    speed0 = np.sqrt(2*GRAVITY*initial)
    acc = GRAVITY*np.sin(np.arctan2(10.,p.centre_spacing))
    assert distance < p.centre_spacing
    assert distance == pytest.approx(speed0*p.pt + .5*acc*p.pt**2)
    assert head == pytest.approx((speed0+acc*p.pt)**2/(2*GRAVITY))
