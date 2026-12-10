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


def test_archived_inputs_outputs_and_common_grid_iou():
    g.verify(*g.inputs())
