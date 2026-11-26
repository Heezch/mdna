import numpy as np
import pytest

import mdna

LINE = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0]], dtype=float)
RING = np.array([[10 * np.cos(t), 10 * np.sin(t), 0] for t in np.linspace(0, 2 * np.pi, 9)])  # closed: first point repeated


@pytest.mark.parametrize("n_bp", [100, 1000, None])
@pytest.mark.parametrize("points, closed", [(LINE, False), (RING, True)])
def test_every_base_pair_step_is_one_rise(points, closed, n_bp):
    # the last step (for a circle, the one that closes it) was 3.4 * (1 + n/999) A: the arc length missed the last segment
    origins = np.asarray(mdna.make(control_points=points, n_bp=n_bp, circular=closed).get_frames())[:, -1, 0]
    if closed:
        origins = np.vstack([origins, origins[:1]])
    rise = np.linalg.norm(np.diff(origins, axis=0), axis=1)
    assert np.abs(rise - 0.34).max() < 0.005, rise[-3:]
