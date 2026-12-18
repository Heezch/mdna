import numpy as np
import pytest

import mdna
from mdna.spline import SplineFrames

POINTS = np.array([[0, 0, 0], [1.5, 0.2, 0], [3, 0, 0.2], [4.5, 0.2, 0]], dtype=float)


def test_rescaled_spline_stays_in_place():
    pts = POINTS + [40, -20, 10]
    natural = SplineFrames(control_points=pts).n_bp
    axis = np.asarray(SplineFrames(control_points=pts, n_bp=int(natural * 1.5)).frames)[:, 0]
    assert np.linalg.norm(axis.mean(axis=0) - pts.mean(axis=0)) < 0.5


def largest_linker_step(offset):
    a = mdna.make(sequence="GACGTTCAGC", control_points=POINTS + offset)
    b = mdna.make(sequence="GACGTTCAGC", control_points=POINTS + offset + [8, 0, 0])
    origins = np.asarray(mdna.connect(a, b, n_bp=14, minimize=False).get_frames())[:, -1, 0]
    return np.linalg.norm(np.diff(origins, axis=0), axis=1).max()


def test_connect_does_not_depend_on_where_the_dna_is():
    assert abs(largest_linker_step(np.zeros(3)) - largest_linker_step(np.array([50.0, 0, 0]))) < 0.01


@pytest.mark.parametrize("n_bp", [1, 5, 14, 60])
def test_linker_steps_are_even(n_bp):
    a = mdna.make(sequence="GACGTTCAGC", control_points=POINTS)
    b = mdna.make(sequence="GACGTTCAGC", control_points=POINTS + [8, 1, 0])
    connected = mdna.connect(a, b, n_bp=n_bp, minimize=False)
    assert len(connected.sequence) == 20 + n_bp
    origins = np.asarray(connected.get_frames())[:, -1, 0]
    steps = np.linalg.norm(np.diff(origins, axis=0), axis=1)[9:10 + n_bp]  # from the last bp of a to the first of b
    assert np.ptp(steps) < 1e-3, steps
