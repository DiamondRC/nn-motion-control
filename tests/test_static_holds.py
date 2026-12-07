import numpy as np

from nn_motion_control.eval.static_holds import _holds


def test_holds_are_runs_of_an_unchanged_command_on_every_axis():
    dac = np.zeros((20, 2))
    dac[5:12, 0] = 100.0  # a step on one axis
    dac[15:, 1] = -50.0  # a later step on the other
    assert _holds(dac, min_len=3) == [(0, 5), (5, 12), (12, 15), (15, 20)]


def test_holds_shorter_than_the_minimum_are_dropped():
    dac = np.zeros((10, 1))
    dac[3:5, 0] = 1.0
    assert _holds(dac, min_len=3) == [(0, 3), (5, 10)]
