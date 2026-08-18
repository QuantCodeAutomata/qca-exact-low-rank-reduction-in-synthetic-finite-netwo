import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from loss import hard_threshold, positive_side_ramp, negative_side_ramp


def test_hard_threshold_positive():
    result = hard_threshold(np.array([0.1, 0.5]))
    assert np.allclose(result, [0.0, 0.0])


def test_hard_threshold_zero():
    result = hard_threshold(np.array([0.0]))
    assert result[0] == 1.0


def test_hard_threshold_negative():
    result = hard_threshold(np.array([-0.1]))
    assert result[0] == 1.0


def test_positive_ramp_outside():
    result = positive_side_ramp(np.array([0.1]), eps=0.05)
    assert result[0] == 0.0


def test_positive_ramp_inside():
    result = positive_side_ramp(np.array([0.03]), eps=0.05)
    assert 0.0 < result[0] < 1.0


def test_positive_ramp_zero():
    result = positive_side_ramp(np.array([0.0]), eps=0.05)
    assert result[0] == 1.0


def test_negative_ramp_positive():
    result = negative_side_ramp(np.array([0.1]), eps=0.05)
    assert result[0] == 0.0


def test_negative_ramp_negative():
    # x = -0.1, eps = 0.05 → -x/eps = 2.0, clipped to 1.0
    result = negative_side_ramp(np.array([-0.1]), eps=0.05)
    assert result[0] == 1.0


def test_positive_ramp_output_range():
    x = np.linspace(-0.2, 0.2, 100)
    out = positive_side_ramp(x, eps=0.05)
    assert np.all(out >= 0.0) and np.all(out <= 1.0)


def test_negative_ramp_output_range():
    x = np.linspace(-0.2, 0.2, 100)
    out = negative_side_ramp(x, eps=0.05)
    assert np.all(out >= 0.0) and np.all(out <= 1.0)
