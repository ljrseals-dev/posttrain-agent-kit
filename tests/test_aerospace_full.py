import math
import os
import runpy
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import aerospace_full as af  # noqa: E402


def test_builtin_self_test_passes():
    runpy.run_path(os.path.join(HERE, "aerospace_full.py"), run_name="__main__")


def test_oblique_shock_weak_branch():
    r = af.oblique_shock_ratios(2.0, math.radians(10.0))
    assert abs(math.degrees(r["beta"]) - 39.31) < 0.05
    assert abs(r["M2"] - 1.64) < 0.01


def test_oblique_shock_detached():
    try:
        af.oblique_shock_beta(2.0, math.radians(30.0))
    except ValueError:
        return
    raise AssertionError("expected detached-shock ValueError")


def test_rk45_is_fast_and_accurate():
    ts, ys = af.rk45(lambda t, y: -y, 0.0, np.array([1.0]), 5.0)
    assert abs(ys[-1][0] - math.exp(-5.0)) < 1e-6
    assert len(ts) < 1000


def test_merge_shares_single_source():
    import aerospace_kit as ak
    assert af.atmosphere is ak.atmosphere
    assert af.rk45 is ak.rk45
    assert af.KalmanFilter is ak.KalmanFilter
