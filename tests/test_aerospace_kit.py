import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aerospace_kit as ak  # noqa: E402


def test_atmosphere_sea_level():
    s = ak.atmosphere(0.0)
    assert s.T == pytest.approx(288.15)
    assert s.p == pytest.approx(101325.0)
    assert s.rho == pytest.approx(1.225, rel=1e-3)
    assert s.a == pytest.approx(340.29, rel=1e-3)


def test_atmosphere_11km():
    s = ak.atmosphere(11_019.0)   # geometric ~ 11 km geopotential
    assert s.T == pytest.approx(216.65, abs=0.1)
    assert s.p == pytest.approx(22632, rel=2e-3)


def test_thin_airfoil_and_finite_wing():
    assert ak.thin_airfoil_cl(math.radians(5)) == pytest.approx(0.548, rel=1e-3)
    a = ak.finite_wing_cl_alpha(2 * math.pi, 8.0, 1.0)
    assert a < 2 * math.pi


def test_normal_shock_m2():
    M2, p21, T21 = ak.normal_shock(2.0)
    assert M2 == pytest.approx(0.5774, rel=1e-3)
    assert p21 == pytest.approx(4.5, rel=1e-3)
    assert T21 == pytest.approx(1.6875, rel=1e-3)


def test_prandtl_glauert_rejects_supersonic():
    with pytest.raises(ValueError):
        ak.prandtl_glauert(-0.3, 1.2)


def test_hohmann_leo_to_geo():
    dv1, dv2, t = ak.hohmann_transfer(ak.R_EARTH + 300e3, 42_164e3)
    assert dv1 + dv2 == pytest.approx(3893, rel=0.01)
    assert t / 3600 == pytest.approx(5.27, rel=0.02)


def test_kepler_roundtrip():
    e, M = 0.3, 1.0
    E = ak.solve_kepler(M, e)
    assert E - e * math.sin(E) == pytest.approx(M, abs=1e-10)


def test_two_body_energy_conserved():
    r0 = np.array([7000e3, 0, 0]); v0 = np.array([0, ak.circular_velocity(7000e3), 0])
    T = ak.orbital_period(7000e3)
    r, v = ak.two_body_propagate(r0, v0, T, steps=2000)
    assert np.linalg.norm(r - r0) < 1e3


def test_sun_synchronous_800km():
    i = math.degrees(ak.sun_synchronous_inclination(ak.R_EARTH + 800e3))
    assert i == pytest.approx(98.6, abs=0.2)


def test_rocket_equation():
    assert ak.tsiolkovsky_dv(300, 1000, 100) == pytest.approx(300 * 9.80665 * math.log(10))
    assert ak.staged_dv([(300, 900, 100)], 0.0) == pytest.approx(ak.tsiolkovsky_dv(300, 1000, 100))


def test_quaternion_rotation():
    q = ak.quat_from_axis_angle([0, 0, 1], math.pi / 2)
    assert np.allclose(ak.quat_rotate(q, [1, 0, 0]), [0, 1, 0], atol=1e-12)


def test_6dof_free_fall():
    b = ak.RigidBody6DOF(mass=1.0, inertia=np.eye(3))
    for _ in range(100):
        b.step([0, 0, -ak.G0], [0, 0, 0], 0.01)
    assert b.vel[2] == pytest.approx(-ak.G0, rel=1e-9)
    assert np.linalg.norm(b.q) == pytest.approx(1.0)


def test_kalman_converges():
    rng = np.random.default_rng(0)
    kf = ak.KalmanFilter([[1]], [[1]], [[1e-5]], [[0.1]], [0.0], [[1.0]])
    for _ in range(200):
        kf.predict(); kf.update([5.0 + rng.normal(0, 0.3)])
    assert kf.x[0] == pytest.approx(5.0, abs=0.1)


def test_reentry_and_ballistic():
    assert ak.allen_eggers_peak_decel(7500, math.radians(20)) > 0
    traj = ak.ballistic_trajectory(300, math.radians(45), 0.0, beta=1e4)
    assert traj[-1][2] <= 0.0 and traj[-1][1] > 0


def test_structures():
    assert ak.euler_buckling_load(200e9, 1e-6, 2.0) == pytest.approx(math.pi ** 2 * 200e9 * 1e-6 / 4)
    assert ak.rect_second_moment(0.1, 0.2) == pytest.approx(0.1 * 0.2 ** 3 / 12)


def test_alcubierre_is_negative_and_isolated():
    assert ak.alcubierre_energy_density(1.0, 1.0) < 0
    ak.assert_speculative_isolated()
    bad = (ak.SpeculativeEntry("x", ak.Provenance.SPECULATIVE, "s", "n", physics_validated=True),)
    with pytest.raises(AssertionError):
        ak.assert_speculative_isolated(bad)
