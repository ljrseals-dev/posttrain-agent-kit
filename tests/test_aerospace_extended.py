import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aerospace_kit as ak  # noqa: E402


def test_high_altitude_density():
    assert ak.atmosphere(400e3).rho == pytest.approx(3.725e-12, rel=1e-6)
    assert ak.atmosphere(100e3).rho < ak.atmosphere(86e3).rho


def test_oblique_shock_m2_10deg():
    beta, M2, p21 = ak.oblique_shock(2.0, math.radians(10))
    assert math.degrees(beta) == pytest.approx(39.31, abs=0.05)
    assert M2 == pytest.approx(1.64, abs=0.01)
    with pytest.raises(ValueError):
        ak.oblique_shock_beta(2.0, math.radians(30))   # detached


def test_prandtl_meyer_roundtrip():
    assert math.degrees(ak.prandtl_meyer(2.0)) == pytest.approx(26.38, abs=0.01)
    assert ak.inverse_prandtl_meyer(ak.prandtl_meyer(3.0)) == pytest.approx(3.0, abs=1e-8)


def test_area_mach():
    assert ak.area_mach_ratio(2.0) == pytest.approx(1.6875, rel=1e-3)
    assert ak.mach_from_area_ratio(1.6875) == pytest.approx(2.0, rel=1e-4)
    assert ak.mach_from_area_ratio(1.6875, supersonic=False) < 1


def test_choked_flow():
    # 1 cm^2 throat, sea-level stagnation: ~0.0241 kg/s
    assert ak.choked_mass_flow(101325, 288.15, 1e-4) == pytest.approx(0.0241, rel=0.01)


def test_aero_additions():
    assert ak.helmbold_cl_alpha(2 * math.pi, 1e6) == pytest.approx(2 * math.pi, rel=1e-3)
    assert ak.flap_effectiveness_tau(1.0) == pytest.approx(1.0)
    assert ak.skin_friction_laminar(1e6) == pytest.approx(1.328e-3)
    assert ak.skin_friction_turbulent(1e7) == pytest.approx(0.00299, rel=0.02)


def test_coe_rv_roundtrip():
    els = (8000e3, 0.1, math.radians(30), math.radians(40), math.radians(60), math.radians(20))
    r, v = ak.coe_to_rv(*els)
    back = ak.rv_to_coe(r, v)
    assert np.allclose(back, els, rtol=1e-9, atol=1e-9)


def test_lambert_matches_propagation():
    r1 = np.array([7000e3, 0, 0]); v1 = np.array([0, 7.8e3, 1.0e3])
    tof = 1800.0
    r2, v2 = ak.two_body_propagate(r1, v1, tof, steps=4000)
    v1s, v2s = ak.lambert_universal(r1, r2, tof)
    assert np.allclose(v1s, v1, atol=0.5)
    assert np.allclose(v2s, v2, atol=0.5)


def test_bi_elliptic_and_plane_change():
    dv, t = ak.bi_elliptic_transfer(7000e3, 105_000e3, 210_000e3)
    assert dv < sum(ak.hohmann_transfer(7000e3, 105_000e3)[:2])   # r2/r1 = 15 > 11.94
    assert ak.plane_change_dv(7500, math.radians(60)) == pytest.approx(7500)


def test_time_systems():
    assert ak.julian_date(2000, 1, 1, 12) == pytest.approx(2451545.0)
    y, m, d, h = ak.jd_to_gregorian(2451545.0)
    assert (y, m, d) == (2000, 1, 1) and h == pytest.approx(12.0)
    # Vallado Ex 3-5: 1992-08-20 12:14 UT1 -> GMST 152.578788 deg
    assert math.degrees(ak.gmst_rad(ak.julian_date(1992, 8, 20, 12, 14))) == pytest.approx(152.5788, abs=1e-3)


def test_geodetic_roundtrip():
    lat, lon, h = math.radians(32.78), math.radians(-96.8), 150.0
    back = ak.ecef_to_llh(ak.llh_to_ecef(lat, lon, h))
    assert back[0] == pytest.approx(lat, abs=1e-11)
    assert back[2] == pytest.approx(h, abs=1e-4)
    r = np.array([7000e3, 1000e3, 500e3]); jd = 2460000.5
    assert np.allclose(ak.ecef_to_eci(ak.eci_to_ecef(r, jd), jd), r)


def test_ground_track_shape():
    r, v = ak.coe_to_rv(ak.R_EARTH + 500e3, 0.0, math.radians(51.6), 0, 0, 0)
    pts = ak.ground_track(r, v, 5400, 90, 2460000.5)
    assert max(abs(p[0]) for p in pts) == pytest.approx(51.6, abs=1.0)


def test_rk45_vs_analytic():
    ts, ys = ak.rk45(lambda t, y: -y, 0.0, np.array([1.0]), 5.0)
    assert ys[-1][0] == pytest.approx(math.exp(-5), rel=1e-6)


def test_linearize_pendulum():
    A, B = ak.linearize(lambda x, u: np.array([x[1], -9.81 * math.sin(x[0]) + u[0]]), [0, 0], [0])
    assert np.allclose(A, [[0, 1], [-9.81, 0]], atol=1e-6)
    assert np.allclose(B, [[0], [1]], atol=1e-6)


def test_ekf_tracks_range():
    ekf = ak.ExtendedKalmanFilter(lambda x: x, lambda x: np.array([math.hypot(x[0], x[1])]),
                                  np.eye(2) * 1e-6, [[0.01]], [3.0, 3.0], np.eye(2))
    for _ in range(50):
        ekf.predict(); ekf.update([5.0])
    assert math.hypot(*ekf.x) == pytest.approx(5.0, abs=0.05)


def test_flight_dynamics_additions():
    V, a, b = ak.alpha_beta_from_body_velocity([100, 0, 10])
    assert a == pytest.approx(math.atan(0.1))
    q = ak.quat_from_euler(0.1, 0.2, 0.3)
    assert np.allclose(ak.euler_from_quat(q), (0.1, 0.2, 0.3))
    F, _ = ak.aero_forces_moments(1.225, 50, 10, 10, 1, 0.5, 0.05, 0, 0, 0, 0, 0.0, 0.0)
    assert F[2] == pytest.approx(-0.5 * 1.225 * 2500 * 10 * 0.5)


def test_structures_additions():
    hoop, axial = ak.thin_wall_pressure_vessel(1e6, 1.0, 0.01)
    assert hoop == pytest.approx(2 * axial)
    N = ak.basquin_cycles_to_failure(300e6, 900e6, -0.1)
    assert ak.basquin_cycles_to_failure(200e6, 900e6, -0.1) > N > 0
    assert ak.cantilever_first_natural_freq(70e9, 1e-8, 0.27, 1.0) > 0


def test_pid_anti_windup():
    pid = ak.PID(1.0, 10.0, 0.0, out_min=-1, out_max=1)
    for _ in range(1000):
        pid.update(5.0, 0.01)
    assert pid._i < 1.0       # integrator froze while saturated
    assert pid.update(-0.5, 0.01) < 1.0


def test_state_feedback_stabilizes():
    x = np.array([1.0, 0.0])
    for _ in range(2000):
        x = ak.state_feedback_step([[0, 1], [0, 0]], [[0], [1]], [[2, 3]], x, 0.01)
    assert np.linalg.norm(x) < 1e-3
