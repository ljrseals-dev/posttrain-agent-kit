import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import flight_sim as fs  # noqa: E402


def test_demo_flight_profile():
    r = fs.simulate(fs.DEMO)
    names = [e[1] for e in r["events"]]
    assert names == ["stage 1 burnout", "stage 2 ignition", "stage 2 burnout", "apogee", "impact"]
    assert 500 < r["apogee_km"] < 800
    assert r["max_speed_mps"] < r["ideal_dv_mps"]          # gravity + drag losses
    assert r["max_q_time_s"] < 30                          # ascent max-q is low and early


def test_converges_with_step_size():
    a = fs.simulate(fs.DEMO, dt=0.02)["apogee_km"]
    b = fs.simulate(fs.DEMO, dt=0.01)["apogee_km"]
    assert abs(a - b) / b < 0.01


def test_drag_table_shape():
    assert fs.drag_coefficient(0.5) == 0.30
    assert fs.drag_coefficient(1.2) > fs.drag_coefficient(0.5)
    assert fs.drag_coefficient(5.0) < fs.drag_coefficient(1.2)


def test_spherical_rotating_earth():
    east = fs.simulate_spherical(fs.DEMO, azimuth_deg=90, dt=0.05)
    west = fs.simulate_spherical(fs.DEMO, azimuth_deg=270, dt=0.05)
    assert 550 < east["apogee_km"] < 750
    assert 400 < east["launch_site_speed_mps"] < 420       # 465 m/s * cos(28.5 deg)
    # Coriolis: high-arc flights drift west, so a westward shot lands farther downrange.
    # Classic vertical-throw drift (4/3) w cos(lat) sqrt(8 h^3 / g) is ~40-50 km here.
    drift = (west["downrange_km"] - east["downrange_km"]) / 2
    assert 30 < drift < 65
    assert [e[1] for e in east["events"]][-2:] == ["apogee", "impact"]


def test_recovery_parachutes():
    rec = fs.Recovery()
    a = fs.simulate_spherical(fs.DEMO, dt=0.05)
    b = fs.simulate_spherical(fs.DEMO, dt=0.05, recovery=rec)
    names = [e[1] for e in b["events"]]
    assert names.index("apogee") < names.index("drogue deploy") < names.index("main deploy") < names.index("impact")
    assert a["impact_speed_mps"] > 100            # ballistic
    assert b["impact_speed_mps"] < 8              # safe on the main
    # Chutes open only below their q limit, so they cannot reduce the upper-air reentry peak.
    assert abs(a["reentry_max_q_kpa"] - b["reentry_max_q_kpa"]) < 1.0


def test_landing_dispersion_reproducible():
    a = fs.landing_dispersion(n=4, seed=3, dt=0.2)
    b = fs.landing_dispersion(n=4, seed=3, dt=0.2)
    assert (a["impact_lat"] == b["impact_lat"]).all()
    assert a["sigma_major_km"] >= a["sigma_minor_km"] > 0


def test_wind_shifts_impact():
    calm = fs.simulate_spherical(fs.DEMO, dt=0.2)
    windy = fs.simulate_spherical(fs.DEMO, dt=0.2, wind_en_mps=(0.0, 15.0))
    assert abs(windy["impact_lat_deg"] - calm["impact_lat_deg"]) > 0.01


def test_error_budget_wind_dominates():
    rows = fs.error_budget(dt=0.2)
    assert len(rows) == 8
    assert [r[1] for r in rows] == sorted((r[1] for r in rows), reverse=True)
    assert "wind" in rows[0][0] and "wind" in rows[1][0]


def test_wind_compensation_hits_aim():
    sens = fs.wind_sensitivity(dt=0.2)
    wind = (-5.0, 9.0)
    kick, az = fs.compensate_launcher(wind, sens)
    r = fs.simulate_spherical(fs.DEMO, pitch_kick_deg=kick, azimuth_deg=az, wind_en_mps=wind, dt=0.2)
    base = sens["base_lonlat"]
    km = [(r["impact_lon_deg"] - base[0]) * sens["km_per_deg_lon"],
          (r["impact_lat_deg"] - base[1]) * sens["km_per_deg_lat"]]
    miss = ((km[0] - sens["calm_impact_km"][0]) ** 2 + (km[1] - sens["calm_impact_km"][1]) ** 2) ** 0.5
    assert miss < 6.0
    assert az < 90.0          # north wind -> aim launcher north of east (rocket weathercocks into wind)


def test_wind_profile_interpolation():
    p = [(0, 0.0, 0.0), (1000, 10.0, -4.0), (2000, 10.0, -4.0)]
    assert fs.wind_at(p, 500) == (5.0, -2.0)
    assert fs.wind_at(p, 5000) == (0.0, 0.0)


def test_ballistic_wind_beats_surface_wind():
    sens = fs.wind_sensitivity(dt=0.2)
    weights = fs.wind_weighting(dt=0.2)
    assert abs(sum(w[4] for w in weights) - 1.0) < 1e-9
    prof = fs.EXAMPLE_PROFILE
    base = sens["base_lonlat"]

    def miss(wind):
        k, a = fs.compensate_launcher(wind, sens, refine=0)
        r = fs.simulate_spherical(fs.DEMO, pitch_kick_deg=k, azimuth_deg=a, wind_profile=prof, dt=0.2)
        e = (r["impact_lon_deg"] - base[0]) * sens["km_per_deg_lon"] - sens["calm_impact_km"][0]
        n = (r["impact_lat_deg"] - base[1]) * sens["km_per_deg_lat"] - sens["calm_impact_km"][1]
        return (e * e + n * n) ** 0.5

    assert miss(fs.ballistic_wind(prof, weights)) < 0.25 * miss(fs.wind_at(prof, 10.0))
