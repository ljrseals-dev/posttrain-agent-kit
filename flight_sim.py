"""flight_sim.py: point-mass + attitude ascent of a small two-stage sounding rocket.

Ties the toolkit together: US76 atmosphere -> Mach -> drag (subsonic/transonic/supersonic
Cd table) -> aero forces in the body frame -> RigidBody6DOF integration, with
staging via the rocket equation, max-q tracking and apogee detection.

All numbers are illustrative, not a real vehicle.  Run:  python flight_sim.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from typing import Optional

import numpy as np

import aerospace_kit as ak


@dataclass(frozen=True)
class Stage:
    isp_s: float
    thrust_N: float
    prop_kg: float
    dry_kg: float


@dataclass(frozen=True)
class Vehicle:
    stages: tuple
    payload_kg: float
    diameter_m: float
    length_m: float

    @property
    def area(self) -> float:
        return math.pi * self.diameter_m ** 2 / 4


# Hand-digitized, low-resolution outlines (lon, lat in degrees), about 10-30 km accuracy.
# Good enough to show context on the ground-track plot; not for navigation or range safety.
COASTLINES = {
    "Florida": [
        (-81.45, 30.71), (-81.40, 30.30), (-81.28, 29.90), (-81.00, 29.20), (-80.60, 28.45),
        (-80.58, 28.05), (-80.38, 27.60), (-80.30, 27.45), (-80.07, 26.95), (-80.03, 26.70),
        (-80.10, 26.10), (-80.13, 25.77), (-80.35, 25.30), (-80.90, 25.15), (-81.10, 25.12),
        (-81.38, 25.85), (-81.80, 26.14), (-82.00, 26.50), (-82.25, 26.90), (-82.55, 27.30),
        (-82.75, 27.60), (-82.82, 27.97), (-82.78, 28.20), (-82.70, 28.90), (-83.03, 29.13),
        (-83.40, 29.67), (-84.15, 30.05), (-84.98, 29.72), (-85.37, 29.67), (-85.70, 30.15),
        (-86.50, 30.39), (-87.20, 30.33),
    ],
    "Grand Bahama": [(-79.00, 26.70), (-78.20, 26.70), (-77.95, 26.60), (-78.50, 26.50),
                     (-79.00, 26.55), (-79.00, 26.70)],
    "Abaco": [(-77.50, 26.90), (-77.20, 26.90), (-77.00, 26.50), (-77.10, 26.00),
              (-77.40, 26.30), (-77.50, 26.90)],
}


@dataclass(frozen=True)
class Recovery:
    """Two-stage parachute recovery for the descending payload (spent stages are dropped at burnout).

    Each chute deploys on descent once the body is below its altitude AND the dynamic
    pressure is under its structural limit (opening-shock limit). If q is still too high,
    deployment waits. Drag area ramps up linearly over each canopy's fill time, which limits the opening shock.
    """
    drogue_cd_area_m2: float = 0.6 * 1.5     # high-speed ribbon drogue: Cd ~0.6, ~1.5 m^2
    drogue_alt_m: float = 10_000.0
    drogue_max_q_pa: float = 30_000.0        # ribbon/hemisflo drogues tolerate tens of kPa
    main_cd_area_m2: float = 0.8 * 40.0      # Cd ~0.8, ~40 m^2 main
    main_alt_m: float = 1_500.0
    main_max_q_pa: float = 1_000.0
    drogue_fill_s: float = 1.5               # canopy inflation time (drag area ramps up)
    main_fill_s: float = 4.0


def drag_coefficient(M: float) -> float:
    """Typical slender-rocket Cd(M): flat subsonic, transonic rise, supersonic decay."""
    if M < 0.8:
        return 0.30
    if M < 1.2:
        return 0.30 + 0.25 * (M - 0.8) / 0.4
    return max(0.20, 0.55 / M ** 0.6)


def simulate(veh: Vehicle, pitch_kick_deg: float = 4.0, kick_time_s: float = 6.0,
             dt: float = 0.02, t_max: float = 1200.0) -> dict:
    """Flat-earth 2-D (x downrange, z up) ascent. Thrust along the velocity vector after the kick
    (gravity turn); body attitude tracked with the quaternion integrator."""
    stage_idx = 0
    prop_left = veh.stages[0].prop_kg
    mass = veh.payload_kg + sum(s.prop_kg + s.dry_kg for s in veh.stages)
    body = ak.RigidBody6DOF(mass=mass, inertia=np.diag([1.0, 50.0, 50.0]))
    pitch = math.radians(90.0)
    body.q = ak.quat_from_axis_angle([0, 1, 0], -(math.pi / 2 - pitch)) if pitch != math.pi / 2 else np.array([1.0, 0, 0, 0])

    t, max_q, max_q_t, max_M, max_q_re = 0.0, 0.0, 0.0, 0.0, 0.0
    events, hist = [], []
    burning = True
    while t < t_max:
        x, _, z = body.pos
        V = float(np.linalg.norm(body.vel))
        atm = ak.atmosphere(max(z, 0.0))
        M = V / atm.a
        q = ak.dynamic_pressure(atm.rho, V)
        ascending = "apogee" not in [e[1] for e in events]
        if q > max_q and ascending:
            max_q, max_q_t = q, t
        if not ascending:
            max_q_re = max(max_q_re, q)
        max_M = max(max_M, M)

        # flight-path direction (gravity turn after kick)
        if t < kick_time_s or V < 1.0:
            u = np.array([0.0, 0.0, 1.0])
        elif t < kick_time_s + dt * 1.5:
            k = math.radians(90 - pitch_kick_deg)
            u = np.array([math.cos(k), 0.0, math.sin(k)])
            body.vel = V * u
        else:
            u = body.vel / V

        thrust = 0.0
        if burning:
            st = veh.stages[stage_idx]
            mdot = ak.mass_flow_from_thrust(st.thrust_N, st.isp_s)
            burn = min(prop_left, mdot * dt)
            prop_left -= burn
            body.mass -= burn
            thrust = st.thrust_N * (burn / (mdot * dt))
            if prop_left <= 1e-9:
                events.append((round(t, 2), f"stage {stage_idx + 1} burnout", round(z / 1000, 2)))
                body.mass -= st.dry_kg
                stage_idx += 1
                if stage_idx < len(veh.stages):
                    prop_left = veh.stages[stage_idx].prop_kg
                    events.append((round(t, 2), f"stage {stage_idx + 1} ignition", round(z / 1000, 2)))
                else:
                    burning = False

        drag = q * veh.area * drag_coefficient(M)
        vdir = body.vel / V if V > 1e-6 else u
        g = ak.G0 * (ak.R_EARTH_M / (ak.R_EARTH_M + max(z, 0.0))) ** 2   # inverse-square gravity
        F = thrust * u - drag * vdir + np.array([0.0, 0.0, -g * body.mass])

        # attitude: align body x with u (small-angle pitch tracking, zero rate)
        gam = math.atan2(u[2], u[0])
        body.q = ak.quat_from_euler(0.0, -gam, 0.0)
        body.step(F, [0, 0, 0], dt)
        t += dt
        hist.append((t, body.pos[0], body.pos[2], float(np.linalg.norm(body.vel)), M, q))

        if not burning and body.vel[2] <= 0 and "apogee" not in [e[1] for e in events]:
            events.append((round(t, 2), "apogee", round(body.pos[2] / 1000, 2)))
        if body.pos[2] < 0 and t > 1.0:
            events.append((round(t, 2), "impact", 0.0))
            break

    h = np.array(hist)
    ideal_dv = ak.staged_dv([(s.isp_s, s.prop_kg, s.dry_kg) for s in veh.stages], veh.payload_kg)
    return {
        "apogee_km": float(h[:, 2].max() / 1000),
        "downrange_km": float(h[-1, 1] / 1000),
        "max_speed_mps": float(h[:, 3].max()),
        "max_mach": max_M,
        "max_q_kpa": max_q / 1000,
        "max_q_time_s": max_q_t,
        "reentry_max_q_kpa": max_q_re / 1000,
        "flight_time_s": t,
        "ideal_dv_mps": ideal_dv,
        "events": events,
        "history": h,
    }


DEMO = Vehicle(
    stages=(Stage(isp_s=230, thrust_N=40_000, prop_kg=450, dry_kg=150),
            Stage(isp_s=250, thrust_N=8_000, prop_kg=110, dry_kg=45)),
    payload_kg=35, diameter_m=0.36, length_m=7.5,
)


# =================================================== spherical, rotating Earth
def _enu_basis(lat: float, lon: float):
    """East, North, Up unit vectors (ECEF) at geocentric lat/lon."""
    e = np.array([-math.sin(lon), math.cos(lon), 0.0])
    n = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    u = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    return e, n, u


def _great_circle_km(lat1, lon1, lat2, lon2, R=ak.R_EARTH_M) -> float:
    d = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(d))) / 1000


def simulate_spherical(veh: Vehicle, lat_deg: float = 28.5, lon_deg: float = -80.6,
                       azimuth_deg: float = 90.0, pitch_kick_deg: float = 4.0,
                       kick_time_s: float = 6.0, dt: float = 0.02, t_max: float = 1500.0,
                       j2: bool = True, recovery: Optional[Recovery] = None,
                       wind_en_mps: tuple = (0.0, 0.0), wind_top_m: float = 15_000.0,
                       wind_profile: Optional[list] = None) -> dict:
    """Inertial-frame (ECI) ascent over a spherical, rotating Earth.

    - Launch pad starts with Earth's rotation velocity (omega x r).
    - The atmosphere co-rotates, so drag uses air-relative velocity v - omega x r.
    - Gravity is mu/r^2, plus the J2 oblateness term if j2=True.
    - Thrust follows the Earth-relative velocity after the pitch kick (gravity turn).
    - Altitude is |r| - R_mean (spherical Earth).
    Position integrates with RK4; mass and thrust are held constant within each step.
    If `recovery` is given, drogue and main chutes add drag area on descent.
    `wind_en_mps` = (east, north) wind, uniform below `wind_top_m`, moving with the air.
    `wind_profile` = [(alt_m, east, north), ...] layered wind (overrides wind_en_mps).
    """
    R = ak.R_EARTH_M
    w = np.array([0.0, 0.0, ak.OMEGA_EARTH])
    lat0, lon0 = math.radians(lat_deg), math.radians(lon_deg)
    E, N, U = _enu_basis(lat0, lon0)
    r = R * U
    v = np.cross(w, r)
    az = math.radians(azimuth_deg)
    horiz = math.sin(az) * E + math.cos(az) * N
    kick = math.radians(90 - pitch_kick_deg)
    kick_dir = math.cos(kick) * horiz + math.sin(kick) * U

    mass = veh.payload_kg + sum(s.prop_kg + s.dry_kg for s in veh.stages)
    stage_idx, prop_left, burning = 0, veh.stages[0].prop_kg, True
    t, max_q, max_q_t, max_q_re, max_M = 0.0, 0.0, 0.0, 0.0, 0.0
    events, hist = [], []
    chute_cda = 0.0
    chute_stage = 0          # 0 none, 1 drogue, 2 main
    chute_from, chute_to, chute_t0, chute_fill = 0.0, 0.0, 0.0, 1.0

    def grav(rv):
        rn = np.linalg.norm(rv)
        a = -ak.MU_EARTH * rv / rn ** 3
        if j2:
            z2 = (rv[2] / rn) ** 2
            k = 1.5 * ak.J2_EARTH * ak.MU_EARTH * ak.R_EARTH ** 2 / rn ** 5
            a = a + k * rv * (5 * z2 - 1) - 2 * k * np.array([0, 0, rv[2]])
        return a

    def wind_eci(rv):
        h_ = np.linalg.norm(rv) - R
        if wind_profile is not None:
            we, wn = wind_at(wind_profile, h_)
        else:
            if wind_en_mps == (0.0, 0.0) or h_ > wind_top_m:
                return np.zeros(3)
            we, wn = wind_en_mps
        if we == 0.0 and wn == 0.0:
            return np.zeros(3)
        up = rv / np.linalg.norm(rv)
        east = np.cross([0.0, 0.0, 1.0], up)
        east /= np.linalg.norm(east)
        north = np.cross(up, east)
        return we * east + wn * north

    def accel(rv, vv, thrust_dir, thrust, m):
        h = np.linalg.norm(rv) - R
        v_air = vv - np.cross(w, rv) - wind_eci(rv)
        Va = np.linalg.norm(v_air)
        atm = ak.atmosphere(max(h, 0.0))
        q = 0.5 * atm.rho * Va * Va
        drag = q * (veh.area * drag_coefficient(Va / atm.a) + chute_cda) if h < 1_000_000 else 0.0
        a = grav(rv) + thrust * thrust_dir / m
        if Va > 1e-6:
            a = a - drag * v_air / Va / m
        return a

    while t < t_max:
        h = np.linalg.norm(r) - R
        v_air = v - np.cross(w, r) - wind_eci(r)
        Va = float(np.linalg.norm(v_air))
        atm = ak.atmosphere(max(h, 0.0))
        M = Va / atm.a
        q = ak.dynamic_pressure(atm.rho, Va)
        ascending = "apogee" not in [e[1] for e in events]
        if ascending and q > max_q:
            max_q, max_q_t = q, t
        if not ascending:
            max_q_re = max(max_q_re, q)
        max_M = max(max_M, M)

        up = r / np.linalg.norm(r)
        if t < kick_time_s or Va < 1.0:
            tdir = up
        elif t < kick_time_s + 1.5 * dt:
            tdir = kick_dir
            v = np.cross(w, r) + Va * kick_dir          # rotate air-relative velocity onto kick
        else:
            tdir = v_air / Va

        thrust = 0.0
        if burning:
            st = veh.stages[stage_idx]
            mdot = ak.mass_flow_from_thrust(st.thrust_N, st.isp_s)
            burn = min(prop_left, mdot * dt)
            thrust = st.thrust_N * burn / (mdot * dt)

        m = mass
        k1v = accel(r, v, tdir, thrust, m); k1r = v
        k2v = accel(r + dt / 2 * k1r, v + dt / 2 * k1v, tdir, thrust, m); k2r = v + dt / 2 * k1v
        k3v = accel(r + dt / 2 * k2r, v + dt / 2 * k2v, tdir, thrust, m); k3r = v + dt / 2 * k2v
        k4v = accel(r + dt * k3r, v + dt * k3v, tdir, thrust, m); k4r = v + dt * k3v
        r = r + dt / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        t += dt

        if burning:
            prop_left -= burn
            mass -= burn
            if prop_left <= 1e-9:
                events.append((round(t, 2), f"stage {stage_idx + 1} burnout", round(h / 1000, 2)))
                mass -= st.dry_kg
                stage_idx += 1
                if stage_idx < len(veh.stages):
                    prop_left = veh.stages[stage_idx].prop_kg
                else:
                    burning = False

        # ground position: rotate ECI -> ECEF by Earth angle, then geocentric lat/lon
        th = ak.OMEGA_EARTH * t
        c, s = math.cos(th), math.sin(th)
        x_e = np.array([c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2]])
        lat = math.asin(x_e[2] / np.linalg.norm(x_e))
        lon = math.atan2(x_e[1], x_e[0])
        h_new = np.linalg.norm(r) - R
        hist.append((t, _great_circle_km(lat0, lon0, lat, lon), h_new,
                     float(np.linalg.norm(v - np.cross(w, r))), M, q,
                     math.degrees(lat), math.degrees(lon)))

        if recovery is not None and not ascending and not burning:
            q_now = 0.5 * ak.atmosphere(max(h_new, 0.0)).rho * float(np.linalg.norm(v - np.cross(w, r))) ** 2
            if chute_stage == 0 and h_new < recovery.drogue_alt_m and q_now < recovery.drogue_max_q_pa:
                chute_stage = 1
                chute_from, chute_to, chute_t0, chute_fill = 0.0, recovery.drogue_cd_area_m2, t, recovery.drogue_fill_s
                events.append((round(t, 2), "drogue deploy", round(h_new / 1000, 2)))
            elif chute_stage == 1 and h_new < recovery.main_alt_m and q_now < recovery.main_max_q_pa:
                chute_stage = 2
                chute_from, chute_to, chute_t0, chute_fill = chute_cda, recovery.main_cd_area_m2, t, recovery.main_fill_s
                events.append((round(t, 2), "main deploy", round(h_new / 1000, 2)))

        if chute_stage:
            f = min(1.0, (t - chute_t0) / chute_fill)
            chute_cda = chute_from + f * (chute_to - chute_from)

        if not burning and ascending and np.dot(v, r) <= 0:
            events.append((round(t, 2), "apogee", round(h_new / 1000, 2)))
        if h_new < 0 and t > 1.0:
            events.append((round(t, 2), "impact", 0.0))
            break

    hh = np.array(hist)
    return {
        "apogee_km": float(hh[:, 2].max() / 1000),
        "downrange_km": float(hh[-1, 1]),
        "impact_lat_deg": float(hh[-1, 6]),
        "impact_lon_deg": float(hh[-1, 7]),
        "max_speed_mps": float(hh[:, 3].max()),   # Earth-relative
        "max_mach": max_M,
        "max_q_kpa": max_q / 1000,
        "max_q_time_s": max_q_t,
        "reentry_max_q_kpa": max_q_re / 1000,
        "flight_time_s": t,
        "impact_speed_mps": float(hh[-1, 3]),
        "max_descent_decel_g": float(max(0.0, -(np.diff(hh[:, 3]) / np.diff(hh[:, 0]))[
            hh[:-1, 0] > (next((e[0] for e in events if e[1] == "apogee"), t))].min(initial=0.0)) / ak.G0),
        "launch_site_speed_mps": float(np.linalg.norm(np.cross(w, R * U))),
        "events": events,
        "history": hh[:, :6],
        "ground_track": hh[:, 6:8],
    }


def plot_profile(result: dict, path: str = "flight_profile.png") -> str:
    """Save altitude, speed, Mach and dynamic pressure vs. time (needs matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, _, z, V, M, q = result["history"].T
    ev = [e for e in result["events"] if e[1] != "stage 2 ignition"]
    fig, ax = plt.subplots(4, 1, figsize=(6, 9), sharex=True)
    for a, y, lab in [(ax[0], z / 1000, "Altitude (km)"), (ax[1], V, "Speed (m/s)"),
                      (ax[2], M, "Mach"), (ax[3], q / 1000, "Dynamic pressure (kPa)")]:
        a.plot(t, y, lw=1.6)
        a.set_ylabel(lab)
        a.grid(alpha=0.3)
        for et, _, _ in ev:
            a.axvline(et, color="gray", ls="--", lw=0.8)
    for et, name, _ in ev:
        ax[0].text(et, ax[0].get_ylim()[1] * 0.97, name, rotation=90, va="top", ha="right", fontsize=7)
    ax[3].set_xlabel("Time (s)")
    fig.suptitle("Two-stage sounding rocket flight profile (illustrative)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_ground_track(results: dict, path: str = "ground_track.png") -> str:
    """Plot sub-rocket lat/lon for one or more spherical-Earth runs, colored by altitude.
    `results` maps a label to a simulate_spherical() result. Draws the built-in COASTLINES outline; no basemap package needed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, pts in COASTLINES.items():
        xs, ys = zip(*pts)
        ax.fill(xs, ys, color="#e7e5e4", zorder=0) if pts[0] == pts[-1] else None
        ax.plot(xs, ys, color="#78716c", lw=0.9, zorder=1)
    ax.text(-81.6, 28.0, "FLORIDA", color="#78716c", fontsize=8, ha="center", zorder=1)
    ax.text(-83.3, 27.3, "Gulf of Mexico", color="#64748b", fontsize=7, style="italic")
    ax.text(-79.3, 29.2, "Atlantic Ocean", color="#64748b", fontsize=7, style="italic")
    sc = None
    for label, res in results.items():
        lat, lon = res["ground_track"].T
        alt = res["history"][:, 2] / 1000
        sc = ax.scatter(lon, lat, c=alt, cmap="viridis", s=4, vmin=0)
        ax.annotate(f"{label}\nimpact {res['downrange_km']:.0f} km",
                    (lon[-1], lat[-1]), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
        ax.plot(lon[-1], lat[-1], "x", color="crimson", ms=8)
    first = next(iter(results.values()))["ground_track"][0]
    ax.plot(first[1], first[0], "^", color="black", ms=8, label="launch site")
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.set_aspect(1 / math.cos(math.radians(first[0])))   # local equal-distance scaling
    lons = np.concatenate([r["ground_track"][:, 1] for r in results.values()])
    span = (lons.max() - lons.min()) * 0.6
    ax.set_xlim(lons.min() - 0.4, lons.max() + 0.4)
    ax.set_ylim(first[0] - span / 2, first[0] + span / 2)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(sc, ax=ax, label="Altitude (km)")
    ax.set_title("Ground track, spherical rotating Earth (illustrative)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# =========================================================== layered winds
def wind_at(profile: list, h_m: float) -> tuple:
    """Linear interpolation of a [(alt_m, east, north), ...] profile; zero above the top level."""
    if h_m > profile[-1][0]:
        return 0.0, 0.0
    if h_m <= profile[0][0]:
        return profile[0][1], profile[0][2]
    for (h0, e0, n0), (h1, e1, n1) in zip(profile, profile[1:]):
        if h_m <= h1:
            f = (h_m - h0) / (h1 - h0)
            return e0 + f * (e1 - e0), n0 + f * (n1 - n0)
    return 0.0, 0.0


# Typical winter Florida profile shape: light surface wind, jet stream near 10-12 km.
# Illustrative values, not a forecast.
EXAMPLE_PROFILE = [
    (0, -3.0, 2.0), (500, -5.0, 3.0), (1_500, -2.0, 4.0), (3_000, 5.0, 3.0),
    (6_000, 15.0, 2.0), (10_000, 35.0, 0.0), (12_000, 40.0, -2.0),
    (15_000, 20.0, -1.0), (20_000, 5.0, 0.0), (25_000, 0.0, 0.0),
]


def wind_weighting(veh: Vehicle = None, layers: list = None, dt: float = 0.2,
                   probe_mps: float = 5.0) -> list:
    """Ballistic wind-weighting: put a probe wind in one altitude layer at a time and measure
    the landing shift per m/s (east and north). Returns rows
    (bottom_m, top_m, km_per_mps_east_wind, km_per_mps_north_wind, weight_fraction),
    where weight_fraction is each layer's share of total sensitivity."""
    veh = veh or DEMO
    layers = layers or [(0, 300), (300, 1000), (1000, 2000), (2000, 4000), (4000, 7000),
                        (7000, 10000), (10000, 15000), (15000, 25000)]
    base = simulate_spherical(veh, dt=dt)
    kx = 111.32 * math.cos(math.radians(base["impact_lat_deg"])); ky = 110.57

    def shift(res):
        return math.hypot((res["impact_lon_deg"] - base["impact_lon_deg"]) * kx,
                          (res["impact_lat_deg"] - base["impact_lat_deg"]) * ky)

    rows = []
    for lo, hi in layers:
        def prof(e, n):
            eps = 1.0
            pts = [(0, 0.0, 0.0)] if lo > 0 else []
            pts += [(lo, e, n), (hi, e, n), (hi + eps, 0.0, 0.0)]
            if lo > 0:
                pts.insert(1, (lo - eps, 0.0, 0.0))
            return sorted(pts)
        se = shift(simulate_spherical(veh, dt=dt, wind_profile=prof(probe_mps, 0.0))) / probe_mps
        sn = shift(simulate_spherical(veh, dt=dt, wind_profile=prof(0.0, probe_mps))) / probe_mps
        rows.append([lo, hi, se, sn])
    tot = sum((r[2] + r[3]) / 2 for r in rows)
    return [(lo, hi, se, sn, (se + sn) / 2 / tot) for lo, hi, se, sn in rows]


def ballistic_wind(profile: list, weights: list) -> tuple:
    """Single equivalent (east, north) wind: layer-averaged winds weighted by sensitivity."""
    e = n = 0.0
    for lo, hi, _, _, w in weights:
        hs = np.linspace(lo, hi, 9)
        we = np.mean([wind_at(profile, h)[0] for h in hs])
        wn = np.mean([wind_at(profile, h)[1] for h in hs])
        e += w * we; n += w * wn
    return e, n


def perturbed_vehicle(veh: Vehicle, rng: np.random.Generator,
                      thrust_sd: float = 0.02, isp_sd: float = 0.01, prop_sd: float = 0.01) -> Vehicle:
    """Random per-stage thrust, Isp and propellant-load errors (1-sigma fractions)."""
    stages = tuple(Stage(isp_s=s.isp_s * (1 + rng.normal(0, isp_sd)),
                         thrust_N=s.thrust_N * (1 + rng.normal(0, thrust_sd)),
                         prop_kg=s.prop_kg * (1 + rng.normal(0, prop_sd)),
                         dry_kg=s.dry_kg) for s in veh.stages)
    return Vehicle(stages, veh.payload_kg, veh.diameter_m, veh.length_m)


def landing_dispersion(veh: Vehicle = None, n: int = 40, seed: int = 7,
                       mean_wind_en_mps: tuple = (-5.0, 3.0), wind_sd_mps: float = 6.0,
                       kick_sd_deg: float = 0.3, azimuth_sd_deg: float = 0.5,
                       recovery: Optional[Recovery] = None, dt: float = 0.1, **kw) -> dict:
    """Monte Carlo landing scatter. Each run draws vehicle errors, pitch-kick and launch-azimuth
    errors, and a low-altitude wind. Returns impact points, 1-sigma/3-sigma ellipse axes and
    the per-run inputs. Seeded, so runs are reproducible."""
    veh = veh or DEMO
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n):
        wind = (mean_wind_en_mps[0] + rng.normal(0, wind_sd_mps),
                mean_wind_en_mps[1] + rng.normal(0, wind_sd_mps))
        res = simulate_spherical(perturbed_vehicle(veh, rng),
                                 pitch_kick_deg=4.0 + rng.normal(0, kick_sd_deg),
                                 azimuth_deg=kw.get("azimuth_deg", 90.0) + rng.normal(0, azimuth_sd_deg),
                                 recovery=recovery, wind_en_mps=wind, dt=dt,
                                 **{k: v for k, v in kw.items() if k != "azimuth_deg"})
        runs.append((res["impact_lat_deg"], res["impact_lon_deg"], res["apogee_km"], wind))
    lat = np.array([r[0] for r in runs]); lon = np.array([r[1] for r in runs])
    # local east/north km about the mean impact point
    lat0, lon0 = lat.mean(), lon.mean()
    km_e = (lon - lon0) * 111.32 * math.cos(math.radians(lat0))
    km_n = (lat - lat0) * 110.57
    cov = np.cov(np.vstack([km_e, km_n]))
    evals, evecs = np.linalg.eigh(cov)
    return {
        "impact_lat": lat, "impact_lon": lon, "apogee_km": np.array([r[2] for r in runs]),
        "mean_lat": lat0, "mean_lon": lon0, "km_e": km_e, "km_n": km_n,
        "sigma_major_km": float(math.sqrt(evals[1])), "sigma_minor_km": float(math.sqrt(evals[0])),
        "major_axis_deg_from_east": float(math.degrees(math.atan2(evecs[1, 1], evecs[0, 1]))),
        "cov_km2": cov, "n": n, "seed": seed,
    }


def error_budget(veh: Vehicle = None, dt: float = 0.1, thrust_sd: float = 0.02, isp_sd: float = 0.01,
                 prop_sd: float = 0.01, kick_sd_deg: float = 0.3, azimuth_sd_deg: float = 0.5,
                 wind_sd_mps: float = 6.0, mean_wind_en_mps: tuple = (-5.0, 3.0)) -> list:
    """One-at-a-time sensitivity: shift each error source by +/-1 sigma from the nominal
    (mean-wind) flight and measure the landing shift. Returns rows sorted largest first:
    (source, 1-sigma landing shift km, downrange km, crossrange km).
    Combined 1-sigma = root-sum-square, which assumes the effects are small and independent."""
    veh = veh or DEMO

    def run(v=veh, kick=4.0, az=90.0, wind=mean_wind_en_mps):
        return simulate_spherical(v, pitch_kick_deg=kick, azimuth_deg=az, wind_en_mps=wind, dt=dt)

    def scaled(**f):
        st = tuple(Stage(isp_s=s.isp_s * f.get("isp", 1.0), thrust_N=s.thrust_N * f.get(f"thrust{i}", 1.0),
                         prop_kg=s.prop_kg * f.get("prop", 1.0), dry_kg=s.dry_kg)
                   for i, s in enumerate(veh.stages))
        return Vehicle(st, veh.payload_kg, veh.diameter_m, veh.length_m)

    base = run()
    lat0 = math.radians(base["impact_lat_deg"])
    # downrange direction: launch site -> nominal impact
    de0 = (base["impact_lon_deg"] + 80.6) * math.cos(lat0); dn0 = base["impact_lat_deg"] - 28.5
    ur = np.array([de0, dn0]) / math.hypot(de0, dn0)

    def shift(res):
        e = (res["impact_lon_deg"] - base["impact_lon_deg"]) * 111.32 * math.cos(lat0)
        n = (res["impact_lat_deg"] - base["impact_lat_deg"]) * 110.57
        return np.array([e, n])

    cases = {
        "stage 1 thrust": lambda s: run(v=scaled(thrust0=1 + s * thrust_sd)),
        "stage 2 thrust": lambda s: run(v=scaled(thrust1=1 + s * thrust_sd)),
        "Isp (both stages)": lambda s: run(v=scaled(isp=1 + s * isp_sd)),
        "propellant load": lambda s: run(v=scaled(prop=1 + s * prop_sd)),
        "pitch kick": lambda s: run(kick=4.0 + s * kick_sd_deg),
        "launch azimuth": lambda s: run(az=90.0 + s * azimuth_sd_deg),
        "east wind": lambda s: run(wind=(mean_wind_en_mps[0] + s * wind_sd_mps, mean_wind_en_mps[1])),
        "north wind": lambda s: run(wind=(mean_wind_en_mps[0], mean_wind_en_mps[1] + s * wind_sd_mps)),
    }
    rows = []
    for name, f in cases.items():
        d = (shift(f(+1)) - shift(f(-1))) / 2          # central difference, km per 1 sigma
        down = float(d @ ur); cross = float(d @ np.array([-ur[1], ur[0]]))
        rows.append((name, float(np.hypot(*d)), down, cross))
    rows.sort(key=lambda r: -r[1])
    return rows


def wind_sensitivity(veh: Vehicle = None, dt: float = 0.1, ref_wind_en_mps: tuple = (-5.0, 3.0),
                     kick_deg: float = 4.0, azimuth_deg: float = 90.0,
                     d_ctrl_deg: float = 0.3, d_wind_mps: float = 3.0) -> dict:
    """Linear model of the landing point around a reference flight (central differences).
    J_ctrl: km east/north per degree of (pitch kick, azimuth).
    J_wind: km east/north per m/s of (east wind, north wind).
    Also stores the calm-air impact, which is the default aim point."""
    veh = veh or DEMO

    def impact(kick=kick_deg, az=azimuth_deg, wind=ref_wind_en_mps):
        r = simulate_spherical(veh, pitch_kick_deg=kick, azimuth_deg=az, wind_en_mps=wind, dt=dt)
        return np.array([r["impact_lon_deg"], r["impact_lat_deg"]])

    base = impact()
    kx = 111.32 * math.cos(math.radians(base[1])); ky = 110.57

    def km(p):
        return np.array([(p[0] - base[0]) * kx, (p[1] - base[1]) * ky])

    def col(fp, fm, step):
        return (km(fp) - km(fm)) / (2 * step)

    w0 = np.array(ref_wind_en_mps, float)
    J_ctrl = np.column_stack([
        col(impact(kick=kick_deg + d_ctrl_deg), impact(kick=kick_deg - d_ctrl_deg), d_ctrl_deg),
        col(impact(az=azimuth_deg + d_ctrl_deg), impact(az=azimuth_deg - d_ctrl_deg), d_ctrl_deg)])
    J_wind = np.column_stack([
        col(impact(wind=tuple(w0 + [d_wind_mps, 0])), impact(wind=tuple(w0 - [d_wind_mps, 0])), d_wind_mps),
        col(impact(wind=tuple(w0 + [0, d_wind_mps])), impact(wind=tuple(w0 - [0, d_wind_mps])), d_wind_mps)])
    calm = km(impact(wind=(0.0, 0.0)))
    return {"base_lonlat": base, "km_per_deg_lon": kx, "km_per_deg_lat": ky,
            "J_ctrl": J_ctrl, "J_wind": J_wind, "ref_wind": w0, "calm_impact_km": calm,
            "kick_deg": kick_deg, "azimuth_deg": azimuth_deg}


def compensate_launcher(measured_wind_en_mps: tuple, sens: dict, aim_km: Optional[np.ndarray] = None,
                        kick_limits_deg: tuple = (0.5, 15.0), refine: int = 2, tol_km: float = 1.0,
                        veh: Vehicle = None, dt: float = 0.2) -> tuple:
    """Launcher setting (pitch kick deg, azimuth deg) that puts the predicted landing on the aim
    point (default: the calm-air impact) for the measured wind. This is the classic
    'wind weighting' procedure for unguided sounding rockets: a linear first guess, then
    `refine` predictor-corrector passes through the full trajectory model (refine=0: linear only)."""
    aim = sens["calm_impact_km"] if aim_km is None else np.asarray(aim_km, float)
    dw = np.asarray(measured_wind_en_mps, float) - sens["ref_wind"]
    predicted = sens["J_wind"] @ dw                       # landing shift from wind, current setting
    dc = np.linalg.solve(sens["J_ctrl"], aim - predicted)
    kick = float(np.clip(sens["kick_deg"] + dc[0], *kick_limits_deg))
    az = float(sens["azimuth_deg"] + dc[1])
    # Refine with the full trajectory model (predictor-corrector), as wind-weighting codes do.
    base = sens["base_lonlat"]; kx, ky = sens["km_per_deg_lon"], sens["km_per_deg_lat"]
    for _ in range(refine):
        r = simulate_spherical(veh or DEMO, pitch_kick_deg=kick, azimuth_deg=az,
                               wind_en_mps=tuple(measured_wind_en_mps), dt=dt)
        err = aim - np.array([(r["impact_lon_deg"] - base[0]) * kx, (r["impact_lat_deg"] - base[1]) * ky])
        if np.hypot(*err) < tol_km:
            break
        d = np.linalg.solve(sens["J_ctrl"], err)
        kick = float(np.clip(kick + d[0], *kick_limits_deg))
        az += float(d[1])
    return kick, az


def compensated_dispersion(veh: Vehicle = None, n: int = 40, seed: int = 7,
                           mean_wind_en_mps: tuple = (-5.0, 3.0), wind_sd_mps: float = 6.0,
                           kick_sd_deg: float = 0.3, azimuth_sd_deg: float = 0.5,
                           wind_meas_sd_mps: float = 1.5, sens: Optional[dict] = None,
                           dt: float = 0.2) -> dict:
    """Same random flights as landing_dispersion(seed=...), but the launcher is set from a
    wind measurement with `wind_meas_sd_mps` error per component before each launch.
    Kick and azimuth execution errors still apply on top of the commanded setting."""
    veh = veh or DEMO
    sens = sens or wind_sensitivity(veh, dt=dt, ref_wind_en_mps=mean_wind_en_mps)
    rng = np.random.default_rng(seed)                     # identical draw order to landing_dispersion
    meas_rng = np.random.default_rng(seed + 10_000)       # separate stream for measurement error
    lat, lon, cmd = [], [], []
    for _ in range(n):
        wind = (mean_wind_en_mps[0] + rng.normal(0, wind_sd_mps),
                mean_wind_en_mps[1] + rng.normal(0, wind_sd_mps))
        v = perturbed_vehicle(veh, rng)
        kick_err, az_err = rng.normal(0, kick_sd_deg), rng.normal(0, azimuth_sd_deg)
        measured = (wind[0] + meas_rng.normal(0, wind_meas_sd_mps),
                    wind[1] + meas_rng.normal(0, wind_meas_sd_mps))
        kick, az = compensate_launcher(measured, sens, veh=veh, dt=dt)
        r = simulate_spherical(v, pitch_kick_deg=kick + kick_err, azimuth_deg=az + az_err,
                               wind_en_mps=wind, dt=dt)
        lat.append(r["impact_lat_deg"]); lon.append(r["impact_lon_deg"]); cmd.append((kick, az))
    lat, lon = np.array(lat), np.array(lon)
    kx, ky = sens["km_per_deg_lon"], sens["km_per_deg_lat"]
    aim_lon = sens["base_lonlat"][0] + sens["calm_impact_km"][0] / kx
    aim_lat = sens["base_lonlat"][1] + sens["calm_impact_km"][1] / ky
    km_e = (lon - lon.mean()) * kx; km_n = (lat - lat.mean()) * ky
    cov = np.cov(np.vstack([km_e, km_n]))
    ev = np.linalg.eigvalsh(cov)
    miss = np.hypot((lon - aim_lon) * kx, (lat - aim_lat) * ky)
    return {"impact_lat": lat, "impact_lon": lon, "mean_lat": float(lat.mean()), "mean_lon": float(lon.mean()),
            "km_e": km_e, "km_n": km_n, "cov_km2": cov, "n": n, "seed": seed,
            "sigma_major_km": float(math.sqrt(ev[1])), "sigma_minor_km": float(math.sqrt(ev[0])),
            "aim_lat": aim_lat, "aim_lon": aim_lon, "miss_km": miss,
            "commands": np.array(cmd), "sens": sens}


def plot_dispersion(disp: dict, path: str = "landing_dispersion.png", title: str = "") -> str:
    """Impact scatter with 1-sigma and 3-sigma ellipses over the built-in coastline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lat0 = disp["mean_lat"]
    kx = 111.32 * math.cos(math.radians(lat0)); ky = 110.57
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, pts in COASTLINES.items():
        xs, ys = zip(*pts)
        if pts[0] == pts[-1]:
            ax.fill(xs, ys, color="#e7e5e4", zorder=0)
        ax.plot(xs, ys, color="#78716c", lw=0.9, zorder=1)
    ax.scatter(disp["impact_lon"], disp["impact_lat"], s=14, color="#2563eb", zorder=3, label=f"{disp['n']} impacts")
    evals, evecs = np.linalg.eigh(disp["cov_km2"])
    th = np.linspace(0, 2 * math.pi, 200)
    for k, style in [(1, "-"), (3, "--")]:
        pts = (evecs @ np.diag(np.sqrt(evals)) @ np.vstack([np.cos(th), np.sin(th)])) * k
        ax.plot(disp["mean_lon"] + pts[0] / kx, lat0 + pts[1] / ky, style, color="crimson", lw=1.2,
                label=f"{k}-sigma ellipse")
    ax.plot(-80.6, 28.5, "^", color="black", ms=8, label="launch site")
    lon_all = np.concatenate([disp["impact_lon"], [-80.6]])
    span_x = lon_all.max() - lon_all.min() + 1.0
    ax.set_xlim(lon_all.min() - 0.5, lon_all.max() + 0.5)
    ax.set_ylim(lat0 - span_x * 0.4, lat0 + span_x * 0.4)
    ax.set_aspect(1 / math.cos(math.radians(lat0)))
    ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg N)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
    ax.set_title(title or f"Landing dispersion (1-sigma {disp['sigma_major_km']:.1f} x "
                          f"{disp['sigma_minor_km']:.1f} km), illustrative", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path


def plot_error_budget(rows: list, path: str = "error_budget.png") -> str:
    """Horizontal bars of 1-sigma landing shift per error source, with share of variance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    tot2 = sum(v * v for v in vals)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(names, vals, color=["#dc2626" if "wind" in n else "#2563eb" for n in names])
    for b, v in zip(bars, vals):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f} km  ({100 * v * v / tot2:.0f}%)" if v * v / tot2 >= 0.01 else f"{v:.1f} km  (<1%)",
                va="center", fontsize=8)
    ax.set_xlabel("Landing shift for a 1-sigma error (km)")
    ax.set_xlim(0, max(vals) * 1.35)
    ax.set_title(f"Landing error budget, combined 1-sigma ~ {math.sqrt(tot2):.0f} km (illustrative)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path


def plot_compensation(uncomp: dict, comp: dict, path: str = "wind_compensation.png") -> str:
    """Side-by-side: same random flights, fixed launcher vs. wind-compensated launcher."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lat0 = comp["aim_lat"]
    kx = 111.32 * math.cos(math.radians(lat0)); ky = 110.57
    lons = np.concatenate([uncomp["impact_lon"], comp["impact_lon"], [-80.6]])
    lats = np.concatenate([uncomp["impact_lat"], comp["impact_lat"], [28.5]])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, pts in COASTLINES.items():
        xs, ys = zip(*pts)
        if pts[0] == pts[-1]:
            ax.fill(xs, ys, color="#e7e5e4", zorder=0)
        ax.plot(xs, ys, color="#78716c", lw=0.9, zorder=1)
    th = np.linspace(0, 2 * math.pi, 200)
    for d, color, label in [(uncomp, "#9ca3af", "fixed launcher"), (comp, "#16a34a", "wind-compensated")]:
        ax.scatter(d["impact_lon"], d["impact_lat"], s=16, color=color, zorder=3,
                   label=f"{label} (1-sigma {d['sigma_major_km']:.0f} x {d['sigma_minor_km']:.0f} km)")
        ev, evec = np.linalg.eigh(d["cov_km2"])
        p = (evec @ np.diag(np.sqrt(ev)) @ np.vstack([np.cos(th), np.sin(th)])) * 2
        ax.plot(d["mean_lon"] + p[0] / kx, d["mean_lat"] + p[1] / ky, "-", color=color, lw=1.1)
    ax.plot(comp["aim_lon"], comp["aim_lat"], "*", color="crimson", ms=13, zorder=4, label="aim point")
    ax.plot(-80.6, 28.5, "^", color="black", ms=8, label="launch site")
    ax.set_xlim(lons.min() - 0.4, lons.max() + 0.4)
    yc = (lats.min() + lats.max()) / 2; span = (lons.max() - lons.min() + 0.8) * 0.42
    ax.set_ylim(yc - span, yc + span)
    ax.set_aspect(1 / math.cos(math.radians(lat0)))
    ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg N)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Wind compensation: same flights, 2-sigma ellipses (illustrative)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path


def plot_wind_weighting(weights: list, profile: list = None, path: str = "wind_weighting.png") -> str:
    """Left: wind profile (east/north vs altitude). Right: each layer's share of landing sensitivity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    profile = profile or EXAMPLE_PROFILE
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 4.5), sharey=True)
    hs = np.linspace(0, profile[-1][0], 300)
    a1.plot([wind_at(profile, h)[0] for h in hs], hs / 1000, label="east")
    a1.plot([wind_at(profile, h)[1] for h in hs], hs / 1000, label="north")
    a1.axvline(0, color="gray", lw=0.6)
    a1.set_xlabel("Wind (m/s)"); a1.set_ylabel("Altitude (km)"); a1.legend(fontsize=8)
    a1.set_title("Example wind profile", fontsize=9); a1.grid(alpha=0.3)
    for lo, hi, _, _, w in weights:
        a2.barh((lo + hi) / 2000, w * 100, height=(hi - lo) / 1000 * 0.9, color="#2563eb")
        a2.text(w * 100 + 0.8, (lo + hi) / 2000, f"{w * 100:.0f}%", va="center", fontsize=8)
    a2.set_xlabel("Share of landing sensitivity (%)")
    a2.set_title("Layer weights", fontsize=9); a2.grid(axis="x", alpha=0.3)
    a2.set_xlim(0, max(w for *_, w in weights) * 130)
    fig.suptitle("Ballistic wind weighting (illustrative)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path


if __name__ == "__main__":
    flat = simulate(DEMO)
    sph = simulate_spherical(DEMO)
    print("Two-stage sounding rocket (illustrative), launched east from 28.5 N")
    print(f"  ideal delta-v {flat['ideal_dv_mps']:.0f} m/s; pad rotation speed {sph['launch_site_speed_mps']:.0f} m/s\n")
    print(f"  {'':22}{'flat Earth':>12}{'round+rotating':>16}")
    for key, label, fmt in [("apogee_km", "apogee (km)", ".1f"), ("downrange_km", "downrange (km)", ".1f"),
                            ("max_speed_mps", "max speed (m/s)", ".0f"), ("max_mach", "max Mach", ".2f"),
                            ("max_q_kpa", "ascent max-q (kPa)", ".1f"),
                            ("reentry_max_q_kpa", "reentry max-q (kPa)", ".1f"),
                            ("flight_time_s", "flight time (s)", ".1f")]:
        print(f"  {label:<22}{flat[key]:>12{fmt}}{sph[key]:>16{fmt}}")
    print(f"\n  impact point {sph['impact_lat_deg']:.2f} N, {sph['impact_lon_deg']:.2f} E")
    rec = simulate_spherical(DEMO, recovery=Recovery())
    print(f"\n  with drogue + main parachutes:")
    for t_ev, name, alt in rec["events"]:
        if "deploy" in name:
            print(f"    {name:<14} at {alt:.2f} km (t={t_ev:.0f} s)")
    print(f"    impact speed   {sph['impact_speed_mps']:.0f} -> {rec['impact_speed_mps']:.1f} m/s")
    print(f"    descent time   {sph['flight_time_s'] - next(e[0] for e in sph['events'] if e[1] == 'apogee'):.0f} -> "
          f"{rec['flight_time_s'] - next(e[0] for e in rec['events'] if e[1] == 'apogee'):.0f} s")
    try:
        print("  plot saved:", plot_profile(sph))
        disp = landing_dispersion(n=40)
        print(f"  landing dispersion (40 runs): 1-sigma {disp['sigma_major_km']:.0f} x {disp['sigma_minor_km']:.0f} km")
        print("  plot saved:", plot_dispersion(disp))
        budget = error_budget()
        print("  error budget (1-sigma landing shift):")
        for name, km, _, _ in budget:
            print(f"    {name:<18} {km:6.1f} km")
        print("  plot saved:", plot_error_budget(budget))
        fixed = landing_dispersion(n=20, dt=0.2)
        comp = compensated_dispersion(n=20)
        print(f"  wind compensation: 1-sigma {fixed['sigma_major_km']:.0f} x {fixed['sigma_minor_km']:.0f} km"
              f" -> {comp['sigma_major_km']:.0f} x {comp['sigma_minor_km']:.0f} km,"
              f" median miss {float(np.median(comp['miss_km'])):.0f} km")
        print("  plot saved:", plot_compensation(fixed, comp))
        weights = wind_weighting()
        bw = ballistic_wind(EXAMPLE_PROFILE, weights)
        print(f"  ballistic wind for EXAMPLE_PROFILE: {bw[0]:.1f} m/s east, {bw[1]:.1f} m/s north")
        print("  plot saved:", plot_wind_weighting(weights))
        west = simulate_spherical(DEMO, azimuth_deg=270.0)
        print("  plot saved:", plot_ground_track({"east launch": sph, "west launch": west}))
    except ImportError:
        print("  (install matplotlib to save flight_profile.png)")
