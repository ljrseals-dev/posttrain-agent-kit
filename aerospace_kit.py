"""aerospace_kit.py: textbook aerospace toolkit (SI units unless noted).

Sections:
  1. Constants (Earth, Sun, Moon, time)      9. Flight dynamics (quaternions, 6-DOF, aero forces)
  2. Atmosphere (US Std 1976 + tail to 1000 km) 10. Navigation (KF, EKF, ECI/ECEF/LLH)
  3. Aerodynamics                              11. Reentry & ballistics
  4. Compressible flow                         12. Structures (beams, plates, vessels, fatigue)
  5. Orbital mechanics (incl. Lambert)         13. Controls (PID with anti-windup)
  6. Propulsion                                14. Numerical helpers (RK4, RK45, bisection, Jacobian)
  7. Time systems (JD, GMST, LST)              15. Speculative (provenance-tagged, isolated)
                                               16. Self-test (python aerospace_kit.py)
Every formula outside section 15 is textbook-standard.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

import numpy as np

# =========================================================== 1. CONSTANTS
G0          = 9.80665                 # m/s^2  standard gravity
R_UNIVERSAL = 8314.32                 # J/(kmol K)
M_AIR       = 28.9644                 # kg/kmol
R_AIR       = R_UNIVERSAL / M_AIR     # ~287.05 J/(kg K)
GAMMA_AIR   = 1.4
P0          = 101_325.0               # Pa     sea level
T0          = 288.15                  # K      sea level
RHO0        = 1.225                   # kg/m^3 sea level
A0          = math.sqrt(GAMMA_AIR * R_AIR * T0)

R_EARTH     = 6_378_137.0             # m  WGS84 semi-major
R_EARTH_M   = 6_371_000.0             # m  mean
MU_EARTH    = 3.986004418e14          # m^3/s^2
J2_EARTH    = 1.08262668e-3
OMEGA_EARTH = 7.2921159e-5            # rad/s sidereal
G_CONST     = 6.67430e-11             # m^3/(kg s^2)
C_LIGHT     = 299_792_458.0           # m/s
SIGMA_SB    = 5.670374419e-8          # W/(m^2 K^4)
F_EARTH     = 1.0 / 298.257223563     # WGS84 flattening
E2_EARTH    = F_EARTH * (2 - F_EARTH) # first eccentricity squared
J3_EARTH    = -2.532656485e-6
AU_M        = 1.495978707e11
MU_SUN      = 1.32712440018e20
MU_MOON     = 4.9048695e12
YEAR_S      = 365.242189 * 86400.0
J2000_JD    = 2451545.0

# ========================================================== 2. ATMOSPHERE
# US Standard Atmosphere 1976, geopotential altitude, 0-86 km.
# (H_b [m], T_b [K], L_b [K/m])
_ATM_LAYERS = [
    (0,       288.15, -0.0065),
    (11000,   216.65,  0.0),
    (20000,   216.65,  0.0010),
    (32000,   228.65,  0.0028),
    (47000,   270.65,  0.0),
    (51000,   270.65, -0.0028),
    (71000,   214.65, -0.0020),
    (84852,   186.87, None),
]

def _build_layer_pressures() -> list[float]:
    """Pre-compute base pressure at each layer boundary."""
    ps = [P0]
    for i in range(len(_ATM_LAYERS) - 1):
        hb, tb, lb = _ATM_LAYERS[i]
        hb2 = _ATM_LAYERS[i + 1][0]
        t_top = tb + lb * (hb2 - hb) if lb != 0.0 else tb
        if lb == 0.0:
            p_top = ps[-1] * math.exp(-G0 * (hb2 - hb) / (R_AIR * tb))
        else:
            p_top = ps[-1] * (t_top / tb) ** (-G0 / (R_AIR * lb))
        ps.append(p_top)
    return ps

_ATM_PB = _build_layer_pressures()

@dataclass(frozen=True)
class AtmoState:
    h_m: float        # geometric altitude
    T: float          # K
    p: float          # Pa
    rho: float        # kg/m^3
    a: float          # speed of sound m/s

    @property
    def mu(self) -> float:
        """Sutherland viscosity (valid 0-30 km)."""
        return 1.458e-6 * self.T ** 1.5 / (self.T + 110.4)

def _geopotential_from_geometric(h: float) -> float:
    """H = r0 h / (r0 + h), with r0 = 6356.766 km."""
    r0 = 6_356_766.0
    return r0 * h / (r0 + h)

_TAIL = [  # (h_km, rho_kg_m3, scale_height_km), Vallado Table 8-4 exponential model
    (86, 6.958e-6, 5.877), (100, 5.297e-7, 5.877), (110, 9.661e-8, 7.263),
    (120, 2.438e-8, 9.473), (130, 8.484e-9, 12.636), (140, 3.845e-9, 16.149),
    (150, 2.070e-9, 22.523), (180, 5.464e-10, 29.740), (200, 2.789e-10, 37.105),
    (250, 7.248e-11, 45.546), (300, 2.418e-11, 53.628), (350, 9.518e-12, 53.298),
    (400, 3.725e-12, 58.515), (450, 1.585e-12, 60.828), (500, 6.967e-13, 63.822),
    (600, 1.454e-13, 71.835), (700, 3.614e-14, 88.667), (800, 1.170e-14, 124.64),
    (900, 5.245e-15, 181.05), (1000, 3.019e-15, 268.00),
]


def density_high_altitude(h_m: float) -> float:
    """Exponential piecewise density, 86-1000 km (rough; solar-activity independent)."""
    hk = h_m / 1000.0
    row = _TAIL[0]
    for r in _TAIL:
        if hk >= r[0]:
            row = r
    h0, r0, H = row
    return r0 * math.exp(-(hk - h0) / H)


def atmosphere(h_m: float) -> AtmoState:
    """US Standard Atmosphere 1976 for 0-86 km. Above 86 km density uses an exponential
    tail and temperature is held at 186.87 K, so treat T, p, a there as indicative only."""
    if h_m > 86_000.0:
        T = 186.87
        rho = density_high_altitude(h_m)
        return AtmoState(h_m=h_m, T=T, p=rho * R_AIR * T, rho=rho, a=math.sqrt(GAMMA_AIR * R_AIR * T))
    H = _geopotential_from_geometric(max(0.0, h_m))
    if H >= _ATM_LAYERS[-1][0]:
        # extrapolate isothermal above top
        hb, tb, _ = _ATM_LAYERS[-1]
        T = tb
        p = _ATM_PB[-1] * math.exp(-G0 * (H - hb) / (R_AIR * tb))
    else:
        idx = 0
        for i in range(len(_ATM_LAYERS) - 1):
            if H < _ATM_LAYERS[i + 1][0]:
                idx = i
                break
        hb, tb, lb = _ATM_LAYERS[idx]
        pb = _ATM_PB[idx]
        if lb == 0.0:
            T = tb
            p = pb * math.exp(-G0 * (H - hb) / (R_AIR * tb))
        else:
            T = tb + lb * (H - hb)
            p = pb * (T / tb) ** (-G0 / (R_AIR * lb))
    rho = p / (R_AIR * T)
    a = math.sqrt(GAMMA_AIR * R_AIR * T)
    return AtmoState(h_m=h_m, T=T, p=p, rho=rho, a=a)

# ======================================================= 3. AERODYNAMICS
def dynamic_pressure(rho: float, V: float) -> float:
    """q = 0.5 * rho * V^2."""
    return 0.5 * rho * V * V

def reynolds_number(rho: float, V: float, L: float, mu: float) -> float:
    return rho * V * L / mu

def kutta_joukowski_lift(rho: float, V: float, gamma: float) -> float:
    """L' = rho * V * Gamma  (lift per unit span, N/m)."""
    return rho * V * gamma

def kutta_joukowski_gamma_from_lift(L_per_span: float, rho: float, V: float) -> float:
    return L_per_span / (rho * V)

def thin_airfoil_cl(alpha_rad: float, alpha_L0: float = 0.0) -> float:
    """Thin airfoil theory: Cl = 2*pi*(alpha - alpha_L0)."""
    return 2.0 * math.pi * (alpha_rad - alpha_L0)


def oswald_efficiency(AR: float) -> float:
    """Raymer empirical estimate for straight wings: e = 1.78(1 - 0.045 AR^0.68) - 0.64."""
    return 1.78 * (1.0 - 0.045 * AR ** 0.68) - 0.64


def finite_wing_cl_alpha(a0: float, AR: float, e: float = 1.0) -> float:
    """Lifting-line lift slope: a = a0 / (1 + a0/(pi e AR))."""
    return a0 / (1.0 + a0 / (math.pi * e * AR))


def induced_drag_coefficient(CL: float, AR: float, e: float) -> float:
    """CDi = CL^2 / (pi e AR)."""
    return CL * CL / (math.pi * e * AR)


def lift_to_drag(CL: float, CD0: float, AR: float, e: float) -> float:
    return CL / (CD0 + induced_drag_coefficient(CL, AR, e))


def max_lift_to_drag(CD0: float, AR: float, e: float) -> float:
    """(L/D)max = 0.5 * sqrt(pi e AR / CD0)."""
    return 0.5 * math.sqrt(math.pi * e * AR / CD0)


# ===================================================== 4. COMPRESSIBILITY
def mach_number(V: float, a: float) -> float:
    return V / a


def prandtl_glauert(cp0: float, M: float) -> float:
    """Cp = Cp0 / sqrt(1 - M^2), subsonic only."""
    if M >= 1.0:
        raise ValueError("Prandtl-Glauert valid only for M < 1")
    return cp0 / math.sqrt(1.0 - M * M)


def karman_tsien(cp0: float, M: float) -> float:
    if M >= 1.0:
        raise ValueError("Karman-Tsien valid only for M < 1")
    b = math.sqrt(1.0 - M * M)
    return cp0 / (b + (M * M / (1.0 + b)) * cp0 / 2.0)


def isentropic_ratios(M: float, g: float = GAMMA_AIR) -> Tuple[float, float, float]:
    """(T0/T, p0/p, rho0/rho)."""
    t = 1.0 + 0.5 * (g - 1.0) * M * M
    return t, t ** (g / (g - 1.0)), t ** (1.0 / (g - 1.0))


def normal_shock(M1: float, g: float = GAMMA_AIR) -> Tuple[float, float, float]:
    """Returns (M2, p2/p1, T2/T1) across a normal shock."""
    if M1 <= 1.0:
        raise ValueError("Normal shock requires M1 > 1")
    M2 = math.sqrt((1 + 0.5 * (g - 1) * M1 ** 2) / (g * M1 ** 2 - 0.5 * (g - 1)))
    p21 = 1 + 2 * g / (g + 1) * (M1 ** 2 - 1)
    r21 = (g + 1) * M1 ** 2 / ((g - 1) * M1 ** 2 + 2)
    return M2, p21, p21 / r21


def korn_drag_divergence_mach(t_c: float, CL: float, kappa_a: float = 0.95, sweep_rad: float = 0.0) -> float:
    """Korn equation with sweep: M_dd = ka/cos - (t/c)/cos^2 - CL/(10 cos^3)."""
    c = math.cos(sweep_rad)
    return kappa_a / c - t_c / c ** 2 - CL / (10 * c ** 3)


# ================================================== 5. ORBITAL MECHANICS
def circular_velocity(r: float, mu: float = MU_EARTH) -> float:
    return math.sqrt(mu / r)


def escape_velocity(r: float, mu: float = MU_EARTH) -> float:
    return math.sqrt(2 * mu / r)


def orbital_period(a: float, mu: float = MU_EARTH) -> float:
    return 2 * math.pi * math.sqrt(a ** 3 / mu)


def vis_viva(r: float, a: float, mu: float = MU_EARTH) -> float:
    return math.sqrt(mu * (2 / r - 1 / a))


def hohmann_transfer(r1: float, r2: float, mu: float = MU_EARTH) -> Tuple[float, float, float]:
    """Returns (dv1, dv2, transfer_time_s)."""
    at = 0.5 * (r1 + r2)
    dv1 = math.sqrt(mu / r1) * (math.sqrt(2 * r2 / (r1 + r2)) - 1)
    dv2 = math.sqrt(mu / r2) * (1 - math.sqrt(2 * r1 / (r1 + r2)))
    return dv1, dv2, math.pi * math.sqrt(at ** 3 / mu)


def solve_kepler(M: float, e: float, tol: float = 1e-12, max_iter: int = 50) -> float:
    """Newton solve of M = E - e sin E (elliptic)."""
    E = M if e < 0.8 else math.pi
    for _ in range(max_iter):
        dE = (E - e * math.sin(E) - M) / (1 - e * math.cos(E))
        E -= dE
        if abs(dE) < tol:
            break
    return E


def true_anomaly_from_E(E: float, e: float) -> float:
    return 2 * math.atan2(math.sqrt(1 + e) * math.sin(E / 2), math.sqrt(1 - e) * math.cos(E / 2))


def two_body_propagate(r0: np.ndarray, v0: np.ndarray, dt: float, mu: float = MU_EARTH,
                       steps: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """RK4 propagation of the two-body problem."""
    def f(y):
        r = y[:3]
        return np.concatenate([y[3:], -mu * r / np.linalg.norm(r) ** 3])
    y = np.concatenate([r0, v0]).astype(float)
    h = dt / steps
    for _ in range(steps):
        k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y[:3], y[3:]


def j2_raan_drift(a: float, e: float, i_rad: float, mu: float = MU_EARTH,
                  R: float = R_EARTH, J2: float = J2_EARTH) -> float:
    """dRAAN/dt [rad/s] = -1.5 n J2 (R/p)^2 cos i."""
    n = math.sqrt(mu / a ** 3)
    p = a * (1 - e * e)
    return -1.5 * n * J2 * (R / p) ** 2 * math.cos(i_rad)


def sun_synchronous_inclination(a: float, e: float = 0.0) -> float:
    """Inclination [rad] giving RAAN drift = 360 deg / tropical year."""
    target = 2 * math.pi / (365.2422 * 86400)
    n = math.sqrt(MU_EARTH / a ** 3)
    p = a * (1 - e * e)
    c = -target / (1.5 * n * J2_EARTH * (R_EARTH / p) ** 2)
    if abs(c) > 1:
        raise ValueError("No sun-synchronous inclination at this altitude")
    return math.acos(c)


# =================================================== 6. ROCKET PROPULSION
def tsiolkovsky_dv(isp_s: float, m0: float, mf: float) -> float:
    return isp_s * G0 * math.log(m0 / mf)


def mass_ratio_for_dv(dv: float, isp_s: float) -> float:
    return math.exp(dv / (isp_s * G0))


def mass_flow_from_thrust(thrust_N: float, isp_s: float) -> float:
    return thrust_N / (isp_s * G0)


def staged_dv(stages: list, payload_kg: float) -> float:
    """stages: list of (isp_s, propellant_kg, dry_kg), bottom stage first."""
    upper = payload_kg + sum(p + d for _, p, d in stages)
    total = 0.0
    for isp, prop, dry in stages:
        m0 = upper
        mf = m0 - prop
        total += tsiolkovsky_dv(isp, m0, mf)
        upper = mf - dry
    return total


def thrust_coefficient(pe_p0: float, pa_p0: float, eps: float, g: float = 1.2) -> float:
    """Ideal nozzle CF (pressures normalized by chamber pressure)."""
    t1 = 2 * g * g / (g - 1) * (2 / (g + 1)) ** ((g + 1) / (g - 1))
    t2 = 1 - pe_p0 ** ((g - 1) / g)
    return math.sqrt(t1 * t2) + (pe_p0 - pa_p0) * eps


# ==================================================== 7. FLIGHT DYNAMICS
def quat_multiply(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamilton product, scalar-first [w, x, y, z]."""
    w0, x0, y0, z0 = q; w1, x1, y1, z1 = r
    return np.array([w0*w1 - x0*x1 - y0*y1 - z0*z1,
                     w0*x1 + x0*w1 + y0*z1 - z0*y1,
                     w0*y1 - x0*z1 + y0*w1 + z0*x1,
                     w0*z1 + x0*y1 - y0*x1 + z0*w1])


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    ax = np.asarray(axis, float); ax = ax / np.linalg.norm(ax)
    return np.concatenate([[math.cos(angle / 2)], ax * math.sin(angle / 2)])


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
                     [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]])


def quat_rotate(q: np.ndarray, v) -> np.ndarray:
    return quat_to_dcm(q) @ np.asarray(v, float)


@dataclass
class RigidBody6DOF:
    """Rigid body: inertial position/velocity, body-frame rates, scalar-first quaternion."""
    mass: float
    inertia: np.ndarray
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def step(self, F_inertial, M_body, dt: float) -> None:
        """Semi-implicit Euler step with quaternion renormalization."""
        F = np.asarray(F_inertial, float); M = np.asarray(M_body, float)
        I = self.inertia
        wdot = np.linalg.solve(I, M - np.cross(self.omega, I @ self.omega))
        self.omega = self.omega + wdot * dt
        self.vel = self.vel + F / self.mass * dt
        self.pos = self.pos + self.vel * dt
        qdot = 0.5 * quat_multiply(self.q, np.concatenate([[0.0], self.omega]))
        self.q = self.q + qdot * dt
        self.q /= np.linalg.norm(self.q)


# ========================================================= 8. NAVIGATION
class KalmanFilter:
    """Linear discrete Kalman filter."""

    def __init__(self, F, H, Q, R, x0, P0):
        self.F, self.H, self.Q, self.R = map(lambda a: np.atleast_2d(np.asarray(a, float)), (F, H, Q, R))
        self.x = np.asarray(x0, float).reshape(-1)
        self.P = np.atleast_2d(np.asarray(P0, float))

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z) -> np.ndarray:
        z = np.asarray(z, float).reshape(-1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(len(self.x))
        self.P = (I - K @ self.H) @ self.P @ (I - K @ self.H).T + K @ self.R @ K.T  # Joseph form
        return self.x


# =================================================== 9. REENTRY / BALLISTICS
def ballistic_coefficient(m: float, Cd: float, A: float) -> float:
    return m / (Cd * A)


def allen_eggers_velocity(h: float, V_e: float, beta: float, gamma_rad: float,
                          H_scale: float = 7200.0) -> float:
    """Allen-Eggers: V = V_e exp(-rho0 H exp(-h/H) / (2 beta sin gamma))."""
    rho = RHO0 * math.exp(-h / H_scale)
    return V_e * math.exp(-rho * H_scale / (2 * beta * math.sin(gamma_rad)))


def allen_eggers_peak_decel(V_e: float, gamma_rad: float, H_scale: float = 7200.0) -> float:
    """Peak deceleration [m/s^2] = V_e^2 sin(gamma) / (2 e H)."""
    return V_e ** 2 * math.sin(gamma_rad) / (2 * math.e * H_scale)


def ballistic_trajectory(V0: float, gamma0_rad: float, h0: float, beta: float,
                         dt: float = 0.05, t_max: float = 2000.0):
    """Flat-earth point-mass with US76 drag. Returns list of (t, x, h, V)."""
    x, h = 0.0, h0
    vx, vz = V0 * math.cos(gamma0_rad), V0 * math.sin(gamma0_rad)
    out, t = [(0.0, x, h, V0)], 0.0
    while t < t_max and h >= 0.0:
        V = math.hypot(vx, vz)
        rho = atmosphere(h).rho
        D = 0.5 * rho * V * V / beta
        ax = -D * vx / V if V else 0.0
        az = (-D * vz / V if V else 0.0) - G0
        vx += ax * dt; vz += az * dt
        x += vx * dt; h += vz * dt; t += dt
        out.append((t, x, h, math.hypot(vx, vz)))
    return out


def stagnation_heat_flux_sutton_graves(rho: float, V: float, r_nose: float, k: float = 1.7415e-4) -> float:
    """Sutton-Graves (Earth): q = k sqrt(rho/r_n) V^3 [W/m^2]."""
    return k * math.sqrt(rho / r_nose) * V ** 3


# ========================================================= 10. STRUCTURES
def euler_buckling_load(E: float, I: float, L: float, K: float = 1.0) -> float:
    """P_cr = pi^2 E I / (K L)^2."""
    return math.pi ** 2 * E * I / (K * L) ** 2


def cantilever_tip_deflection(P: float, L: float, E: float, I: float) -> float:
    return P * L ** 3 / (3 * E * I)


def simply_supported_max_deflection_udl(w: float, L: float, E: float, I: float) -> float:
    return 5 * w * L ** 4 / (384 * E * I)


def bending_stress(M: float, c: float, I: float) -> float:
    return M * c / I


def rect_second_moment(b: float, h: float) -> float:
    return b * h ** 3 / 12.0


def tube_second_moment(d_out: float, d_in: float) -> float:
    return math.pi * (d_out ** 4 - d_in ** 4) / 64.0



# =========================================== 3b. AERODYNAMICS (additions)
def helmbold_cl_alpha(a0: float, AR: float, sweep_rad: float = 0.0) -> float:
    """Helmbold/DATCOM lift-curve slope for low-AR or swept wings [per rad]."""
    k = a0 / (2 * math.pi)
    return 2 * math.pi * AR / (2 + math.sqrt(4 + (AR / k) ** 2 * (1 + math.tan(sweep_rad) ** 2)))


def flap_effectiveness_tau(cf_c: float) -> float:
    """Thin-airfoil flap effectiveness: tau = 1 - (theta_f - sin theta_f)/pi, cos theta_f = 2cf/c - 1."""
    th = math.acos(2 * cf_c - 1)
    return 1 - (th - math.sin(th)) / math.pi


def skin_friction_laminar(Re: float) -> float:
    """Blasius flat plate, average Cf = 1.328/sqrt(Re)."""
    return 1.328 / math.sqrt(Re)


def skin_friction_turbulent(Re: float, M: float = 0.0) -> float:
    """Prandtl-Schlichting with compressibility: Cf = 0.455/(log10 Re)^2.58/(1+0.144M^2)^0.65."""
    return 0.455 / (math.log10(Re) ** 2.58 * (1 + 0.144 * M * M) ** 0.65)


def downwash_gradient(CL_alpha_w: float, AR: float) -> float:
    """d(epsilon)/d(alpha) = 2 CL_alpha / (pi AR)."""
    return 2 * CL_alpha_w / (math.pi * AR)


# ========================================= 4b. COMPRESSIBLE (additions)
def oblique_shock_beta(M1: float, theta_rad: float, g: float = GAMMA_AIR, weak: bool = True) -> float:
    """Shock angle from theta-beta-M relation (weak or strong solution)."""
    mu = math.asin(1 / M1)

    def f(b):
        return math.tan(theta_rad) - 2 / math.tan(b) * (M1 ** 2 * math.sin(b) ** 2 - 1) / \
            (M1 ** 2 * (g + math.cos(2 * b)) + 2)
    # locate max-deflection beta, then bisect on the requested branch
    bs = np.linspace(mu + 1e-6, math.pi / 2 - 1e-6, 2000)
    vals = [f(b) for b in bs]
    imin = int(np.argmin(vals))
    if vals[imin] > 0:
        raise ValueError("Detached shock: theta exceeds theta_max")
    lo, hi = (mu + 1e-6, bs[imin]) if weak else (bs[imin], math.pi / 2 - 1e-6)
    return bisection(f, lo, hi)


def oblique_shock(M1: float, theta_rad: float, g: float = GAMMA_AIR):
    """Returns (beta, M2, p2/p1) for weak oblique shock."""
    beta = oblique_shock_beta(M1, theta_rad, g)
    Mn1 = M1 * math.sin(beta)
    Mn2, p21, _ = normal_shock(Mn1, g)
    return beta, Mn2 / math.sin(beta - theta_rad), p21


def prandtl_meyer(M: float, g: float = GAMMA_AIR) -> float:
    """nu(M) [rad]."""
    if M < 1:
        raise ValueError("Prandtl-Meyer requires M >= 1")
    k = math.sqrt((g + 1) / (g - 1))
    return k * math.atan(math.sqrt((M * M - 1) / k ** 2)) - math.atan(math.sqrt(M * M - 1))


def inverse_prandtl_meyer(nu: float, g: float = GAMMA_AIR) -> float:
    return bisection(lambda M: prandtl_meyer(M, g) - nu, 1.0, 50.0, tol=1e-12)


def area_mach_ratio(M: float, g: float = GAMMA_AIR) -> float:
    """A/A* = (1/M) [ (2/(g+1)) (1 + (g-1)/2 M^2) ]^((g+1)/(2(g-1)))."""
    return (1 / M) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * M * M)) ** ((g + 1) / (2 * (g - 1)))


def mach_from_area_ratio(AR: float, supersonic: bool = True, g: float = GAMMA_AIR) -> float:
    if AR < 1:
        raise ValueError("A/A* must be >= 1")
    if supersonic:
        return bisection(lambda M: area_mach_ratio(M, g) - AR, 1.0 + 1e-9, 100.0, tol=1e-12)
    return bisection(lambda M: area_mach_ratio(M, g) - AR, 1e-6, 1.0 - 1e-9, tol=1e-12)


def choked_mass_flow(p0: float, T0_: float, A_star: float, g: float = GAMMA_AIR, R: float = R_AIR) -> float:
    """mdot = A* p0 sqrt(g/(R T0)) (2/(g+1))^((g+1)/(2(g-1)))."""
    return A_star * p0 * math.sqrt(g / (R * T0_)) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))


# ============================================ 5b. ORBITS (additions)
def coe_to_rv(a, e, i, raan, argp, nu, mu=MU_EARTH):
    """Classical elements (rad) -> ECI (r, v)."""
    p = a * (1 - e * e)
    r_pf = np.array([math.cos(nu), math.sin(nu), 0.0]) * p / (1 + e * math.cos(nu))
    v_pf = np.array([-math.sin(nu), e + math.cos(nu), 0.0]) * math.sqrt(mu / p)
    cO, sO, ci, si, cw, sw = math.cos(raan), math.sin(raan), math.cos(i), math.sin(i), math.cos(argp), math.sin(argp)
    Q = np.array([[cO*cw - sO*sw*ci, -cO*sw - sO*cw*ci, sO*si],
                  [sO*cw + cO*sw*ci, -sO*sw + cO*cw*ci, -cO*si],
                  [sw*si,            cw*si,             ci]])
    return Q @ r_pf, Q @ v_pf


def rv_to_coe(r, v, mu=MU_EARTH):
    """ECI (r, v) -> (a, e, i, raan, argp, nu). Angles in rad."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v); hn = np.linalg.norm(h)
    n = np.cross([0, 0, 1.0], h); nn = np.linalg.norm(n)
    ev = ((vn ** 2 - mu / rn) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(ev)
    a = 1 / (2 / rn - vn ** 2 / mu)
    i = math.acos(h[2] / hn)
    raan = math.atan2(n[1], n[0]) % (2 * math.pi) if nn > 1e-12 else 0.0
    if nn > 1e-12 and e > 1e-10:
        argp = math.acos(np.clip(np.dot(n, ev) / (nn * e), -1, 1))
        if ev[2] < 0:
            argp = 2 * math.pi - argp
    else:
        argp = 0.0
    if e > 1e-10:
        nu = math.acos(np.clip(np.dot(ev, r) / (e * rn), -1, 1))
        if np.dot(r, v) < 0:
            nu = 2 * math.pi - nu
    else:
        nu = math.acos(np.clip(np.dot(n, r) / (nn * rn), -1, 1)) if nn > 1e-12 else math.atan2(r[1], r[0]) % (2 * math.pi)
        if nn > 1e-12 and r[2] < 0:
            nu = 2 * math.pi - nu
    return a, e, i, raan, argp, nu


def plane_change_dv(v: float, delta_i_rad: float) -> float:
    return 2 * v * math.sin(delta_i_rad / 2)


def bi_elliptic_transfer(r1: float, r2: float, rb: float, mu: float = MU_EARTH) -> Tuple[float, float]:
    """Returns (total dv, total time)."""
    a1, a2 = 0.5 * (r1 + rb), 0.5 * (r2 + rb)
    dv1 = math.sqrt(2 * mu / r1 - mu / a1) - math.sqrt(mu / r1)
    dv2 = math.sqrt(2 * mu / rb - mu / a2) - math.sqrt(2 * mu / rb - mu / a1)
    dv3 = math.sqrt(2 * mu / r2 - mu / a2) - math.sqrt(mu / r2)
    t = math.pi * (math.sqrt(a1 ** 3 / mu) + math.sqrt(a2 ** 3 / mu))
    return abs(dv1) + abs(dv2) + abs(dv3), t


def _stumpff(z: float) -> Tuple[float, float]:
    if z > 1e-8:
        s = math.sqrt(z); return (1 - math.cos(s)) / z, (s - math.sin(s)) / s ** 3
    if z < -1e-8:
        s = math.sqrt(-z); return (math.cosh(s) - 1) / -z, (math.sinh(s) - s) / s ** 3
    return 0.5, 1 / 6


def lambert_universal(r1, r2, tof: float, mu: float = MU_EARTH, prograde: bool = True):
    """Universal-variable Lambert solver (Curtis Alg. 5.2), zero-revolution. Returns (v1, v2)."""
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    R1, R2 = np.linalg.norm(r1), np.linalg.norm(r2)
    cz = np.cross(r1, r2)[2]
    dth = math.acos(np.clip(np.dot(r1, r2) / (R1 * R2), -1, 1))
    if (prograde and cz < 0) or (not prograde and cz >= 0):
        dth = 2 * math.pi - dth
    A = math.sin(dth) * math.sqrt(R1 * R2 / (1 - math.cos(dth)))

    def y(z):
        C, S = _stumpff(z); return R1 + R2 + A * (z * S - 1) / math.sqrt(C)

    def F(z):
        C, S = _stumpff(z)
        yz = y(z)
        if yz < 0:
            return -tof
        return (yz / C) ** 1.5 * S + A * math.sqrt(yz) - math.sqrt(mu) * tof
    lo = -4 * math.pi ** 2 + 1e-6
    while y(lo) < 0:
        lo += 0.1
    z = bisection(F, lo, 4 * math.pi ** 2 - 1e-6, tol=1e-12, max_iter=500)
    yz = y(z)
    f = 1 - yz / R1
    g = A * math.sqrt(yz / mu)
    gd = 1 - yz / R2
    return (r2 - f * r1) / g, (gd * r2 - r1) / g


def ground_track(r0, v0, duration_s: float, n: int, jd0: float) -> List[Tuple[float, float]]:
    """Sub-satellite (lat_deg, lon_deg) points, two-body + Earth rotation."""
    def f(t, y):
        r = y[:3]; return np.concatenate([y[3:], -MU_EARTH * r / np.linalg.norm(r) ** 3])
    ts, ys = rk4(f, 0.0, np.concatenate([r0, v0]), duration_s / n, n)
    out = []
    for t, yv in zip(ts, ys):
        lat, lon, _ = ecef_to_llh(eci_to_ecef(yv[:3], jd0 + t / 86400))
        out.append((math.degrees(lat), math.degrees(lon)))
    return out


# ========================================= 6b. PROPULSION (additions)
def characteristic_velocity(p_c: float, A_t: float, mdot: float) -> float:
    """c* = p_c A_t / mdot."""
    return p_c * A_t / mdot


def ideal_exhaust_velocity(T_c: float, M_mol: float, pe_pc: float, g: float = 1.2) -> float:
    """ve = sqrt(2g/(g-1) R T_c / M (1 - (pe/pc)^((g-1)/g)))."""
    return math.sqrt(2 * g / (g - 1) * R_UNIVERSAL * T_c / M_mol * (1 - pe_pc ** ((g - 1) / g)))


# ================================================= 7. TIME SYSTEMS
def julian_date(year: int, month: int, day: int, hour: int = 0, minute: int = 0, sec: float = 0.0) -> float:
    """Gregorian UTC -> Julian Date (Vallado Alg. 14, valid 1900-2100)."""
    return (367 * year - int(7 * (year + int((month + 9) / 12)) / 4) + int(275 * month / 9)
            + day + 1721013.5 + ((sec / 60 + minute) / 60 + hour) / 24)


def jd_to_gregorian(jd: float) -> Tuple[int, int, int, float]:
    """JD -> (year, month, day, fractional hours) (Meeus)."""
    z = int(jd + 0.5); f = jd + 0.5 - z
    a = z if z < 2299161 else z + 1 + int((z - 1867216.25) / 36524.25) - int(int((z - 1867216.25) / 36524.25) / 4)
    b = a + 1524; c = int((b - 122.1) / 365.25); d = int(365.25 * c); e = int((b - d) / 30.6001)
    day = b - d - int(30.6001 * e)
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715
    return year, month, day, f * 24


def gmst_rad(jd_ut1: float) -> float:
    """Greenwich Mean Sidereal Time (IAU-82)."""
    T = (jd_ut1 - J2000_JD) / 36525.0
    s = 67310.54841 + (876600 * 3600 + 8640184.812866) * T + 0.093104 * T ** 2 - 6.2e-6 * T ** 3
    return math.radians((s % 86400) / 240.0) % (2 * math.pi)


def lst_rad(jd_ut1: float, lon_rad: float) -> float:
    return (gmst_rad(jd_ut1) + lon_rad) % (2 * math.pi)


# ========================================= 9b. FLIGHT DYNAMICS (additions)
def alpha_beta_from_body_velocity(v_body) -> Tuple[float, float, float]:
    """Returns (V, alpha, beta) from body-axis velocity [u, v, w]."""
    u, v, w = v_body
    V = math.sqrt(u * u + v * v + w * w)
    return V, math.atan2(w, u), math.asin(v / V) if V else 0.0


def aero_forces_moments(rho: float, V: float, S: float, b: float, c: float,
                        CL: float, CD: float, CY: float, Cl: float, Cm: float, Cn: float,
                        alpha: float, beta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Wind-axis coefficients -> body-axis force and moment vectors."""
    q = 0.5 * rho * V * V
    D, Y, L = q * S * CD, q * S * CY, q * S * CL
    ca, sa, cb, sb = math.cos(alpha), math.sin(alpha), math.cos(beta), math.sin(beta)
    F = np.array([-D * ca * cb - Y * ca * sb + L * sa,
                  -D * sb + Y * cb,
                  -D * sa * cb - Y * sa * sb - L * ca])
    M = np.array([q * S * b * Cl, q * S * c * Cm, q * S * b * Cn])
    return F, M


def euler_from_quat(q) -> Tuple[float, float, float]:
    """(roll, pitch, yaw) 3-2-1 from scalar-first quaternion."""
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])


# ========================================= 10b. NAVIGATION (additions)
class ExtendedKalmanFilter:
    """EKF with user-supplied f, h and their Jacobians (or numeric via jacobian())."""

    def __init__(self, f, h, Q, R, x0, P0, F_jac=None, H_jac=None):
        self.f, self.h = f, h
        self.Q, self.R = np.atleast_2d(Q).astype(float), np.atleast_2d(R).astype(float)
        self.x = np.asarray(x0, float).reshape(-1)
        self.P = np.atleast_2d(P0).astype(float)
        self.F_jac = F_jac or (lambda x: jacobian(self.f, x))
        self.H_jac = H_jac or (lambda x: jacobian(self.h, x))

    def predict(self):
        F = self.F_jac(self.x)
        self.x = np.asarray(self.f(self.x), float)
        self.P = F @ self.P @ F.T + self.Q
        return self.x

    def update(self, z):
        H = self.H_jac(self.x)
        y = np.asarray(z, float).reshape(-1) - np.asarray(self.h(self.x), float).reshape(-1)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(len(self.x))
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T
        return self.x


def llh_to_ecef(lat: float, lon: float, h: float) -> np.ndarray:
    """WGS84 geodetic (rad, rad, m) -> ECEF (m)."""
    N = R_EARTH / math.sqrt(1 - E2_EARTH * math.sin(lat) ** 2)
    return np.array([(N + h) * math.cos(lat) * math.cos(lon),
                     (N + h) * math.cos(lat) * math.sin(lon),
                     (N * (1 - E2_EARTH) + h) * math.sin(lat)])


def ecef_to_llh(r) -> Tuple[float, float, float]:
    """ECEF -> WGS84 geodetic via Bowring iteration."""
    x, y, z = r
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - E2_EARTH))
    for _ in range(10):
        N = R_EARTH / math.sqrt(1 - E2_EARTH * math.sin(lat) ** 2)
        h = p / math.cos(lat) - N if abs(math.cos(lat)) > 1e-12 else abs(z) - R_EARTH * (1 - F_EARTH)
        lat_new = math.atan2(z, p * (1 - E2_EARTH * N / (N + h)))
        if abs(lat_new - lat) < 1e-13:
            lat = lat_new; break
        lat = lat_new
    N = R_EARTH / math.sqrt(1 - E2_EARTH * math.sin(lat) ** 2)
    h = p / math.cos(lat) - N if abs(math.cos(lat)) > 1e-12 else abs(z) - R_EARTH * (1 - F_EARTH)
    return lat, lon, h


def _rot_z(th: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def eci_to_ecef(r_eci, jd_ut1: float) -> np.ndarray:
    """Rotation by GMST only (ignores precession, nutation, polar motion)."""
    return _rot_z(gmst_rad(jd_ut1)) @ np.asarray(r_eci, float)


def ecef_to_eci(r_ecef, jd_ut1: float) -> np.ndarray:
    return _rot_z(gmst_rad(jd_ut1)).T @ np.asarray(r_ecef, float)


# ========================================= 12b. STRUCTURES (additions)
def plate_buckling_stress(E: float, nu: float, t: float, b: float, k: float = 4.0) -> float:
    """sigma_cr = k pi^2 E / (12(1-nu^2)) (t/b)^2; k=4 simply supported long plate."""
    return k * math.pi ** 2 * E / (12 * (1 - nu * nu)) * (t / b) ** 2


def thin_wall_pressure_vessel(p: float, r: float, t: float) -> Tuple[float, float]:
    """Cylinder (hoop, axial) stress."""
    return p * r / t, p * r / (2 * t)


def spherical_vessel_stress(p: float, r: float, t: float) -> float:
    return p * r / (2 * t)


def thermal_stress_constrained(E: float, alpha: float, dT: float) -> float:
    return -E * alpha * dT


def basquin_cycles_to_failure(sigma_a: float, sigma_f_prime: float, b: float) -> float:
    """sigma_a = sigma_f' (2N)^b  ->  N."""
    return 0.5 * (sigma_a / sigma_f_prime) ** (1 / b)


def cantilever_first_natural_freq(E: float, I: float, rho_A: float, L: float) -> float:
    """f1 = (1.8751^2 / 2 pi) sqrt(E I / (rho A L^4)) [Hz]."""
    return 1.8751 ** 2 / (2 * math.pi) * math.sqrt(E * I / (rho_A * L ** 4))


# ============================================================ 13. CONTROLS
@dataclass
class PID:
    kp: float
    ki: float
    kd: float
    out_min: float = -math.inf
    out_max: float = math.inf
    _i: float = 0.0
    _prev: Optional[float] = None

    def update(self, error: float, dt: float) -> float:
        d = 0.0 if self._prev is None else (error - self._prev) / dt
        self._prev = error
        i_new = self._i + error * dt
        u = self.kp * error + self.ki * i_new + self.kd * d
        if self.out_min <= u <= self.out_max:
            self._i = i_new                       # conditional integration = anti-windup
        return min(self.out_max, max(self.out_min, u))


def state_feedback_step(A, B, K, x, dt: float) -> np.ndarray:
    """One Euler step of x' = (A - B K) x."""
    A, B, K = map(np.atleast_2d, (A, B, K))
    return np.asarray(x, float) + dt * (A - B @ K) @ np.asarray(x, float)


# ================================================== 14. NUMERICAL HELPERS
def rk4(f: Callable[[float, np.ndarray], np.ndarray], t0: float, y0, dt: float, n: int):
    """Classical RK4. Returns (ts, ys) with shape (n+1, m)."""
    y = np.asarray(y0, float).copy()
    ts = np.linspace(t0, t0 + n * dt, n + 1)
    ys = np.zeros((n + 1, y.size)); ys[0] = y
    for i in range(n):
        t = ts[i]
        k1 = f(t, y); k2 = f(t + dt / 2, y + dt / 2 * k1)
        k3 = f(t + dt / 2, y + dt / 2 * k2); k4 = f(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys[i + 1] = y
    return ts, ys


_DP_C = [0, 1/5, 3/10, 4/5, 8/9, 1, 1]
_DP_A = [[], [1/5], [3/40, 9/40], [44/45, -56/15, 32/9],
         [19372/6561, -25360/2187, 64448/6561, -212/729],
         [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
         [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]]
_DP_B5 = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0]
_DP_B4 = [5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40]


def rk45(f, t0: float, y0, t_end: float, rtol: float = 1e-9, atol: float = 1e-9, max_steps: int = 1_000_000):
    """Dormand-Prince adaptive RK45 with mixed abs/rel error control. Returns (ts, ys)."""
    y = np.asarray(y0, float).copy(); t = float(t0)
    dt = (t_end - t0) / 100.0
    ts, ys = [t], [y.copy()]
    for _ in range(max_steps):
        if t >= t_end:
            break
        dt = min(dt, t_end - t)
        k = [f(t, y)]
        for i in range(1, 7):
            k.append(f(t + _DP_C[i] * dt, y + dt * sum(a * kj for a, kj in zip(_DP_A[i], k))))
        y5 = y + dt * sum(b * kj for b, kj in zip(_DP_B5, k))
        y4 = y + dt * sum(b * kj for b, kj in zip(_DP_B4, k))
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err = float(np.sqrt(np.mean(((y5 - y4) / scale) ** 2)))
        if err <= 1.0:
            t += dt; y = y5; ts.append(t); ys.append(y.copy())
        dt *= min(5.0, max(0.2, 0.9 * (1.0 / max(err, 1e-16)) ** 0.2))
    else:
        raise RuntimeError("rk45: max_steps exceeded")
    return np.array(ts), np.array(ys)


def bisection(f: Callable[[float], float], a: float, b: float, tol: float = 1e-10, max_iter: int = 200) -> float:
    fa, fb = f(a), f(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    for _ in range(max_iter):
        c = 0.5 * (a + b); fc = f(c)
        if fc == 0 or 0.5 * (b - a) < tol:
            return c
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return 0.5 * (a + b)


def jacobian(f: Callable, x, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of vector function f at x."""
    x = np.asarray(x, float)
    f0 = np.atleast_1d(np.asarray(f(x), float))
    J = np.zeros((f0.size, x.size))
    for j in range(x.size):
        h = eps * max(1.0, abs(x[j]))
        dx = np.zeros_like(x); dx[j] = h
        J[:, j] = (np.atleast_1d(f(x + dx)) - np.atleast_1d(f(x - dx))) / (2 * h)
    return J


def linearize(f: Callable[[np.ndarray, np.ndarray], np.ndarray], x0, u0, eps: float = 1e-6):
    """Linearize x' = f(x, u) about (x0, u0). Returns (A, B)."""
    x0, u0 = np.asarray(x0, float), np.asarray(u0, float)
    return jacobian(lambda x: f(x, u0), x0, eps), jacobian(lambda u: f(x0, u), u0, eps)


# ===================================================== 15. SPECULATIVE
class Provenance(str, Enum):
    TEXTBOOK = "textbook"
    SPECULATIVE = "speculative"
    UNVALIDATED_GENERATED = "unvalidated_generated"


@dataclass(frozen=True)
class SpeculativeEntry:
    name: str
    provenance: Provenance
    source: str
    note: str
    physics_validated: bool = False


SPECULATIVE_REGISTRY = (
    SpeculativeEntry("alcubierre_metric", Provenance.SPECULATIVE,
                     "Alcubierre (1994), Class. Quantum Grav. 11 L73",
                     "Requires negative energy density (exotic matter)."),
    SpeculativeEntry("white_toroidal_optimization", Provenance.SPECULATIVE,
                     "H. White, NASA Eagleworks (not peer-reviewed as a result)",
                     "Claimed reduction of exotic-energy requirement. Not a NASA theorem."),
    SpeculativeEntry("uf_clw_108", Provenance.UNVALIDATED_GENERATED,
                     "Grok-generated text",
                     "No scientific standing. Provenance entry only; never computed."),
)


def alcubierre_energy_density(r_s: float, v_s: float, R: float = 1.0, sigma: float = 8.0) -> float:
    """Eulerian energy density T^00 for the Alcubierre tanh bubble at rho=r_s, on the
    x-axis's perpendicular plane maximum (y^2+z^2 = r_s^2 term), geometric units (G=c=1).

    T^00 = -(1/(8 pi)) * v_s^2 * rho_perp^2 / (4 r_s^2) * (df/dr_s)^2.
    Here we take rho_perp = r_s (worst case), so the result is <= 0 for any gradient.
    """
    def f(r):
        return (math.tanh(sigma * (r + R)) - math.tanh(sigma * (r - R))) / (2 * math.tanh(sigma * R))
    h = 1e-6
    dfdr = (f(r_s + h) - f(r_s - h)) / (2 * h)
    return -(1.0 / (8 * math.pi)) * v_s ** 2 * (1.0 / 4.0) * dfdr ** 2


def assert_speculative_isolated(registry=SPECULATIVE_REGISTRY) -> None:
    """Fail closed if any speculative entry is marked validated."""
    for e in registry:
        if e.physics_validated:
            raise AssertionError(f"{e.name} marked physics_validated=True; speculative entries must stay False")


assert_speculative_isolated()


# ============================================================ 16. SELF-TEST
def self_test() -> None:
    assert abs(atmosphere(0).rho - 1.225) < 1e-3
    assert abs(sum(hohmann_transfer(R_EARTH + 300e3, 42_164e3)[:2]) - 3893) < 40
    assert abs(math.degrees(oblique_shock_beta(2.0, math.radians(10))) - 39.31) < 0.05
    assert abs(math.degrees(prandtl_meyer(2.0)) - 26.38) < 0.01
    assert abs(area_mach_ratio(2.0) - 1.6875) < 1e-3
    assert abs(julian_date(2000, 1, 1, 12) - J2000_JD) < 1e-9
    assert_speculative_isolated()
    print("aerospace_kit self-test passed")


if __name__ == "__main__":
    self_test()
