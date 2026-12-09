"""aerospace_full.py: dict-returning, class-based API layered on aerospace_kit.py.

Anything identical to aerospace_kit is imported from it, along with its atmosphere
model and ECI/ECEF rotation. Only functions whose return shape differs are defined here.

Sections (SI units unless noted):
   1. Physical & planetary constants (expanded)
   2. Numerical helpers (RK4, RK45 Dormand-Prince, bisection, linearize)
   3. Time systems (Gregorian <-> JD, GMST, LST)
   4. Atmosphere (US Std 1976, 0-86 km + exponential tail 86-1000 km)
   5. Aerodynamics (thin airfoil, KJ, finite wing, flap, skin friction)
   6. Compressible flow (isentropic, normal/oblique shock, PM, nozzle, choked)
   7. Orbital mechanics (elements<->RV, propagation, Hohmann, plane change,
      Lambert universal, J2, sun-sync, escape, ground track)
   8. Propulsion (Tsiolkovsky, nozzle, staged, c*, CT, mass flow)
   9. Flight dynamics (quaternions, 6DOF w/ aero, Euler, rotations)
  10. Navigation (KF, EKF stub, ECI<->ECEF<->LLH, geodetic)
  11. Reentry (Allen-Eggers, Sutton-Graves, numerical ballistic)
  12. Structures (beams, plates, pressure vessels, fatigue, thermoelastic)
  13. Controls (PID, state feedback)
  14. Speculative (provenance-tagged, isolated)
  15. Self-test
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Shared definitions come from aerospace_kit (single source of truth).
from aerospace_kit import (  # noqa: E402,F401
    A0,
    AU_M,
    AtmoState,
    C_LIGHT,
    F_EARTH,
    G0,
    GAMMA_AIR,
    G_CONST,
    J2000_JD,
    J2_EARTH,
    J3_EARTH,
    MU_EARTH,
    MU_MOON,
    MU_SUN,
    M_AIR,
    OMEGA_EARTH,
    P0,
    RHO0,
    R_AIR,
    R_EARTH,
    R_EARTH_M,
    R_UNIVERSAL,
    SIGMA_SB,
    T0,
    YEAR_S,
    _ATM_LAYERS,
    _ATM_PB,
    _DP_A,
    _DP_B4,
    _DP_B5,
    _DP_C,
    _build_layer_pressures,
    _geopotential_from_geometric,
    atmosphere,
    bisection,
    circular_velocity,
    dynamic_pressure,
    ecef_to_eci,
    eci_to_ecef,
    escape_velocity,
    gmst_rad,
    jd_to_gregorian,
    kutta_joukowski_gamma_from_lift,
    kutta_joukowski_lift,
    reynolds_number,
    rk4,
    rk45,
    thin_airfoil_cl,
    vis_viva,
)


# =========================================================== 1. CONSTANTS

M_SUN_KG    = 1.98892e30
M_MOON_KG   = 7.342e22


# ================================================== 2. NUMERICAL HELPERS


def linearize(f: Callable[[np.ndarray, np.ndarray], np.ndarray],
              x_eq: np.ndarray, u_eq: np.ndarray,
              eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Return (A, B) Jacobians of dx/dt = f(x, u) at equilibrium."""
    x_eq = np.asarray(x_eq, dtype=float)
    u_eq = np.asarray(u_eq, dtype=float)
    nx, nu = x_eq.size, u_eq.size
    A = np.zeros((nx, nx))
    B = np.zeros((nx, nu))
    for i in range(nx):
        dx = np.zeros(nx)
        dx[i] = eps
        A[:, i] = (f(x_eq + dx, u_eq) - f(x_eq - dx, u_eq)) / (2 * eps)
    for i in range(nu):
        du = np.zeros(nu)
        du[i] = eps
        B[:, i] = (f(x_eq, u_eq + du) - f(x_eq, u_eq - du)) / (2 * eps)
    return A, B


# ==================================================== 3. TIME SYSTEMS
def gregorian_to_jd(year: int, month: int, day: int,
                    hour: float = 0.0) -> float:
    """Julian Date from Gregorian calendar (UT1)."""
    if month <= 2:
        year -= 1
        month += 12
    a = year // 100
    b = 2 - a + a // 4
    jd = (math.floor(365.25 * (year + 4716))
          + math.floor(30.6001 * (month + 1))
          + day + b - 1524.5 + hour / 24.0)
    return float(jd)


def lst_rad(jd_ut1: float, longitude_east_rad: float) -> float:
    """Local sidereal time (east longitude positive)."""
    return (gmst_rad(jd_ut1) + longitude_east_rad) % (2.0 * math.pi)


# ======================================================= 4. ATMOSPHERE
# US Standard Atmosphere 1976, 7 layers to 86 km geopotential.


def atmosphere_density(h_m: float) -> float:
    return atmosphere(h_m).rho


# ==================================================== 5. AERODYNAMICS


def thin_airfoil_cl_alpha(AR: float) -> float:
    """3D lift-curve slope corrected for finite aspect ratio (Helmbold)."""
    return 2.0 * math.pi * AR / (AR + 2.0)


def thin_airfoil_cm(alpha_rad: float, x_ac: float = 0.25) -> float:
    return -math.pi / 2.0 * alpha_rad


def induced_drag_coefficient(Cl: float, AR: float, e: float = 0.85) -> float:
    return Cl * Cl / (math.pi * e * AR)


def lift_to_drag(Cl: float, Cd0: float, AR: float, e: float = 0.85) -> float:
    return Cl / (Cd0 + induced_drag_coefficient(Cl, AR, e))


def best_ld_cl(Cd0: float, AR: float, e: float = 0.85) -> float:
    return math.sqrt(Cd0 * math.pi * e * AR)


def flap_effectiveness(eta: float) -> float:
    """τ for flap effectiveness dCl/dδ = τ Cl_α (thin airfoil)."""
    return 1.0 - (math.acos(2.0 * eta - 1.0) - 2.0 * (2.0 * eta - 1.0)
                  * math.sqrt(eta * (1.0 - eta))) / math.pi


def skin_friction_cf_turbulent(Re: float) -> float:
    """Prandtl-Schlichting flat-plate Cf."""
    return 0.455 / (math.log10(Re) ** 2.58)


def skin_friction_cf_laminar(Re: float) -> float:
    """Blasius flat-plate Cf."""
    return 1.328 / math.sqrt(Re)


def downwash_angle(Cl: float, AR: float, e: float = 0.85) -> float:
    """ε = Cl / (π e AR) at the wing (rad)."""
    return Cl / (math.pi * e * AR)


# =========================================== 6. COMPRESSIBLE FLOW
def mach(V: float, a: float) -> float:
    return V / a


def isentropic_T_ratio(M: float, gamma: float = 1.4) -> float:
    return 1.0 + 0.5 * (gamma - 1.0) * M * M


def isentropic_p_ratio(M: float, gamma: float = 1.4) -> float:
    return isentropic_T_ratio(M, gamma) ** (gamma / (gamma - 1.0))


def isentropic_rho_ratio(M: float, gamma: float = 1.4) -> float:
    return isentropic_T_ratio(M, gamma) ** (1.0 / (gamma - 1.0))


def prandtl_glauert(Cl0: float, M: float) -> float:
    if M >= 1.0:
        raise ValueError("Prandtl-Glauert requires M < 1")
    return Cl0 / math.sqrt(1.0 - M * M)


def karman_tsien(Cl0: float, M: float) -> float:
    b2 = 1.0 - M * M
    if b2 <= 0:
        raise ValueError("Karman-Tsien requires M < 1")
    b = math.sqrt(b2)
    return Cl0 / (b + 0.5 * M * M * (1.0 + b))


def pitot_ratio(M: float, gamma: float = 1.4) -> float:
    if M <= 1.0:
        return isentropic_p_ratio(M, gamma)
    return (((gamma + 1.0) * M * M / 2.0) ** (gamma / (gamma - 1.0))
            * ((gamma + 1.0) / (2.0 * gamma * M * M - (gamma - 1.0))) ** (1.0 / (gamma - 1.0)))


def normal_shock_ratios(M1: float, gamma: float = 1.4) -> Dict[str, float]:
    if M1 < 1.0:
        raise ValueError("Normal shock requires M1 >= 1")
    M2 = math.sqrt((1.0 + (gamma - 1.0) / 2.0 * M1 * M1) /
                   (gamma * M1 * M1 - (gamma - 1.0) / 2.0))
    p2_p1 = 1.0 + 2.0 * gamma / (gamma + 1.0) * (M1 * M1 - 1.0)
    rho2_rho1 = (gamma + 1.0) * M1 * M1 / ((gamma - 1.0) * M1 * M1 + 2.0)
    T2_T1 = p2_p1 / rho2_rho1
    p02_p01 = (((gamma + 1.0) * M1 * M1 / ((gamma - 1.0) * M1 * M1 + 2.0))
               ** (gamma / (gamma - 1.0))
               * (1.0 / (2.0 * gamma * M1 * M1 / (gamma + 1.0)
                         - (gamma - 1.0) / (gamma + 1.0))
                  ** (1.0 / (gamma - 1.0))))
    return dict(M2=M2, p2_p1=p2_p1, rho2_rho1=rho2_rho1, T2_T1=T2_T1,
                p02_p01=p02_p01)


def _theta_from_beta(M1: float, beta: float, gamma: float = 1.4) -> float:
    num = 2.0 / math.tan(beta) * (M1 * M1 * math.sin(beta) ** 2 - 1.0)
    den = M1 * M1 * (gamma + math.cos(2.0 * beta)) + 2.0
    return math.atan2(num, den)


def oblique_shock_beta(M1: float, theta: float, gamma: float = 1.4) -> float:
    """Solve θ-β-M for weak shock branch. theta in radians."""
    if M1 <= 1.0:
        raise ValueError("Oblique shock requires M1 > 1")
    mu = math.asin(1.0 / M1)                      # Mach angle (weak-branch lower bound)
    # beta at maximum deflection splits the weak and strong branches
    bs = np.linspace(mu + 1e-9, math.pi / 2.0 - 1e-9, 4000)
    thetas = [_theta_from_beta(M1, b, gamma) for b in bs]
    i_max = int(np.argmax(thetas))
    if theta > thetas[i_max]:
        raise ValueError("Detached shock: theta exceeds theta_max for this Mach number")
    f = lambda b: _theta_from_beta(M1, b, gamma) - theta
    return bisection(f, mu + 1e-9, bs[i_max])


def oblique_shock_ratios(M1: float, theta: float,
                         gamma: float = 1.4) -> Dict[str, float]:
    beta = oblique_shock_beta(M1, theta, gamma)
    Mn1 = M1 * math.sin(beta)
    ratios = normal_shock_ratios(Mn1, gamma)
    Mn2 = ratios.pop("M2")
    M2 = Mn2 / math.sin(beta - theta)
    return dict(beta=beta, Mn1=Mn1, Mn2=Mn2, M2=M2, **ratios)


def prandtl_meyer(M: float, gamma: float = 1.4) -> float:
    """Prandtl-Meyer angle ν(M) in radians."""
    if M < 1.0:
        return 0.0
    g = (gamma + 1.0) / (gamma - 1.0)
    return math.sqrt(g) * math.atan(math.sqrt((M * M - 1.0) / g)) \
           - math.atan(math.sqrt(M * M - 1.0))


def mach_from_prandtl_meyer(nu: float, gamma: float = 1.4) -> float:
    """Inverse Prandtl-Meyer."""
    if nu <= 0:
        return 1.0
    f = lambda M: prandtl_meyer(M, gamma) - nu
    return bisection(f, 1.0, 20.0)


def area_mach_ratio(M: float, gamma: float = 1.4) -> float:
    """A/A* as a function of M (two branches)."""
    return (1.0 / M) * ((2.0 / (gamma + 1.0))
                        * (1.0 + 0.5 * (gamma - 1.0) * M * M)) \
           ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))


def mach_from_area_ratio(A_over_Astar: float, supersonic: bool = True,
                         gamma: float = 1.4) -> float:
    if A_over_Astar < 1.0:
        raise ValueError("A/A* must be >= 1")
    f = lambda M: area_mach_ratio(M, gamma) - A_over_Astar
    return bisection(f, 1.0 + 1e-9, 20.0) if supersonic \
           else bisection(f, 1e-6, 1.0 - 1e-9)


def choked_mass_flow(p0: float, T0: float, A_star: float,
                     gamma: float = 1.4, R: float = R_AIR) -> float:
    """mdot through a choked nozzle."""
    return (p0 * A_star / math.sqrt(T0) * math.sqrt(gamma / R)
            * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))


# ============================================== 7. ORBITAL MECHANICS
@dataclass(frozen=True)
class OrbitElements:
    a: float
    e: float
    i: float
    raan: float
    argp: float
    nu: float
    mu: float = MU_EARTH

    @property
    def p(self) -> float:
        return self.a * (1.0 - self.e * self.e)

    @property
    def period(self) -> float:
        return 2.0 * math.pi * math.sqrt(self.a ** 3 / self.mu)

    @property
    def r_periapsis(self) -> float:
        return self.a * (1.0 - self.e)

    @property
    def r_apoapsis(self) -> float:
        return self.a * (1.0 + self.e)

    @property
    def specific_energy(self) -> float:
        return -self.mu / (2.0 * self.a)

    @property
    def mean_motion(self) -> float:
        return math.sqrt(self.mu / self.a ** 3)


def _rot3(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot1(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rv_from_elements(el: OrbitElements) -> Tuple[np.ndarray, np.ndarray]:
    p, e, nu = el.p, el.e, el.nu
    r = p / (1.0 + e * math.cos(nu))
    r_pf = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
    vs = math.sqrt(el.mu / p)
    v_pf = np.array([-vs * math.sin(nu), vs * (e + math.cos(nu)), 0.0])
    R = _rot3(-el.raan) @ _rot1(-el.i) @ _rot3(-el.argp)
    return R @ r_pf, R @ v_pf


def elements_from_rv(r: np.ndarray, v: np.ndarray,
                     mu: float = MU_EARTH) -> OrbitElements:
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    rmag, vmag = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    hmag = np.linalg.norm(h)
    n = np.cross([0.0, 0.0, 1.0], h)
    nmag = np.linalg.norm(n)
    evec = np.cross(v, h) / mu - r / rmag
    e = np.linalg.norm(evec)
    a = 1.0 / (2.0 / rmag - vmag * vmag / mu)
    inc = math.acos(np.clip(h[2] / hmag, -1.0, 1.0))
    raan = 0.0 if nmag < 1e-9 else math.acos(np.clip(n[0] / nmag, -1.0, 1.0))
    if nmag > 1e-9 and n[1] < 0.0:
        raan = 2.0 * math.pi - raan
    if nmag > 1e-9 and e > 1e-9:
        argp = math.acos(np.clip(np.dot(n, evec) / (nmag * e), -1.0, 1.0))
        if evec[2] < 0.0:
            argp = 2.0 * math.pi - argp
    else:
        argp = 0.0
    if e > 1e-9:
        nu = math.acos(np.clip(np.dot(evec, r) / (e * rmag), -1.0, 1.0))
        if np.dot(r, v) < 0.0:
            nu = 2.0 * math.pi - nu
    else:
        nu = 0.0
    return OrbitElements(a=a, e=e, i=inc, raan=raan, argp=argp, nu=nu, mu=mu)


def kepler_solve(M: float, e: float, tol: float = 1e-12) -> float:
    M = math.fmod(M, 2.0 * math.pi)
    E = M if e < 0.8 else math.pi
    for _ in range(80):
        f = E - e * math.sin(E) - M
        fp = 1.0 - e * math.cos(E)
        dE = -f / fp
        E += dE
        if abs(dE) < tol:
            break
    return E


def mean_anomaly_from_nu(nu: float, e: float) -> float:
    E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu / 2.0),
                         math.sqrt(1.0 + e) * math.cos(nu / 2.0))
    return E - e * math.sin(E)


def nu_from_mean_anomaly(M: float, e: float) -> float:
    E = kepler_solve(M, e)
    return 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(E / 2.0),
                            math.sqrt(1.0 - e) * math.cos(E / 2.0))


def propagate_kepler(el: OrbitElements, dt: float) -> OrbitElements:
    M0 = mean_anomaly_from_nu(el.nu, el.e)
    M = M0 + el.mean_motion * dt
    nu = nu_from_mean_anomaly(M, el.e)
    return OrbitElements(el.a, el.e, el.i, el.raan, el.argp, nu, el.mu)


def hohmann_transfer(r1: float, r2: float,
                     mu: float = MU_EARTH) -> Dict[str, float]:
    a_t = 0.5 * (r1 + r2)
    dv1 = math.sqrt(mu / r1) * (math.sqrt(2.0 * r2 / (r1 + r2)) - 1.0)
    dv2 = math.sqrt(mu / r2) * (1.0 - math.sqrt(2.0 * r1 / (r1 + r2)))
    return dict(dv1=dv1, dv2=dv2, dv_total=abs(dv1) + abs(dv2),
                a_transfer=a_t, tof_s=math.pi * math.sqrt(a_t ** 3 / mu))


def bielliptic_transfer(r1: float, r2: float, rb: float,
                        mu: float = MU_EARTH) -> Dict[str, float]:
    """Bi-elliptic transfer via apoapsis rb >= r2."""
    if rb < r2:
        raise ValueError("rb must be >= r2")
    a1 = 0.5 * (r1 + rb)
    a2 = 0.5 * (r2 + rb)
    dv1 = math.sqrt(mu / r1) * (math.sqrt(2.0 * rb / (r1 + rb)) - 1.0)
    vp_b = math.sqrt(mu / rb) * math.sqrt(2.0 * r1 / (r1 + rb))
    vp_b2 = math.sqrt(mu / rb) * math.sqrt(2.0 * r2 / (r2 + rb))
    dv2 = abs(vp_b - vp_b2)
    dv3 = math.sqrt(mu / r2) * (1.0 - math.sqrt(2.0 * rb / (r2 + rb)))
    return dict(dv1=dv1, dv2=dv2, dv3=dv3, dv_total=abs(dv1) + abs(dv2) + abs(dv3),
                tof_s=math.pi * math.sqrt(a1 ** 3 / mu) + math.pi * math.sqrt(a2 ** 3 / mu))


def plane_change_dv(v: float, delta_i: float) -> float:
    """Delta-v for impulsive plane change at speed v (rad)."""
    return 2.0 * v * math.sin(delta_i / 2.0)


def combined_plane_change_dv(v1: float, v2: float, delta_i: float) -> float:
    """Combined plane change + speed change at one burn."""
    return math.sqrt(v1 * v1 + v2 * v2 - 2.0 * v1 * v2 * math.cos(delta_i))


def lambert(r1: np.ndarray, r2: np.ndarray, tof: float,
            prograde: bool = True, mu: float = MU_EARTH,
            tol: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """Lambert's problem via universal variables (Vallado Alg 57)."""
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    r1n, r2n = np.linalg.norm(r1), np.linalg.norm(r2)
    cosdnu = np.dot(r1, r2) / (r1n * r2n)
    h = np.cross(r1, r2)
    dnu0 = math.acos(np.clip(cosdnu, -1.0, 1.0))
    if prograde:
        dnu = dnu0 if h[2] >= 0 else 2 * math.pi - dnu0
    else:
        dnu = 2 * math.pi - dnu0 if h[2] >= 0 else dnu0
    A = math.sin(dnu) * math.sqrt(r1n * r2n / (1.0 - math.cos(dnu)))

    def _C_S(z: float) -> Tuple[float, float]:
        if z > 1e-10:
            sz = math.sqrt(z)
            return (1.0 - math.cos(sz)) / z, (sz - math.sin(sz)) / (sz ** 3)
        if z < -1e-10:
            sz = math.sqrt(-z)
            return (math.cosh(sz) - 1.0) / (-z), (math.sinh(sz) - sz) / (sz ** 3)
        return 0.5, 1.0 / 6.0

    def _y(z: float) -> float:
        C, _ = _C_S(z)
        return r1n + r2n + A * (z * _C_S(z)[1] - 1.0) / math.sqrt(C)

    def _tof(z: float) -> float:
        C, S = _C_S(z)
        y = _y(z)
        if A > 0 and y < 0:
            return -1.0
        x = math.sqrt(y / C)
        return (x ** 3 * S + A * math.sqrt(y)) / math.sqrt(mu)

    lo, hi = -4 * math.pi ** 2, 4 * math.pi ** 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _tof(mid) < tof:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    z = 0.5 * (lo + hi)
    C, S = _C_S(z)
    y = _y(z)
    f = 1.0 - y / r1n
    g = A * math.sqrt(y / mu)
    gdot = 1.0 - y / r2n
    v1 = (r2 - f * r1) / g
    v2 = (gdot * r2 - r1) / g
    return v1, v2


def j2_raan_drift(a: float, e: float, i: float,
                  mu: float = MU_EARTH) -> float:
    """Secular RAAN drift (rad/s) from J2."""
    n = math.sqrt(mu / a ** 3)
    return (-1.5 * J2_EARTH * n * (R_EARTH / a) ** 2
            * math.cos(i) / (1.0 - e * e) ** 2)


def j2_argp_drift(a: float, e: float, i: float,
                  mu: float = MU_EARTH) -> float:
    n = math.sqrt(mu / a ** 3)
    return (0.75 * J2_EARTH * n * (R_EARTH / a) ** 2
            * (5.0 * math.cos(i) ** 2 - 1.0) / (1.0 - e * e) ** 2)


def j2_mean_motion_drift(a: float, e: float, i: float,
                         mu: float = MU_EARTH) -> float:
    n = math.sqrt(mu / a ** 3)
    return (0.75 * J2_EARTH * n * (R_EARTH / a) ** 2
            * math.sqrt(1.0 - e * e) * (3.0 * math.cos(i) ** 2 - 1.0)
            / (1.0 - e * e) ** 2)


def sun_synchronous_inclination(alt_m: float,
                                e: float = 0.0,
                                mu: float = MU_EARTH) -> float:
    """Inclination (rad) for sun-sync (RAAN drift = +2π / tropical year)."""
    a = R_EARTH + alt_m
    n = math.sqrt(mu / a ** 3)
    target = 2.0 * math.pi / YEAR_S
    cosi = -target * (1.0 - e * e) ** 2 * a ** 2 / (1.5 * J2_EARTH * n * R_EARTH ** 2)
    return math.acos(max(-1.0, min(1.0, cosi)))


def ecef_to_geodetic(r_ecef: np.ndarray, a: float = R_EARTH,
                     f: float = F_EARTH,
                     tol: float = 1e-12) -> Tuple[float, float, float]:
    """Return (lat, lon, h) in radians/meters (WGS84)."""
    x, y, z = r_ecef
    e2 = 2 * f - f * f
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - e2))
    for _ in range(20):
        N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        h = p / math.cos(lat) - N
        lat_new = math.atan2(z, p * (1 - e2 * N / (N + h)))
        if abs(lat_new - lat) < tol:
            lat = lat_new
            break
        lat = lat_new
    N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    h = p / math.cos(lat) - N
    return lat, lon, h


def geodetic_to_ecef(lat: float, lon: float, h: float = 0.0,
                     a: float = R_EARTH, f: float = F_EARTH) -> np.ndarray:
    e2 = 2 * f - f * f
    N = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    return np.array([(N + h) * math.cos(lat) * math.cos(lon),
                     (N + h) * math.cos(lat) * math.sin(lon),
                     (N * (1 - e2) + h) * math.sin(lat)])


def ground_track(el: OrbitElements, jd0: float, t_s: float,
                 mu: float = MU_EARTH) -> Tuple[float, float]:
    """(lat, lon) in radians at time t_s after jd0."""
    el_t = propagate_kepler(el, t_s)
    r_eci, _ = rv_from_elements(el_t)
    jd_t = jd0 + t_s / 86400.0
    r_ecef = eci_to_ecef(r_eci, jd_t)
    lat, lon, _ = ecef_to_geodetic(r_ecef, a=R_EARTH_M, f=0.0)
    return lat, lon


# ================================================ 8. PROPULSION
def tsiolkovsky_dv(isp_s: float, m0: float, mf: float, g0: float = G0) -> float:
    return isp_s * g0 * math.log(m0 / mf)


def mass_ratio_from_dv(dv: float, isp_s: float, g0: float = G0) -> float:
    return math.exp(dv / (isp_s * g0))


def exhaust_velocity(isp_s: float, g0: float = G0) -> float:
    return isp_s * g0


def mass_flow_from_thrust(F: float, isp_s: float, g0: float = G0) -> float:
    return F / (isp_s * g0)


def c_star(p0: float, A_star: float, mdot: float) -> float:
    """Characteristic velocity c* = p0 A*/mdot (m/s)."""
    return p0 * A_star / mdot


def thrust_coefficient(F: float, p0: float, A_star: float) -> float:
    """C_F = F / (p0 A*)."""
    return F / (p0 * A_star)


def ideal_thrust(mdot: float, ve: float, p_e: float, p_a: float,
                 A_e: float) -> float:
    return mdot * ve + (p_e - p_a) * A_e


def ideal_exit_velocity(chamber_T: float, p_e_over_p0: float,
                        gamma: float = 1.4, R: float = R_AIR) -> float:
    """Ve = sqrt(2γRT_c/(γ-1) · (1 - (pe/p0)^((γ-1)/γ)))."""
    return math.sqrt(2.0 * gamma * R * chamber_T / (gamma - 1.0)
                     * (1.0 - p_e_over_p0 ** ((gamma - 1.0) / gamma)))


def staged_dv(stages: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Payload propagates through stages (last stage carries payload)."""
    payload = stages[-1]["m_payload"]
    out: List[Dict[str, float]] = []
    for s in reversed(stages):
        m0 = s["m_prop"] + s["m_struct"] + payload
        mf = s["m_struct"] + payload
        out.append(dict(dv=tsiolkovsky_dv(s["isp_s"], m0, mf),
                        m0=m0, mf=mf, ratio=m0 / mf))
        payload = m0
    return list(reversed(out))


# =============================================== 9. FLIGHT DYNAMICS
@dataclass
class Quaternion:
    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def normalize(self) -> "Quaternion":
        n = math.sqrt(self.w ** 2 + self.x ** 2 + self.y ** 2 + self.z ** 2)
        if n < 1e-15:
            return Quaternion()
        return Quaternion(self.w / n, self.x / n, self.y / n, self.z / n)

    def __mul__(self, q: "Quaternion") -> "Quaternion":
        w1, x1, y1, z1 = self.w, self.x, self.y, self.z
        w2, x2, y2, z2 = q.w, q.x, q.y, q.z
        return Quaternion(
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )

    def conjugate(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def to_dcm(self) -> np.ndarray:
        w, x, y, z = self.w, self.x, self.y, self.z
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
            [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
        ])

    @staticmethod
    def from_dcm(R: np.ndarray) -> "Quaternion":
        R = np.asarray(R, dtype=float)
        tr = np.trace(R)
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            return Quaternion(0.25 * s,
                              (R[2, 1] - R[1, 2]) / s,
                              (R[0, 2] - R[2, 0]) / s,
                              (R[1, 0] - R[0, 1]) / s).normalize()
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            return Quaternion((R[2, 1] - R[1, 2]) / s, 0.25 * s,
                              (R[0, 1] + R[1, 0]) / s,
                              (R[0, 2] + R[2, 0]) / s).normalize()
        if i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            return Quaternion((R[0, 2] - R[2, 0]) / s,
                              (R[0, 1] + R[1, 0]) / s, 0.25 * s,
                              (R[1, 2] + R[2, 1]) / s).normalize()
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        return Quaternion((R[1, 0] - R[0, 1]) / s,
                          (R[0, 2] + R[2, 0]) / s,
                          (R[1, 2] + R[2, 1]) / s, 0.25 * s).normalize()

    def euler_zyx(self) -> Tuple[float, float, float]:
        w, x, y, z = self.w, self.x, self.y, self.z
        phi = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        theta = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        psi = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return phi, theta, psi

    @staticmethod
    def from_euler_zyx(phi: float, theta: float, psi: float) -> "Quaternion":
        cy, sy = math.cos(psi / 2), math.sin(psi / 2)
        cp, sp = math.cos(phi / 2), math.sin(phi / 2)
        ct, st = math.cos(theta / 2), math.sin(theta / 2)
        return Quaternion(
            cy * cp * ct + sy * sp * st,
            cy * sp * ct - sy * cp * st,
            cy * cp * st + sy * sp * ct,
            sy * cp * ct - cy * sp * st,
        ).normalize()


def quat_kinematics(q: Quaternion, omega: np.ndarray, dt: float) -> Quaternion:
    ox, oy, oz = omega
    dq = q * Quaternion(0.0, ox, oy, oz)
    return Quaternion(q.w + 0.5 * dq.w * dt,
                      q.x + 0.5 * dq.x * dt,
                      q.y + 0.5 * dq.y * dt,
                      q.z + 0.5 * dq.z * dt).normalize()


@dataclass
class RigidBody6DOF:
    r: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: Quaternion = field(default_factory=Quaternion)
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))
    m: float = 1.0
    I: np.ndarray = field(default_factory=lambda: np.eye(3))
    F_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tau_body: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def _gravity(self) -> np.ndarray:
        r_norm = np.linalg.norm(self.r)
        if r_norm < 1e-6:
            return np.zeros(3)
        return -MU_EARTH * self.m * self.r / r_norm ** 3

    def step(self, dt: float, apply_gravity: bool = False) -> None:
        R = self.q.to_dcm()
        F_inertial = R @ self.F_body + (self._gravity() if apply_gravity else 0.0)
        a = F_inertial / self.m
        self.v = self.v + a * dt
        self.r = self.r + self.v * dt
        I_inv = np.linalg.inv(self.I)
        omega_dot = I_inv @ (self.tau_body - np.cross(self.omega, self.I @ self.omega))
        self.omega = self.omega + omega_dot * dt
        self.q = quat_kinematics(self.q, self.omega, dt)


def body_velocity(v_inertial: np.ndarray, q: Quaternion) -> np.ndarray:
    """Velocity in body frame: v_b = R^T v_inertial."""
    R = q.to_dcm()
    return R.T @ np.asarray(v_inertial, dtype=float)


def angle_of_attack_sideslip(v_body: np.ndarray) -> Tuple[float, float]:
    u, v, w = v_body
    V = math.sqrt(u * u + v * v + w * w)
    if V < 1e-9:
        return 0.0, 0.0
    alpha = math.atan2(w, u)
    beta = math.asin(max(-1.0, min(1.0, v / V)))
    return alpha, beta


def aero_forces_moments(rho: float, V: float, alpha: float, beta: float,
                        S: float, c: float, b: float,
                        CL0: float = 0.2, CLa: float = 5.0,
                        CD0: float = 0.03, K_ind: float = 0.05,
                        CYb: float = -0.5,
                        Cm0: float = 0.0, Cma: float = -0.5,
                        Cl_beta: float = -0.1, Cn_beta: float = 0.1
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute body-frame aero forces and moments (body axes: x-forward, y-right, z-down)."""
    q = 0.5 * rho * V * V
    CL = CL0 + CLa * alpha
    CD = CD0 + K_ind * CL * CL
    CY = CYb * beta
    Cm = Cm0 + Cma * alpha
    Cl = Cl_beta * beta
    Cn = Cn_beta * beta
    F = np.array([-q * S * CD, q * S * CY, -q * S * CL])
    M = np.array([q * S * b * Cl, q * S * c * Cm, q * S * b * Cn])
    return F, M


# ================================================== 10. NAVIGATION
class KalmanFilter:
    """Linear KF: x' = F x + B u; z = H x + v."""

    def __init__(self, F: np.ndarray, H: np.ndarray,
                 Q: np.ndarray, R: np.ndarray,
                 x0: np.ndarray, P0: np.ndarray):
        self.F, self.H, self.Q, self.R = F, H, Q, R
        self.x = np.asarray(x0, dtype=float).reshape(-1, 1)
        self.P = np.asarray(P0, dtype=float)

    def predict(self, B: Optional[np.ndarray] = None,
                u: Optional[np.ndarray] = None) -> None:
        Bu = 0.0 if (B is None or u is None) else B @ np.asarray(u).reshape(-1, 1)
        self.x = self.F @ self.x + Bu
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        z = np.asarray(z, dtype=float).reshape(-1, 1)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ self.x
        self.x = self.x + K @ y
        n = self.x.shape[0]
        self.P = (np.eye(n) - K @ self.H) @ self.P

    @property
    def state(self) -> np.ndarray:
        return self.x.flatten()


class ExtendedKalmanFilter:
    """EKF with user-supplied f(x, dt) and h(x)."""

    def __init__(self, f: Callable[[np.ndarray, float], np.ndarray],
                 h: Callable[[np.ndarray], np.ndarray],
                 F_jac: Callable[[np.ndarray, float], np.ndarray],
                 H_jac: Callable[[np.ndarray], np.ndarray],
                 Q: np.ndarray, R: np.ndarray,
                 x0: np.ndarray, P0: np.ndarray):
        self.f, self.h, self.Fj, self.Hj = f, h, F_jac, H_jac
        self.Q, self.R = Q, R
        self.x = np.asarray(x0, dtype=float)
        self.P = np.asarray(P0, dtype=float)

    def predict(self, dt: float) -> None:
        self.x = self.f(self.x, dt)
        F = self.Fj(self.x, dt)
        self.P = F @ self.P @ F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        z = np.asarray(z, dtype=float)
        H = self.Hj(self.x)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.h(self.x))
        n = self.x.size
        self.P = (np.eye(n) - K @ H) @ self.P


# ==================================================== 11. REENTRY
def allen_eggers_peak(rho0: float, H_scale: float, beta: float,
                      V_e: float, gamma_e: float,
                      g: float = G0) -> Dict[str, float]:
    """Allen-Eggers closed-form peak deceleration and heat-load altitudes.

    gamma_e positive downward (0 < gamma_e < π/2).
    beta = m/(C_d A) ballistic coefficient (kg/m²).
    """
    if not (0.0 < gamma_e < math.pi / 2.0):
        raise ValueError("gamma_e must be in (0, π/2)")
    rho_peak_dec = rho0 * H_scale * math.sin(gamma_e) / (2.0 * beta)
    rho_peak_heat = rho0 * H_scale * math.sin(gamma_e) / (6.0 * beta)
    return dict(
        rho_peak_decel=rho_peak_dec,
        v_peak_decel=V_e * math.exp(-0.5),
        decel_peak_mps2=V_e * V_e * math.sin(gamma_e) / (2.0 * math.e * H_scale),
        rho_peak_heat=rho_peak_heat,
        v_peak_heat=V_e / math.sqrt(3.0),
    )


def sutton_graves_heating(rho: float, V: float, R_nose: float) -> float:
    """Stagnation-point convective heat flux (W/m²), R_nose in m."""
    return 1.7415e-4 * math.sqrt(rho / max(R_nose, 1e-6)) * V ** 3


def ballistic_reentry(V0: float, h0: float, gamma0: float,
                      beta: float, dt: float = 0.05,
                      h_end: float = 0.0) -> Dict[str, np.ndarray]:
    """Numeric 2D ballistic reentry, spherical Earth, US Std Atm."""
    V, h, gam, t = V0, h0, gamma0, 0.0
    ts, hs, Vs, gs, qs = [], [], [], [], []
    while h > h_end and t < 3600.0:
        at = atmosphere(h)
        q = 0.5 * at.rho * V * V
        D = q / beta
        g = MU_EARTH / (R_EARTH_M + h) ** 2
        dV = -D - g * math.sin(gam)
        dgam = -g * math.cos(gam) / V + V * math.cos(gam) / (R_EARTH_M + h)
        dh = V * math.sin(gam)
        V_m = V + 0.5 * dV * dt
        h_m = h + 0.5 * dh * dt
        gam_m = gam + 0.5 * dgam * dt
        at_m = atmosphere(h_m)
        q_m = 0.5 * at_m.rho * V_m * V_m
        D_m = q_m / beta
        g_m = MU_EARTH / (R_EARTH_M + h_m) ** 2
        V += (-D_m - g_m * math.sin(gam_m)) * dt
        h += V_m * math.sin(gam_m) * dt
        gam += (-g_m * math.cos(gam_m) / V_m
                + V_m * math.cos(gam_m) / (R_EARTH_M + h_m)) * dt
        t += dt
        ts.append(t); hs.append(h); Vs.append(V); gs.append(gam)
        qs.append(0.5 * at.rho * V * V)
    return dict(t=np.array(ts), h=np.array(hs), V=np.array(Vs),
                gamma=np.array(gs), q=np.array(qs))


# ==================================================== 12. STRUCTURES
def euler_buckling_pcr(E: float, I: float, L: float, K: float = 1.0) -> float:
    return math.pi ** 2 * E * I / (K * L) ** 2


def beam_max_stress(M: float, y: float, I: float) -> float:
    return M * y / I


def beam_simply_supported_point(P: float, L: float, E: float, I: float,
                                a: float) -> Dict[str, float]:
    """Simply supported beam, point load at a from left. Returns max deflection, moment."""
    b = L - a
    x_max = math.sqrt((L * L - b * b) / 3.0) if b < L else L / 2.0
    if a < b:
        x_max = L - math.sqrt((L * L - a * a) / 3.0)
    delta = P * b * x_max * (L * L - b * b - x_max * x_max) / (6.0 * L * E * I) if a < b \
        else P * a * (L - x_max) * (L * L - a * a - (L - x_max) ** 2) / (6.0 * L * E * I)
    M_max = P * a * b / L
    return dict(delta_max=abs(delta), M_max=M_max)


def beam_cantilever_point(P: float, L: float, E: float, I: float) -> Dict[str, float]:
    return dict(delta_max=P * L ** 3 / (3.0 * E * I), M_max=P * L)


def beam_simply_supported_udl(w: float, L: float, E: float,
                              I: float) -> Dict[str, float]:
    return dict(delta_max=5.0 * w * L ** 4 / (384.0 * E * I),
                M_max=w * L * L / 8.0)


def beam_cantilever_udl(w: float, L: float, E: float,
                        I: float) -> Dict[str, float]:
    return dict(delta_max=w * L ** 4 / (8.0 * E * I),
                M_max=w * L * L / 2.0)


def plate_buckling_uniaxial(E: float, t: float, b: float,
                            nu: float = 0.3, K: float = 4.0) -> float:
    """Uniaxial buckling stress for a flat plate, N/m² (K=4 simply supported)."""
    D = E * t ** 3 / (12.0 * (1.0 - nu * nu))
    N_cr = K * math.pi ** 2 * D / (b * b)
    return N_cr / t


def pressure_vessel_stress(p: float, r: float, t: float) -> Dict[str, float]:
    """Thin-wall cylindrical pressure vessel (p internal, r mean radius, t thickness)."""
    return dict(hoop=p * r / t, longitudinal=p * r / (2.0 * t))


def thermal_stress_constrained(E: float, alpha: float, dT: float,
                               nu: float = 0.3) -> float:
    """Fully constrained thermal stress (compressive if dT > 0)."""
    return -E * alpha * dT / (1.0 - nu)


def fatigue_basquin(sigma_a: float, sigma_f: float,
                    b: float) -> float:
    """Basquin: sigma_a = sigma_f * (2N)^b; return N."""
    if sigma_a <= 0:
        return float("inf")
    return 0.5 * (sigma_a / sigma_f) ** (1.0 / b)


def natural_freq_beam(L: float, E: float, I: float, rho: float,
                      A: float, mode: int = 1) -> float:
    """Cantilever beam bending natural frequency (Hz)."""
    betas = [1.87510407, 4.69409113, 7.85475744, 10.9955407]
    if mode < 1 or mode > 4:
        raise ValueError("mode must be 1-4")
    beta = betas[mode - 1]
    omega = beta ** 2 * math.sqrt(E * I / (rho * A * L ** 4))
    return omega / (2.0 * math.pi)


# ==================================================== 13. CONTROLS
class PID:
    """PID with anti-windup and derivative on measurement."""

    def __init__(self, kp: float, ki: float, kd: float,
                 u_min: float = -float("inf"),
                 u_max: float = float("inf")):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.u_min, self.u_max = u_min, u_max
        self.integ = 0.0
        self.prev_meas: Optional[float] = None
        self.prev_t: Optional[float] = None

    def __call__(self, setpoint: float, meas: float, t: float) -> float:
        err = setpoint - meas
        dt = 0.0 if self.prev_t is None else t - self.prev_t
        self.integ += err * dt
        dmeas = 0.0 if self.prev_meas is None or dt <= 0 else (meas - self.prev_meas) / dt
        u = self.kp * err + self.ki * self.integ - self.kd * dmeas
        if u > self.u_max:
            u = self.u_max
            self.integ -= err * dt
        elif u < self.u_min:
            u = self.u_min
            self.integ -= err * dt
        self.prev_meas, self.prev_t = meas, t
        return u


def pole_place_2nd_order(K: np.ndarray, wn: float, zeta: float) -> np.ndarray:
    """State feedback for a controllable 2-state system via Ackermann (K: [k1, k2])."""
    raise NotImplementedError("Provide your A, B directly to compute via scipy.signal.place_poles")


# =============================================== 14. SPECULATIVE (ONLY)
class ScientificStatus(str, Enum):
    VALIDATED = "validated"
    SPECULATIVE = "speculative"
    UNVALIDATED = "unvalidated_generated"


@dataclass(frozen=True)
class SpeculativeClaim:
    name: str
    status: ScientificStatus
    source: str
    claim: str
    physics_validated: bool = False


ALCUBIERRE = SpeculativeClaim(
    name="alcubierre_1994",
    status=ScientificStatus.SPECULATIVE,
    source="Alcubierre, Class. Quantum Grav. 11 (1994) L73",
    claim="Warp metric requires negative energy density (exotic matter).",
)
WHITE_TOROIDAL = SpeculativeClaim(
    name="white_toroidal",
    status=ScientificStatus.SPECULATIVE,
    source="H. White, Eagleworks (unpublished)",
    claim="Oscillating toroidal bubble claimed to reduce exotic energy; "
          "not peer-reviewed, not a NASA theorem.",
)
UF_CLW_108 = SpeculativeClaim(
    name="uf_clw_108",
    status=ScientificStatus.UNVALIDATED,
    source="Grok 4 output, Dec 2025 (archive.org)",
    claim="Claims quantum flux density 9.337e27 W/m^3 removes exotic "
          "matter requirement; generated construct, no validation.",
)
SPECULATIVE_REGISTRY = (ALCUBIERRE, WHITE_TOROIDAL, UF_CLW_108)


def alcubierre_energy_density(x: float, y: float, z: float,
                              x_s: float, v_s: float,
                              R: float = 1.0, sigma: float = 8.0) -> float:
    """Toy T^00 for a tanh bubble (natural units c=G=1). Illustrative only."""
    dx, dy, dz = x - x_s, y, z
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    if r < 1e-12:
        return 0.0
    z1, z2 = sigma * (r + R), sigma * (r - R)
    sech1, sech2 = 1.0 / math.cosh(z1), 1.0 / math.cosh(z2)
    denom = 2.0 * math.tanh(sigma * R)
    df_dr = sigma * (sech1 * sech1 - sech2 * sech2) / denom
    return -(v_s * v_s / (32.0 * math.pi)) * (dx * dx / (r * r)) * df_dr * df_dr


def assert_speculative_isolated() -> None:
    for c in SPECULATIVE_REGISTRY:
        if c.physics_validated:
            raise AssertionError(f"{c.name}: must remain physics_validated=False")


# ============================================================ SELF-TEST
if __name__ == "__main__":
    # --- atmosphere
    s0 = atmosphere(0.0)
    assert abs(s0.T - 288.15) < 1e-6
    assert abs(s0.p - 101325.0) < 1.0
    assert abs(s0.rho - 1.225) < 5e-3
    assert abs(s0.a - 340.29) < 0.5
    s11 = atmosphere(11019.0)   # 11 km geopotential = ~11.019 km geometric
    assert abs(s11.T - 216.65) < 1e-2
    assert 22_000 < s11.p < 23_500
    s100 = atmosphere(100_000.0)
    assert 1e-8 < s100.rho < 1e-4

    # --- aero
    assert abs(kutta_joukowski_lift(1.225, 50.0, 5.0) - 306.25) < 1e-6
    assert abs(thin_airfoil_cl(math.radians(5.0)) - 2 * math.pi * math.radians(5.0)) < 1e-12
    Cl = best_ld_cl(0.02, 8.0)
    assert 0.5 < Cl < 1.0

    # --- compressible
    assert abs(isentropic_p_ratio(0.0) - 1.0) < 1e-12
    ns = normal_shock_ratios(2.0)
    assert abs(ns["p2_p1"] - 4.5) < 0.01
    ob = oblique_shock_ratios(2.0, math.radians(10.0))
    assert 35.0 < math.degrees(ob["beta"]) < 45.0
    assert abs(area_mach_ratio(1.0) - 1.0) < 1e-12
    assert abs(mach_from_area_ratio(1.6875, supersonic=True) - 2.0) < 1e-3
    assert abs(prandtl_meyer(2.0) - math.radians(26.3798)) < 1e-3
    assert abs(mach_from_prandtl_meyer(prandtl_meyer(3.0)) - 3.0) < 1e-6
    md = choked_mass_flow(1e6, 300.0, 0.01)
    assert 0.5 < md < 50.0

    # --- orbit
    el = OrbitElements(a=7_000_000.0, e=0.01, i=math.radians(51.6),
                       raan=math.radians(30.0), argp=math.radians(45.0),
                       nu=math.radians(10.0))
    r, v = rv_from_elements(el)
    el2 = elements_from_rv(r, v)
    assert abs(el2.a - el.a) < 1.0 and abs(el2.e - el.e) < 1e-9

    h_t = hohmann_transfer(6_700_000.0, 42_164_000.0)
    assert 3.8e3 < h_t["dv_total"] < 4.1e3

    # Lambert: two LEO points 90° apart, circular
    r1 = np.array([7e6, 0.0, 0.0])
    r2 = np.array([0.0, 7e6, 0.0])
    tof = math.pi / 2.0 * math.sqrt(7e6 ** 3 / MU_EARTH)
    v1, v2 = lambert(r1, r2, tof)
    # on a circular orbit, initial speed should match circular velocity
    assert abs(np.linalg.norm(v1) - circular_velocity(7e6)) < 10.0

    # Sun-sync inclination ~98° at 700 km
    issi = math.degrees(sun_synchronous_inclination(700_000.0))
    assert 96.0 < issi < 100.0

    # Time systems: J2000 GMST ≈ 280.46°
    jd0 = gregorian_to_jd(2000, 1, 1, 12.0)
    assert abs(jd0 - J2000_JD) < 1e-6
    assert abs(math.degrees(gmst_rad(J2000_JD)) - 280.46061837) < 1e-3

    # ECEF/ECI round trip at GMST=0
    lat, lon = math.radians(45.0), math.radians(20.0)
    r_ecef = geodetic_to_ecef(lat, lon, 0.0)
    lat2, lon2, h2 = ecef_to_geodetic(r_ecef)
    assert abs(lat - lat2) < 1e-8 and abs(lon - lon2) < 1e-8
    r_eci = ecef_to_eci(r_ecef, J2000_JD)
    r_ecef2 = eci_to_ecef(r_eci, J2000_JD)
    assert np.linalg.norm(r_ecef - r_ecef2) < 1e-6

    # --- propulsion
    dv = tsiolkovsky_dv(350.0, 1_000_000.0, 100_000.0)
    assert 7_500 < dv < 8_500
    md = mass_flow_from_thrust(1e6, 350.0)
    assert 200 < md < 400
    stg = staged_dv([
        {"isp_s": 280, "m_prop": 400_000, "m_struct": 30_000, "m_payload": 0},
        {"isp_s": 340, "m_prop": 100_000, "m_struct": 10_000, "m_payload": 5_000},
    ])
    assert len(stg) == 2 and stg[0]["dv"] > 0

    # --- dynamics
    q = Quaternion.from_euler_zyx(0.1, -0.2, 0.3)
    q2 = Quaternion.from_dcm(q.to_dcm())
    assert abs(abs(q.w) - abs(q2.w)) < 1e-9
    rb = RigidBody6DOF()
    rb.m = 1.0
    rb.F_body = np.array([1.0, 0.0, 0.0])
    rb.step(0.1)
    assert rb.v[0] > 0

    # --- navigation
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    kf = KalmanFilter(F, H, np.eye(2) * 1e-3, np.array([[1e-2]]),
                      [0.0, 1.0], np.eye(2))
    for z in [1.0, 2.0, 3.0, 4.0, 5.0]:
        kf.predict(); kf.update([z])
    assert abs(kf.state[0] - 5.0) < 0.6

    # --- reentry
    ae = allen_eggers_peak(rho0=1.225, H_scale=7000.0, beta=500.0,
                           V_e=7800.0, gamma_e=math.radians(2.0))
    assert ae["decel_peak_mps2"] > 50
    sg = sutton_graves_heating(rho=1e-4, V=7000.0, R_nose=0.5)
    assert 1e5 < sg < 1e8

    out = ballistic_reentry(V0=7800.0, h0=120_000.0,
                            gamma0=math.radians(-2.0), beta=500.0)
    assert out["t"].size > 10 and out["h"][-1] < out["h"][0]

    # --- structures
    assert 4.90e5 < euler_buckling_pcr(200e9, 1e-6, 2.0) < 5.00e5
    pv = pressure_vessel_stress(p=2e6, r=0.5, t=0.005)
    assert pv["hoop"] == 2.0 * pv["longitudinal"]
    ss = beam_simply_supported_udl(1000.0, 4.0, 200e9, 1e-6)
    assert ss["delta_max"] > 0 and ss["M_max"] > 0

    # --- controls
    pid = PID(2.0, 0.5, 0.1, -10.0, 10.0)
    u = pid(1.0, 0.0, 0.0)
    assert u > 0

    # --- numeric
    ts, ys = rk4(lambda t, y: -y, 0.0, np.array([1.0]), 0.01, 500)
    assert abs(ys[-1, 0] - math.exp(-5.0)) < 1e-6

    # --- speculative isolated
    assert_speculative_isolated()
    print("all checks passed")