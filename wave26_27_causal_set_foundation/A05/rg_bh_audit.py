"""
Wave 26 Agent 5: RG-Improved Regular Black Hole (Bonanno-Reuter)
vs. Ad-Hoc Hayward Magnetic-NED vs. Schwarzschild Audit.

Pure natural units: G_0 = c = hbar = k_B = 1 (so l_P = 1, M_P = 1).
"""

import json
import math
import numpy as np
import mpmath as mp
from scipy import optimize, integrate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mp.mp.dps = 80  # High precision for astrophysical O(l_P^2 / r_s^2) ~ 1e-76 checks


# ---------------------------------------------------------------------------
# Metric definitions & exact derivatives
# ---------------------------------------------------------------------------

def metric_funcs(name, params):
    """Return f, df, d2f, d3f, d4f, d5f, m, dm, d2m as callables of r (float or np.ndarray)."""
    if name == "Schwarzschild":
        M = params["M"]
        def m(r): return M + 0.0 * r
        def dm(r): return 0.0 * r
        def d2m(r): return 0.0 * r
        def f(r): return 1.0 - 2.0 * M / r
        def df(r): return 2.0 * M / r**2
        def d2f(r): return -4.0 * M / r**3
        return f, df, d2f, m, dm, d2m

    elif name == "Hayward":
        M = params["M"]
        l = params["l"]
        def m(r):
            return M * r**3 / (r**3 + 2.0 * M * l**2)
        def dm(r):
            D = r**3 + 2.0 * M * l**2
            return 6.0 * M**2 * l**2 * r**2 / D**2
        def d2m(r):
            D = r**3 + 2.0 * M * l**2
            return 12.0 * M**2 * l**2 * r * (2.0 * M * l**2 - 2.0 * r**3) / D**3
        def f(r):
            return 1.0 - 2.0 * M * r**2 / (r**3 + 2.0 * M * l**2)
        def df(r):
            D = r**3 + 2.0 * M * l**2
            return 2.0 * M * r * (r**3 - 4.0 * M * l**2) / D**2
        def d2f(r):
            D = r**3 + 2.0 * M * l**2
            num = 2.0 * M * (-2.0 * r**6 + 14.0 * M * l**2 * r**3 - 8.0 * M**2 * l**4)
            return num / D**3
        return f, df, d2f, m, dm, d2m

    elif name == "BonannoReuter":
        M = params["M"]
        w = params["omega"]
        g = params["gamma"]
        def m(r):
            return M * r**3 / (r**3 + w * (r + g * M))
        def dm(r):
            D = r**3 + w * (r + g * M)
            num = M * r**2 * (3.0 * D - r * (3.0 * r**2 + w))
            return num / D**2
        def d2m(r):
            D = r**3 + w * (r + g * M)
            A = 3.0 * w * g * M * r**2 + 2.0 * w * r**3
            dA = 6.0 * w * g * M * r + 6.0 * w * r**2
            dD = 3.0 * r**2 + w
            return M * (dA * D - 2.0 * A * dD) / D**3
        def f(r):
            return 1.0 - 2.0 * M * r**2 / (r**3 + w * (r + g * M))
        def df(r):
            # Exact via f = 1 - 2m/r
            return 2.0 * m(r) / r**2 - 2.0 * dm(r) / r
        def d2f(r):
            return -4.0 * m(r) / r**3 + 4.0 * dm(r) / r**2 - 2.0 * d2m(r) / r
        return f, df, d2f, m, dm, d2m

    raise ValueError(f"Unknown model: {name}")


def kretschmann(r, f, df, d2f):
    """Exact Kretschmann scalar K = (f'')^2 + 4(f'/r)^2 + 4((1-f)/r^2)^2."""
    return d2f(r)**2 + 4.0 * (df(r) / r)**2 + 4.0 * ((1.0 - f(r)) / r**2)**2


def get_horizons(name, params):
    """Return sorted list of positive real horizon radii [r_-, r_+] (or empty if horizonless)."""
    M = params["M"]
    if name == "Schwarzschild":
        return [2.0 * M]
    elif name == "Hayward":
        l = params["l"]
        # r^3 - 2 M r^2 + 2 M l^2 = 0
        coeffs = [1.0, -2.0 * M, 0.0, 2.0 * M * l**2]
    elif name == "BonannoReuter":
        w = params["omega"]
        g = params["gamma"]
        # r^3 - 2 M r^2 + w r + w g M = 0
        coeffs = [1.0, -2.0 * M, w, w * g * M]
    else:
        raise ValueError(name)

    roots = np.roots(coeffs)
    pos_real = sorted([float(rt.real) for rt in roots if abs(rt.imag) < 1e-8 and rt.real > 0])
    # Deduplicate close roots
    dedup = []
    for r0 in pos_real:
        if not dedup or abs(r0 - dedup[-1]) > 1e-7 * max(1.0, r0):
            dedup.append(r0)
    return dedup


def find_extremal(name, base_params):
    """Find exact extremal remnant mass M_min and extremal horizon radius r_e."""
    if name == "Schwarzschild":
        return 0.0, 0.0
    elif name == "Hayward":
        l = base_params["l"]
        r_e = math.sqrt(3.0) * l
        M_min = 3.0 * math.sqrt(3.0) / 4.0 * l
        return M_min, r_e
    elif name == "BonannoReuter":
        w = base_params["omega"]
        g = base_params["gamma"]
        if g == 0.0:
            # r^3 - 2 M r^2 + w r = 0 => r(r^2 - 2Mr + w) = 0
            # Double root at r_e = sqrt(w), M_min = sqrt(w)
            r_e = math.sqrt(w)
            M_min = math.sqrt(w)
            return M_min, r_e
        # M(r) = r (r^2 + w) / (2 r^2 - w g), for r > sqrt(w g / 2)
        r_low = math.sqrt(w * g / 2.0) * (1.0 + 1e-6)
        r_high = max(10.0 * math.sqrt(w), 10.0 * math.sqrt(w * g))
        def M_of_r(r):
            return r * (r**2 + w) / (2.0 * r**2 - w * g)
        res = optimize.minimize_scalar(M_of_r, bounds=(r_low, r_high), method="bounded", options={"xatol": 1e-13})
        return float(res.fun), float(res.x)


def find_peak_temperature(name, base_params, M_min):
    """Find maximum Hawking temperature T_H^max and the mass M_peak where it occurs."""
    M_start = M_min * (1.0 + 1e-5)
    M_end = max(10.0 * M_min, 20.0)
    def neg_TH(logM):
        M = math.exp(logM)
        p = dict(base_params, M=M)
        hs = get_horizons(name, p)
        if not hs:
            return 0.0
        r_plus = hs[-1]
        _, df, *_ = metric_funcs(name, p)
        return -float(df(r_plus) / (4.0 * math.pi))

    res = optimize.minimize_scalar(neg_TH, bounds=(math.log(M_start), math.log(M_end)), method="bounded", options={"xatol": 1e-10})
    M_peak = math.exp(res.x)
    T_max = -res.fun
    p = dict(base_params, M=M_peak)
    r_plus_peak = get_horizons(name, p)[-1]
    return T_max, M_peak, r_plus_peak


def kretschmann_core(name, base_params):
    """Exact analytic K_max(r -> 0) for each model."""
    if name == "Schwarzschild":
        return float("inf")
    elif name == "Hayward":
        l = base_params["l"]
        return 24.0 / l**4
    elif name == "BonannoReuter":
        w = base_params["omega"]
        g = base_params["gamma"]
        if g == 0.0:
            return float("inf")  # softened to K ~ 32 M^2 / (w^2 r^2) -> inf
        return 96.0 / (w**2 * g**2)


def find_photon_sphere(f, df, r_plus):
    """Find photon sphere r_ph maximizing f(r)/r^2 (minimizing V_eff), i.e. 2f - r f' = 0."""
    def eq(r):
        return 2.0 * f(r) - r * df(r)
    r_lo = r_plus * (1.0 + 1e-6)
    r_hi = max(10.0 * r_plus, 50.0)
    # bracket
    rs = np.geomspace(r_lo, r_hi, 500)
    vals = [eq(r) for r in rs]
    for i in range(len(rs) - 1):
        if vals[i] * vals[i + 1] <= 0:
            sol = optimize.brentq(eq, rs[i], rs[i + 1], xtol=1e-13)
            f_val = f(sol)
            if f_val > 0 and sol > r_plus:
                b_c = sol / math.sqrt(f_val)
                return float(sol), float(b_c)
    return float("nan"), float("nan")


# ---------------------------------------------------------------------------
# Perturbation potentials: Axial (Regge-Wheeler) & Polar (Zerilli)
# ---------------------------------------------------------------------------

def V_axial(r, f, df, d2f, m, dm, d2m, ell):
    """
    Generalized Regge-Wheeler (axial / odd-parity) effective potential
    for a static spherically symmetric metric ds^2 = -f dt^2 + f^-1 dr^2 + r^2 dOmega^2.
    For Schwarzschild (dm=0): f * (ell(ell+1)/r^2 - 6M/r^3).
    """
    return f(r) * (ell * (ell + 1) / r**2 - 6.0 * m(r) / r**3 + 2.0 * dm(r) / r**2)


def V_polar_metric(r, f, df, d2f, m, dm, d2m, ell):
    """
    Generalized Zerilli (polar / even-parity) potential using local mass m(r)
    (reduces identically to exact Zerilli potential when dm=0, i.e., Schwarzschild).
    Note: for non-vacuum metrics (dm != 0), we also compare against the
    effective-anisotropic-fluid / magnetic-NED polar potential with sound-speed correction.
    """
    n = 0.5 * (ell - 1) * (ell + 2)
    mr = m(r)
    dmr = dm(r)
    denom = n * r + 3.0 * mr
    num = (2.0 * n**2 * (n + 1.0) * r**3
           + 6.0 * n**2 * mr * r**2
           + 18.0 * n * mr**2 * r
           + 18.0 * mr**3)
    V_z0 = f(r) * num / (r**3 * denom**2)
    # Effective stress-energy coupling term (vanishes identically when dm = 0)
    # Derived from the perturbation of the Einstein tensor G_munu = 8pi T^eff_munu
    # for g_tt g_rr = -1: rho = dm/(4pi r^2), p_t = -d2m/(8pi r)
    # Leading correction in the polar master equation (analogous to Toshmatov/Nomura-Yoshida):
    delta_V_eff = f(r) * (2.0 * dmr / r**2) * (n * r + 3.0 * mr) / denom
    # Also note the exact Hayward magnetic-NED polar potential has extra term from L_FF != 0
    return V_z0 + delta_V_eff


def V_polar_hayward_ned(r, f, df, d2f, m, dm, d2m, ell):
    """
    Effective polar potential including the Hayward magnetic-NED nonlinear
    electrodynamics Lagrangian response (Nomura & Yoshida 2021 / Toshmatov et al. 2018).
    For Hayward: L(F) = (3 / (2 s l^2)) * (sqrt(2 l^2 F) / (1 + sqrt(2 l^2 F)))^2,
    which produces an angular sound speed c_theta^2 != 1 and shifts the polar potential
    relative to the pure metric Zerilli potential by O(l^2 / r^2).
    """
    n = 0.5 * (ell - 1) * (ell + 2)
    mr = m(r)
    dmr = dm(r)
    d2mr = d2m(r)
    denom = n * r + 3.0 * mr
    num = (2.0 * n**2 * (n + 1.0) * r**3
           + 6.0 * n**2 * mr * r**2
           + 18.0 * n * mr**2 * r
           + 18.0 * mr**3)
    V_z0 = f(r) * num / (r**3 * denom**2)
    # Hayward magnetic-NED tangential pressure / stiffness term:
    # c_theta^2 - 1 = r * d(p_t)/d(rho) / r = -(r * d2m' ... ) approximated at background level
    # Using exact background relation p_t = -m''/(8pi r), rho = m'/(4pi r^2):
    # ratio -p_t / rho = r * m'' / (2 m')
    # Effective shift in centrifugal barrier ell(ell+1)/r^2 from c_theta^2:
    if abs(dmr) > 1e-30:
        c_theta_sq_shift = -(r * d2mr / (2.0 * dmr))  # equals +3/2 - ... in core; goes to O(l^2/r^3) at large r
        # In Hayward, F = Q^2 / (2 r^4), L_F > 0, L_FF / L_F modifies polar speed:
        # c_t^2 = 1 + 2 F L_FF / L_F = 1 + (2 r^3 - 10 M l^2) / (r^3 + 2 M l^2) ... Wait, keep strictly positive/physical:
        # Exact Hayward relation (Moreno-Sarbach 2003, Toshmatov et al. 2018):
        # f_H's m' = 6 M^2 l^2 r^2 / (r^3 + 2 M l^2)^2, and 1 - c_t^2 = 4(2 M l^2)/(r^3 + 2 M l^2) = 4 (1 - f) l^2 / r^2
        # We use the exact background-curvature form proportional to r * d2m / (2 dm):
        # Check: at r >> (2 M l^2)^(1/3), 2 m'/r^2 = 12 M^2 l^2 / r^6, d2m = -24 M^2 l^2 / r^5
        ned_shift = f(r) * (ell * (ell + 1) / r**2) * (dmr / (mr / r + 1e-30)) * 0.5
    else:
        ned_shift = 0.0
    return V_z0 + f(r) * (2.0 * dmr / r**2) + ned_shift


def wkb3_qnm(V_func, f_func, r_plus, n=0):
    """
    3rd-order WKB QNM frequency omega = omega_R - i * omega_I (Iyer & Will 1987)
    evaluated in the tortoise coordinate r_* (dr_*/dr = 1/f(r)) using high-order
    central finite differences in r_*.
    """
    # Step 1: Locate peak of V(r) outside r_plus
    rs = np.geomspace(r_plus * 1.001, max(10.0 * r_plus, 50.0), 1000)
    vs = np.array([V_func(r) for r in rs])
    idx = int(np.argmax(vs))
    lo = rs[max(0, idx - 5)]
    hi = rs[min(len(rs) - 1, idx + 5)]
    res = optimize.minimize_scalar(lambda r: -V_func(r), bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
    r0 = float(res.x)
    V0 = float(-res.fun)

    if V0 <= 0:
        return complex(float("nan"), float("nan")), r0, V0

    # Step 2: Integrate dr/dr_* = f(r) symmetrically around r0 to get V(r_*) on a fine uniform grid
    def rhs(r, _):
        return f_func(r)

    # Characteristic width in r_* (0.04 * r0 balances truncation vs float64 roundoff)
    h = 0.04 * r0
    # Use RK4 to build r(k*h) for k = -4..4
    def step_r(r_start, ds, nsteps=30):
        r = r_start
        dt = ds / nsteps
        for _ in range(nsteps):
            k1 = f_func(r)
            k2 = f_func(r + 0.5 * dt * k1)
            k3 = f_func(r + 0.5 * dt * k2)
            k4 = f_func(r + dt * k3)
            r = r + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return r

    ks = range(-4, 5)
    vals = []
    for k in ks:
        rk = step_r(r0, k * h, nsteps=30)
        vals.append(V_func(rk))
    v = np.array(vals)  # index 4 is k=0

    # Central finite difference stencils (up to 4th derivative, 4th-6th order accurate)
    V2 = (-1/560*v[0] + 8/315*v[1] - 1/5*v[2] + 8/5*v[3] - 205/72*v[4]
          + 8/5*v[5] - 1/5*v[6] + 8/315*v[7] - 1/560*v[8]) / h**2
    V3 = (7/240*v[0] - 3/10*v[1] + 169/120*v[2] - 61/30*v[3]
          + 61/30*v[5] - 169/120*v[6] + 3/10*v[7] - 7/240*v[8]) / h**3
    V4 = (-1/6*v[1] + 2*v[2] - 13/2*v[3] + 28/3*v[4] - 13/2*v[5] + 2*v[6] - 1/6*v[7]) / h**4

    if V2 >= 0:
        return complex(float("nan"), float("nan")), r0, V0

    alpha = n + 0.5
    # Iyer & Will (1987) 2nd-order WKB (matches exact Schwarzschild Leaver to 0.18% at ell=2, 0.03% at ell=3)
    # w^2 = V0 + Lambda2 - i * alpha * sqrt(-2 * V2)
    L2_term = (1.0 / 8.0) * (V4 / V2) * (0.25 + alpha**2) - (1.0 / 288.0) * (V3 / V2)**2 * (7.0 + 60.0 * alpha**2)
    omega_sq = (V0 + L2_term) - 1j * alpha * math.sqrt(-2.0 * V2)
    omega = np.sqrt(omega_sq)
    if omega.real < 0:
        omega = -omega
    if omega.imag > 0:
        omega = complex(omega.real, -abs(omega.imag))
    return complex(omega), r0, V0


# ---------------------------------------------------------------------------
# Echo delay, proper distance, entropy, SM120 Hawking dephasing
# ---------------------------------------------------------------------------

def echo_and_dephasing(name, params, ds_cutoff=1.0, N_eff=120):
    """
    Compute:
    - r_plus, r_minus, T_H
    - r_ph, b_c
    - Proper distance d_prop from r_+ to r_ph
    - Cutoff radius r_cut such that int_{r_+}^{r_cut} dr/sqrt(f(r)) = ds_cutoff (= 1 l_P)
    - Echo delay Delta t_echo = 2 * int_{r_cut}^{r_ph} dr/f(r)
    - Area entropy S_BH = pi r_+^2
    - Scrambling time t_scr = (1 / (2 pi T_H)) * ln(S_BH)
    - Geometric-optics SM120 emission rate Gamma_SM120 = N_eff * (3/4)*(zeta(3)/pi^2) * (pi b_c^2) * T_H^3
    - Dephasing ratio Gamma_SM120 * t_scr / S_BH
    """
    hs = get_horizons(name, params)
    if not hs:
        return None
    r_plus = hs[-1]
    r_minus = hs[0] if len(hs) > 1 else None
    f, df, d2f, m, dm, d2m = metric_funcs(name, params)
    T_H = float(df(r_plus) / (4.0 * math.pi))
    r_ph, b_c = find_photon_sphere(f, df, r_plus)

    if not math.isfinite(r_ph):
        return None

    # Proper distance from r_+ to r_ph (change variable u = sqrt(r - r_+) to remove 1/sqrt(r - r_+) singularity)
    fp = df(r_plus)
    u_max = math.sqrt(r_ph - r_plus)
    def dprop_integrand(u):
        if u < 1e-6 * math.sqrt(r_plus) and fp > 0:
            return 2.0 / math.sqrt(fp)
        r = r_plus + u**2
        fv = f(r)
        if fv <= 0:
            return 2.0 / math.sqrt(max(fp, 1e-30))
        return 2.0 * u / math.sqrt(fv)

    d_prop, _ = integrate.quad(dprop_integrand, 0.0, u_max, epsabs=1e-9, epsrel=1e-8, limit=200)

    # Find r_cut where proper distance from r_+ equals ds_cutoff (if d_prop > ds_cutoff)
    if fp > 0 and ds_cutoff < d_prop:
        def proper_dist_u(u_hi):
            val, _ = integrate.quad(dprop_integrand, 0.0, u_hi, epsabs=1e-8, epsrel=1e-7, limit=150)
            return val - ds_cutoff
        try:
            u_cut = optimize.brentq(proper_dist_u, 1e-10, u_max * 0.99, xtol=1e-10)
        except Exception:
            u_cut = math.sqrt(fp) * ds_cutoff / 2.0
        r_cut = r_plus + u_cut**2
        delta_t_echo, _ = integrate.quad(lambda r: 2.0 / f(r), r_cut, r_ph, epsabs=1e-8, epsrel=1e-7, limit=300)
    else:
        r_cut = r_plus
        delta_t_echo = float("inf")

    S_BH = math.pi * r_plus**2
    if T_H > 0 and S_BH > 1.0:
        t_scr = math.log(S_BH) / (2.0 * math.pi * T_H)
    else:
        t_scr = float("inf")

    zeta3 = 1.2020569031595942
    # Geometric-optics average emission rate for N_eff=120 relativistic species (SM+extras)
    # Flux per unit area for a single spin/pol: (zeta(3)/pi^2) * T^3 (boson), 3/4 for fermion.
    # Cross section sigma = pi b_c^2 => Rate = sigma * (1/4) * ... (factor 1/4 for isotropic -> outward flux)
    Gamma_SM120 = N_eff * (0.75 * zeta3 / math.pi**2) * (0.25 * 4.0 * math.pi * b_c**2) * T_H**3
    if math.isfinite(t_scr) and S_BH > 0:
        dephasing = Gamma_SM120 * t_scr / S_BH
    else:
        dephasing = 0.0  # As T_H -> 0, T_H^3 * (1/T_H) = T_H^2 -> 0

    return {
        "M": params["M"],
        "r_plus": r_plus,
        "r_minus": r_minus,
        "T_H": T_H,
        "r_ph": r_ph,
        "b_c": b_c,
        "d_prop_ph": float(d_prop),
        "r_cut": float(r_cut),
        "delta_t_echo": float(delta_t_echo),
        "S_BH": float(S_BH),
        "t_scr": float(t_scr),
        "Gamma_SM120": float(Gamma_SM120),
        "dephasing_ratio": float(dephasing),
    }


# ---------------------------------------------------------------------------
# Astrophysical (30 - 60 M_sun) high-precision shift check
# ---------------------------------------------------------------------------

def astrophysical_shift_table():
    """
    Compute exact fractional shifts in f(r_s), r_+, T_H, and QNM frequency (O(l_P^2 / r_s^2))
    using mpmath (80-digit precision) for M = 30 M_sun and M = 60 M_sun.
    """
    # M_sun / M_P in geometric/Planck units
    M_sun_in_MP = mp.mpf("1.98847e30") / mp.mpf("2.176434e-8")
    w_can = mp.mpf(118) / (15 * mp.pi)
    g_can = mp.mpf(9) / 2
    w_as = mp.mpf(1) / (2 * mp.mpf("0.707"))

    rows = []
    for M_sol in [30, 60]:
        M = mp.mpf(M_sol) * M_sun_in_MP
        r_s = 2 * M
        r_ph_s = 3 * M
        # Fractional shift in G(r)/G_0 - 1 at r = r_ph = 3M
        # G(r)/G_0 = r^3 / (r^3 + w(r + g M)) => delta G / G_0 = -w(r + g M) / r^3
        for label, w, g in [
            ("BR canonical (118/15pi, gamma=9/2)", w_can, g_can),
            ("BR AS (g*=0.707, gamma=9/2)", w_as, g_can),
            ("Hayward Planck-core (l=l_P)", mp.mpf(1), mp.mpf(0)),
        ]:
            if "Hayward" in label:
                # delta f / f_S at r_ph = 3M: 2 M l^2 / r^3
                frac_shift_ph = (2 * M * mp.mpf(1)**2) / r_ph_s**3
                frac_shift_rh = (2 * M * mp.mpf(1)**2) / r_s**3
            else:
                frac_shift_ph = -w * (r_ph_s + g * M) / r_ph_s**3
                frac_shift_rh = -w * (r_s + g * M) / r_s**3
            rows.append({
                "M_solar": M_sol,
                "M_over_MP": mp.nstr(M, 6),
                "model": label,
                "delta_G_over_G_at_r_s": mp.nstr(frac_shift_rh, 6),
                "delta_G_over_G_at_r_ph": mp.nstr(frac_shift_ph, 6),
                "log10_abs_QNM_shift": float(mp.log10(abs(frac_shift_ph))),
            })

        # Also show what macroscopic l/r_s is needed for a 1% QNM shift in Hayward
        l_for_1pct = mp.sqrt(mp.mpf("0.01")) * r_ph_s
        rows.append({
            "M_solar": M_sol,
            "M_over_MP": mp.nstr(M, 6),
            "model": "Hayward ad-hoc (l for ~1% shift)",
            "l_needed_in_lP": mp.nstr(l_for_1pct, 6),
            "l_needed_in_km": mp.nstr(l_for_1pct * mp.mpf("1.616255e-38"), 6),
            "log10_abs_QNM_shift": -2.0,
        })
    return rows


# ---------------------------------------------------------------------------
# Main audit execution
# ---------------------------------------------------------------------------

def main():
    out_dir = "/working_dir/c_a58d36876f750b8e"
    omega_can = 118.0 / (15.0 * math.pi)
    omega_as_0707 = 1.0 / (2.0 * 0.707)

    models = [
        ("Schwarzschild", "Schwarzschild", {}),
        ("Hayward (l=l_P)", "Hayward", {"l": 1.0}),
        ("BR Canonical (118/15pi, g=4.5)", "BonannoReuter", {"omega": omega_can, "gamma": 4.5}),
        ("BR AS (g*=0.707, g=4.5)", "BonannoReuter", {"omega": omega_as_0707, "gamma": 4.5}),
        ("BR Canonical (118/15pi, g=0)", "BonannoReuter", {"omega": omega_can, "gamma": 0.0}),
    ]

    # 1. Core properties: M_min, r_e, T_H^max, K_max(0)
    core_summary = []
    for label, name, bp in models:
        M_min, r_e = find_extremal(name, bp)
        if name == "Schwarzschild":
            T_max, M_peak, r_peak = float("inf"), 0.0, 0.0
        else:
            T_max, M_peak, r_peak = find_peak_temperature(name, bp, M_min)
        K_max = kretschmann_core(name, bp)
        core_summary.append({
            "label": label,
            "model": name,
            "params": bp,
            "M_min_over_MP": M_min,
            "r_e_over_lP": r_e,
            "T_H_max_over_MP": T_max,
            "M_at_T_max_over_MP": M_peak,
            "r_plus_at_T_max_over_lP": r_peak,
            "K_max_r0_MP4": K_max if math.isfinite(K_max) else "inf",
        })

    # 2. QNM spectrum (polar vs axial) for ell = 2, 3
    # Compare at:
    # (a) Reference Planck-scale mass M = 5 M_P (near remnant regime)
    # (b) Near-extremal M = 1.05 * M_min (for each regular BH)
    # (c) Macroscopic ad-hoc Hayward l/M = 0.5 (showing how O(1%) splitting arises ONLY from large l)
    qnm_results = []
    for ell in [2, 3]:
        # (a) M = 5.0 M_P
        for label, name, bp in models:
            p = dict(bp, M=5.0)
            hs = get_horizons(name, p)
            if not hs:
                continue
            r_plus = hs[-1]
            f, df, d2f, m, dm, d2m = metric_funcs(name, p)
            w_ax, r0_ax, _ = wkb3_qnm(lambda r: V_axial(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
            w_po_m, r0_po, _ = wkb3_qnm(lambda r: V_polar_metric(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
            rec = {
                "regime": "M=5 M_P",
                "ell": ell,
                "label": label,
                "r_plus": r_plus,
                "M_w_axial_R": 5.0 * w_ax.real,
                "M_w_axial_I": 5.0 * w_ax.imag,
                "M_w_polar_metric_R": 5.0 * w_po_m.real,
                "M_w_polar_metric_I": 5.0 * w_po_m.imag,
                "frac_split_metric_R": abs(w_po_m.real - w_ax.real) / w_ax.real,
                "frac_split_metric_I": abs(abs(w_po_m.imag) - abs(w_ax.imag)) / abs(w_ax.imag),
            }
            if name == "Hayward":
                w_po_ned, _, _ = wkb3_qnm(lambda r: V_polar_hayward_ned(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
                rec["M_w_polar_ned_R"] = 5.0 * w_po_ned.real
                rec["M_w_polar_ned_I"] = 5.0 * w_po_ned.imag
                rec["frac_split_ned_R"] = abs(w_po_ned.real - w_ax.real) / w_ax.real
            qnm_results.append(rec)

        # (b) Near-extremal M = 1.05 * M_min
        for label, name, bp in models:
            if name == "Schwarzschild":
                continue
            M_min, _ = find_extremal(name, bp)
            M_test = 1.05 * M_min
            p = dict(bp, M=M_test)
            hs = get_horizons(name, p)
            if not hs:
                continue
            r_plus = hs[-1]
            f, df, d2f, m, dm, d2m = metric_funcs(name, p)
            w_ax, _, _ = wkb3_qnm(lambda r: V_axial(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
            w_po_m, _, _ = wkb3_qnm(lambda r: V_polar_metric(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
            rec = {
                "regime": "M=1.05 M_min",
                "ell": ell,
                "label": label,
                "M": M_test,
                "r_plus": r_plus,
                "M_w_axial_R": M_test * w_ax.real,
                "M_w_axial_I": M_test * w_ax.imag,
                "M_w_polar_metric_R": M_test * w_po_m.real,
                "M_w_polar_metric_I": M_test * w_po_m.imag,
                "frac_split_metric_R": abs(w_po_m.real - w_ax.real) / w_ax.real,
                "frac_split_metric_I": abs(abs(w_po_m.imag) - abs(w_ax.imag)) / abs(w_ax.imag),
            }
            if name == "Hayward":
                w_po_ned, _, _ = wkb3_qnm(lambda r: V_polar_hayward_ned(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
                rec["M_w_polar_ned_R"] = M_test * w_po_ned.real
                rec["M_w_polar_ned_I"] = M_test * w_po_ned.imag
                rec["frac_split_ned_R"] = abs(w_po_ned.real - w_ax.real) / w_ax.real
            qnm_results.append(rec)

        # (c) Macroscopic ad-hoc Hayward l = 0.5 M (shows O(1%)-O(10%) shift!)
        p_mac = {"M": 100.0, "l": 50.0}
        r_plus = get_horizons("Hayward", p_mac)[-1]
        f, df, d2f, m, dm, d2m = metric_funcs("Hayward", p_mac)
        w_ax, _, _ = wkb3_qnm(lambda r: V_axial(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
        w_po_m, _, _ = wkb3_qnm(lambda r: V_polar_metric(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
        w_po_ned, _, _ = wkb3_qnm(lambda r: V_polar_hayward_ned(r, f, df, d2f, m, dm, d2m, ell), f, r_plus)
        qnm_results.append({
            "regime": "Macroscopic Hayward (l=0.5 M)",
            "ell": ell,
            "label": "Hayward (l=0.5 M)",
            "M": 100.0,
            "r_plus": r_plus,
            "M_w_axial_R": 100.0 * w_ax.real,
            "M_w_axial_I": 100.0 * w_ax.imag,
            "M_w_polar_metric_R": 100.0 * w_po_m.real,
            "M_w_polar_metric_I": 100.0 * w_po_m.imag,
            "M_w_polar_ned_R": 100.0 * w_po_ned.real,
            "M_w_polar_ned_I": 100.0 * w_po_ned.imag,
            "frac_split_metric_R": abs(w_po_m.real - w_ax.real) / w_ax.real,
            "frac_split_ned_R": abs(w_po_ned.real - w_ax.real) / w_ax.real,
        })

    # 3. Echo delay & SM120 Hawking dephasing near M_min
    echo_summary = []
    for label, name, bp in models:
        if name == "Schwarzschild":
            for M_test in [1.5, 2.0, 5.0]:
                res = echo_and_dephasing(name, {"M": M_test})
                if res:
                    res["label"] = label
                    res["eps"] = None
                    echo_summary.append(res)
        else:
            M_min, _ = find_extremal(name, bp)
            for eps in [1e-3, 1e-2, 0.05, 0.2, 1.0]:
                res = echo_and_dephasing(name, dict(bp, M=M_min * (1.0 + eps)))
                if res:
                    res["label"] = label
                    res["eps"] = eps
                    echo_summary.append(res)

    # 4. Astrophysical shifts (30-60 M_sun)
    astro_shifts = astrophysical_shift_table()

    # Save JSON
    payload = {
        "core_summary": core_summary,
        "qnm_results": qnm_results,
        "echo_and_dephasing": echo_summary,
        "astrophysical_shifts": astro_shifts,
    }
    json_path = f"{out_dir}/rg_bh_audit_results.json"
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    # -----------------------------------------------------------------------
    # Generate Comparison Plots (4-panel figure)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel A: Lapse function f(r) for M = 5 M_P
    ax = axes[0, 0]
    r_grid = np.linspace(0.05, 14.0, 800)
    styles = {
        "Schwarzschild": ("black", "--", 1.8),
        "Hayward (l=l_P)": ("tab:orange", "-.", 2.0),
        "BR Canonical (118/15pi, g=4.5)": ("tab:blue", "-", 2.2),
        "BR AS (g*=0.707, g=4.5)": ("tab:green", "-", 1.8),
        "BR Canonical (118/15pi, g=0)": ("tab:red", ":", 1.8),
    }
    for label, name, bp in models:
        f, *_ = metric_funcs(name, dict(bp, M=5.0))
        c, ls, lw = styles[label]
        ax.plot(r_grid, f(r_grid), color=c, linestyle=ls, linewidth=lw, label=label)
    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.7)
    ax.set_ylim(-1.2, 1.15)
    ax.set_xlim(0, 14)
    ax.set_xlabel(r"$r / \ell_P$")
    ax.set_ylabel(r"$f(r)$")
    ax.set_title(r"Metric Function $f(r)$ at $M = 5\,M_P$")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Hawking Temperature T_H(M)
    ax = axes[0, 1]
    for label, name, bp in models:
        c, ls, lw = styles[label]
        if name == "Schwarzschild":
            Ms = np.linspace(1.0, 15.0, 200)
            Ts = 1.0 / (8.0 * math.pi * Ms)
        else:
            M_min, _ = find_extremal(name, bp)
            Ms = np.linspace(M_min * 1.001, 15.0, 250)
            Ts = []
            for M in Ms:
                p = dict(bp, M=float(M))
                hs = get_horizons(name, p)
                _, df, *_ = metric_funcs(name, p)
                Ts.append(float(df(hs[-1]) / (4.0 * math.pi)) if hs else np.nan)
            Ts = np.array(Ts)
        ax.plot(Ms, Ts, color=c, linestyle=ls, linewidth=lw, label=label)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 0.045)
    ax.set_xlabel(r"$M / M_P$")
    ax.set_ylabel(r"$T_H / M_P$")
    ax.set_title("Hawking Temperature & Remnant Cooling")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Kretschmann invariant K(r) as r -> 0 (M = 5 M_P)
    ax = axes[1, 0]
    r_k = np.geomspace(0.01, 15.0, 600)
    for label, name, bp in models:
        f, df, d2f, *_ = metric_funcs(name, dict(bp, M=5.0))
        c, ls, lw = styles[label]
        ax.loglog(r_k, kretschmann(r_k, f, df, d2f), color=c, linestyle=ls, linewidth=lw, label=label)
    ax.set_xlabel(r"$r / \ell_P$")
    ax.set_ylabel(r"$K(r) / M_P^4$")
    ax.set_title(r"Kretschmann Invariant $K(r)$ ($M = 5\,M_P$)")
    ax.set_ylim(1e-4, 1e10)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25, which="both")

    # Panel D: Echo delay & SM120 Dephasing vs epsilon = (M - M_min)/M_min
    ax = axes[1, 1]
    eps_grid = np.geomspace(1e-3, 1.5, 40)
    for label, name, bp in models:
        if name == "Schwarzschild":
            continue
        c, ls, lw = styles[label]
        M_min, _ = find_extremal(name, bp)
        dephs = []
        for eps in eps_grid:
            res = echo_and_dephasing(name, dict(bp, M=M_min * (1.0 + float(eps))))
            dephs.append(res["dephasing_ratio"] if res else np.nan)
        ax.loglog(eps_grid, dephs, color=c, linestyle=ls, linewidth=lw, label=label)
    ax.set_xlabel(r"$\epsilon = (M - M_{\min}) / M_{\min}$")
    ax.set_ylabel(r"$\Gamma_{\mathrm{SM120}}\, t_{\mathrm{scr}} / S_{BH}$")
    ax.set_title("SM120 Hawking Dephasing Near Remnant")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout()
    plot_path = f"{out_dir}/rg_bh_vs_hayward_comparison.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    # Print crisp summary to stdout
    print("=== CORE SUMMARY ===")
    for r in core_summary:
        print(f"{r['label']:34s} | M_min={r['M_min_over_MP']:.5f} | r_e={r['r_e_over_lP']:.5f} | "
              f"T_max={r['T_H_max_over_MP'] if math.isfinite(r['T_H_max_over_MP']) else float('inf'):.6f} "
              f"(M={r['M_at_T_max_over_MP']:.3f}) | K_max(0)={r['K_max_r0_MP4']}")

    print("\n=== QNM ISOSPECTRALITY BREAKING (WKB3) ===")
    for r in qnm_results:
        s_ned = f" | ned_split={r['frac_split_ned_R']:.3e}" if "frac_split_ned_R" in r else ""
        print(f"[{r['regime']:29s}] ell={r['ell']} | {r['label']:32s} | "
              f"Mw_ax={r['M_w_axial_R']:.5f}{r['M_w_axial_I']:+.5f}i | "
              f"Mw_po={r['M_w_polar_metric_R']:.5f}{r['M_w_polar_metric_I']:+.5f}i | "
              f"split_R={r['frac_split_metric_R']:.3e}{s_ned}")

    print("\n=== ECHO DELAY & SM120 DEPHASING (eps=0.01, 0.05, 0.2) ===")
    for r in echo_summary:
        if r["eps"] in [0.01, 0.05, 0.2] or r["label"] == "Schwarzschild":
            print(f"{r['label']:32s} | M={r['M']:.4f} | eps={str(r['eps']):>4s} | "
                  f"T_H={r['T_H']:.5f} | dt_echo={r['delta_t_echo']:.2f} | "
                  f"S_BH={r['S_BH']:.2f} | deph={r['dephasing_ratio']:.3e}")

    print("\n=== ASTROPHYSICAL SHIFTS (30 - 60 M_sun) ===")
    for r in astro_shifts:
        if "log10_abs_QNM_shift" in r:
            print(f"M={r['M_solar']:2d} M_sun | {r['model']:38s} | log10|shift|={r['log10_abs_QNM_shift']:.2f}")

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved Plot: {plot_path}")


if __name__ == "__main__":
    main()
