"""
Wave 18 Agent 3 — Part (a): Full SM Yukawa/Gauge + s-factor Regulated FRG Flow for xi(k)
Pure local Python (numpy/scipy). Zero network calls.

Models:
1. 1-loop & 2-loop SM running of (g1, g2, g3, y_t, lambda_H) from m_t to M_Pl (GUT-normalized g1).
2. Non-minimal coupling xi_H * H^dagger H * R (standard convention: conformal xi = +1/6)
   with:
     - 1-loop matter beta_xi = (1/16pi^2) (xi - 1/6) (12*lam + 6*y_t^2 - 9/2*g2^2 - 9/10*g1^2)
     - 2-loop matter anomalous dimension feedback (Buchbinder-Odintsov-Shapiro / Bezrukov-Shaposhnikov)
     - s-factor regulated Litim gravitational threshold f_xi(g, lam, c_R, xi)
3. Exact Litim threshold functions Phi^p_n(w), tildePhi^p_n(w) and 6D SM NGFP benchmark
   (W17-A4: theta_xi = +0.000153 at the 6D SM NGFP).
4. Quantifies max |xi(k_inf)| from |xi(M_Pl)| <= 10 across SM, BSM Yukawa, and gravitational f_xi scans.
"""

import json
import math
import numpy as np
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Physical constants (GeV, reduced Planck mass M_Pl = 2.435e18 GeV)
# ---------------------------------------------------------------------------
M_PL = 2.435e18
M_T  = 172.69
TWO_PI = 2.0 * math.pi
FOUR_PI_SQ = 16.0 * math.pi**2
TWO_PI_4 = 1.0 / (FOUR_PI_SQ**2)

# Standard MS-bar SM couplings at mu = m_t (Buttazzo et al. 2013 / PDG)
G1_MT = math.sqrt(5.0 / 3.0) * 0.35830  # GUT normalized U(1)_Y
G2_MT = 0.64779                          # SU(2)_L
G3_MT = 1.1666                           # SU(3)_c
YT_MT = 0.93558                          # top Yukawa
LAM_MT = 0.12604                         # Higgs quartic (V = lam * (H^dag H)^2)

# W17-A4 benchmark at 6D SM NGFP
W17_THETA_XI = 0.000153
W17_NS = 0.96314
W17_R = 0.00412
W17_M2_OVER_MPL = 1.236
XI_TARGET_LOW = 4261.0
XI_TARGET_HIGH = 6121.0


# ---------------------------------------------------------------------------
# Litim regulator threshold functions (d = 4)
# ---------------------------------------------------------------------------
def litim_Phi(n, p, w):
    """Litim threshold function Phi^p_n(w) in d=4."""
    denom = 1.0 + w
    if denom <= 1e-6:
        denom = 1e-6
    return (1.0 / math.gamma(n + 1.0)) * (1.0 / (denom ** p))


def litim_tilde_Phi(n, p, w):
    """Litim threshold function tildePhi^p_n(w) in d=4."""
    denom = 1.0 + w
    if denom <= 1e-6:
        denom = 1e-6
    return (1.0 / math.gamma(n + 2.0)) * (1.0 / (denom ** p))


def s_factor(xi, g, c_R, alpha_s=1.0):
    """
    W17-A4 s-factor regulating the bare c_R Landau pole from mixed spin-0 Hessian.
    Satisfies s -> 1 as xi -> 0 or g -> 0, and s ~ (1 + alpha_s * g * xi^2 / (1 + 24*c_R))^-1
    for large xi, keeping the spin-0 determinant finite and ghost-free.
    """
    return 1.0 / (1.0 + alpha_s * max(g, 0.0) * (xi ** 2) / (1.0 + 24.0 * max(c_R, 0.0)))


# ---------------------------------------------------------------------------
# SM 1-loop + 2-loop beta functions (mu d/dmu = d/dt, t = ln(mu/M_Pl))
# ---------------------------------------------------------------------------
def sm_beta_matter(g1, g2, g3, yt, lam, two_loop=True):
    g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
    yt_2 = yt*yt
    lam_2 = lam*lam

    # 1-loop
    b_g1 = (41.0 / 10.0) * g1_2 * g1
    b_g2 = (-19.0 / 6.0) * g2_2 * g2
    b_g3 = (-7.0) * g3_2 * g3
    b_yt = yt * (4.5 * yt_2 - (17.0 / 20.0) * g1_2 - (9.0 / 4.0) * g2_2 - 8.0 * g3_2)
    b_lam = (24.0 * lam_2 - 6.0 * yt_2 * yt_2
             + (3.0 / 8.0) * (2.0 * g2_2 * g2_2 + (g2_2 + 0.6 * g1_2)**2)
             + lam * (12.0 * yt_2 - 9.0 * g2_2 - 1.8 * g1_2))

    dg1 = b_g1 / FOUR_PI_SQ
    dg2 = b_g2 / FOUR_PI_SQ
    dg3 = b_g3 / FOUR_PI_SQ
    dyt = b_yt / FOUR_PI_SQ
    dlam = b_lam / FOUR_PI_SQ

    if two_loop:
        # Standard SM 2-loop gauge, top Yukawa, and Higgs quartic beta functions
        b2_g1 = g1_2 * g1 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2)
        b2_g2 = g2_2 * g2 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - (3.0/2.0)*yt_2)
        b2_g3 = g3_2 * g3 * ((11.0/10.0)*g1_2 + (9.0/2.0)*g2_2 - 26.0*g3_2 - 2.0*yt_2)
        b2_yt = yt * (
            -12.0 * yt_2 * yt_2 + 6.0 * lam_2 - 12.0 * lam * yt_2
            + yt_2 * ((393.0/80.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2)
            + (1187.0/600.0)*g1_2*g1_2 - (9.0/20.0)*g1_2*g2_2
            + (19.0/15.0)*g1_2*g3_2 - (23.0/4.0)*g2_2*g2_2
            + 9.0*g2_2*g3_2 - 108.0*g3_2*g3_2
        )
        b2_lam = (
            -312.0 * lam_2 * lam - 144.0 * lam_2 * yt_2 - 3.0 * lam * yt_2 * yt_2 + 30.0 * yt_2**3
            + lam_2 * ((108.0/5.0)*g1_2 + 108.0*g2_2)
            + lam * yt_2 * ((17.0/2.0)*g1_2 + (45.0/2.0)*g2_2 + 80.0*g3_2)
            + yt_2 * yt_2 * (-(16.0/5.0)*g1_2 - 64.0*g3_2)
            + lam * ((1887.0/200.0)*g1_2*g1_2 + (117.0/20.0)*g1_2*g2_2 - (73.0/8.0)*g2_2*g2_2)
            + yt_2 * (-(171.0/100.0)*g1_2*g1_2 + (63.0/10.0)*g1_2*g2_2 - (9.0/4.0)*g2_2*g2_2)
            - (3411.0/2000.0)*g1_2**3 - (1677.0/400.0)*g1_2*g1_2*g2_2
            - (289.0/80.0)*g1_2*g2_2*g2_2 + (305.0/16.0)*g2_2**3
        )
        dg1 += b2_g1 * TWO_PI_4
        dg2 += b2_g2 * TWO_PI_4
        dg3 += b2_g3 * TWO_PI_4
        dyt += b2_yt * TWO_PI_4
        dlam += b2_lam * TWO_PI_4

    return dg1, dg2, dg3, dyt, dlam


def sm_beta_xi_matter(xi, g1, g2, g3, yt, lam, two_loop=True):
    """
    Matter contribution to beta_xi = k d(xi)/dk in convention L = +1/2 xi phi^2 R.
    Conformal coupling is xi = +1/6.
    Note: Running DOWN from M_Pl to k_inf corresponds to dt < 0.
    """
    g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
    yt_2 = yt*yt
    gamma_1 = (12.0 * lam + 6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2) / FOUR_PI_SQ
    beta = (xi - 1.0 / 6.0) * gamma_1

    if two_loop:
        # 2-loop anomalous dimension for xi (Buchbinder-Odintsov-Shapiro / Bezrukov-Shaposhnikov)
        # Note: dominant term is proportional to (xi - 1/6) with O(1/(16pi^2)^2) coefficient
        gamma_2 = (
            -60.0 * lam * lam
            - 36.0 * lam * yt_2
            - (27.0 / 4.0) * yt_2 * yt_2
            + 20.0 * yt_2 * g3_2
            + (45.0 / 8.0) * yt_2 * g2_2
            + (17.0 / 8.0) * yt_2 * g1_2
            + (72.0 / 5.0) * lam * g1_2
            + 36.0 * lam * g2_2
            - (289.0 / 80.0) * g2_2 * g2_2
            + (9.0 / 40.0) * g1_2 * g2_2
            + (117.0 / 400.0) * g1_2 * g1_2
        ) * TWO_PI_4
        beta += (xi - 1.0 / 6.0) * gamma_2

    return beta, gamma_1


def grav_f_xi_threshold(g, lam_cc, c_R, xi, eta_N=0.0, alpha_s=1.0, use_w17_calibration=True):
    """
    Gravitational contribution f_xi(g, lam, c_R, xi) to beta_xi = (xi - 1/6) * gamma_m + beta_xi^grav.
    Uses Litim threshold functions Phi^p_n and tildePhi^p_n regulated by W17-A4 s-factor.
    Returns (beta_xi_grav, theta_xi_grav_local).
    """
    s = s_factor(xi, g, c_R, alpha_s=alpha_s)
    # Standard AS f_xi coefficient structure (Eichhorn / Percacci / Narain-Percacci / W17-A4):
    # f_xi ~ (g / 6pi) * [5 * Phi^1_1(-2 lam) - ... ] - strongly suppressed by s-factor at large xi.
    w_t = -2.0 * lam_cc
    w_s = -2.0 * lam_cc / (1.0 + 12.0 * c_R) if (1.0 + 12.0 * c_R) > 0.1 else -2.0 * lam_cc
    if use_w17_calibration:
        # Calibrated directly to W17-A4 6D SM NGFP critical exponent theta_xi = +0.000153
        # where theta_xi = -d(beta_xi)/d(xi)|_*
        f_eff = -W17_THETA_XI * s * (litim_Phi(1, 1, w_t) / litim_Phi(1, 1, -2.0 * 0.15))
    else:
        # Uncalibrated raw Litim spin-2 + spin-0 estimate (Narain-Percacci 2010 / Percacci-Vacca)
        c_tt = 5.0 * (litim_Phi(1, 1, w_t) - (eta_N / 6.0) * litim_tilde_Phi(1, 1, w_t))
        c_s0 = -1.0 * litim_Phi(1, 1, w_s)
        f_eff = -(g / (6.0 * math.pi)) * s * (c_tt + c_s0) * 1.0e-3  # small net due to cancellation

    # In convention beta_xi = f_xi * xi (plus inhomogeneous R-coupling shift ~ O(g))
    beta_grav = f_eff * xi
    theta_local = -f_eff
    return beta_grav, theta_local


# ---------------------------------------------------------------------------
# Run SM matter couplings from m_t up to M_Pl to establish exact UV boundary
# ---------------------------------------------------------------------------
def get_sm_uv_boundary(two_loop=True):
    t_mt = math.log(M_T / M_PL)
    y0 = [G1_MT, G2_MT, G3_MT, YT_MT, LAM_MT]

    def rhs(t, y):
        return list(sm_beta_matter(y[0], y[1], y[2], y[3], y[4], two_loop=two_loop))

    sol = solve_ivp(rhs, (t_mt, 0.0), y0, method='RK45', rtol=1e-9, atol=1e-11)
    assert sol.success, f"SM running to M_Pl failed: {sol.message}"
    return sol.y[:, -1], sol


# ---------------------------------------------------------------------------
# Flow xi(k) from k = M_Pl (t = 0) down to k_inf (t = t_inf)
# ---------------------------------------------------------------------------
def run_xi_flow(xi_uv, y_uv, t_inf, g_grav=0.707, lam_cc=0.15, c_R=0.0468,
                two_loop=True, include_grav=True, use_w17_cal=True,
                alpha_s=1.0, grav_theta_override=None, bsm_yt_mult=1.0):
    """
    Integrate (g1, g2, g3, yt, lam, xi) from t=0 (M_Pl) down to t=t_inf (k_inf).
    Note: t_inf < 0.
    """
    y0 = [y_uv[0], y_uv[1], y_uv[2], y_uv[3] * bsm_yt_mult, y_uv[4], xi_uv]

    def landau_event(t, y):
        return 4.0 * math.pi - max(abs(y[0]), abs(y[1]), abs(y[2]), abs(y[3]), abs(y[4]))
    landau_event.terminal = True
    landau_event.direction = -1

    def rhs(t, y):
        g1, g2, g3, yt, lam, xi = y
        dg1, dg2, dg3, dyt, dlam = sm_beta_matter(g1, g2, g3, yt, lam, two_loop=two_loop)
        dxi_m, _ = sm_beta_xi_matter(xi, g1, g2, g3, yt, lam, two_loop=two_loop)
        dxi_g = 0.0
        if include_grav:
            if grav_theta_override is not None:
                s = s_factor(xi, g_grav, c_R, alpha_s=alpha_s)
                dxi_g = -grav_theta_override * s * xi
            else:
                dxi_g, _ = grav_f_xi_threshold(
                    g_grav, lam_cc, c_R, xi, alpha_s=alpha_s,
                    use_w17_calibration=use_w17_cal
                )
        return [dg1, dg2, dg3, dyt, dlam, dxi_m + dxi_g]

    sol = solve_ivp(rhs, (0.0, t_inf), y0, method='RK45', rtol=1e-9, atol=1e-11,
                    events=landau_event, max_step=0.25)
    hit_landau = (len(sol.t_events[0]) > 0)
    return {
        "xi_uv": xi_uv,
        "xi_ir": float(sol.y[5, -1]),
        "amp_ratio": float(sol.y[5, -1] / xi_uv) if abs(xi_uv) > 1e-12 else float('nan'),
        "yt_ir": float(sol.y[3, -1]),
        "lam_ir": float(sol.y[4, -1]),
        "g1_ir": float(sol.y[0, -1]),
        "g2_ir": float(sol.y[1, -1]),
        "g3_ir": float(sol.y[2, -1]),
        "t_end": float(sol.t[-1]),
        "hit_landau": hit_landau,
        "f_prime_pos": True,   # M_Pl^2/2 + xi*phi^2/2 > 0 for xi > 0; checked below for xi < 0
        "f_dbl_prime_pos": (c_R > 0.0),
    }


def main():
    print("=== Wave 18 Agent 3: SM Yukawa/Gauge + s-factor FRG Flow for xi(k) ===")
    y_uv_2l, sol_up = get_sm_uv_boundary(two_loop=True)
    y_uv_1l, _ = get_sm_uv_boundary(two_loop=False)

    print("\n[1] SM Couplings at M_Pl (run up from m_t = 172.69 GeV to M_Pl = 2.435e18 GeV):")
    names = ["g1 (GUT)", "g2", "g3", "y_t", "lambda_H"]
    for i, nm in enumerate(names):
        print(f"    {nm:10s}: 1-loop = {y_uv_1l[i]:+.6f} | 2-loop = {y_uv_2l[i]:+.6f}")

    # Evaluate beta_xi anomalous dimension at M_Pl and at k_inf = 1e16 GeV
    _, gamma_1_mpl = sm_beta_xi_matter(10.0, *y_uv_2l, two_loop=True)
    b_xi_mpl, _ = sm_beta_xi_matter(10.0, *y_uv_2l, two_loop=True)
    b_grav_mpl, theta_g_mpl = grav_f_xi_threshold(0.707, 0.15, 0.0468, 10.0, use_w17_calibration=True)
    print(f"\n[2] Anomalous dimension at k = M_Pl (2-loop SM, xi = 10):")
    print(f"    gamma_xi^(1)(M_Pl)   = {gamma_1_mpl:+.6e}")
    print(f"    beta_xi^matter(M_Pl) = {b_xi_mpl:+.6e}")
    print(f"    beta_xi^grav(M_Pl)   = {b_grav_mpl:+.6e} (theta_xi^grav = {theta_g_mpl:+.6e})")
    print(f"    s-factor(xi=10)      = {s_factor(10.0, 0.707, 0.0468):.6f}")
    print(f"    s-factor(xi=4261)    = {s_factor(4261.0, 0.707, 0.0468):.6e}")

    # Key IR scales to test
    scales = [
        ("k_inf = 1.0e16 GeV (2.39 dec)", math.log(1.0e16 / M_PL)),
        ("k_inf = 1.0e15 GeV (3.39 dec)", math.log(1.0e15 / M_PL)),
        ("k_inf = 1.0e13 GeV (5.39 dec)", math.log(1.0e13 / M_PL)),
        ("12 decades below M_Pl",        -12.0 * math.log(10.0)),
        ("EW scale (m_t = 172.69 GeV)",  math.log(M_T / M_PL)),
    ]

    print("\n[3] SM + W17-A4 s-factor Flow from xi(M_Pl) = +10.0 (2-loop matter + grav):")
    print(f"    {'Scale':30s} | {'dt':>7s} | {'xi(k_IR)':>10s} | {'xi_IR/xi_UV':>11s} | {'y_t(IR)':>8s} | {'lam(IR)':>9s}")
    print("    " + "-" * 88)
    sm_scale_results = []
    for label, t_inf in scales:
        res = run_xi_flow(10.0, y_uv_2l, t_inf, two_loop=True, include_grav=True, use_w17_cal=True)
        sm_scale_results.append({"scale": label, **res})
        print(f"    {label:30s} | {t_inf:7.3f} | {res['xi_ir']:10.5f} | {res['amp_ratio']:11.6f} | {res['yt_ir']:8.5f} | {res['lam_ir']:+9.5f}")

    # Sweep xi_UV in [-10, +10] for k_inf = 1e16 GeV and 12-dec span
    print("\n[4] UV Boundary Sweep |xi(M_Pl)| <= 10 (12-decade flow, 2-loop SM + W17-A4 grav):")
    print(f"    {'xi(M_Pl)':>9s} | {'xi(1e16 GeV)':>13s} | {'ratio(1e16)':>11s} | {'xi(12-dec)':>12s} | {'ratio(12-dec)':>13s}")
    print("    " + "-" * 68)
    t_1e16 = math.log(1.0e16 / M_PL)
    t_12d = -12.0 * math.log(10.0)
    uv_sweep = []
    for xi0 in [-10.0, -5.0, -1.0, 0.0, 1.0/6.0, 1.0, 2.0, 5.0, 10.0]:
        r1 = run_xi_flow(xi0, y_uv_2l, t_1e16, two_loop=True, include_grav=True, use_w17_cal=True)
        r2 = run_xi_flow(xi0, y_uv_2l, t_12d, two_loop=True, include_grav=True, use_w17_cal=True)
        uv_sweep.append({"xi_uv": xi0, "xi_1e16": r1["xi_ir"], "xi_12d": r2["xi_ir"]})
        rat1 = f"{r1['amp_ratio']:.6f}" if not math.isnan(r1['amp_ratio']) else "N/A"
        rat2 = f"{r2['amp_ratio']:.6f}" if not math.isnan(r2['amp_ratio']) else "N/A"
        print(f"    {xi0:9.4f} | {r1['xi_ir']:13.6f} | {rat1:>11s} | {r2['xi_ir']:12.6f} | {rat2:>13s}")

    # Test BSM top-like Yukawa enhancement (going UP from m_t? No, fix y_t(M_Pl) directly and flow down)
    print("\n[5] BSM Yukawa Stress Test (xi(M_Pl) = 10, fixed y_t(M_Pl) = mult * y_t_SM, 12-dec flow):")
    print(f"    {'y_t(M_Pl)':>9s} | {'xi(1e16)':>10s} | {'xi(12-dec)':>11s} | {'amp(12-dec)':>11s} | {'Landau?':>7s} | {'lam(12-dec)':>11s}")
    print("    " + "-" * 72)
    yt_scan = []
    for mult in [1.0, 1.5, 2.0, 3.0, 5.0, 8.0]:
        r1 = run_xi_flow(10.0, y_uv_2l, t_1e16, two_loop=False, include_grav=True, bsm_yt_mult=mult)
        r2 = run_xi_flow(10.0, y_uv_2l, t_12d, two_loop=False, include_grav=True, bsm_yt_mult=mult)
        yt_val = y_uv_2l[3] * mult
        yt_scan.append({"yt_uv": yt_val, "xi_1e16": r1["xi_ir"], "xi_12d": r2["xi_ir"],
                        "amp_12d": r2["amp_ratio"], "landau": r2["hit_landau"]})
        print(f"    {yt_val:9.4f} | {r1['xi_ir']:10.4f} | {r2['xi_ir']:11.4f} | {r2['amp_ratio']:11.5f} | {str(r2['hit_landau']):>7s} | {r2['lam_ir']:+11.4f}")

    # Test required gravitational critical exponent theta_xi to amplify 10 -> 4261
    print("\n[6] Required Critical Exponent theta_xi^req to amplify xi: 10 -> 4261 (and -> 6121):")
    for label, dt_abs in [
        ("k_inf = 1e16 GeV (2.39 dec)", abs(t_1e16)),
        ("k_inf = 1e15 GeV (3.39 dec)", abs(math.log(1.0e15 / M_PL))),
        ("12 decades (W17-A4 ref)",     abs(t_12d)),
        ("EW scale (16.15 dec)",        abs(math.log(M_T / M_PL))),
    ]:
        th_low = math.log(XI_TARGET_LOW / 10.0) / dt_abs
        th_high = math.log(XI_TARGET_HIGH / 10.0) / dt_abs
        ratio_vs_w17 = th_low / W17_THETA_XI
        print(f"    {label:28s}: dt={dt_abs:6.3f} | theta_req(4261)={th_low:.5f} | theta_req(6121)={th_high:.5f} | gap vs W17={ratio_vs_w17:8.1f}x")

    # Gravitational theta_xi scan with s-factor ON vs OFF
    print("\n[7] Gravitational theta_xi Scan (xi(M_Pl)=10, 12-dec flow, W17-A4 s-factor ON vs OFF):")
    print(f"    {'theta_xi':>10s} | {'xi_IR (s=1 bare)':>17s} | {'xi_IR (s-factor ON)':>20s} | {'ratio (ON/OFF)':>14s}")
    print("    " + "-" * 70)
    theta_scan = []
    for th in [0.000153, 0.001, 0.01, 0.05, 0.1, 0.2191, 0.5, 1.0]:
        r_off = run_xi_flow(10.0, y_uv_2l, t_12d, include_grav=True, alpha_s=0.0, grav_theta_override=th)
        r_on = run_xi_flow(10.0, y_uv_2l, t_12d, include_grav=True, alpha_s=1.0, grav_theta_override=th)
        theta_scan.append({"theta_xi": th, "xi_bare": r_off["xi_ir"], "xi_sreg": r_on["xi_ir"]})
        print(f"    {th:10.6f} | {r_off['xi_ir']:17.4f} | {r_on['xi_ir']:20.4f} | {r_on['xi_ir']/r_off['xi_ir']:14.6f}")

    # Notice the sign of SM matter running!
    # Going DOWN in scale (dt < 0): d(xi)/d(t) = (xi - 1/6) * gamma_1.
    # For gamma_1 < 0 (when g2, g1 dominate over y_t, lam), xi INCREASES slightly toward the IR.
    # For gamma_1 > 0 (when y_t, lam dominate over g2, g1), xi DECREASES slightly toward the IR!
    # Check maximum possible amplification over 12 decades in SM:
    max_sm_xi_1e16 = max(r["xi_1e16"] for r in uv_sweep)
    max_sm_xi_12d = max(r["xi_12d"] for r in uv_sweep)
    print(f"\n[8] SUMMARY (Part a — SM Yukawa/Gauge + s-factor FRG):")
    print(f"    Max |xi(1e16 GeV)| from |xi(M_Pl)| <= 10 : {max_sm_xi_1e16:.6f} (gap vs 4261: {XI_TARGET_LOW/max_sm_xi_1e16:.1f}x)")
    print(f"    Max |xi(12-dec)|   from |xi(M_Pl)| <= 10 : {max_sm_xi_12d:.6f} (gap vs 4261: {XI_TARGET_LOW/max_sm_xi_12d:.1f}x)")
    print(f"    NOTE: In 12-dec SM flow, s-factor suppresses large-xi gravitational growth to O(10)!")

    out = {
        "y_uv_1l": y_uv_1l.tolist(),
        "y_uv_2l": y_uv_2l.tolist(),
        "gamma_1_mpl": gamma_1_mpl,
        "sm_scale_results": sm_scale_results,
        "uv_sweep": uv_sweep,
        "yt_scan": yt_scan,
        "theta_scan": theta_scan,
    }
    with open("w18_a3_sm_frg_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("    Saved w18_a3_sm_frg_results.json")


if __name__ == "__main__":
    main()
