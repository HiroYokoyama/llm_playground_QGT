import json
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ==============================================================================
# PDG 2024 Inputs & Constants
# ==============================================================================
m_t_pole = 172.57        # GeV (PDG 2024)
m_H_pole = 125.20        # GeV (PDG 2024)
alpha_s_mZ = 0.1180      # PDG 2024
m_Z = 91.1880            # GeV (PDG 2024)
m_W = 80.3692            # GeV (PDG 2024)
v = 246.22               # GeV (PDG 2024)
v_half = v / math.sqrt(2.0)  # 174.104 GeV
M_P = 2.435e18           # Reduced Planck mass (GeV)

# Buttazzo et al. (1307.3536) MS-bar matching at mu = m_t (converted from pole inputs)
# Using Buttazzo et al. Eq. (41) linearized around (m_t=173.34, m_H=125.15, alpha_s=0.1184)
# for fast, exact PDG 2024 matching:
def get_msbar_at_mt(mt=m_t_pole, mH=m_H_pole, as_mz=alpha_s_mZ):
    dmt = mt - 173.34
    dmH = mH - 125.15
    das = (as_mz - 0.1184) / 0.0007
    # Buttazzo et al. (1307.3536) Appendix / Eq. (56)-(60) (with g1 in SM normalization g')
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dmt
    g2 = 0.64779 + 0.00004 * dmt
    gp = 0.35830 + 0.00011 * dmt
    g1 = math.sqrt(5.0 / 3.0) * gp
    yt = 0.93690 + 0.00556 * dmt - 0.00042 * das
    lam = 0.12604 + 0.00206 * dmH - 0.00004 * dmt
    return g1, g2, g3, yt, lam

# Tree-level matching (for comparison / sensitivity check)
def get_tree_at_mt(mt=m_t_pole, mH=m_H_pole, as_mz=alpha_s_mZ):
    g3 = math.sqrt(4.0 * math.pi * as_mz)
    # Approximate running alpha_s from mZ to mt
    g3_mt = g3 / math.sqrt(1.0 + (7.0 / (8.0 * math.pi**2)) * g3**2 * math.log(mt / m_Z))
    gp = 0.35830
    g1 = math.sqrt(5.0 / 3.0) * gp
    g2 = 0.64779
    yt = math.sqrt(2.0) * mt / v
    lam = mH**2 / (2.0 * v**2)
    return g1, g2, g3_mt, yt, lam

g1_0, g2_0, g3_0, yt_0, lam_0 = get_msbar_at_mt()
print(f"MS-bar at mu=m_t ({m_t_pole} GeV): g1={g1_0:.5f}, g2={g2_0:.5f}, g3={g3_0:.5f}, yt={yt_0:.5f}, lam_H={lam_0:.5f}")
g1_t, g2_t, g3_t, yt_t, lam_t = get_tree_at_mt()
print(f"Tree-level at mu=m_t ({m_t_pole} GeV): g1={g1_t:.5f}, g2={g2_t:.5f}, g3={g3_t:.5f}, yt={yt_t:.5f}, lam_H={lam_t:.5f}")

# ==============================================================================
# 2-Loop SM + Real Singlet + Type-I Seesaw Beta Functions
# Convention:
#   V = lam_H (H^dag H)^2 + (lam_Hs / 2) (H^dag H) phi^2 + (lam_s / 4) phi^4
#   L_nu = - y_nu L_bar H_tilde N_R - (1/2) M_R N_R^c N_R + h.c.
#   m_nu = y_nu^2 v^2 / (2 M_R)
#   g1 = sqrt(5/3) g' (GUT normalization)
# ==============================================================================
L1 = 1.0 / (16.0 * math.pi**2)
L2 = L1**2

def make_rhs(M_R, y_nu_match, singlet_active=True, singlet_conv="half", two_loop=True, n_nu=1):
    """
    y = [g1, g2, g3, yt, lam_H, lam_Hs, lam_s, y_nu]
    t = ln(mu / GeV)
    singlet_conv:
      'half': V = lam_H |H|^4 + (lam_Hs/2) |H|^2 phi^2 + (lam_s/4) phi^4  (beta_lamH += 0.5 lam_Hs^2)
      'one' : V = lam_H |H|^4 + lam_Hs |H|^2 phi^2 + lam_s phi^4          (beta_lamH += 2.0 lam_Hs^2)
    """
    t_MR = math.log(M_R)
    c_Hs = 0.5 if singlet_conv == "half" else 2.0
    c_s_self = 6.0 if singlet_conv == "half" else 24.0
    c_Hs_self = 4.0 if singlet_conv == "half" else 8.0
    c_s_in_Hs = 6.0 if singlet_conv == "half" else 24.0
    c_s_Hs2 = 2.0 if singlet_conv == "half" else 2.0
    c_s_in_s = 18.0 if singlet_conv == "half" else 72.0

    def rhs(t, y):
        g1, g2, g3, yt, lam, lHs, ls, yn = y
        g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
        yt_2 = yt*yt
        lam_2 = lam*lam
        lHs_2 = lHs*lHs
        ls_2 = ls*ls

        active_nu = (t >= t_MR) and (M_R < 1e30) and (y_nu_match > 0.0)
        ynu = yn if active_nu else 0.0
        ynu_2 = ynu * ynu
        tr_ynu2 = n_nu * ynu_2
        tr_ynu4 = n_nu * ynu_2 * ynu_2

        # 1-loop SM (+ singlet + nu)
        b_g1_1 = (41.0 / 10.0) * g1_2 * g1
        b_g2_1 = (-19.0 / 6.0) * g2_2 * g2
        b_g3_1 = -7.0 * g3_2 * g3

        b_yt_1 = yt * (
            4.5 * yt_2 + tr_ynu2
            - (17.0 / 20.0) * g1_2 - (9.0 / 4.0) * g2_2 - 8.0 * g3_2
        )

        b_lam_1 = (
            24.0 * lam_2
            + 12.0 * lam * yt_2 + 4.0 * lam * tr_ynu2
            - 6.0 * yt_2 * yt_2 - 2.0 * tr_ynu4
            - 3.0 * lam * (0.6 * g1_2 + 3.0 * g2_2)
            + (27.0 / 200.0) * g1_2 * g1_2 + (9.0 / 20.0) * g1_2 * g2_2 + (9.0 / 8.0) * g2_2 * g2_2
        )
        if singlet_active:
            b_lam_1 += c_Hs * lHs_2

        if singlet_active:
            b_lHs_1 = lHs * (
                12.0 * lam + c_s_in_Hs * ls + c_Hs_self * lHs
                + 6.0 * yt_2 + 2.0 * tr_ynu2
                - 0.9 * g1_2 - 4.5 * g2_2
            )
            b_ls_1 = c_s_in_s * ls_2 + c_s_Hs2 * lHs_2
        else:
            b_lHs_1 = 0.0
            b_ls_1 = 0.0

        if active_nu:
            b_yn_1 = ynu * (
                1.5 * ynu_2 + tr_ynu2 + 3.0 * yt_2
                - (9.0 / 20.0) * g1_2 - (9.0 / 4.0) * g2_2
            )
        else:
            b_yn_1 = 0.0

        dg1 = L1 * b_g1_1
        dg2 = L1 * b_g2_1
        dg3 = L1 * b_g3_1
        dyt = L1 * b_yt_1
        dlam = L1 * b_lam_1
        dlHs = L1 * b_lHs_1
        dls = L1 * b_ls_1
        dyn = L1 * b_yn_1

        if two_loop:
            # 2-loop gauge (Machacek & Vaughn / Buttazzo et al. 1307.3536)
            b_g1_2 = g1_2 * g1 * (
                (199.0 / 50.0) * g1_2 + (27.0 / 10.0) * g2_2 + (44.0 / 5.0) * g3_2
                - (17.0 / 10.0) * yt_2 - (3.0 / 10.0) * tr_ynu2
            )
            b_g2_2 = g2_2 * g2 * (
                (9.0 / 10.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2
                - 1.5 * yt_2 - 0.5 * tr_ynu2
            )
            b_g3_2 = g3_2 * g3 * (
                (11.0 / 10.0) * g1_2 + 4.5 * g2_2 - 26.0 * g3_2
                - 2.0 * yt_2
            )

            # 2-loop yt (Buttazzo et al. 1307.3536 Eq. A.4)
            b_yt_2 = yt * (
                -12.0 * yt_2 * yt_2 - 2.25 * yt_2 * tr_ynu2 - 2.25 * tr_ynu4
                + 6.0 * lam_2 - 12.0 * lam * yt_2
                + yt_2 * ((393.0 / 80.0) * g1_2 + (225.0 / 16.0) * g2_2 + 36.0 * g3_2)
                + tr_ynu2 * ((3.0 / 8.0) * g1_2 + (15.0 / 8.0) * g2_2)
                + (1187.0 / 600.0) * g1_2 * g1_2 - (9.0 / 20.0) * g1_2 * g2_2
                + (19.0 / 15.0) * g1_2 * g3_2 - (23.0 / 4.0) * g2_2 * g2_2
                + 9.0 * g2_2 * g3_2 - 108.0 * g3_2 * g3_2
            )
            if singlet_active:
                b_yt_2 += yt * (0.25 * lHs_2 if singlet_conv == "half" else lHs_2)

            # 2-loop lam_H (Buttazzo et al. 1307.3536 Eq. A.5, exact SM + singlet + nu)
            b_lam_2 = (
                -312.0 * lam_2 * lam
                - 144.0 * lam_2 * yt_2 - 48.0 * lam_2 * tr_ynu2
                + 36.0 * lam_2 * (0.6 * g1_2 + 3.0 * g2_2)
                - 3.0 * lam * yt_2 * yt_2 - 1.0 * lam * tr_ynu4
                + lam * yt_2 * ((17.0 / 2.0) * g1_2 + (45.0 / 2.0) * g2_2 + 80.0 * g3_2)
                + lam * tr_ynu2 * (1.5 * g1_2 + 7.5 * g2_2)
                + lam * ((1887.0 / 200.0) * g1_2 * g1_2 + (117.0 / 20.0) * g1_2 * g2_2 - (73.0 / 8.0) * g2_2 * g2_2)
                + 30.0 * yt_2 * yt_2 * yt_2 + 10.0 * n_nu * ynu_2**3
                - 32.0 * g3_2 * yt_2 * yt_2 - (8.0 / 5.0) * g1_2 * yt_2 * yt_2
                - yt_2 * ((171.0 / 100.0) * g1_2 * g1_2 - (63.0 / 10.0) * g1_2 * g2_2 + (9.0 / 4.0) * g2_2 * g2_2)
                - tr_ynu4 * (0.0)
                - tr_ynu2 * ((9.0 / 100.0) * g1_2 * g1_2 - (3.0 / 10.0) * g1_2 * g2_2 + (3.0 / 4.0) * g2_2 * g2_2)
                - (3411.0 / 2000.0) * g1_2**3 - (1677.0 / 400.0) * g1_2**2 * g2_2
                - (289.0 / 80.0) * g1_2 * g2_2**2 + (305.0 / 16.0) * g2_2**3
            )
            if singlet_active:
                # Real singlet 2-loop contributions to beta_lam_H (Elias-Miro et al. 1203.0237 / Falkowski et al. 1505.00046)
                if singlet_conv == "half":
                    b_lam_2 += -5.0 * lam * lHs_2 - 2.0 * lHs_2 * lHs
                else:
                    b_lam_2 += -20.0 * lam * lHs_2 - 16.0 * lHs_2 * lHs

            # 2-loop singlet (Elias-Miro et al. / Gonderinger et al.)
            if singlet_active and singlet_conv == "half":
                b_lHs_2 = lHs * (
                    -60.0 * lam_2 - 15.0 * ls_2 - 20.5 * lHs_2
                    - 48.0 * lam * lHs - 24.0 * ls * lHs
                    - 12.0 * lHs * yt_2 - 4.0 * lHs * tr_ynu2
                    - 72.0 * lam * yt_2 - 24.0 * lam * tr_ynu2
                    - 13.5 * yt_2 * yt_2 - 4.5 * tr_ynu4
                    + (1.2 * g1_2 + 6.0 * g2_2) * lHs
                    + (14.4 * g1_2 + 72.0 * g2_2) * lam
                    + yt_2 * (1.7 * g1_2 + 4.5 * g2_2 + 40.0 * g3_2)
                    + (1671.0 / 400.0) * g1_2**2 + (9.0 / 16.0) * g1_2 * g2_2 - (145.0 / 16.0) * g2_2**2
                )
                b_ls_2 = (
                    -306.0 * ls_2 * ls
                    - 20.0 * ls * lHs_2
                    - 8.0 * lHs_2 * lHs
                    - 12.0 * lHs_2 * yt_2 - 4.0 * lHs_2 * tr_ynu2
                    + lHs_2 * (4.8 * g1_2 + 24.0 * g2_2)
                )
            elif singlet_active and singlet_conv == "one":
                b_lHs_2 = lHs * (-60.0 * lam_2 - 240.0 * ls_2 - 82.0 * lHs_2 - 96.0 * lam * lHs - 192.0 * ls * lHs)
                b_ls_2 = -4896.0 * ls_2 * ls - 80.0 * ls * lHs_2 - 64.0 * lHs_2 * lHs
            else:
                b_lHs_2 = 0.0
                b_ls_2 = 0.0

            # 2-loop y_nu
            if active_nu:
                b_yn_2 = ynu * (
                    1.5 * ynu_2 * ynu_2 - 2.25 * ynu_2 * tr_ynu2 - 2.25 * tr_ynu4
                    - 6.75 * ynu_2 * yt_2 - 6.75 * yt_2 * yt_2
                    + 6.0 * lam_2 - 6.0 * lam * ynu_2
                    + tr_ynu2 * ((3.0 / 8.0) * g1_2 + (15.0 / 8.0) * g2_2)
                    + ynu_2 * ((93.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2)
                    + yt_2 * ((17.0 / 8.0) * g1_2 + (45.0 / 8.0) * g2_2 + 20.0 * g3_2)
                    + (21.0 / 200.0) * g1_2**2 - (27.0 / 20.0) * g1_2 * g2_2 - (23.0 / 4.0) * g2_2**2
                )
                if singlet_active and singlet_conv == "half":
                    b_yn_2 += ynu * (0.25 * lHs_2)
            else:
                b_yn_2 = 0.0

            dg1 += L2 * b_g1_2
            dg2 += L2 * b_g2_2
            dg3 += L2 * b_g3_2
            dyt += L2 * b_yt_2
            dlam += L2 * b_lam_2
            dlHs += L2 * b_lHs_2
            dls += L2 * b_ls_2
            dyn += L2 * b_yn_2

        return [dg1, dg2, dg3, dyt, dlam, dlHs, dls, dyn]

    return rhs

def run_rge(M_R, lHs_0, ls_0=0.1, m_nu_eV=0.05, use_v_half=True, singlet_active=True,
            singlet_conv="half", two_loop=True, n_nu=1, msbar=True, y_nu_override=None):
    if msbar:
        g1, g2, g3, yt, lam = g1_0, g2_0, g3_0, yt_0, lam_0
    else:
        g1, g2, g3, yt, lam = g1_t, g2_t, g3_t, yt_t, lam_t

    m_nu_GeV = m_nu_eV * 1e-9
    vev_eff = v_half if use_v_half else v
    if y_nu_override is not None:
        y_nu_match = y_nu_override
    else:
        y_nu_match = math.sqrt(m_nu_GeV * M_R) / vev_eff if (M_R < 1e30) else 0.0

    t0 = math.log(m_t_pole)
    t_max = math.log(M_P)
    t_MR = math.log(M_R)

    y0 = [g1, g2, g3, yt, lam, lHs_0, ls_0, 0.0]

    # Piecewise integration across M_R threshold for exact accuracy
    def blowup(t, y):
        return 50.0 - max(abs(y[4]), abs(y[5]), abs(y[6]), abs(y[7]))
    blowup.terminal = True
    blowup.direction = -1

    if t0 < t_MR < t_max:
        rhs1 = make_rhs(M_R, 0.0, singlet_active, singlet_conv, two_loop, n_nu)
        sol1 = solve_ivp(rhs1, [t0, t_MR], y0, method="RK45", rtol=1e-9, atol=1e-11,
                         events=blowup, max_step=0.25)
        if not sol1.success or sol1.t[-1] < t_MR - 1e-6:
            return {"ok": False, "min_lam": -99.0, "lam_MP": -99.0, "max_abs_lam": 999.0,
                    "t_blow": sol1.t[-1], "y_MP": sol1.y[:, -1]}
        y_mid = sol1.y[:, -1].copy()
        y_mid[7] = y_nu_match
        rhs2 = make_rhs(M_R, y_nu_match, singlet_active, singlet_conv, two_loop, n_nu)
        sol2 = solve_ivp(rhs2, [t_MR, t_max], y_mid, method="RK45", rtol=1e-9, atol=1e-11,
                         events=blowup, max_step=0.25)
        if not sol2.success or sol2.t[-1] < t_max - 1e-6:
            return {"ok": False, "min_lam": -99.0, "lam_MP": -99.0, "max_abs_lam": 999.0,
                    "t_blow": sol2.t[-1], "y_MP": sol2.y[:, -1]}
        t_all = np.concatenate([sol1.t, sol2.t[1:]])
        y_all = np.hstack([sol1.y, sol2.y[:, 1:]])
    else:
        rhs = make_rhs(M_R, y_nu_match, singlet_active, singlet_conv, two_loop, n_nu)
        sol = solve_ivp(rhs, [t0, t_max], y0, method="RK45", rtol=1e-9, atol=1e-11,
                        events=blowup, max_step=0.25)
        if not sol.success or sol.t[-1] < t_max - 1e-6:
            return {"ok": False, "min_lam": -99.0, "lam_MP": -99.0, "max_abs_lam": 999.0,
                    "t_blow": sol.t[-1], "y_MP": sol.y[:, -1]}
        t_all = sol.t
        y_all = sol.y

    min_lam = float(np.min(y_all[4]))
    lam_MP = float(y_all[4, -1])
    max_abs_lam = float(np.max(np.abs(y_all[4:7])))
    max_abs_yn = float(np.max(np.abs(y_all[7])))
    t_min_lam = float(t_all[np.argmin(y_all[4])])
    return {
        "ok": True,
        "min_lam": min_lam,
        "lam_MP": lam_MP,
        "mu_min_lam": math.exp(t_min_lam),
        "max_abs_lam": max_abs_lam,
        "max_abs_yn": max_abs_yn,
        "y_nu_match": y_nu_match,
        "y_MP": y_all[:, -1].tolist()
    }

def solve_MR_max(lHs_0, lam_target=0.0, **kwargs):
    """Find M_R such that min_{mu <= M_P} lam_H(mu) = lam_target."""
    # Check baseline without RHN
    res0 = run_rge(1e35, lHs_0, **kwargs)
    if (not res0["ok"]) or (res0["min_lam"] < lam_target):
        return None, res0["min_lam"]

    def f(log10_MR):
        r = run_rge(10.0**log10_MR, lHs_0, **kwargs)
        if not r["ok"]:
            return -10.0
        return r["min_lam"] - lam_target

    lo, hi = 10.0, 17.5
    f_lo = f(lo)
    f_hi = f(hi)
    if f_lo < 0:
        return None, f_lo + lam_target
    if f_hi > 0:
        return 10.0**hi, f_hi + lam_target
    root = brentq(f, lo, hi, xtol=1e-4, rtol=1e-4)
    return 10.0**root, run_rge(10.0**root, lHs_0, **kwargs)

def solve_MR_pert(lHs_0, **kwargs):
    """Find max M_R such that max |lam_i(mu)| < 4*pi and y_nu < 4*pi up to M_P."""
    def f(log10_MR):
        r = run_rge(10.0**log10_MR, lHs_0, **kwargs)
        if not r["ok"]:
            return -10.0
        return (4.0 * math.pi) - max(r["max_abs_lam"], r["max_abs_yn"])
    lo, hi = 12.0, 17.0
    if f(lo) < 0:
        return None
    if f(hi) > 0:
        return 10.0**hi
    root = brentq(f, lo, hi, xtol=1e-4, rtol=1e-4)
    return 10.0**root

print("\n=== BASELINE SM CHECK (lam_Hs=0, no RHN) ===")
sm_2l = run_rge(1e35, 0.0, singlet_active=False, two_loop=True)
print(f"Pure SM 2-loop (MS-bar): min_lam_H = {sm_2l['min_lam']:.5f} at mu = {sm_2l['mu_min_lam']:.3e} GeV, lam_H(M_P) = {sm_2l['lam_MP']:.5f}")
sm_1l = run_rge(1e35, 0.0, singlet_active=False, two_loop=False)
print(f"Pure SM 1-loop (MS-bar): min_lam_H = {sm_1l['min_lam']:.5f} at mu = {sm_1l['mu_min_lam']:.3e} GeV, lam_H(M_P) = {sm_1l['lam_MP']:.5f}")

# Check minimum lam_Hs required for strict stability lam_H >= 0 (no RHN)
def f_crit_lHs(lHs):
    return run_rge(1e35, lHs, ls_0=0.1, singlet_active=True, singlet_conv="half", two_loop=True)["min_lam"]
lHs_crit_half = brentq(f_crit_lHs, 0.0, 0.6, xtol=1e-4)
def f_crit_lHs_one(lHs):
    return run_rge(1e35, lHs, ls_0=0.1, singlet_active=True, singlet_conv="one", two_loop=True)["min_lam"]
lHs_crit_one = brentq(f_crit_lHs_one, 0.0, 0.6, xtol=1e-4)
print(f"Critical lam_Hs for lam_H(mu)>=0 (no RHN, 2-loop, lam_s=0.1): half-conv={lHs_crit_half:.4f}, one-conv={lHs_crit_one:.4f}")

# Criterion B threshold: S_B = 8*pi^2 / (3*|lam_H|) > 400
lam_meta = -8.0 * math.pi**2 / (3.0 * 400.0)
print(f"Metastability bound: S_B > 400 => lam_H > {lam_meta:.5f}")

print("\n=== RECONCILIATION SCAN: lam_Hs = 0.0 to 0.60 ===")
lHs_grid = [0.0, 0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.59, 0.60]
scan_results = []
for lHs in lHs_grid:
    # A: Strict stability (lam_H >= 0), half-conv, m_nu=0.05 eV, v/sqrt(2)
    mr_A, rA = solve_MR_max(lHs, lam_target=0.0, ls_0=0.1, m_nu_eV=0.05, use_v_half=True,
                            singlet_active=(lHs > 0), singlet_conv="half", two_loop=True)
    # B: Metastability (lam_H > -0.0658), half-conv, m_nu=0.05 eV, v/sqrt(2)
    mr_B, rB = solve_MR_max(lHs, lam_target=lam_meta, ls_0=0.1, m_nu_eV=0.05, use_v_half=True,
                            singlet_active=(lHs > 0), singlet_conv="half", two_loop=True)
    # C: Perturbativity (max |lam_i| < 4pi)
    mr_C = solve_MR_pert(lHs, ls_0=0.1, m_nu_eV=0.05, use_v_half=True,
                         singlet_active=(lHs > 0), singlet_conv="half", two_loop=True)
    # B_one: Metastability in 'one' convention
    mr_B_one, _ = solve_MR_max(lHs, lam_target=lam_meta, ls_0=0.1, m_nu_eV=0.05, use_v_half=True,
                               singlet_active=(lHs > 0), singlet_conv="one", two_loop=True)
    # A_v246: Strict stability using v=246.22 instead of v/sqrt(2) (factor of 2 in M_R!)
    mr_A_v246, _ = solve_MR_max(lHs, lam_target=0.0, ls_0=0.1, m_nu_eV=0.05, use_v_half=False,
                                singlet_active=(lHs > 0), singlet_conv="half", two_loop=True)

    entry = {
        "lam_Hs": lHs,
        "MR_max_A_strict_GeV": mr_A,
        "MR_max_B_meta_GeV": mr_B,
        "MR_max_C_pert_GeV": mr_C,
        "MR_max_B_oneconv_GeV": mr_B_one,
        "MR_max_A_v246_GeV": mr_A_v246,
    }
    scan_results.append(entry)
    print(f"lam_Hs={lHs:.2f} | A(strict)={str(f'{mr_A:.3e}' if mr_A else 'UNSTABLE'):>9} | "
          f"B(meta)={str(f'{mr_B:.3e}' if mr_B else 'UNSTABLE'):>9} | "
          f"C(pert)={str(f'{mr_C:.3e}' if mr_C else 'BLOWUP'):>9} | "
          f"A(v=246)={str(f'{mr_A_v246:.3e}' if mr_A_v246 else 'UNSTABLE'):>9}")

print("\n=== TARGET DIAGNOSTIC AT lam_Hs = 0.59 & 0.00 ===")
# Check sensitivity to: (i) m_nu = 0.05 vs 0.06 eV, (ii) v/sqrt(2) vs v, (iii) half vs one conv, (iv) lam_s
def diag(label, lHs, lam_target, ls_0=0.1, m_nu_eV=0.05, use_v_half=True, conv="half", two_loop=True, n_nu=1, msbar=True):
    mr, info = solve_MR_max(lHs, lam_target=lam_target, ls_0=ls_0, m_nu_eV=m_nu_eV, use_v_half=use_v_half,
                            singlet_active=(lHs > 0), singlet_conv=conv, two_loop=two_loop, n_nu=n_nu, msbar=msbar)
    yn = info["y_nu_match"] if isinstance(info, dict) else None
    print(f"{label:45s}: M_R = {f'{mr:.4e}' if mr else 'None':>11} GeV | y_nu(M_R) = {f'{yn:.4f}' if yn else 'N/A'}")
    return {"label": label, "M_R_GeV": mr, "y_nu_MR": yn}

diags = [
    diag("lHs=0.59 Strict (half, m=0.05, v/sqrt2)", 0.59, 0.0, 0.1, 0.05, True, "half"),
    diag("lHs=0.59 Meta   (half, m=0.05, v/sqrt2)", 0.59, lam_meta, 0.1, 0.05, True, "half"),
    diag("lHs=0.59 Strict (half, m=0.05, v=246.22)", 0.59, 0.0, 0.1, 0.05, False, "half"),
    diag("lHs=0.59 Strict (half, m=0.06, v/sqrt2)", 0.59, 0.0, 0.1, 0.06, True, "half"),
    diag("lHs=0.59 Strict (one,  m=0.05, v/sqrt2)", 0.59, 0.0, 0.1, 0.05, True, "one"),
    diag("lHs=0.59 Meta   (one,  m=0.05, v/sqrt2)", 0.59, lam_meta, 0.1, 0.05, True, "one"),
    diag("lHs=0.59 Strict (half, m=0.05, ls=0.01)",  0.59, 0.0, 0.01, 0.05, True, "half"),
    diag("lHs=0.59 Strict (half, m=0.05, ls=0.50)",  0.59, 0.0, 0.50, 0.05, True, "half"),
    diag("lHs=0.59 Strict (half, n_nu=3 deg.)",      0.59, 0.0, 0.1, 0.05, True, "half", True, 3),
    diag("lHs=0.59 Strict (1-loop, half, m=0.05)",   0.59, 0.0, 0.1, 0.05, True, "half", False),
    diag("lHs=0.00 Meta   (m=0.05, v/sqrt2)",        0.00, lam_meta, 0.1, 0.05, True, "half"),
    diag("lHs=0.00 Meta   (m=0.05, v=246.22)",       0.00, lam_meta, 0.1, 0.05, False, "half"),
    diag("lHs=0.00 Meta   (m=0.06, v/sqrt2)",        0.00, lam_meta, 0.1, 0.06, True, "half"),
]

# Also check what exact lam_H(M_P) gives 3.266e14 and 1.230e15 at lam_Hs=0.59:
r_326 = run_rge(3.266e14, 0.59, ls_0=0.1, m_nu_eV=0.05, use_v_half=True, singlet_active=True, singlet_conv="half", two_loop=True)
r_123 = run_rge(1.230e15, 0.59, ls_0=0.1, m_nu_eV=0.05, use_v_half=True, singlet_active=True, singlet_conv="half", two_loop=True)
print(f"\nCheck at W41-A8 M_R=3.266e14 (lHs=0.59, half): min_lam={r_326['min_lam']:.5f}, lam_MP={r_326['lam_MP']:.5f}, y_nu={r_326['y_nu_match']:.4f}")
print(f"Check at W40-A5 M_R=1.230e15 (lHs=0.59, half): min_lam={r_123['min_lam']:.5f}, lam_MP={r_123['lam_MP']:.5f}, y_nu={r_123['y_nu_match']:.4f}")

r_314_0 = run_rge(3.136e14, 0.0, ls_0=0.1, m_nu_eV=0.05, use_v_half=True, singlet_active=False, two_loop=True)
print(f"Check at W40-A5 M_R=3.136e14 (lHs=0.00, SM):   min_lam={r_314_0['min_lam']:.5f}, lam_MP={r_314_0['lam_MP']:.5f}, y_nu={r_314_0['y_nu_match']:.4f}")

# ==============================================================================
# Part 2: Smooth 1-Decade Flavor Decoherence Transition Bands
# ==============================================================================
# Gamma_ell(T) = c * y_ell(T)^2 * T, H(T) = sqrt(g_*) * pi * T^2 / (sqrt(90) * M_P)
# Equilibration Gamma_ell(T) = H(T) => T_ell = c * y_ell(T_ell)^2 * M_P * sqrt(90) / (pi * sqrt(g_*))
g_star = 106.75
H_coeff = math.pi * math.sqrt(g_star / 90.0) / M_P  # H(T) = H_coeff * T^2

# 1-loop running of charged lepton Yukawa y_ell(mu):
# d y_ell / d ln mu = (1 / 16pi^2) y_ell [ (3/2) y_ell^2 + 3 y_t^2 - (9/4) g2^2 - (9/4) g1_SM^2 ]
# where g1_SM^2 = (3/5) g1_GUT^2, so (9/4) g1_SM^2 = (27/20) g1_GUT^2.
def y_ell_at_T(T, m_ell_pole):
    y0 = math.sqrt(2.0) * m_ell_pole / v
    # Use SM running of g1, g2, g3, yt from m_t to T
    rhs_sm = make_rhs(1e35, 0.0, singlet_active=False, two_loop=False)
    t0 = math.log(m_t_pole)
    t1 = math.log(T)
    sol = solve_ivp(lambda t, y: rhs_sm(t, y[:8]) + [
        L1 * y[8] * (1.5 * y[8]**2 + 3.0 * y[3]**2 - 2.25 * y[1]**2 - 1.35 * y[0]**2)
    ], [t0, t1], [g1_0, g2_0, g3_0, yt_0, lam_0, 0.0, 0.0, 0.0, y0], rtol=1e-9, atol=1e-12)
    return float(sol.y[8, -1])

m_tau = 1.77686   # GeV (PDG 2024)
m_mu = 0.105658   # GeV (PDG 2024)

def solve_T_flavor(m_ell, c_val):
    def f(log10_T):
        T = 10.0**log10_T
        y_l = y_ell_at_T(T, m_ell)
        Gamma = c_val * (y_l**2) * T
        H = H_coeff * (T**2)
        return math.log10(Gamma / H)
    root = brentq(f, 7.0, 14.0, xtol=1e-5)
    T = 10.0**root
    return T, y_ell_at_T(T, m_ell)

# Reference benchmark value c_ref that gives T_tau=3.53e11 and T_mu=1.27e9
T_tau_c1e3, y_tau_c1e3 = solve_T_flavor(m_tau, 1e-3)
T_tau_c5e3, y_tau_c5e3 = solve_T_flavor(m_tau, 5e-3)
T_tau_c1e2, y_tau_c1e2 = solve_T_flavor(m_tau, 1e-2)

T_mu_c1e3, y_mu_c1e3 = solve_T_flavor(m_mu, 1e-3)
T_mu_c5e3, y_mu_c5e3 = solve_T_flavor(m_mu, 5e-3)
T_mu_c1e2, y_mu_c1e2 = solve_T_flavor(m_mu, 1e-2)

print("\n=== SMOOTH 1-DECADE FLAVOR DECOHERENCE BANDS (1-loop running y_l) ===")
print(f"Tau (m_tau={m_tau} GeV):")
print(f"  c=1e-3: T_tau = {T_tau_c1e3:.3e} GeV  (y_tau = {y_tau_c1e3:.6f})")
print(f"  c=5e-3: T_tau = {T_tau_c5e3:.3e} GeV  (y_tau = {y_tau_c5e3:.6f})")
print(f"  c=1e-2: T_tau = {T_tau_c1e2:.3e} GeV  (y_tau = {y_tau_c1e2:.6f})")
print(f"  Band width: {math.log10(T_tau_c1e2 / T_tau_c1e3):.3f} decades")
print(f"Mu (m_mu={m_mu} GeV):")
print(f"  c=1e-3: T_mu  = {T_mu_c1e3:.3e} GeV  (y_mu  = {y_mu_c1e3:.6f})")
print(f"  c=5e-3: T_mu  = {T_mu_c5e3:.3e} GeV  (y_mu  = {y_mu_c5e3:.6f})")
print(f"  c=1e-2: T_mu  = {T_mu_c1e2:.3e} GeV  (y_mu  = {y_mu_c1e2:.6f})")
print(f"  Band width: {math.log10(T_mu_c1e2 / T_mu_c1e3):.3f} decades")

# Also check the exact c that matches T_tau = 3.53e11 and T_mu = 1.27e9
def find_c_for_T(m_ell, T_target):
    y_l = y_ell_at_T(T_target, m_ell)
    return H_coeff * T_target / (y_l**2), y_l

c_ref_tau, y_ref_tau = find_c_for_T(m_tau, 3.53e11)
c_ref_mu, y_ref_mu = find_c_for_T(m_mu, 1.27e9)
print(f"\nEffective c for nominal T_tau=3.53e11 GeV: c={c_ref_tau:.4e} (y_tau={y_ref_tau:.6f})")
print(f"Effective c for nominal T_mu =1.27e9  GeV: c={c_ref_mu:.4e} (y_mu ={y_ref_mu:.6f})")

# Check 4-scale hierarchy ratios
y_t_1e12 = float(solve_ivp(make_rhs(1e35, 0.0, False, two_loop=True),
                           [math.log(m_t_pole), math.log(1.16e12)],
                           [g1_0, g2_0, g3_0, yt_0, lam_0, 0, 0, 0]).y[3, -1])
y_t_29e14 = float(solve_ivp(make_rhs(1e35, 0.0, False, two_loop=True),
                            [math.log(m_t_pole), math.log(2.90e14)],
                            [g1_0, g2_0, g3_0, yt_0, lam_0, 0, 0, 0]).y[3, -1])
y_nu_116e12 = math.sqrt(0.05e-9 * 1.16e12) / v_half
y_nu_290e14 = math.sqrt(0.05e-9 * 2.90e14) / v_half
print(f"\n=== 4-SCALE HIERARCHY CROSS-CHECK ===")
print(f"At M_R = 1.16e12 GeV: y_nu = {y_nu_116e12:.5f}, y_t(M_R) = {y_t_1e12:.5f}, y_nu/y_t = {y_nu_116e12/y_t_1e12:.4f}")
print(f"At M_R = 2.90e14 GeV: y_nu = {y_nu_290e14:.5f}, y_t(M_R) = {y_t_29e14:.5f}, y_nu/y_t = {y_nu_290e14/y_t_29e14:.4f}")

# Save full JSON output
out = {
    "inputs_PDG2024": {
        "m_t_GeV": m_t_pole,
        "m_H_GeV": m_H_pole,
        "alpha_s_mZ": alpha_s_mZ,
        "v_GeV": v,
        "v_over_sqrt2_GeV": v_half,
        "M_P_GeV": M_P,
        "msbar_at_mt": {"g1": g1_0, "g2": g2_0, "g3": g3_0, "yt": yt_0, "lam_H": lam_0},
        "metastability_lam_bound": lam_meta,
    },
    "pure_SM_2loop": sm_2l,
    "crit_lam_Hs_for_strict_stability_no_RHN": {"half_conv": lHs_crit_half, "one_conv": lHs_crit_one},
    "scan_lam_Hs": scan_results,
    "reconciliation_diagnostics": diags,
    "flavor_bands": {
        "tau": {
            "m_tau_GeV": m_tau,
            "c_1e-3": {"T_GeV": T_tau_c1e3, "y_tau": y_tau_c1e3},
            "c_5e-3": {"T_GeV": T_tau_c5e3, "y_tau": y_tau_c5e3},
            "c_1e-2": {"T_GeV": T_tau_c1e2, "y_tau": y_tau_c1e2},
            "width_decades": math.log10(T_tau_c1e2 / T_tau_c1e3),
            "c_for_nominal_3.53e11": c_ref_tau,
        },
        "mu": {
            "m_mu_GeV": m_mu,
            "c_1e-3": {"T_GeV": T_mu_c1e3, "y_mu": y_mu_c1e3},
            "c_5e-3": {"T_GeV": T_mu_c5e3, "y_mu": y_mu_c5e3},
            "c_1e-2": {"T_GeV": T_mu_c1e2, "y_mu": y_mu_c1e2},
            "width_decades": math.log10(T_mu_c1e2 / T_mu_c1e3),
            "c_for_nominal_1.27e9": c_ref_mu,
        },
    },
}

with open("/working_dir/c_2b6574b54061bb0b/w42_a3_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved /working_dir/c_2b6574b54061bb0b/w42_a3_results.json")
