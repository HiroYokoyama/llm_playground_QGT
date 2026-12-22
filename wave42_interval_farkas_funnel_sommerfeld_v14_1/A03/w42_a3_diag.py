import json
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

m_t_pole = 172.57
m_H_pole = 125.20
alpha_s_mZ = 0.1180
v = 246.22
v_half = v / math.sqrt(2.0)
M_P = 2.435e18
L1 = 1.0 / (16.0 * math.pi**2)
L2 = L1**2

def get_msbar_at_mt(mt=m_t_pole, mH=m_H_pole, as_mz=alpha_s_mZ):
    dmt = mt - 173.34
    dmH = mH - 125.15
    das = (as_mz - 0.1184) / 0.0007
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dmt
    g2 = 0.64779 + 0.00004 * dmt
    gp = 0.35830 + 0.00011 * dmt
    g1 = math.sqrt(5.0 / 3.0) * gp
    yt = 0.93690 + 0.00556 * dmt - 0.00042 * das
    lam = 0.12604 + 0.00206 * dmH - 0.00004 * dmt
    return g1, g2, g3, yt, lam

g1_0, g2_0, g3_0, yt_0, lam_0 = get_msbar_at_mt()
lam_meta = -8.0 * math.pi**2 / (3.0 * 400.0)

def run_fast(M_R, lHs_0, ls_0=0.1, m_nu_eV=0.05, use_v_half=True, two_loop=True,
             n_nu=1, singlet_runs=True, tree_shift=False, include_nu_in_lam_only=False):
    m_nu_GeV = m_nu_eV * 1e-9
    vev = v_half if use_v_half else v
    yn_match = math.sqrt(m_nu_GeV * M_R) / vev if M_R < 1e30 else 0.0
    t_MR = math.log(M_R)
    t0 = math.log(m_t_pole)
    t_max = math.log(M_P)

    lam_init = lam_0 - (lHs_0**2 / (4.0 * ls_0) if (tree_shift and ls_0 > 0) else 0.0)

    def make_rhs(active_nu):
        def rhs(t, y):
            g1, g2, g3, yt, lam, lHs, ls, yn = y
            g1_2, g2_2, g3_2, yt_2, lam_2, lHs_2, ls_2 = g1*g1, g2*g2, g3*g3, yt*yt, lam*lam, lHs*lHs, ls*ls
            ynu = yn if active_nu else 0.0
            ynu_2 = ynu * ynu
            tr2 = n_nu * ynu_2
            tr4 = n_nu * ynu_2 * ynu_2

            bg1 = (41.0/10.0)*g1_2*g1
            bg2 = (-19.0/6.0)*g2_2*g2
            bg3 = -7.0*g3_2*g3
            byt = yt*(4.5*yt_2 + (0.0 if include_nu_in_lam_only else tr2) - 0.85*g1_2 - 2.25*g2_2 - 8.0*g3_2)
            blam = (24.0*lam_2 + 12.0*lam*yt_2 + 4.0*lam*tr2 - 6.0*yt_2*yt_2 - 2.0*tr4
                    - 3.0*lam*(0.6*g1_2 + 3.0*g2_2) + 0.135*g1_2**2 + 0.45*g1_2*g2_2 + 1.125*g2_2**2
                    + 0.5*lHs_2)
            if singlet_runs and lHs_0 > 0:
                blHs = lHs*(12.0*lam + 6.0*ls + 4.0*lHs + 6.0*yt_2 + 2.0*tr2 - 0.9*g1_2 - 4.5*g2_2)
                bls = 18.0*ls_2 + 2.0*lHs_2
            else:
                blHs = 0.0
                bls = 0.0
            byn = ynu*(1.5*ynu_2 + tr2 + 3.0*yt_2 - 0.45*g1_2 - 2.25*g2_2) if active_nu else 0.0

            d = [L1*bg1, L1*bg2, L1*bg3, L1*byt, L1*blam, L1*blHs, L1*bls, L1*byn]
            if two_loop:
                b2g1 = g1_2*g1*((199.0/50.0)*g1_2 + 2.7*g2_2 + 8.8*g3_2 - 1.7*yt_2 - 0.3*tr2)
                b2g2 = g2_2*g2*(0.9*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2 - 0.5*tr2)
                b2g3 = g3_2*g3*(1.1*g1_2 + 4.5*g2_2 - 26.0*g3_2 - 2.0*yt_2)
                b2yt = yt*(-12.0*yt_2**2 - 2.25*yt_2*tr2 - 2.25*tr4 + 6.0*lam_2 - 12.0*lam*yt_2
                           + yt_2*((393.0/80.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2)
                           + tr2*(0.375*g1_2 + 1.875*g2_2)
                           + (1187.0/600.0)*g1_2**2 - 0.45*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2
                           - 5.75*g2_2**2 + 9.0*g2_2*g3_2 - 108.0*g3_2**2 + 0.25*lHs_2)
                b2lam = (-312.0*lam_2*lam - 144.0*lam_2*yt_2 - 48.0*lam_2*tr2
                         + 36.0*lam_2*(0.6*g1_2 + 3.0*g2_2) - 3.0*lam*yt_2**2 - lam*tr4
                         + lam*yt_2*(8.5*g1_2 + 22.5*g2_2 + 80.0*g3_2)
                         + lam*tr2*(1.5*g1_2 + 7.5*g2_2)
                         + lam*(9.435*g1_2**2 + 5.85*g1_2*g2_2 - 9.125*g2_2**2)
                         + 30.0*yt_2**3 + 10.0*n_nu*ynu_2**3
                         - 32.0*g3_2*yt_2**2 - 1.6*g1_2*yt_2**2
                         - yt_2*(1.71*g1_2**2 - 6.3*g1_2*g2_2 + 2.25*g2_2**2)
                         - tr2*(0.09*g1_2**2 - 0.3*g1_2*g2_2 + 0.75*g2_2**2)
                         - 1.7055*g1_2**3 - 4.1925*g1_2**2*g2_2 - 3.6125*g1_2*g2_2**2 + 19.0625*g2_2**3
                         - 5.0*lam*lHs_2 - 2.0*lHs_2*lHs)
                if singlet_runs and lHs_0 > 0:
                    b2lHs = lHs*(-60.0*lam_2 - 15.0*ls_2 - 20.5*lHs_2 - 48.0*lam*lHs - 24.0*ls*lHs
                                 - 12.0*lHs*yt_2 - 4.0*lHs*tr2 - 72.0*lam*yt_2 - 24.0*lam*tr2
                                 - 13.5*yt_2**2 - 4.5*tr4 + (1.2*g1_2 + 6.0*g2_2)*lHs
                                 + (14.4*g1_2 + 72.0*g2_2)*lam + yt_2*(1.7*g1_2 + 4.5*g2_2 + 40.0*g3_2)
                                 + 4.1775*g1_2**2 + 0.5625*g1_2*g2_2 - 9.0625*g2_2**2)
                    b2ls = -306.0*ls_2*ls - 20.0*ls*lHs_2 - 8.0*lHs_2*lHs - 12.0*lHs_2*yt_2 - 4.0*lHs_2*tr2 + lHs_2*(4.8*g1_2 + 24.0*g2_2)
                else:
                    b2lHs = 0.0
                    b2ls = 0.0
                b2yn = ynu*(1.5*ynu_2**2 - 2.25*ynu_2*tr2 - 2.25*tr4 - 6.75*ynu_2*yt_2 - 6.75*yt_2**2
                            + 6.0*lam_2 - 6.0*lam*ynu_2 + tr2*(0.375*g1_2 + 1.875*g2_2)
                            + ynu_2*(1.1625*g1_2 + 8.4375*g2_2)
                            + yt_2*(2.125*g1_2 + 5.625*g2_2 + 20.0*g3_2)
                            + 0.105*g1_2**2 - 1.35*g1_2*g2_2 - 5.75*g2_2**2 + 0.25*lHs_2) if active_nu else 0.0
                d[0] += L2*b2g1; d[1] += L2*b2g2; d[2] += L2*b2g3; d[3] += L2*b2yt
                d[4] += L2*b2lam; d[5] += L2*b2lHs; d[6] += L2*b2ls; d[7] += L2*b2yn
            return d
        return rhs

    def blowup(t, y):
        return 4.0*math.pi - max(abs(y[4]), abs(y[5]), abs(y[6]), abs(y[7]))
    blowup.terminal = True
    blowup.direction = -1

    y0 = [g1_0, g2_0, g3_0, yt_0, lam_init, lHs_0, ls_0, 0.0]
    s1 = solve_ivp(make_rhs(False), [t0, t_MR], y0, method="RK45", rtol=1e-6, atol=1e-8)
    if not s1.success:
        return None
    ym = s1.y[:, -1].copy()
    ym[7] = yn_match
    s2 = solve_ivp(make_rhs(True), [t_MR, t_max], ym, method="RK45", rtol=1e-6, atol=1e-8)
    if not s2.success:
        return None
    lam_all = np.concatenate([s1.y[4], s2.y[4, 1:]])
    return {
        "min_lam": float(np.min(lam_all)),
        "lam_MP": float(lam_all[-1]),
        "max_lHs": float(max(np.max(s1.y[5]), np.max(s2.y[5]))),
        "max_ls": float(max(np.max(s1.y[6]), np.max(s2.y[6]))),
        "max_yn": float(np.max(s2.y[7])),
    }

def solve_mr(lam_target=0.0, **kw):
    def f(l10):
        r = run_fast(10.0**l10, **kw)
        return r["min_lam"] - lam_target if r else -10.0
    if f(10.0) < 0: return None
    if f(17.0) > 0: return 1e17
    return 10.0**brentq(f, 10.0, 17.0, xtol=1e-3)

def solve_pert_lHs(lHs_0, ls_0=0.1, m_nu_eV=0.05):
    def f(l10):
        r = run_fast(10.0**l10, lHs_0, ls_0=ls_0, m_nu_eV=m_nu_eV)
        if not r: return -10.0
        return 4.0*math.pi - max(abs(r["lam_MP"]), r["max_lHs"], r["max_ls"], r["max_yn"])
    return f(10.0), f(14.0), f(15.0)

print("=== CHECKING WHY lam_Hs=0.59 HIT BLOWUP IN C(pert) ===")
for ls0 in [0.0, 0.01, 0.05, 0.1, 0.2]:
    r = run_fast(1e14, 0.59, ls_0=ls0)
    print(f"lHs=0.59, ls0={ls0:.2f} at M_R=1e14: max_lHs={r['max_lHs']:.3f}, max_ls={r['max_ls']:.3f}, lam_MP={r['lam_MP']:.3f}")

print("\n=== CHECKING EXACT RECONCILIATION OF W41-A8 (3.266e14) vs W40-A5 (1.230e15) ===")
tests = [
    ("W40-A5 target: lHs=0.59, m=0.06, ls=0.1, strict", 0.0, dict(lHs_0=0.59, ls_0=0.1, m_nu_eV=0.06)),
    ("W40-A5 target: lHs=0.00, m=0.06, meta",           lam_meta, dict(lHs_0=0.00, ls_0=0.1, m_nu_eV=0.06)),
    ("lHs=0.59, ls=0.00 (no running ls), strict",       0.0, dict(lHs_0=0.59, ls_0=0.0, m_nu_eV=0.05)),
    ("lHs=0.59, FROZEN lHs (no singlet RGE), strict",   0.0, dict(lHs_0=0.59, ls_0=0.1, m_nu_eV=0.05, singlet_runs=False)),
    ("lHs=0.59, ls=0.1, m=0.05, n_nu=1, strict",        0.0, dict(lHs_0=0.59, ls_0=0.1, m_nu_eV=0.05, n_nu=1)),
    ("lHs=0.59, ls=0.1, m=0.05, n_nu=3, strict",        0.0, dict(lHs_0=0.59, ls_0=0.1, m_nu_eV=0.05, n_nu=3)),
    ("lHs=0.59, ls=0.1, m=0.05, tree_shift, strict",    0.0, dict(lHs_0=0.59, ls_0=0.1, m_nu_eV=0.05, tree_shift=True)),
    ("lHs=0.59, ls=0.5, m=0.05, tree_shift, strict",    0.0, dict(lHs_0=0.59, ls_0=0.5, m_nu_eV=0.05, tree_shift=True)),
    ("lHs=0.35, ls=0.1, m=0.05, strict",                0.0, dict(lHs_0=0.35, ls_0=0.1, m_nu_eV=0.05)),
    ("lHs=0.00, m=0.05, meta",                          lam_meta, dict(lHs_0=0.00, ls_0=0.1, m_nu_eV=0.05)),
]
for label, targ, kw in tests:
    mr = solve_mr(targ, **kw)
    print(f"{label:50s}: {f'{mr:.4e}' if mr else 'None':>11} GeV")

# Also check what constant lam_H(M_P) threshold corresponds to W41-A8 3.266e14 vs W40-A5 1.230e15
for ls0 in [0.01, 0.05, 0.10]:
    r_326 = run_fast(3.266e14, 0.59, ls_0=ls0, m_nu_eV=0.05)
    r_123 = run_fast(1.230e15, 0.59, ls_0=ls0, m_nu_eV=0.05)
    print(f"ls0={ls0:.2f} | at 3.266e14: min_lam={r_326['min_lam']:+.5f}, lam_MP={r_326['lam_MP']:+.5f}, max_ls={r_326['max_ls']:.2f} | at 1.230e15: min_lam={r_123['min_lam']:+.5f}, max_ls={r_123['max_ls']:.2f}")
