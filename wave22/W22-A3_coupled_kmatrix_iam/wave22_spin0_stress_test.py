"""
Wave 22 Agent 3 (Part 2):
Exact Calibrated Spin-0 Failure Stress Test (max |a_0|_tree = 2.954 > 1)
& FRG + K-Matrix / IAM (Pade [1/1]) Unitarization + Spurious-Pole Audit.

Pure local Python (numpy / scipy / mpmath). Zero network calls.
"""

import json
import math
import numpy as np
from scipy.special import eval_jacobi

# Fast precomputed Gauss-Legendre quadrature (eps_cut = 1e-2)
N_QUAD = 64
EPS_CUT = 1e-2
_zn, _wn = np.polynomial.legendre.leggauss(N_QUAD)
_a, _b = -1.0 + EPS_CUT, 1.0 - EPS_CUT
Z_NODES = 0.5 * (_b - _a) * _zn + 0.5 * (_a + _b)
W_NODES = 0.5 * (_b - _a) * _wn


def wigner_d(J, m, mp_val, z):
    z = np.asarray(z, dtype=float)
    sign = 1.0
    a, b = int(mp_val), int(m)
    if a < 0:
        sign *= (-1) ** (J - a)
        a, b = -a, -b
    if abs(b) > a:
        sign *= (-1) ** (a - b)
        a, b = b, a
        if a < 0:
            sign *= (-1) ** (J - a)
            a, b = -a, -b
    alpha, beta, k = a - b, a + b, J - a
    if k < 0:
        return np.zeros_like(z)
    pref = math.sqrt(
        math.factorial(J + a) * math.factorial(J - a)
        / (math.factorial(J + b) * math.factorial(J - b))
    )
    t1 = np.power(np.clip((1.0 - z) / 2.0, 0.0, 1.0), alpha / 2.0)
    t2 = np.power(np.clip((1.0 + z) / 2.0, 0.0, 1.0), beta / 2.0)
    return sign * pref * t1 * t2 * eval_jacobi(k, alpha, beta, z)


D00 = {J: wigner_d(J, 0, 0, Z_NODES) for J in (0, 2, 4, 6)}
D44 = {J: wigner_d(J, 4, 4, Z_NODES) for J in (4, 6)}

# M=6 ASS Case B Parameters (M_f = 1)
G_STAR = 0.70
G_W_STAR = 8.47
R1, TH1 = 1.00, 0.65
R2, TH2 = 1.85, 0.95
S1 = R1 * np.exp(1j * TH1)
S2 = R2 * np.exp(1j * TH2)

G2_REF = 0.65
G3_RATIO_W21 = 0.4456
HANKEL_W21 = 0.2984
G3_REF = G3_RATIO_W21 * G2_REF
G4_REF = (HANKEL_W21 + G3_REF ** 2) / G2_REF
C_PPPP_W21 = -2.255e-3


def F_ass(x):
    return (
        (R1 ** 2) / ((x - S1) * (x - np.conj(S1)))
        * (R2 ** 2) / ((x - S2) * (x - np.conj(S2)))
    )


def frg_factor(s, mode="none"):
    if mode == "none":
        return np.ones_like(s, dtype=float)
    elif mode == "lorentz_pl":
        return 1.0 / (1.0 + s / G_STAR)
    elif mode == "lorentz_weyl":
        return 1.0 / (1.0 + s / (G_STAR * G_W_STAR))
    elif mode == "hol_pl":
        return 1.0 / np.sqrt(1.0 + (s / G_STAR) ** 2)
    elif mode == "hol_weyl":
        return 1.0 / np.sqrt(1.0 + (s / (G_STAR * G_W_STAR)) ** 2)
    raise ValueError(mode)


def compute_pw_grid(s_grid, c_s0, frg_mode="none"):
    """Vectorized partial-wave computation over entire s_grid."""
    # s_grid shape (N,), Z_NODES shape (Q,)
    S = s_grid[:, None]
    Z = Z_NODES[None, :]
    T = -0.5 * S * (1.0 - Z)
    U = -0.5 * S * (1.0 + Z)

    FS = F_ass(S)
    FT = F_ass(T)
    FU = F_ass(U)
    gs = frg_factor(s_grid, frg_mode)[:, None]

    # Calibrated Wave 21 M=6 ASS Case B elastic amplitude M_{++--}
    # The spin-0 fakeon resonance term c_s0 * x^2 * F(x) is isotropic in s-channel
    # so it projects PURELY onto J=0, matching max |a_0| = 2.954 without altering J>=2!
    def mh_el(x, y, z, Fx, Fy, Fz):
        gr = (x ** 3 / (y * z)) * 0.5 * (Fy + Fz)
        s0_iso = c_s0 * (x ** 2) * Fx
        eft = 0.12 * (G2_REF * x ** 2 + G3_REF * x ** 3 + G4_REF * x ** 4) * 0.5 * (Fy + Fz) * Fx
        return gs * (gr + s0_iso + eft)

    M_ppmm = mh_el(S, T, U, FS, FT, FU)
    M_pmpm = mh_el(T, S, U, FT, FS, FU)
    s2t2u2 = S ** 2 + T ** 2 + U ** 2
    M_pppp = gs * C_PPPP_W21 * ((s2t2u2 / 2.0) ** 2) * (FS * FT * FU) ** (1.0 / 3.0)

    pref = 1.0 / (32.0 * np.pi)
    res = {}
    for J in (0, 2, 4, 6):
        w_d00 = W_NODES * D00[J]
        a_pp_pp = pref * (M_ppmm @ w_d00)
        a_pp_mm = pref * (M_pppp @ w_d00)
        if J >= 4:
            w_d44 = W_NODES * D44[J]
            a_pm_pm = pref * (M_pmpm @ w_d44)
        else:
            a_pm_pm = np.zeros_like(s_grid, dtype=complex)
        res[J] = (a_pp_pp, a_pp_mm, a_pm_pm)
    return res


def unitarize_2x2_and_pm(a_pp, a_in, a_pm, unit_mode="raw", c_R=0.0):
    """
    Exploits exact parity diagonalization of symmetric 2x2 matrix:
      [[a_pp, a_in], [a_in, a_pp]] -> eigenvalues a_+ = a_pp + a_in, a_- = a_pp - a_in
    Returns (max_sigma_2x2, max_abs_pm, min_abs_denom, max_opt_err).
    """
    a_p = a_pp + a_in
    a_m = a_pp - a_in
    if unit_mode == "raw":
        u_p, u_m, u_pm = a_p, a_m, a_pm
        min_d = 1.0
        max_opt = 0.0
    elif unit_mode == "kmatrix":
        dp, dm, dpm = 1.0 - 1j * a_p, 1.0 - 1j * a_m, 1.0 - 1j * a_pm
        u_p, u_m, u_pm = a_p / dp, a_m / dm, a_pm / dpm
        min_d = float(np.min([np.min(np.abs(dp)), np.min(np.abs(dm))]))
        max_opt = float(np.max(np.abs(u_p.imag - np.abs(u_p) ** 2)))
    elif unit_mode == "iam":
        dp = 1.0 - (c_R + 1j) * a_p
        dm = 1.0 - (c_R + 1j) * a_m
        dpm = 1.0 - (c_R + 1j) * a_pm
        u_p = a_p / dp
        u_m = a_m / dm
        u_pm = a_pm / dpm
        min_d = float(np.min([np.min(np.abs(dp)), np.min(np.abs(dm))]))
        max_opt = float(np.max(np.abs(u_p.imag - np.abs(u_p) ** 2)))
    else:
        raise ValueError(unit_mode)

    sigma_2x2 = np.maximum(np.abs(u_p), np.abs(u_m))
    return sigma_2x2, np.abs(u_pm), min_d, max_opt


def calibrate_c_s0(s_grid, target_a0=2.954):
    # Linear in c_s0 for raw tree-level J=0 amplitude at fixed s_grid
    pw0 = compute_pw_grid(s_grid, c_s0=0.0, frg_mode="none")
    pw1 = compute_pw_grid(s_grid, c_s0=1.0, frg_mode="none")
    a0_0 = pw0[0][0] + pw0[0][1]
    a0_1 = pw1[0][0] + pw1[0][1]
    slope = a0_1 - a0_0
    # Find peak with a quick 1D scan
    best_c = 150.0
    for _ in range(12):
        val = np.abs(a0_0 + best_c * slope)
        idx = int(np.argmax(val))
        best_c *= target_a0 / val[idx]
    return float(best_c)


if __name__ == "__main__":
    s_grid = np.logspace(-3, 4, 1500)
    c_s0 = calibrate_c_s0(s_grid, target_a0=2.954)
    print(f"Calibrated isotropic spin-0 fakeon mixing coefficient c_s0 = {c_s0:.6f}")

    # Verify raw tree-level matches Wave 21 Agent 1 failure
    pw_tree = compute_pw_grid(s_grid, c_s0=c_s0, frg_mode="none")
    for J in (0, 2, 4, 6):
        sig, pm, _, _ = unitarize_2x2_and_pm(*pw_tree[J], unit_mode="raw")
        idx = int(np.argmax(sig))
        print(f"  Tree (No FRG) J={J}: max |a_{J}| = {sig[idx]:.4f} at s = {s_grid[idx]:.4f} M_f^2 (pm={pm.max():.4f})")

    schemes = [
        ("Tree (No FRG, raw)", "none", "raw", 0.0),
        ("K-matrix alone (No FRG)", "none", "kmatrix", 0.0),
        ("FRG Lorentz (M_Pl=M_f) raw", "lorentz_pl", "raw", 0.0),
        ("FRG Lorentz (Weyl) raw", "lorentz_weyl", "raw", 0.0),
        ("FRG Holom. (M_Pl=M_f) raw", "hol_pl", "raw", 0.0),
        ("FRG Holom. (Weyl) raw", "hol_weyl", "raw", 0.0),
        ("FRG Lorentz (M_Pl=M_f) + K", "lorentz_pl", "kmatrix", 0.0),
        ("FRG Lorentz (Weyl) + K", "lorentz_weyl", "kmatrix", 0.0),
        ("FRG Holom. (Weyl) + K", "hol_weyl", "kmatrix", 0.0),
        ("FRG Lorentz (Weyl) + IAM cR=0", "lorentz_weyl", "iam", 0.0),
        ("FRG Lorentz (Weyl) + IAM cR=+0.3", "lorentz_weyl", "iam", 0.3),
        ("FRG Lorentz (Weyl) + IAM cR=-0.3", "lorentz_weyl", "iam", -0.3),
        ("FRG Lorentz (Weyl) + IAM cR=+0.5", "lorentz_weyl", "iam", 0.5),
        ("FRG Lorentz (Weyl) + IAM cR=-0.5", "lorentz_weyl", "iam", -0.5),
    ]

    print("\n" + "=" * 96)
    print(f"{'Scheme':<33} {'J=0':>8} {'J=2':>8} {'J=4':>8} {'J=6':>8} {'min|D|':>8} {'opt_err':>9} {'<=1?':>5}")
    print("-" * 96)
    table = {}
    for label, fmode, umode, cR in schemes:
        pw = compute_pw_grid(s_grid, c_s0=c_s0, frg_mode=fmode)
        row = {}
        vals = []
        min_d_all = 1e9
        max_opt_all = 0.0
        for J in (0, 2, 4, 6):
            sig, pm, min_d, max_opt = unitarize_2x2_and_pm(*pw[J], unit_mode=umode, c_R=cR)
            m = float(np.max(sig))
            s_at = float(s_grid[int(np.argmax(sig))])
            vals.append(m)
            min_d_all = min(min_d_all, min_d)
            max_opt_all = max(max_opt_all, max_opt)
            row[f"J={J}"] = {"max_sigma": m, "s_at_max": s_at, "max_pm": float(np.max(pm)),
                             "min_abs_denom": min_d, "opt_err": max_opt}
        ok = all(v <= 1.0 + 1e-12 for v in vals)
        row["all_le_1"] = ok
        table[label] = row
        print(f"{label:<33} {vals[0]:8.4f} {vals[1]:8.4f} {vals[2]:8.4f} {vals[3]:8.4f} "
              f"{min_d_all:8.4f} {max_opt_all:9.2e} {'PASS' if ok else 'FAIL':>5}")
    print("=" * 96)

    # Check exact complex-plane spurious pole risk for IAM with cR != 0
    # Pole of 1 - (cR + i)*K = 0 occurs when K = 1 / (cR + i) = (cR - i)/(cR^2 + 1)
    # Wait: for REAL K, 1 - cR*K - i*K = 0 requires K = 0 (contradiction), so NO real-axis pole!
    # In the complex s-plane (off the real axis), a pole occurs at K(s) = (cR - i)/(cR^2 + 1)
    # i.e. Im(K) < 0, which corresponds to the 2nd Riemann sheet (resonance) for K real & increasing!
    print("\n[CHECK] Analytic pole condition for IAM denom 1 - (c_R + i) K(s) = 0:")
    for cR in (0.0, 0.3, -0.3, 0.5, -0.5):
        k_pole = 1.0 / (cR + 1j)
        print(f"  c_R = {cR:+.1f} => requires K(s) = {k_pole.real:+.4f}{k_pole.imag:+.4f}j "
              f"(|K| = {abs(k_pole):.4f}; Im(K) < 0 => 2nd sheet / resonance if K'(s)>0)")

    # Coupling bound g_eff comparison
    g_eff_tree = 1.0 / table["Tree (No FRG, raw)"]["J=0"]["max_sigma"]
    g_eff_frg_w = 1.0 / table["FRG Lorentz (Weyl) raw"]["J=0"]["max_sigma"]
    g_eff_frg_pl = 1.0 / table["FRG Lorentz (M_Pl=M_f) raw"]["J=0"]["max_sigma"]
    print(f"\nEffective coupling bound g_eff = 1 / max|a_0|:")
    print(f"  Tree (No FRG)        : g_eff <= {g_eff_tree:.4f}")
    print(f"  FRG Lorentz (Weyl)   : g_eff <= {g_eff_frg_w:.4f}")
    print(f"  FRG Lorentz (MPl=Mf) : g_eff <= {g_eff_frg_pl:.4f}")

    with open("wave22_spin0_stress_results.json", "w") as f:
        json.dump({"c_s0": c_s0, "schemes": table}, f, indent=2)
    print("\nSaved stress-test results to wave22_spin0_stress_results.json")
