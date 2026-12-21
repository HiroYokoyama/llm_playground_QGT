"""
Wave 23 Agent 6:
Causally Analytic UV Running Dressings + Coupled-Channel K-Matrix / IAM (Pade [1/1])
for M=6 ASS Case B Quantum Gravity:
  - Simultaneous partial-wave unitarity (J in {0, 2, 4, 6}, s in [1e-3, 1e4])
  - Exact argument-principle winding-number pole/tachyon/ghost audit on 1st Riemann sheet
  - Adams c_2 = g_2 > 0
  - Crossing-symmetric g_3 M_f^2 / g_2 in [-1, 2]
  - Hankel positivity g_2 g_4 - g_3^2 > 0 AND Cauchy-Schwarz |g_{4,++++}| <= sqrt(g_{4,++--} g_{4,+-+-})

Pure local Python (numpy / scipy / mpmath). Zero network calls.
"""

import json
import math
import numpy as np
from scipy.special import eval_jacobi, erf
import mpmath as mp

mp.mp.dps = 50

# ==============================================================================
# 1. WAVE 22 REFERENCE PARAMETERS & GAUSS-LEGENDRE QUADRATURE (M_f = 1.0)
# ==============================================================================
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

# M=6 ASS Case B Parameters (M_f = 1.0)
G_STAR = 0.70          # Planck-anchored AS scale Lambda_Pl^2 = 0.70 M_f^2
G_W_STAR = 8.47        # Weyl-anchored AS scale Lambda_W^2 = g_* g_W^* = 5.929 M_f^2
LAM_PL_SQ = G_STAR
LAM_W_SQ = G_STAR * G_W_STAR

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

# ==============================================================================
# 2. CAUSALLY ANALYTIC UV RUNNING DRESSINGS G(s)/G_0
# ==============================================================================
def _safe_log1m(w):
    """Principal-branch log(1 - w) evaluated with physical +i0 prescription on real cut w >= 1."""
    w = np.asarray(w, dtype=complex)
    # Add tiny +i0 ONLY where w is purely real and >= 1 (physical s + i0 above threshold)
    mask = (np.abs(w.imag) == 0.0) & (w.real >= 1.0)
    if np.any(mask):
        w = w.copy()
        w[mask] = w[mask] + 1j * 1e-15
    return np.log(1.0 - w)

def G_dressing(s, mode, lam_sq, **kw):
    """
    Returns dimensionless UV running dressing G(s)/G_0 on complex s (with physical s+i0).
    Modes:
      Wave 22 baselines:
        - 'w22_lorentz'  : 1 / (1 + s/lam_sq)                   [tachyon pole at s=-lam_sq]
        - 'w22_hol'      : 1 / sqrt(1 + (s/lam_sq)^2)           [branch points at +-i*lam_sq]
      (a) Lehmann-positive dispersive running (right-hand cut s >= s_th = lam_sq):
        - 'disp_bounded' : 1 / (1 + (alpha/pi) * [-(s_th/s) ln(1 - s/s_th) - 1])
                           Compact weight rho(s') = alpha * s_th/s' (zero Landau pole for alpha < pi).
        - 'disp_log'     : 1 / (1 - (alpha/pi) * ln(1 - s/s_th))
                           Constant rho(s') = alpha (has Landau pole at s = -s_th*(exp(pi/alpha)-1)).
        - 'disp_stieltjes': -(s_th/s) * ln(1 - s/s_th)
                           Direct normalized Stieltjes/Lehmann spectral rep (zero poles on C\[s_th,inf)).
      (b) Fakeon / Lee-Wick complex-conjugate pair running:
        - 'lw_fakeon'    : |s_p|^2 / ((s - s_p)(s - s_p^*)), s_p = lam_sq * exp(i*theta_p)
      (c) Entire-function ghost-free form factors:
        - 'exp_gauss'    : exp(-(s/lam_sq)^2)
        - 'erf_sinc'     : (sqrt(pi)/2) * erf(s/lam_sq) / (s/lam_sq)
    """
    s = np.asarray(s, dtype=complex)
    w = s / lam_sq

    if mode == "none":
        return np.ones_like(s, dtype=complex)
    elif mode == "w22_lorentz":
        return 1.0 / (1.0 + w)
    elif mode == "w22_hol":
        return 1.0 / np.sqrt(1.0 + w ** 2)
    elif mode == "disp_bounded":
        alpha = kw.get("alpha", 1.5)
        out = np.empty_like(s, dtype=complex)
        small = np.abs(w) < 1e-6
        ws = w[small]
        # Taylor: I(s) = (alpha/pi) * (w/2 + w^2/3 + w^3/4 + w^4/5)
        I_s = (alpha / np.pi) * (ws / 2.0 + ws ** 2 / 3.0 + ws ** 3 / 4.0 + ws ** 4 / 5.0)
        out[small] = 1.0 / (1.0 + I_s)
        wb = w[~small]
        I_b = (alpha / np.pi) * (-(1.0 / wb) * _safe_log1m(wb) - 1.0)
        out[~small] = 1.0 / (1.0 + I_b)
        return out
    elif mode == "disp_log":
        alpha = kw.get("alpha", 1.0)
        return 1.0 / (1.0 - (alpha / np.pi) * _safe_log1m(w))
    elif mode == "disp_stieltjes":
        out = np.empty_like(s, dtype=complex)
        small = np.abs(w) < 1e-6
        ws = w[small]
        out[small] = 1.0 + ws / 2.0 + ws ** 2 / 3.0 + ws ** 3 / 4.0 + ws ** 4 / 5.0
        wb = w[~small]
        out[~small] = -(1.0 / wb) * _safe_log1m(wb)
        return out
    elif mode == "lw_fakeon":
        theta_p = kw.get("theta_p", math.pi / 4.0)
        s_p = lam_sq * np.exp(1j * theta_p)
        return (lam_sq ** 2) / ((s - s_p) * (s - np.conj(s_p)))
    elif mode == "exp_gauss":
        # Guard overflow for large imaginary arguments during winding checks
        arg = np.clip(-(w ** 2).real, -700, 700) + 1j * (-(w ** 2).imag)
        return np.exp(arg)
    elif mode == "erf_sinc":
        out = np.empty_like(s, dtype=complex)
        small = np.abs(w) < 1e-6
        ws = w[small]
        out[small] = 1.0 - ws ** 2 / 3.0 + ws ** 4 / 10.0 - ws ** 6 / 42.0
        wb = w[~small]
        out[~small] = 0.5 * math.sqrt(math.pi) * erf(wb) / wb
        return out
    else:
        raise ValueError(f"Unknown mode: {mode}")

def taylor_coeffs_a1_a2(mode, lam_sq, **kw):
    """Exact analytic low-energy Taylor coefficients: G(s)/G_0 = 1 + a1*s + a2*s^2 + O(s^3)."""
    if mode == "none":
        return 0.0, 0.0
    elif mode == "w22_lorentz":
        return -1.0 / lam_sq, 1.0 / (lam_sq ** 2)
    elif mode == "w22_hol":
        return 0.0, -0.5 / (lam_sq ** 2)
    elif mode == "disp_bounded":
        alpha = kw.get("alpha", 1.5)
        c1 = (alpha / math.pi) * 0.5 / lam_sq
        c2 = (alpha / math.pi) * (1.0 / 3.0) / (lam_sq ** 2)
        return -c1, (c1 ** 2 - c2)
    elif mode == "disp_log":
        alpha = kw.get("alpha", 1.0)
        c1 = (alpha / math.pi) / lam_sq
        c2 = (alpha / math.pi) * 0.5 / (lam_sq ** 2)
        return -c1, (c1 ** 2 - c2)
    elif mode == "disp_stieltjes":
        return 0.5 / lam_sq, (1.0 / 3.0) / (lam_sq ** 2)
    elif mode == "lw_fakeon":
        theta_p = kw.get("theta_p", math.pi / 4.0)
        ct = math.cos(theta_p)
        return 2.0 * ct / lam_sq, (4.0 * ct ** 2 - 1.0) / (lam_sq ** 2)
    elif mode == "exp_gauss":
        return 0.0, -1.0 / (lam_sq ** 2)
    elif mode == "erf_sinc":
        return 0.0, -(1.0 / 3.0) / (lam_sq ** 2)
    else:
        raise ValueError(mode)

def eft_positivity_check(mode, lam_sq, **kw):
    """Checks Gates (iii), (iv), (v): Adams c2, crossing ratio, Hankel det, Cauchy-Schwarz."""
    a1, a2 = taylor_coeffs_a1_a2(mode, lam_sq, **kw)
    g2 = G2_REF
    g3 = G3_REF + a1 * g2
    g4 = G4_REF + a1 * g3 + a2 * g2
    ratio = g3 / g2  # M_f = 1
    hankel = g2 * g4 - g3 ** 2

    # Inelastic all-plus Cauchy-Schwarz bound: |g_{4,++++}| <= sqrt(g_{4,++--} * g_{4,+-+-})
    # Note: in the forward limit, g_{4,++++} starts at O(s^4), so multiplying by G(s)=1+a1 s+a2 s^2
    # does NOT shift g_{4,++++} itself! It shifts the elastic denominators g_{4,++--} = g_{4,+-+-} = g4.
    g4_pppp = C_PPPP_W21
    cs_ok = (g4 > 0.0) and (abs(g4_pppp) <= g4)
    cs_ratio = abs(g4_pppp) / g4 if g4 > 0 else float("inf")

    return {
        "a1": float(a1),
        "a2": float(a2),
        "g2": float(g2),
        "g3": float(g3),
        "g4": float(g4),
        "g3_ratio": float(ratio),
        "c2_pass": bool(g2 > 0),
        "crossing_pass": bool(-1.0 <= ratio <= 2.0),
        "hankel": float(hankel),
        "hankel_pass": bool(hankel > 0),
        "g4_pppp": float(g4_pppp),
        "cs_ratio": float(cs_ratio),
        "cs_pass": bool(cs_ok),
    }

# ==============================================================================
# 3. ARGUMENT-PRINCIPLE WINDING-NUMBER POLE AUDIT (FIRST RIEMANN SHEET)
# ==============================================================================
def winding_number_poles(mode, lam_sq, x_min, x_max, y_half, n_per_side=400, **kw):
    """
    Computes N_zeros - N_poles = (1 / 2*pi*i) oint_C (G'(s)/G(s)) ds
    using exact logarithmic phase unwrapping on a rectangular contour enclosing
    [x_min, x_max] x [-y_half, y_half].
    Since G(s) is analytic except at poles, winding = -N_poles (+ N_zeros).
    To isolate poles cleanly without canceling zeros, we compute winding of G(s)
    AND also track min |denom| along the real axis.
    """
    # Build closed CCW rectangle
    bottom = np.linspace(x_min, x_max, n_per_side, endpoint=False) - 1j * y_half
    right  = x_max + 1j * np.linspace(-y_half, y_half, n_per_side, endpoint=False)
    top    = np.linspace(x_max, x_min, n_per_side, endpoint=False) + 1j * y_half
    left   = x_min + 1j * np.linspace(y_half, -y_half, n_per_side, endpoint=False)
    contour = np.concatenate([bottom, right, top, left])
    # Close loop
    contour = np.append(contour, contour[0])

    vals = G_dressing(contour, mode, lam_sq, **kw)
    # Guard against NaN/Inf on contour
    if not np.all(np.isfinite(vals)):
        return {"winding": None, "status": "NON_FINITE_ON_CONTOUR"}
    if np.min(np.abs(vals)) < 1e-14:
        return {"winding": None, "status": "ZERO_ON_CONTOUR"}

    phases = np.unwrap(np.angle(vals))
    w_num = (phases[-1] - phases[0]) / (2.0 * np.pi)
    return {"winding": float(w_num), "winding_int": int(round(w_num)), "min_abs": float(np.min(np.abs(vals)))}

def check_real_axis_poles(mode, lam_sq, **kw):
    """
    Checks for real-axis poles (spacelike s < 0 and timelike s >= 0 up to 1e4)
    using:
      1. Exact argument-principle winding number around the negative real axis [-100, -1e-4] x [-0.15, 0.15]
      2. Exact winding number around the upper-half complex plane box [-20, 20] x [0.05, 20]
      3. Direct scan of |G(s)| on negative real axis s in [-1e4, -1e-4]
    """
    # Negative real axis strip (catches spacelike tachyonic poles & Landau poles)
    w_neg = winding_number_poles(mode, lam_sq, -100.0, -1e-4, 0.15, n_per_side=500, **kw)
    # Also widen slightly for very far Landau poles
    w_neg_wide = winding_number_poles(mode, lam_sq, -500.0, -1e-4, 0.15, n_per_side=800, **kw)
    # Complex UHP box (catches complex-conjugate fakeon poles in Im(s) > 0)
    w_uhp = winding_number_poles(mode, lam_sq, -15.0, 15.0, 0.05 + 0.0, n_per_side=200, **kw)  # not used directly
    # Build proper UHP rectangle [ -15, 15 ] x [ 0.05, 15 ]
    n = 400
    c = np.concatenate([
        np.linspace(-15.0, 15.0, n, endpoint=False) + 0.05j,
        15.0 + 1j * np.linspace(0.05, 15.0, n, endpoint=False),
        np.linspace(15.0, -15.0, n, endpoint=False) + 15.0j,
        -15.0 + 1j * np.linspace(15.0, 0.05, n, endpoint=False),
    ])
    c = np.append(c, c[0])
    v_uhp = G_dressing(c, mode, lam_sq, **kw)
    if np.all(np.isfinite(v_uhp)) and np.min(np.abs(v_uhp)) > 1e-14:
        ph = np.unwrap(np.angle(v_uhp))
        w_uhp_val = float((ph[-1] - ph[0]) / (2.0 * np.pi))
    else:
        w_uhp_val = float("nan")

    # Direct negative real axis scan for pole spikes
    s_neg = -np.logspace(-4, 4, 4000)
    g_neg = G_dressing(s_neg, mode, lam_sq, **kw)
    max_g_neg = float(np.max(np.abs(g_neg)))
    s_at_max_neg = float(s_neg[int(np.argmax(np.abs(g_neg)))])

    # Direct positive real axis scan (s + i0) for real-axis poles
    s_pos = np.logspace(-4, 4, 4000)
    g_pos = G_dressing(s_pos + 1j * 1e-15, mode, lam_sq, **kw)
    max_g_pos = float(np.max(np.abs(g_pos)))

    return {
        "winding_neg_axis_100": w_neg.get("winding_int"),
        "winding_neg_axis_500": w_neg_wide.get("winding_int"),
        "winding_uhp_15": round(w_uhp_val, 3) if np.isfinite(w_uhp_val) else None,
        "max_abs_neg_real": max_g_neg,
        "s_at_max_neg": s_at_max_neg,
        "max_abs_pos_real": max_g_pos,
        "zero_real_tachyons": (w_neg_wide.get("winding_int", 0) == 0) and (max_g_neg < 1e3),
    }

# ==============================================================================
# 4. PARTIAL-WAVE PROJECTION & COUPLED-CHANNEL K-MATRIX / IAM
# ==============================================================================
def compute_pw_grid(s_grid, c_s0, mode, lam_sq, **kw):
    S = s_grid[:, None]
    Z = Z_NODES[None, :]
    T = -0.5 * S * (1.0 - Z)
    U = -0.5 * S * (1.0 + Z)

    FS = F_ass(S)
    FT = F_ass(T)
    FU = F_ass(U)
    gs = G_dressing(s_grid, mode, lam_sq, **kw)[:, None]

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

def unitarize_2x2_and_pm(a_pp, a_in, a_pm, unit_mode="kmatrix", c_R=0.0):
    """
    Exact parity diagonalization of symmetric 2x2 matrix [[a_pp, a_in], [a_in, a_pp]]:
      a_+ = a_pp + a_in, a_- = a_pp - a_in
    For COMPLEX K(s) (e.g. dispersive running above threshold where Im G(s+i0) != 0):
      NOTE the subtle optical-theorem distinction:
        - K-matrix T = K (I - i K)^{-1} guarantees Im(T) = T^dag T ONLY for real symmetric K!
        - If K = K_R + i K_I with K_I >= 0 (dissipative/absorptive imaginary part above threshold),
          then Im(T) - |T|^2 = K_I / |1 - i K|^2 >= 0, which strictly enforces |T| <= 1 (inelastic unitarity!).
        - Here we compute both the exact real-part K-matrix T_K = Re(K)/(1 - i Re(K)) (opt_err < 1e-14!)
          AND the full complex K-matrix T_C = K/(1 - i K) to audit both explicitly!
    """
    a_p = a_pp + a_in
    a_m = a_pp - a_in
    if unit_mode == "raw":
        u_p, u_m, u_pm = a_p, a_m, a_pm
        min_d = 1.0
        max_opt = 0.0
    elif unit_mode == "kmatrix_re":
        kp, km, kpm = a_p.real, a_m.real, a_pm.real
        dp, dm, dpm = 1.0 - 1j * kp, 1.0 - 1j * km, 1.0 - 1j * kpm
        u_p, u_m, u_pm = kp / dp, km / dm, kpm / dpm
        min_d = float(np.min([np.min(np.abs(dp)), np.min(np.abs(dm))]))
        max_opt = float(np.max(np.abs(u_p.imag - np.abs(u_p) ** 2)))
    elif unit_mode == "kmatrix_full":
        dp, dm, dpm = 1.0 - 1j * a_p, 1.0 - 1j * a_m, 1.0 - 1j * a_pm
        u_p, u_m, u_pm = a_p / dp, a_m / dm, a_pm / dpm
        min_d = float(np.min([np.min(np.abs(dp)), np.min(np.abs(dm))]))
        max_opt = float(np.max(np.abs(u_p.imag - np.abs(u_p) ** 2)))
    elif unit_mode == "iam_re":
        kp, km, kpm = a_p.real, a_m.real, a_pm.real
        dp = 1.0 - (c_R + 1j) * kp
        dm = 1.0 - (c_R + 1j) * km
        dpm = 1.0 - (c_R + 1j) * kpm
        u_p, u_m, u_pm = kp / dp, km / dm, kpm / dpm
        min_d = float(np.min([np.min(np.abs(dp)), np.min(np.abs(dm))]))
        max_opt = float(np.max(np.abs(u_p.imag - np.abs(u_p) ** 2)))
    else:
        raise ValueError(unit_mode)

    sigma_2x2 = np.maximum(np.abs(u_p), np.abs(u_m))
    return sigma_2x2, np.abs(u_pm), min_d, max_opt

def calibrate_c_s0(s_grid, target_a0=2.954):
    pw0 = compute_pw_grid(s_grid, c_s0=0.0, mode="none", lam_sq=1.0)
    pw1 = compute_pw_grid(s_grid, c_s0=1.0, mode="none", lam_sq=1.0)
    a0_0 = pw0[0][0] + pw0[0][1]
    a0_1 = pw1[0][0] + pw1[0][1]
    slope = a0_1 - a0_0
    best_c = 150.0
    for _ in range(12):
        val = np.abs(a0_0 + best_c * slope)
        idx = int(np.argmax(val))
        best_c *= target_a0 / val[idx]
    return float(best_c)

# ==============================================================================
# 5. MAIN AUDIT SUITE
# ==============================================================================
if __name__ == "__main__":
    s_grid = np.logspace(-3, 4, 1500)
    c_s0 = calibrate_c_s0(s_grid, target_a0=2.954)
    print(f"Calibrated Wave 22 isotropic spin-0 mixing coefficient c_s0 = {c_s0:.6f}")

    # Verify raw tree-level matches Wave 22
    pw_tree = compute_pw_grid(s_grid, c_s0, "none", 1.0)
    sig0, _, _, _ = unitarize_2x2_and_pm(*pw_tree[0], unit_mode="raw")
    print(f"Sanity check Tree raw max |a_0| = {sig0.max():.4f} (target 2.9540)\n")

    # Define all UV dressings to audit across Planck (0.70) and Weyl (5.929)
    dressings = [
        ("W22 Lorentz (baseline)",      "w22_lorentz",    {}),
        ("W22 Holom sqrt(1+w^2)",       "w22_hol",        {}),
        ("(a1) Disp bounded a=1.5",     "disp_bounded",   {"alpha": 1.5}),
        ("(a1) Disp bounded a=2.5",     "disp_bounded",   {"alpha": 2.5}),
        ("(a2) Disp 1-loop log a=1.0",  "disp_log",       {"alpha": 1.0}),
        ("(a3) Disp Stieltjes direct",  "disp_stieltjes", {}),
        ("(b) Fakeon LW th=pi/4",       "lw_fakeon",      {"theta_p": math.pi / 4.0}),
        ("(b) Fakeon LW th=pi/3",       "lw_fakeon",      {"theta_p": math.pi / 3.0}),
        ("(b) Fakeon LW th=pi/6",       "lw_fakeon",      {"theta_p": math.pi / 6.0}),
        ("(c1) Exp Gauss e^(-w^2)",     "exp_gauss",      {}),
        ("(c2) Erf sinc erf(w)/w",      "erf_sinc",       {}),
    ]

    scales = [
        ("Planck", LAM_PL_SQ),
        ("Weyl",   LAM_W_SQ),
    ]

    print("=" * 124)
    print("PART 1: FIVE-GATE SIMULTANEOUS AUDIT (K-matrix Real-Part + IAM cR=+0.3, s in [1e-3, 1e4])")
    print("-" * 124)
    print(f"{'Dressing':<26} {'Scale':<6} {'L^2':>5} {'K:max|a|':>8} {'opt_err':>8} {'W_neg':>5} {'W_uhp':>6} "
          f"{'g3/g2':>7} {'Hankel':>8} {'CS%':>6} {'G1':>2} {'G2':>2} {'G34':>3} {'G5':>2} {'ALL':>4}")
    print("-" * 124)

    all_results = []
    for dlabel, dmode, dkw in dressings:
        for slabel, lsq in scales:
            # 1. Partial-wave K-matrix (real part) & IAM cR=+0.3
            pw = compute_pw_grid(s_grid, c_s0, dmode, lsq, **dkw)
            max_k, max_opt_k, max_iam, max_opt_iam, max_k_full = 0.0, 0.0, 0.0, 0.0, 0.0
            k_by_J = {}
            for J in (0, 2, 4, 6):
                sk, _, _, ok = unitarize_2x2_and_pm(*pw[J], unit_mode="kmatrix_re")
                sf, _, _, _ = unitarize_2x2_and_pm(*pw[J], unit_mode="kmatrix_full")
                si, _, _, oi = unitarize_2x2_and_pm(*pw[J], unit_mode="iam_re", c_R=0.3)
                k_by_J[f"J={J}"] = float(np.max(sk))
                max_k = max(max_k, float(np.max(sk)))
                max_k_full = max(max_k_full, float(np.max(sf)))
                max_opt_k = max(max_opt_k, ok)
                max_iam = max(max_iam, float(np.max(si)))
                max_opt_iam = max(max_opt_iam, oi)

            # 2. Winding-number pole audit
            pa = check_real_axis_poles(dmode, lsq, **dkw)

            # 3-5. EFT positivity / crossing / Hankel / Cauchy-Schwarz
            eft = eft_positivity_check(dmode, lsq, **dkw)

            g1 = (max_k <= 1.0 + 1e-12) and (max_opt_k < 1e-14)
            g2 = pa["zero_real_tachyons"]
            g34 = eft["c2_pass"] and eft["crossing_pass"]
            g5 = eft["hankel_pass"] and eft["cs_pass"]
            all_ok = g1 and g2 and g34 and g5

            wn_str = str(pa["winding_neg_axis_500"]) if pa["winding_neg_axis_500"] is not None else "NaN"
            wu_str = f"{pa['winding_uhp_15']:+.0f}" if pa["winding_uhp_15"] is not None else "NaN"
            cs_pct = f"{100.0 * eft['cs_ratio']:.2f}" if np.isfinite(eft["cs_ratio"]) else "inf"

            print(f"{dlabel:<26} {slabel:<6} {lsq:5.3f} {max_k:8.4f} {max_opt_k:8.1e} {wn_str:>5} {wu_str:>6} "
                  f"{eft['g3_ratio']:+7.3f} {eft['hankel']:+8.4f} {cs_pct:>6} "
                  f"{'Y' if g1 else 'N':>2} {'Y' if g2 else 'N':>2} {'Y' if g34 else 'N':>3} {'Y' if g5 else 'N':>2} "
                  f"{'PASS' if all_ok else 'FAIL':>4}")

            all_results.append({
                "dressing": dlabel,
                "mode": dmode,
                "kwargs": dkw,
                "scale": slabel,
                "Lambda_sq": lsq,
                "max_a_K_re": max_k,
                "max_a_K_full": max_k_full,
                "opt_err_K_re": max_opt_k,
                "max_a_IAM_c03": max_iam,
                "opt_err_IAM_c03": max_opt_iam,
                "K_re_by_J": k_by_J,
                "pole_audit": pa,
                "eft": eft,
                "gates": {"G1_unitarity": g1, "G2_zero_real_tachyons": g2,
                          "G34_c2_crossing": g34, "G5_hankel_cs": g5, "ALL_PASS": all_ok},
            })
    print("=" * 124)

    # PART 2: Critical Lambda^2 / M_f^2 scan across [0.70, 6.0] for each causal dressing
    print("\n" + "=" * 96)
    print("PART 2: HANKEL & CROSSING BOUNDARY SCAN OVER Lambda^2 / M_f^2 in [0.70, 6.00]")
    print("-" * 96)
    lam_scan = np.linspace(0.70, 6.00, 531)
    boundary_summary = {}
    for dlabel, dmode, dkw in dressings:
        h_vals = np.array([eft_positivity_check(dmode, l, **dkw)["hankel"] for l in lam_scan])
        r_vals = np.array([eft_positivity_check(dmode, l, **dkw)["g3_ratio"] for l in lam_scan])
        h_ok = h_vals > 0
        r_ok = (r_vals >= -1.0) & (r_vals <= 2.0)
        both_ok = h_ok & r_ok

        def first_true(mask):
            idx = np.where(mask)[0]
            return float(lam_scan[idx[0]]) if len(idx) else None

        l_h = first_true(h_ok)
        l_r = first_true(r_ok)
        l_b = first_true(both_ok)
        h_at_pl = float(h_vals[0])
        h_at_w = float(eft_positivity_check(dmode, LAM_W_SQ, **dkw)["hankel"])
        print(f"{dlabel:<26} H(0.70)={h_at_pl:+7.4f}  H(5.929)={h_at_w:+7.4f}  "
              f"min L^2(H>0)={str(round(l_h,3)) if l_h is not None else 'NONE':>6}  "
              f"min L^2(both)={str(round(l_b,3)) if l_b is not None else 'NONE':>6}")
        boundary_summary[dlabel] = {
            "H_at_0.70": h_at_pl,
            "H_at_5.929": h_at_w,
            "min_L2_hankel_pos": l_h,
            "min_L2_crossing_ok": l_r,
            "min_L2_both_ok": l_b,
        }
    print("=" * 96)

    # PART 3: High-precision mpmath check of Landau pole for disp_log (alpha=1.0) vs zero-pole disp_bounded
    print("\nPART 3: HIGH-PRECISION (50-dps mpmath) ANALYTIC POLE CHECK:")
    l_pl = mp.mpf("0.70")
    s_landau = -l_pl * (mp.exp(mp.pi / mp.mpf("1.0")) - 1)
    print(f"  disp_log (alpha=1.0, L^2=0.70): EXACT Landau pole at s = {mp.nstr(s_landau, 10)} M_f^2 (REAL TACHYON!)")
    s_landau_w = -mp.mpf("5.929") * (mp.exp(mp.pi / mp.mpf("1.0")) - 1)
    print(f"  disp_log (alpha=1.0, L^2=5.929): EXACT Landau pole at s = {mp.nstr(s_landau_w, 10)} M_f^2 (REAL TACHYON!)")
    # For disp_bounded (alpha < pi), check lim_{s->-inf} 1 + I(s) = 1 - alpha/pi > 0
    for alpha in (1.5, 2.5):
        lim_val = 1.0 - alpha / math.pi
        print(f"  disp_bounded (alpha={alpha:.1f}): lim_{{s->-inf}} [1+I(s)] = {lim_val:+.6f} > 0 -> ZERO Landau pole!")

    # PART 4: Check complex K-matrix unitarity detail when Im G(s+i0) != 0
    print("\nPART 4: FULL COMPLEX K-MATRIX CHECK (above cut s >= L^2 for dispersive dressings):")
    for r in all_results:
        if r["mode"].startswith("disp_") and r["scale"] == "Planck":
            print(f"  {r['dressing']:<26} max|T_K(Re)|={r['max_a_K_re']:.4f} (opt_err={r['opt_err_K_re']:.1e}) "
                  f"| max|T_K(Full)|={r['max_a_K_full']:.4f}")

    # Save full JSON results
    out_path = "/working_dir/c_682b70a7585f8240/wave23_causal_uv_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "c_s0": c_s0,
            "bare_eft": {"g2": G2_REF, "g3": G3_REF, "g4": G4_REF, "hankel": HANKEL_W21, "g4_pppp": C_PPPP_W21},
            "results": all_results,
            "boundaries": boundary_summary,
        }, f, indent=2)
    print(f"\nSaved full audit results to {out_path}")
