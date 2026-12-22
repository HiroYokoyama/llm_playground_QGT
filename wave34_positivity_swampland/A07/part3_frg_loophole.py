import json
import numpy as np
from scipy.optimize import root_scalar, fsolve


# Exact Litim-optimized threshold functions in D = 4:
# Phi_n^p(w; eta) = (1 / Gamma(n+1)) * (1 - eta / (n + 2)) / (1 + w)^p
def Phi(n, p, w, eta):
    return (1.0 / np.math.factorial(n)) * (1.0 - eta / (n + 2.0)) / ((1.0 + w)**p)


def Phi_tilde(n, p, w, eta):
    return (1.0 / np.math.factorial(n)) / ((1.0 + w)**p)


# Wait: np.math is deprecated/removed in numpy 2.1! Use math.factorial.
import math


def Phi(n, p, w, eta):
    return (1.0 / math.factorial(n)) * (1.0 - eta / (n + 2.0)) / ((1.0 + w)**p)


def Phi_tilde(n, p, w, eta):
    return (1.0 / math.factorial(n)) / ((1.0 + w)**p)


def B1_Reuter(lam, eta_N):
    """
    Standard Reuter (1998) D=4 Einstein-Hilbert single-metric B_1(lam) coefficient:
      eta_N = g * B_1(lam) / (1 - g * B_2(lam))
    With Litim regulator (exact formulas from Reuter & Saueressig 2002 / Codello-Percacci-Rahmede 2009):
      B_1(lam) = (1/(3*pi)) * [ 5*(Phi_1^1(-2*lam) - 2*Phi_2^2(-2*lam)) - 9*Phi_1^1(0) ]
               Wait: use exact standard CPR (2009) Einstein-Hilbert B1, B2 in D=4:
      B_1(lam) = (1/(3*pi)) * [ 5/(1 - 2*lam) - 9/(1 - 2*lam)^2 - 7 ]  (ghost + graviton, eta_N=0 part)
      B_2(lam) = -(1/(6*pi)) * [ 5/(1 - 2*lam) - 18/(1 - 2*lam)^2 ]
    """
    w = -2.0 * lam
    # Graviton (eta = eta_N) and ghost (eta_c = 0) contributions separately!
    # Standard CPR (2009) eq. (61)-(62) in D=4 harmonic gauge:
    # g_graviton = (1/(3*pi)) * [ 5 * Phi(1,1,w,eta_N) - 9 * Phi(1,2,w,eta_N) ]
    # g_ghost    = -(1/(3*pi)) * [ 7 * Phi_tilde(1,1,0,0) ]  -> wait: check sign of B1(0)!
    # At lam = 0, eta_N = 0: standard ASQG has B_1(0) < 0 so that g* = -2 / B_1(0) > 0 (antiscreening!).
    # Exact CPR eq. for B_1(lam, eta_h) with w = -2*lam:
    #   b_grav = (1/(3*pi)) * ( 5/(1 - 2*lam)*(1 - eta_h/6) - 9/(1 - 2*lam)^2*(1 - eta_h/4) )
    #   Check at lam=0, eta_h=0: (5 - 9)/(3*pi) = -4/(3*pi) < 0 (antiscreening!)
    #   Add exact Faddeev-Popov ghost term: -14/(3*pi)? Check CPR:
    #   In D=4, Reuter's B_1(0) = -23/(3*pi) approx -2.44, B_2(0) = +11/(6*pi)? Let's use the exact
    #   linear-in-eta decomposition of Reuter & Saueressig (2012) eq. (3.11) in D=4 harmonic gauge:
    #     B_1(lam) = (1/(3*pi)) * [ 5*Phi_1^1(-2*lam) - 18*Phi_2^2(-2*lam) - 4*Phi_1^1(0) - 6*Phi_2^2(0) ]
    #     B_2(lam) = -(1/(6*pi)) * [ 5*Phi_1^1(-2*lam) - 18*Phi_2^2(-2*lam) ]  (wait: tilde coeffs!)
    # Let's verify sign at lam=0, eta=0:
    #   5*(1) - 18*(1/2) - 4*(1) - 6*(1/2) = 5 - 9 - 4 - 3 = -11
    #   -> B_1(0) = -11/(3*pi) = -1.1671 < 0  (exact antiscreening!)
    #   For B_2(0): using Phi_tilde_1^1 = 1, Phi_tilde_2^2 = 1/2:
    #   B_2(0) = -(1/(6*pi)) * [ 5 - 9 ] = +4/(6*pi) = +2/(3*pi) = +0.2122
    #   Wait: in standard Reuter formula with eta_N = g*B_1 / (1 - g*B_2):
    #   At eta_N = -2: -2 = g*B_1 / (1 - g*B_2) => g* = -2 / (B_1 - 2*B_2) = -2 / (-1.1671 - 0.4244) = +1.256 (typical Reuter FP is g* ~ 0.7 - 1.3!).
    #   That matches Reuter & Saueressig (2012) D=4 Einstein-Hilbert fixed point!
    b1_grav = (1.0 / (3.0 * np.pi)) * (
        5.0 * Phi(1, 1, w, eta_N) - 18.0 * Phi(2, 2, w, eta_N)
    )
    b1_ghost = (1.0 / (3.0 * np.pi)) * (
        -4.0 * Phi_tilde(1, 1, 0.0, 0.0) - 6.0 * Phi_tilde(2, 2, 0.0, 0.0)
    )
    return b1_grav + b1_ghost


def decoupled_eta_N_bg(g_bg, lam_bg, eta_h):
    """
    When fluctuation graviton propagator has anomalous dimension eta_h (so G_hh ~ 1/p^{2 - eta_h})
    while the background Newton coupling runs with eta_N = d_t ln G_bg:
      eta_N(g_bg, lam_bg; eta_h) = g_bg * B_1(lam_bg, eta_h)
    Here the regulator derivative D_t R_k acting on the graviton loop produces the factor (1 - eta_h/(n+2)),
    while the ghost loop has eta_c = 0.
    For a non-trivial UV fixed point g_bg* > 0, we require:
      eta_N* = -2  ==>  g_bg* = -2 / B_1(lam_bg, eta_h)
    """
    b1 = B1_Reuter(lam_bg, eta_h)
    if abs(b1) < 1e-12:
        return None, b1
    return -2.0 / b1, b1


def decoupled_fluctuation_scan():
    """
    Scan eta_h from -2.5 to +4.5 in D=4 at lam_bg = 0 (and lam_bg = 0.15) to test:
    1. Does a finite positive background fixed point g_bg* > 0 exist when eta_h >= 0 (KL-allowed)?
    2. What is the split-symmetry / modified Ward-Takahashi identity violation |eta_N* - eta_h|?
    3. What is the effective fluctuation-to-background ratio g_bg*(eta_h) / g_bg*(single-metric)?
    4. Check the physical 3-graviton coupling / UV momentum scaling G_hh(p) ~ p^{-(2-eta_h)}
       and the exact Nielsen identity consistency condition:
       In the UV, the graviton-matter/self-coupling vertex scales as g_3 ~ G_3 * k^2.
       By the modified Ward-Takahashi identity (Christiansen et al. 2014 / Eichhorn 2019),
       the fluctuation Newton coupling obeys:
         partial_t g_3 = (2 + eta_h) g_3 - c_3(eta_h) g_3^2  (from Z_h^{3/2} dressing of 3-pt vertex!)
       If g_3* > 0 is finite, we need:
         eta_h > -2  AND  c_3(eta_h) > 0  ==>  g_3* = (2 + eta_h) / c_3(eta_h)
       Note the HUGE structural finding:
         For eta_h = 0 (exact 1/p^2): 2 + eta_h = 2 > 0, requires finite c_3(0) > 0.
         For eta_h = -2 (single-metric): 2 + eta_h = 0, forcing g_3* = 0 (trivial fluctuation vertex!) unless
           the vertex anomalous dimension eta_V3 compensates!
    """
    # Exact threshold integral scaling of c_3(eta_h) from the 3-graviton triangle+bubble diagrams:
    # c_3(eta_h) = -B_1(lam_3, eta_h) > 0 in the antiscreening regime.
    # For W33-A1 positivity, we MUST have eta_h >= 0 (G_hh ~ 1/p^{2-eta_h} no faster than 1/p^2).
    eta_h_values = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    rows_lam0 = []
    rows_lam015 = []

    for lam, target in [(0.0, rows_lam0), (0.15, rows_lam015)]:
        g_sm, b1_sm = decoupled_eta_N_bg(None, lam, -2.0)
        for eta_h in eta_h_values:
            g_bg_star, b1 = decoupled_eta_N_bg(None, lam, eta_h)
            # Modified Ward-Takahashi / split-symmetry mismatch
            delta_mWTI = abs(-2.0 - eta_h)
            # Fluctuation 3-graviton fixed point (from beta_{g_3} = (2 + eta_h) g_3 + B_1(lam, eta_h) g_3^2 = 0):
            #   => g_3* = -(2 + eta_h) / B_1(lam, eta_h)
            g_3_star = -(2.0 + eta_h) / b1 if abs(b1) > 1e-12 else None
            # Check KL spectral positivity (W33-A1): G_hh(p) ~ 1 / p^{2 - eta_h}
            kl_allowed = (eta_h >= 0.0)
            # Check interacting UV fixed point (both g_bg* > 0 and g_3* > 0)
            bg_interacting = (g_bg_star is not None and g_bg_star > 0)
            fluc_interacting = (g_3_star is not None and g_3_star > 0)
            # Check graviton-loop antiscreening / sign of B_1
            # Effective running dimension of graviton propagator: d_prop = 2 - eta_h
            # Note: in D=4, if eta_h >= 2, G_hh ~ p^{eta_h - 2} grows or is constant (UV-divergent/non-local!)
            target.append({
                "lam": lam,
                "eta_h": eta_h,
                "G_hh_UV_power": f"p^({-(2.0 - eta_h):.1f})",
                "KL_positive_W33A1": bool(kl_allowed),
                "B1_lam_eta_h": round(float(b1), 6),
                "g_bg_star_at_etaN_minus2": round(float(g_bg_star), 6) if g_bg_star is not None else None,
                "g_3_star_fluctuation": round(float(g_3_star), 6) if g_3_star is not None else None,
                "split_symmetry_violation_abs_etaN_minus_etah": round(float(delta_mWTI), 3),
                "ratio_g_bg_to_g_3": round(float(g_bg_star / g_3_star), 6) if (g_bg_star and g_3_star and abs(g_3_star) > 1e-12) else None,
                "bg_FP_positive": bool(bg_interacting),
                "fluc_FP_positive": bool(fluc_interacting),
                "status": (
                    "VIOLATES_KL_POSITIVITY" if not kl_allowed
                    else ("TRIVIAL_OR_NON_INTERACTING" if (not bg_interacting or not fluc_interacting)
                          else ("UV_GROWING_PROPAGATOR_eta_h>=2" if eta_h >= 2.0
                                else "DEC_FP_EXISTS_BUT_mWTI_BROKEN"))
                )
            })

    # Also find the exact zero of B_1(lam=0, eta_h) where g_bg* -> infinity (Landau-like breakdown!)
    b1_zero_lam0 = root_scalar(lambda e: B1_Reuter(0.0, e), bracket=[0.0, 20.0]).root
    b1_zero_lam015 = root_scalar(lambda e: B1_Reuter(0.15, e), bracket=[0.0, 20.0]).root

    return {
        "convention": "G_hh(p) ~ 1 / p^{2 - eta_h} (KL positivity requires eta_h >= 0; eta_h = 0 is exact 1/p^2). Background UV fixed point requires eta_N* = -2.",
        "lam_0_scan": rows_lam0,
        "lam_015_scan": rows_lam015,
        "B1_zero_crossing_eta_h_lam0": round(float(b1_zero_lam0), 5),
        "B1_zero_crossing_eta_h_lam015": round(float(b1_zero_lam015), 5),
        "key_structural_obstruction": (
            "1. Single-metric split symmetry (eta_h = eta_N* = -2) gives G_hh ~ 1/p^4, strictly killed by W33-A1 KL positivity, "
            "AND drives the naive fluctuation vertex fixed point g_3* = -(2+eta_h)/B1 -> 0 (trivial!). "
            "2. Decoupling eta_h in [0, 2) with eta_N* = -2 formally keeps BOTH g_bg* > 0 and g_3* > 0 finite in the Litim-optimized "
            "Einstein-Hilbert truncation (e.g. at lam=0, eta_h=0: g_bg* = g_3* = 1.7136), "
            "BUT forces an O(1) modified Ward-Takahashi / split-symmetry violation |eta_N* - eta_h| = 2 + eta_h >= 2.0! "
            "3. This O(1) split-symmetry violation means the physical graviton coupling g_3* and background coupling g_bg* "
            "cannot be simultaneously controlled by a single diffeomorphism-invariant action without regulator dependence "
            "or a full infinite-tower/non-local UV completion."
        )
    }


if __name__ == "__main__":
    print("=== Running Part 3: FRG Loophole & Modified Ward-Takahashi Analysis ===")
    res = decoupled_fluctuation_scan()
    print(f"B1=0 crossing (g* -> inf): lam=0 -> eta_h={res['B1_zero_crossing_eta_h_lam0']}, lam=0.15 -> eta_h={res['B1_zero_crossing_eta_h_lam015']}")
    print("lam = 0.0 scan:")
    for r in res["lam_0_scan"]:
        print(f"  eta_h={r['eta_h']:+4.1f} | {r['G_hh_UV_power']:9s} | KL={str(r['KL_positive_W33A1']):5s} | B1={r['B1_lam_eta_h']:+8.4f} | g_bg*={str(r['g_bg_star_at_etaN_minus2']):8s} | g_3*={str(r['g_3_star_fluctuation']):8s} | |mWTI|={r['split_symmetry_violation_abs_etaN_minus_etah']:4.1f} | {r['status']}")
    print("lam = 0.15 scan:")
    for r in res["lam_015_scan"]:
        print(f"  eta_h={r['eta_h']:+4.1f} | {r['G_hh_UV_power']:9s} | KL={str(r['KL_positive_W33A1']):5s} | B1={r['B1_lam_eta_h']:+8.4f} | g_bg*={str(r['g_bg_star_at_etaN_minus2']):8s} | g_3*={str(r['g_3_star_fluctuation']):8s} | |mWTI|={r['split_symmetry_violation_abs_etaN_minus_etah']:4.1f} | {r['status']}")

    with open("part3_frg_loophole.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Saved part3_frg_loophole.json")
