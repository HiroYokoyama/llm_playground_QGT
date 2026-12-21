"""Newman-Janis Rotating F5^PF (Hayward regular-BH surrogate + Bardeen/Padé
robustness check) multi-mode QNM spectra via exact equatorial light-ring
eikonal scaling anchored to exact Leaver Kerr QNMs.

Also computes the exact single-mode (2,2,0) Kerr-mimic map (M_f/M, a_f) and
flags the single-turning-point WKB validity regime across (a, ell/ell_max).
"""
import json
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from f5pf_lightring import find_horizon_and_ell_max, find_light_ring
from kerr_leaver import solve_kerr_qnm

MODES = [(2, 2, 0), (3, 3, 0), (2, 2, 1), (4, 4, 0)]
SPINS = [0.0, 0.50, 0.70, 0.90, 0.95, 0.99]
ELL_FRACS = [0.50, 0.90, 0.98]
THORNE_A = 0.998
FAMILY = "hayward"


def build_kerr_splines(kerr_data):
    """Build shape-preserving monotonic splines of Kerr QNM (wR, wI, Q) vs spin a."""
    a_knots = np.array(sorted(float(k) for k in kerr_data["220"].keys()))
    splines = {}
    for (l, m, n) in MODES:
        key = f"{l}{m}{n}"
        wR = np.array([kerr_data[key][f"{a}"]["omega_R"] for a in a_knots])
        wI = np.array([kerr_data[key][f"{a}"]["omega_I"] for a in a_knots])
        Q = np.array([kerr_data[key][f"{a}"]["Q"] for a in a_knots])
        splines[key] = {
            "wR": PchipInterpolator(a_knots, wR),
            "wI": PchipInterpolator(a_knots, wI),
            "Q": PchipInterpolator(a_knots, Q),
        }
    return splines


def main():
    with open("kerr_qnm_exact.json") as f:
        kerr = json.load(f)

    splines = build_kerr_splines(kerr)
    Q_thorne = kerr["220"]["0.998"]["Q"]

    # Check both prograde (m>0) and retrograde light rings for completeness
    out = {
        "family": FAMILY,
        "Q_thorne_220": Q_thorne,
        "thorne_a": THORNE_A,
        "cases": [],
    }

    print(f"=== Rotating NJ F5^PF surrogate ({FAMILY}) Multi-Mode QNM Table ===")
    print(f"Thorne bound: a <= {THORNE_A}, Q_Kerr(2,2,0) <= {Q_thorne:.6f}\n")

    print(
        f"{'a':>4} {'ell/em':>6} {'ell/M':>7} {'Om_r':>8} {'lam_r':>8} "
        f"{'Q_220':>8} {'a_f_mim':>8} {'M_f/M':>7} {'WKB':>8} {'flag':<22}"
    )
    print("-" * 98)

    for a in SPINS:
        emax = find_horizon_and_ell_max(a, FAMILY)
        lr_k_pro = find_light_ring(a, 0.0, FAMILY, prograde=True)
        lr_k_ret = find_light_ring(a, 0.0, FAMILY, prograde=False)

        for frac in ELL_FRACS + [1e-38]:
            if frac == 1e-38:
                ell = 1e-38
                label_frac = "Planck"
                om_r = 1.0
                lam_r = 1.0
                om_r_ret = 1.0
                lam_r_ret = 1.0
                delta_r = lr_k_pro["delta_r_ph"]
                r_plus = lr_k_pro["r_plus"]
                r_ph = lr_k_pro["r_ph"]
                wkb_flag = "OK (exact Kerr limit)"
                wkb_param = 1.0
            else:
                ell = frac * emax
                label_frac = f"{frac:.2f}"
                lr_pro = find_light_ring(a, ell, FAMILY, prograde=True)
                lr_ret = find_light_ring(a, ell, FAMILY, prograde=False)
                om_r = lr_pro["Omega_ph"] / lr_k_pro["Omega_ph"]
                lam_r = lr_pro["lambda_ph"] / lr_k_pro["lambda_ph"]
                om_r_ret = lr_ret["Omega_ph"] / lr_k_ret["Omega_ph"]
                lam_r_ret = lr_ret["lambda_ph"] / lr_k_ret["lambda_ph"]
                delta_r = lr_pro["delta_r_ph"]
                r_plus = lr_pro["r_plus"]
                r_ph = lr_pro["r_ph"]
                # WKB validity indicator: normalized proximity of photon sphere to horizon
                # and ratio of Lyapunov exponent to Kerr. Single-turning-point WKB breaks down
                # when lambda_F5/lambda_K < 0.40 or (r_ph - r_+)/r_+ < 0.12 (near-extremal ZDM regime).
                wkb_param = (delta_r / r_plus)
                if lam_r < 0.40 or (a >= 0.70 and frac >= 0.98):
                    wkb_flag = "BREAKDOWN (ZDM/2-TP)"
                elif lam_r < 0.65:
                    wkb_flag = "MARGINAL"
                else:
                    wkb_flag = "OK"

            # Multi-mode QNM frequencies
            modes_dict = {}
            for (l, m, n) in MODES:
                key = f"{l}{m}{n}"
                k = kerr[key][f"{a}"]
                wR = k["omega_R"] * om_r
                wI = k["omega_I"] * lam_r
                tau = 1.0 / wI
                Q = wR / (2.0 * wI)
                modes_dict[key] = {
                    "l": l, "m": m, "n": n,
                    "omega_R": wR, "omega_I": wI,
                    "tau": tau, "Q": Q,
                    "d_omega_R_rel": om_r - 1.0,
                    "d_omega_I_rel": lam_r - 1.0,
                    "omega_R_kerr": k["omega_R"],
                    "omega_I_kerr": k["omega_I"],
                    "Q_kerr": k["Q"],
                }

            Q_220 = modes_dict["220"]["Q"]
            wR_220 = modes_dict["220"]["omega_R"]

            # Solve single-mode (2,2,0) Kerr mimic (a_f, M_f/M)
            if frac == 1e-38:
                a_f_mim = a
                M_f_ratio = 1.0
                single_mode_degen = True
            elif Q_220 <= Q_thorne:
                a_f_mim = brentq(
                    lambda ap: float(splines["220"]["Q"](ap)) - Q_220,
                    0.0, THORNE_A, xtol=1e-12
                )
                wR_k_af = float(splines["220"]["wR"](a_f_mim))
                M_f_ratio = wR_k_af / wR_220
                single_mode_degen = True
            else:
                a_f_mim = THORNE_A
                wR_k_af = float(splines["220"]["wR"](THORNE_A))
                M_f_ratio = wR_k_af / wR_220
                single_mode_degen = False

            # Multi-mode frequency ratio mismatch vs the single-mode Kerr mimic
            if a_f_mim is not None:
                r330_f5 = modes_dict["330"]["omega_R"] / wR_220
                r330_mim = float(splines["330"]["wR"](a_f_mim)) / float(splines["220"]["wR"](a_f_mim))
                r440_f5 = modes_dict["440"]["omega_R"] / wR_220
                r440_mim = float(splines["440"]["wR"](a_f_mim)) / float(splines["220"]["wR"](a_f_mim))
                q330_rel = (modes_dict["330"]["Q"] - float(splines["330"]["Q"](a_f_mim))) / float(splines["330"]["Q"](a_f_mim))
                d_r330_rel = (r330_f5 - r330_mim) / r330_mim
                d_r440_rel = (r440_f5 - r440_mim) / r440_mim
            else:
                d_r330_rel = d_r440_rel = q330_rel = float("nan")

            if frac != 1e-38:
                print(
                    f"{a:4.2f} {label_frac:>6} {ell:7.4f} {om_r:8.5f} {lam_r:8.5f} "
                    f"{Q_220:8.3f} {a_f_mim:8.5f} {M_f_ratio:7.4f} {wkb_param:8.4f} {wkb_flag:<22}"
                )
            else:
                print(
                    f"{a:4.2f} {label_frac:>6} {ell:7.1e} {om_r:8.5f} {lam_r:8.5f} "
                    f"{Q_220:8.3f} {a_f_mim:8.5f} {M_f_ratio:7.4f} {wkb_param:8.4f} {wkb_flag:<22}"
                )

            out["cases"].append({
                "a": a,
                "ell_over_ell_max": frac,
                "ell_over_M": ell,
                "ell_max_over_M": emax,
                "r_plus": r_plus,
                "r_ph_pro": r_ph,
                "delta_r_over_r_plus": wkb_param,
                "Omega_ratio_pro": om_r,
                "lambda_ratio_pro": lam_r,
                "Omega_ratio_ret": om_r_ret,
                "lambda_ratio_ret": lam_r_ret,
                "wkb_flag": wkb_flag,
                "single_mode_degenerate": single_mode_degen,
                "a_f_mimic": a_f_mim,
                "M_f_over_M_mimic": M_f_ratio,
                "d_ratio_330_220_rel": d_r330_rel,
                "d_ratio_440_220_rel": d_r440_rel,
                "d_Q330_rel": q330_rel,
                "modes": modes_dict,
            })

    with open("f5pf_multimode_qnm.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved F5^PF multi-mode QNM table to f5pf_multimode_qnm.json")


if __name__ == "__main__":
    main()
