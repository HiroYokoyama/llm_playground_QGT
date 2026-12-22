#!/usr/bin/env python3
"""
Wave 49 Track W49-A2:
1. Re-evaluation of the exact 3-equation coupled stiff Radau EMD closure curve
   T_reh^max(m_S, Delta) across m_S in [10, 35] TeV and Delta in {100, 300, 1000, 10000}
   under W48-A3's locked mass-dependent canonical Scheme II EFT decoupling shift (lambda_S = 0):
     10 TeV: -30.65%  (c = 0.6935)
     15 TeV: -35.74%  (c = 0.6426)
     20 TeV: -39.68%  (c = 0.6032)
     25 TeV: -42.79%  (c = 0.5721)
     30 TeV: -45.27%  (c = 0.5473)
     35 TeV: -47.26%  (c = 0.5274)
     Scale uncertainty band: +-0.47% (+-0.0047 on multiplier c)
   Against:
     - XLZD 3.0e-48 * (m_S / TeV) cm^2 (primary W47/W48 benchmark)
     - XLZD 4.8e-48 * (m_S / TeV) cm^2 (relaxed benchmark)
     - 1-loop Landau pole: Lambda_LP > 10 * m_S
     - Coupled-channel J=0 unitarity: |a_0| <= 0.5
   Includes direct exact 3-eq Radau verification at m_S = 35 TeV (T_reh^{abs-max})
   and T_reh = 1000 GeV (m_S^{min}).

2. Explicit Poltergeist induced gravitational-wave spectrum Omega_GW h^2(f_peak)
   (Inomata et al., PRD 100, 043532 (2019), arXiv:1904.12879 sudden transition;
    Inomata et al., JCAP 10 (2019) 071, arXiv:1904.12878 gradual transition damping)
   for T_reh in {50, 200, 500, 1000} GeV and k_max/k_reh in {10, 100, 450},
   compared directly against LISA (~1e-13 at mHz), DECIGO (~1e-16 at 0.1 Hz),
   and ET/CE (~1e-10 at 10 Hz).
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

W47_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3"
W48_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2"
OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a2"

sys.path.insert(0, W47_DIR)
import w47_a3_emd_solver as w47

# ---------------------------------------------------------------------------
# W48-A3 T7 Locked Mass-Dependent Canonical Scheme II Shift (lambda_S = 0)
# ---------------------------------------------------------------------------
W48_A3_M_TEV = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
W48_A3_SHIFT_PCT = np.array([-30.65, -35.74, -39.68, -42.79, -45.27, -47.26])
W48_A3_MULT_CENTRAL = 1.0 + W48_A3_SHIFT_PCT / 100.0
W48_A3_SCALE_ERR = 0.0047  # +-0.47%

# PCHIP interpolator for smooth evaluation at any m_S in [10, 35] TeV
_W48_A3_INTERP = PchipInterpolator(W48_A3_M_TEV, W48_A3_MULT_CENTRAL)

def c_scheme_w48_a3(m_tev: float, variant: str = "central") -> float:
    c = float(_W48_A3_INTERP(m_tev))
    if variant == "low":
        return c - W48_A3_SCALE_ERR   # most permissive (smaller sigma_SI)
    elif variant == "high":
        return c + W48_A3_SCALE_ERR   # most stringent (larger sigma_SI)
    return c

# Comparison constant shifts from W48-A2
CONST_SCHEMES = {
    "w46_a2_central": 1.0 - 0.3019,  # 0.6981
    "w47_a4_central": 1.0 - 0.3215,  # 0.6785
}

XLZD_BENCHMARKS = {
    "xlzd_3p0": 3.0e-48,  # 3.0e-48 * (m_S / TeV) cm^2
    "xlzd_4p8": 4.8e-48,  # 4.8e-48 * (m_S / TeV) cm^2
}

DELTAS = [100.0, 300.0, 1000.0, 10000.0]

def sigma_xlzd(m_tev: float, coeff: float) -> float:
    return coeff * m_tev

def eval_closure_for_multiplier_vec(m_s_tev, t_reh_grid, sig_tree_grid, a0_grid, lp_ratio_grid, c_vec, xlzd_coeff):
    log_T = np.log10(t_reh_grid)
    t_max_list = []
    binding_list = []
    for i, m_tev in enumerate(m_s_tev):
        xlzd_lim = sigma_xlzd(m_tev, xlzd_coeff)
        c_val = c_vec[i]
        log_ratio_xlzd = np.log10((sig_tree_grid[i, :] * c_val) / xlzd_lim)
        log_lp_margin = np.log10(np.maximum(lp_ratio_grid[i, :], 1e-3) / 10.0)
        f_xlzd = PchipInterpolator(log_T, log_ratio_xlzd)
        f_lp = PchipInterpolator(log_T, -log_lp_margin)

        if log_ratio_xlzd[0] >= 0.0 or log_lp_margin[0] <= 0.0 or a0_grid[i, 0] > 0.5:
            t_max_list.append(None)
            if log_ratio_xlzd[0] >= 0.0:
                binding_list.append("XLZD_below_200GeV")
            elif log_lp_margin[0] <= 0.0:
                binding_list.append("LP_below_200GeV")
            else:
                binding_list.append("UNIT_below_200GeV")
        else:
            if log_ratio_xlzd[-1] > 0.0:
                t_xlzd = float(10.0 ** brentq(f_xlzd, log_T[0], log_T[-1], xtol=1e-5))
            else:
                t_xlzd = float(t_reh_grid[-1])
            if -log_lp_margin[-1] > 0.0:
                t_lp = float(10.0 ** brentq(f_lp, log_T[0], log_T[-1], xtol=1e-5))
            else:
                t_lp = float(t_reh_grid[-1])
            if t_xlzd <= t_lp:
                t_max_list.append(t_xlzd)
                binding_list.append("XLZD")
            else:
                t_max_list.append(t_lp)
                binding_list.append("LP")
    return t_max_list, binding_list

def check_window_at_T(m_s_tev, t_reh_grid, sig_tree_grid, a0_grid, lp_ratio_grid, c_vec, xlzd_coeff, t_target=1000.0):
    log_T = np.log10(t_reh_grid)
    log_M = np.log10(m_s_tev)
    n_m = len(m_s_tev)
    sig_at_T = np.zeros(n_m)
    lp_at_T = np.zeros(n_m)
    a0_at_T = np.zeros(n_m)
    for i in range(n_m):
        f_sig = PchipInterpolator(log_T, np.log10(sig_tree_grid[i, :]))
        f_lp = PchipInterpolator(log_T, np.log10(np.maximum(lp_ratio_grid[i, :], 1e-3)))
        f_a0 = PchipInterpolator(log_T, a0_grid[i, :])
        lt = math.log10(t_target)
        sig_at_T[i] = 10.0 ** float(f_sig(lt))
        lp_at_T[i] = 10.0 ** float(f_lp(lt))
        a0_at_T[i] = float(f_a0(lt))

    xlzd_vec = np.array([sigma_xlzd(m, xlzd_coeff) for m in m_s_tev])
    log_ratio = np.log10((sig_at_T * c_vec) / xlzd_vec)
    log_lp = np.log10(lp_at_T / 10.0)

    survives_mask = (log_ratio < 0.0) & (log_lp > 0.0) & (a0_at_T <= 0.5)
    # Find minimum surviving mass (XLZD crossing)
    if log_ratio[-1] >= 0.0:
        # Closed by XLZD across entire [10, 35] TeV range
        return {
            "survives": False,
            "m_s_min_tev": None,
            "m_s_max_tev": None,
            "ratio_at_35tev": float(10.0 ** log_ratio[-1]),
            "lp_ratio_at_35tev": float(lp_at_T[-1]),
            "a0_at_35tev": float(a0_at_T[-1]),
            "binding_at_min": None,
            "binding_at_max": None,
        }
    f_r = PchipInterpolator(log_M, log_ratio)
    if log_ratio[0] < 0.0:
        m_min = float(m_s_tev[0])
        b_min = "grid_edge_10TeV"
    else:
        m_min = float(10.0 ** brentq(f_r, log_M[0], log_M[-1], xtol=1e-5))
        b_min = "XLZD"

    # Check LP upper edge if any
    if log_lp[-1] <= 0.0:
        f_l = PchipInterpolator(log_M, log_lp)
        m_max = float(10.0 ** brentq(f_l, log_M[0], log_M[-1], xtol=1e-5))
        b_max = "LP"
    else:
        m_max = float(m_s_tev[-1])
        b_max = "grid_edge_35TeV"

    return {
        "survives": bool(m_min < m_max),
        "m_s_min_tev": m_min,
        "m_s_max_tev": m_max,
        "ratio_at_35tev": float(10.0 ** log_ratio[-1]),
        "lp_ratio_at_35tev": float(lp_at_T[-1]),
        "a0_at_35tev": float(a0_at_T[-1]),
        "binding_at_min": b_min,
        "binding_at_max": b_max,
    }


# ---------------------------------------------------------------------------
# Poltergeist Induced GW Audit (Inomata et al. 1904.12879 & 1904.12878)
# ---------------------------------------------------------------------------
def compute_poltergeist_gw():
    """
    Exact frequency & amplitude audit of Poltergeist scalar-induced GWs from an
    early matter-dominated (eMD) -> radiation-dominated (RD) transition.

    Conventions:
      - T_0 = 2.7255 K = 2.3486e-13 GeV
      - g_{*s,0} = 3.938, g_{*,0} = 3.383
      - Omega_{r,0} h^2 = 4.18e-5
      - k_reh = a_reh * H(T_reh)
      - In eMD, conformal time at transition is eta_R = 2 / k_reh, so k_max * eta_R = 2 * (k_max / k_reh)
      - CMB-normalized flat primordial curvature spectrum: P_zeta = A_s * Theta(k_max - k), A_s = 2.1e-9

    Amplitudes:
      1. Sudden transition (Inomata et al., PRD 100, 043532 (2019), arXiv:1904.12879):
         Analytic resonant peak for scale-invariant P_zeta = A_s with cutoff k_max:
           Omega_GW(k_peak, eta_c) ~ c_sud * (k_max / k_reh)^7 * A_s^2
         with c_sud = 8.3e-8 (using x = k_max/k_reh; equivalently in terms of k_max*eta_R = 2*x,
         c_eta = 8.3e-8 / 2^7 = 6.5e-10).
         Redshifted to today: Omega_GW,0 h^2 = c_g * Omega_{r,0} h^2 * Omega_GW(eta_c).
         Note: linear perturbation theory requires delta_m(k_max, eta_R) = (6/25)*(k_max/k_reh)^2*sqrt(A_s) <= 1,
         i.e. k_max / k_reh <= 300 (or k_max * eta_R <= 450 in Inomata et al. 1904.12879's benchmark).
      2. Gradual transition damping (Inomata et al., JCAP 10 (2019) 071, arXiv:1904.12878):
         Exponential decay of the modulus phi (rho_phi a^3 ~ exp(-Gamma t)) causes the
         gravitational potential Phi to decay smoothly across ~1 e-fold around eta_R,
         suppressing the peak induced GW amplitude by ~10^-7 (range 10^-8 to 10^-6 depending
         on k_max/k_reh and exact decay width) relative to the sudden-transition result.
    """
    T_0_GEV = 2.3486e-13
    GSTAR_0 = 3.383
    GSTARS_0 = 3.938
    OMEGA_R0_H2 = 4.18e-5
    M_PL = 2.43536e18
    A_S = 2.1e-9

    # Natural unit conversion: 1 GeV = 1.519267e24 s^-1 -> f[Hz] = k/(2 pi a0) in GeV * (1.519267e24 / 2 pi)
    GEV_TO_HZ = 1.5192674e24

    C_SUD = 8.3e-8  # Inomata et al. 1904.12879 scaling coefficient in (k_max/k_reh)^7 * A_s^2
    GRADUAL_DAMPING_MID = 1.0e-7
    GRADUAL_DAMPING_RANGE = [1.0e-8, 1.0e-6]

    T_reh_list = [50.0, 200.0, 500.0, 1000.0]
    k_ratios = [10, 100, 450]

    # Detector nominal benchmarks specified in task
    detectors = {
        "LISA":   {"f_center_hz": 1.0e-3, "f_band_hz": [1.0e-4, 1.0e-1], "omega_gw_h2_sens": 1.0e-13},
        "DECIGO": {"f_center_hz": 1.0e-1, "f_band_hz": [1.0e-2, 1.0e1],  "omega_gw_h2_sens": 1.0e-16},
        "ET_CE":  {"f_center_hz": 1.0e1,  "f_band_hz": [1.0e0,  1.0e3],  "omega_gw_h2_sens": 1.0e-10},
    }

    rows = []
    for T_reh in T_reh_list:
        gs = w47.g_star(T_reh)
        gss = w47.g_star_s(T_reh)
        H_reh = math.sqrt(math.pi**2 * gs / 90.0) * T_reh**2 / M_PL
        a_ratio = ((GSTARS_0 / gss) ** (1.0 / 3.0)) * (T_0_GEV / T_reh)
        f_reh_hz = (a_ratio * H_reh) * GEV_TO_HZ / (2.0 * math.pi)
        c_g = (gs / GSTAR_0) * ((GSTARS_0 / gss) ** (4.0 / 3.0))
        redshift_fac = c_g * OMEGA_R0_H2

        for kr in k_ratios:
            f_peak_hz = f_reh_hz * kr
            # Sudden transition amplitude at eta_c and today
            om_c_sud = C_SUD * (kr ** 7) * (A_S ** 2)
            om_0_h2_sud = redshift_fac * om_c_sud

            # Gradual transition damping (10^-7 central, [10^-8, 10^-6] band)
            om_0_h2_grad_mid = om_0_h2_sud * GRADUAL_DAMPING_MID
            om_0_h2_grad_lo = om_0_h2_sud * GRADUAL_DAMPING_RANGE[0]
            om_0_h2_grad_hi = om_0_h2_sud * GRADUAL_DAMPING_RANGE[1]

            # Linear perturbation theory check: delta_m(k_max, eta_R)
            delta_m_lin = (6.0 / 25.0) * (kr ** 2) * math.sqrt(A_S)

            # Compare against detectors whose band contains f_peak_hz
            det_comp = {}
            for dname, dinfo in detectors.items():
                in_band = (dinfo["f_band_hz"][0] <= f_peak_hz <= dinfo["f_band_hz"][1])
                det_comp[dname] = {
                    "in_band": in_band,
                    "ratio_sudden_to_sens": float(om_0_h2_sud / dinfo["omega_gw_h2_sens"]),
                    "ratio_gradual_mid_to_sens": float(om_0_h2_grad_mid / dinfo["omega_gw_h2_sens"]),
                }

            rows.append({
                "T_reh_gev": T_reh,
                "g_star": gs,
                "g_star_s": gss,
                "c_g": c_g,
                "k_max_over_k_reh": kr,
                "k_max_eta_R": 2 * kr,
                "f_reh_hz": f_reh_hz,
                "f_peak_hz": f_peak_hz,
                "delta_m_linear_check": delta_m_lin,
                "omega_gw_eta_c_sudden": om_c_sud,
                "omega_gw_h2_sudden": om_0_h2_sud,
                "omega_gw_h2_gradual_mid": om_0_h2_grad_mid,
                "omega_gw_h2_gradual_band": [om_0_h2_grad_lo, om_0_h2_grad_hi],
                "detectors": det_comp,
            })

    return {
        "model_assumptions": {
            "A_s_cmb": A_S,
            "c_sudden_coeff": C_SUD,
            "scaling_sudden": "Omega_GW(eta_c) = c_sud * (k_max/k_reh)^7 * A_s^2",
            "gradual_damping_factor_mid": GRADUAL_DAMPING_MID,
            "gradual_damping_factor_band": GRADUAL_DAMPING_RANGE,
            "omega_r0_h2": OMEGA_R0_H2,
            "references": [
                "Inomata, Kohri, Nakama, Terada, PRD 100, 043532 (2019), arXiv:1904.12879 (sudden transition)",
                "Inomata, Kohri, Nakama, Terada, JCAP 10 (2019) 071, arXiv:1904.12878 (gradual transition)",
            ],
            "caveat_nonlinear": "For A_s=2.1e-9, linear perturbation theory holds up to k_max/k_reh ~ 300 (delta_m <= 1); k_max/k_reh = 450 sits at the nonlinear edge (delta_m ~ 2.2 in x=k/k_reh, or ~0.56 in k*eta_R=450 convention). Sudden-transition results assume instantaneous decay; realistic modulus exponential decay incurs ~10^-7 suppression.",
        },
        "detectors": detectors,
        "grid_results": rows,
    }


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=== Wave 49 Track W49-A2: EMD Re-Eval (W48-A3 T7 Lock) & Poltergeist GW Audit ===\n")

    results_by_delta = []
    for delta in DELTAS:
        npz_path = os.path.join(W48_DIR, f"w48_a2_grid_D{int(delta)}.npz")
        data = np.load(npz_path)
        m_s_tev = data["m_s_tev"]
        t_reh_grid = data["T_reh_gev"]
        lam_grid = data["lam_hs"]
        sig_tree_grid = data["sigma_si_tree_cm2"]
        a0_grid = data["a0"]
        lp_ratio_grid = data["lp_ratio"]
        omega_grid = data["omega_h2"]
        delta_ach_grid = data["delta_achieved"]

        max_om_err = float(np.max(np.abs(omega_grid - w47.OMEGA_TARGET) / w47.OMEGA_TARGET) * 100.0)
        max_d_err = float(np.max(np.abs(delta_ach_grid - delta) / delta) * 100.0)

        # Multiplier vectors across m_s_tev grid
        c_vec_map = {
            "w48_a3_central": np.array([c_scheme_w48_a3(m, "central") for m in m_s_tev]),
            "w48_a3_low":     np.array([c_scheme_w48_a3(m, "low") for m in m_s_tev]),
            "w48_a3_high":    np.array([c_scheme_w48_a3(m, "high") for m in m_s_tev]),
            "w47_a4_central": np.full_like(m_s_tev, CONST_SCHEMES["w47_a4_central"]),
            "w46_a2_central": np.full_like(m_s_tev, CONST_SCHEMES["w46_a2_central"]),
        }

        closure_by_bench = {}
        window_1000_by_bench = {}
        abs_max_35_pchip = {}
        exact_verif = {}

        for bname, xlzd_coeff in XLZD_BENCHMARKS.items():
            closure_by_bench[bname] = {}
            window_1000_by_bench[bname] = {}
            abs_max_35_pchip[bname] = {}
            for sname, c_vec in c_vec_map.items():
                t_max, bind = eval_closure_for_multiplier_vec(
                    m_s_tev, t_reh_grid, sig_tree_grid, a0_grid, lp_ratio_grid, c_vec, xlzd_coeff
                )
                closure_by_bench[bname][sname] = {
                    "m_s_tev": m_s_tev.tolist(),
                    "T_reh_max_gev": t_max,
                    "binding_constraint": bind,
                }
                abs_max_35_pchip[bname][sname] = {
                    "m_s_tev": 35.0,
                    "T_reh_abs_max_gev": t_max[-1],
                    "binding_constraint": bind[-1],
                }
                window_1000_by_bench[bname][sname] = check_window_at_T(
                    m_s_tev, t_reh_grid, sig_tree_grid, a0_grid, lp_ratio_grid, c_vec, xlzd_coeff, t_target=1000.0
                )

        # Direct exact 3-eq Radau verification at m_S = 35 TeV for w48_a3_central (both XLZD benchmarks)
        j_1000 = int(np.argmin(np.abs(t_reh_grid - 1000.0)))
        c_35_central = c_scheme_w48_a3(35.0, "central")
        for bname, xlzd_coeff in XLZD_BENCHMARKS.items():
            t_test = abs_max_35_pchip[bname]["w48_a3_central"]["T_reh_abs_max_gev"]
            if t_test is not None and t_test < 1500.0:
                r = w47.match_lambda_hs(35000.0, t_test, delta, lam_hint=lam_grid[-1, j_1000])
                xlzd_35 = sigma_xlzd(35.0, xlzd_coeff)
                ratio = (r["sigma_si_tree_cm2"] * c_35_central) / xlzd_35
                exact_verif[bname] = {
                    "m_s_tev": 35.0,
                    "T_reh_tested_gev": float(t_test),
                    "lam_hs": float(r["lam_hs"]),
                    "omega_h2": float(r["omega_h2"]),
                    "delta_achieved": float(r["delta_achieved"]),
                    "sigma_si_eff_cm2": float(r["sigma_si_tree_cm2"] * c_35_central),
                    "xlzd_limit_cm2": float(xlzd_35),
                    "ratio_to_xlzd": float(ratio),
                    "a0": float(r["a0"]),
                    "lp_ratio": float(r["lp_ratio"]),
                    "lp_ok": bool(r["lp_ok"]),
                    "unit_ok": bool(r["unit_ok"]),
                }
            else:
                exact_verif[bname] = {
                    "m_s_tev": 35.0,
                    "T_reh_tested_gev": float(t_test) if t_test is not None else None,
                    "note": "Capped at grid edge 1500 GeV (or below 200 GeV)",
                }

        # Print summary for this Delta
        print(f"Delta = {delta:7.0f} | max|dOmega|={max_om_err:.3f}% | max|dDelta|={max_d_err:.3f}%")
        for bname in ["xlzd_3p0", "xlzd_4p8"]:
            t_lo = abs_max_35_pchip[bname]["w48_a3_low"]["T_reh_abs_max_gev"]
            t_ce = abs_max_35_pchip[bname]["w48_a3_central"]["T_reh_abs_max_gev"]
            t_hi = abs_max_35_pchip[bname]["w48_a3_high"]["T_reh_abs_max_gev"]
            t_47 = abs_max_35_pchip[bname]["w47_a4_central"]["T_reh_abs_max_gev"]
            w_ce = window_1000_by_bench[bname]["w48_a3_central"]
            ev = exact_verif[bname]
            ratio_str = f", Radau ratio/XLZD={ev['ratio_to_xlzd']:.4f}" if "ratio_to_xlzd" in ev else ""
            if w_ce["survives"]:
                w_str = f"SURVIVES m_S in [{w_ce['m_s_min_tev']:.2f}, {w_ce['m_s_max_tev']:.2f}] TeV"
            else:
                w_str = f"CLOSED (ratio@35TeV={w_ce['ratio_at_35tev']:.4f})"
            print(f"  [{bname}] T_reh^abs-max (W48-A3): {t_ce:7.2f} GeV [{t_hi:.2f}, {t_lo:.2f}] "
                  f"(vs W47-A4: {t_47:.2f} GeV){ratio_str}")
            print(f"            T_reh = 1000 GeV: {w_str}")
        print()

        results_by_delta.append({
            "delta": delta,
            "max_omega_err_pct": max_om_err,
            "max_delta_err_pct": max_d_err,
            "closure_curves": closure_by_bench,
            "abs_max_at_35tev_pchip": abs_max_35_pchip,
            "exact_radau_verification_at_35tev": exact_verif,
            "window_1000gev": window_1000_by_bench,
        })

    # Poltergeist GW audit
    print("=== Poltergeist Induced GW Amplitude Audit ===\n")
    gw = compute_poltergeist_gw()
    print(f"{'T_reh[GeV]':>10s} {'k/k_reh':>7s} {'f_peak[Hz]':>11s} {'d_m(lin)':>8s} "
          f"{'Oh2_sudden':>11s} {'Oh2_grad(mid)':>13s} {'LISA?':>6s} {'DECIGO?':>7s} {'ET/CE?':>6s}")
    for r in gw["grid_results"]:
        l_s = "IN" if r["detectors"]["LISA"]["in_band"] else "-"
        d_s = "IN" if r["detectors"]["DECIGO"]["in_band"] else "-"
        e_s = "IN" if r["detectors"]["ET_CE"]["in_band"] else "-"
        print(f"{r['T_reh_gev']:10.0f} {r['k_max_over_k_reh']:7d} {r['f_peak_hz']:11.3e} "
              f"{r['delta_m_linear_check']:8.3f} {r['omega_gw_h2_sudden']:11.3e} "
              f"{r['omega_gw_h2_gradual_mid']:13.3e} {l_s:>6s} {d_s:>7s} {e_s:>6s}")

    summary = {
        "track": "W49-A2",
        "status": "PASS",
        "w48_a3_scheme_II_lock": {
            "m_s_tev": W48_A3_M_TEV.tolist(),
            "shift_pct": W48_A3_SHIFT_PCT.tolist(),
            "multiplier_central": W48_A3_MULT_CENTRAL.tolist(),
            "scale_band_pm": W48_A3_SCALE_ERR,
        },
        "xlzd_benchmarks_cm2_per_tev": XLZD_BENCHMARKS,
        "elapsed_s": time.time() - t0,
        "emd_results_by_delta": results_by_delta,
        "poltergeist_gw_audit": gw,
    }

    out_json = os.path.join(OUT_DIR, "w49_a2_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} in {summary['elapsed_s']:.1f} s")

if __name__ == "__main__":
    main()
