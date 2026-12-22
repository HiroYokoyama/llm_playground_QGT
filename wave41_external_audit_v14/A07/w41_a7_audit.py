#!/usr/bin/env python3
"""
Wave 41 Track A7:
Exact Delta N_eff Statistical Tiering & 2028-2050 Multi-Messenger Stealth Floor Audit.
De-hyped numerical benchmark for Paper v13/v14.
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

OUT_DIR = Path(__file__).parent

# ==============================================================================
# PART 1: EXACT DELTA N_eff CALCULATION & STATISTICAL TIERING
# ==============================================================================

G_STAR_S_SM = 106.75       # SM relativistic entropy d.o.f. above EW scale (T >> m_t)
G_STAR_S_DEC_NU = 10.75    # Standard neutrino decoupling normalization (43/4 = 10.75)
N_EFF_SM_EXACT = 3.044     # Precision SM value (Froustey et al. 2020; Bennett et al. 2021)

# Standard thermal relic formula (decoupled above EW scale, g_*s = 106.75):
#   Delta N_eff = (4/7) * g_eff * (10.75 / g_*s(T_dec))^(4/3)
# where g_eff = g_b (boson) or (7/8) * g_f (fermion).
# Under precision N_eff^SM = 3.044 normalization:
#   (a) Definition A (standard rho_BSM / rho_{nu,inst}): unchanged numerically = (4/7)*g_eff*(10.75/106.75)^(4/3)
#   (b) Definition B (scaled by N_eff^SM / 3 = 3.044/3): accounts for non-instantaneous nu heating factor
#   (c) Definition C (rho_BSM / rho_{nu,eff} = div by 3.044/3): smaller by 3/3.044
PREFACTOR_1075 = (4.0 / 7.0) * (G_STAR_S_DEC_NU / G_STAR_S_SM) ** (4.0 / 3.0)
SCALE_3044_OVER_3 = N_EFF_SM_EXACT / 3.0

RELICS = [
    {"id": "real_scalar",       "name": "1 real scalar (Goldstone/axion)",    "g_eff": 1.00, "paper_ref": 0.0268},
    {"id": "weyl_fermion",      "name": "1 Weyl fermion (majorana/sterile)",  "g_eff": 1.75, "paper_ref": 0.0469},
    {"id": "complex_scalar_vec","name": "1 complex scalar / massless vector", "g_eff": 2.00, "paper_ref": 0.0535},
    {"id": "dirac_fermion",     "name": "1 Dirac fermion",                    "g_eff": 3.50, "paper_ref": 0.0937},
    {"id": "three_weyl_rhns",   "name": "3 Weyl RHNs (thermalized)",          "g_eff": 5.25, "paper_ref": 0.1406},
    {"id": "freeze_in_fimp",    "name": "Freeze-in FIMP (non-thermal)",       "g_eff": 0.00, "paper_ref": 1.0e-3, "upper_bound": True},
]

EXPERIMENTS = [
    {"id": "Planck18", "label": "Planck 2018 (TT,TE,EE+lowE+lensing+BAO)", "sigma": 0.170, "year": 2018},
    {"id": "SO_Base",  "label": "Simons Observatory (Baseline)",            "sigma": 0.070, "year": 2028},
    {"id": "SO_Goal",  "label": "Simons Observatory (Goal)",                "sigma": 0.050, "year": 2030},
    {"id": "CMB_S4",   "label": "CMB-S4 (de-lensed, 1-sigma)",              "sigma": 0.030, "year": 2038},
    {"id": "CMB_HD",   "label": "CMB-HD (ultimate ground, 1-sigma)",        "sigma": 0.014, "year": 2048},
]

def classify_tier(z_sigma: float) -> str:
    if z_sigma < 1.0:
        return "<1σ undetectable"
    elif z_sigma < 2.0:
        return "1–2σ marginal"
    elif z_sigma < 3.0:
        return "2–3σ exclusion"
    elif z_sigma < 5.0:
        return ">=3σ evidence"
    else:
        return ">=5σ discovery"

def run_part1():
    rows = []
    for r in RELICS:
        if r.get("upper_bound"):
            dneff_std = 1.0e-3  # conservative ceiling (actual << 1e-3)
            dneff_3044_div = dneff_std / SCALE_3044_OVER_3
            dneff_3044_mul = dneff_std * SCALE_3044_OVER_3
        else:
            dneff_std = PREFACTOR_1075 * r["g_eff"]
            dneff_3044_div = dneff_std / SCALE_3044_OVER_3
            dneff_3044_mul = dneff_std * SCALE_3044_OVER_3

        exp_results = {}
        for exp in EXPERIMENTS:
            sig = exp["sigma"]
            z_std = dneff_std / sig
            z_ref = r["paper_ref"] / sig
            z_div = dneff_3044_div / sig
            z_mul = dneff_3044_mul / sig
            p_one_sided = float(stats.norm.sf(z_std))
            exp_results[exp["id"]] = {
                "sigma": sig,
                "z_exact_1075": round(z_std, 4),
                "z_paper_ref": round(z_ref, 4),
                "z_3044_div": round(z_div, 4),
                "z_3044_mul": round(z_mul, 4),
                "p_one_sided_1075": p_one_sided,
                "tier_1075": classify_tier(z_std),
                "tier_paper_ref": classify_tier(z_ref),
                "tier_3044_div": classify_tier(z_div),
                "tier_3044_mul": classify_tier(z_mul),
            }

        rows.append({
            "id": r["id"],
            "name": r["name"],
            "g_eff": r["g_eff"],
            "is_upper_bound": bool(r.get("upper_bound", False)),
            "dneff_exact_1075": round(dneff_std, 6),
            "dneff_paper_ref": r["paper_ref"],
            "dneff_3044_div": round(dneff_3044_div, 6),
            "dneff_3044_mul": round(dneff_3044_mul, 6),
            "experiments": exp_results,
        })

    # Explicitly quantify Defect 3 from W40-A10
    defect3_check = {
        "claimed_hook": "ΔN_eff = 0.027–0.141 (CMB-S4 4.7σ hook)",
        "lower_edge_dneff": round(PREFACTOR_1075 * 1.0, 4),
        "lower_edge_cmb_s4_sigma": round((PREFACTOR_1075 * 1.0) / 0.030, 3),
        "lower_edge_cmb_s4_tier": classify_tier((PREFACTOR_1075 * 1.0) / 0.030),
        "lower_edge_cmb_hd_sigma": round((PREFACTOR_1075 * 1.0) / 0.014, 3),
        "lower_edge_cmb_hd_tier": classify_tier((PREFACTOR_1075 * 1.0) / 0.014),
        "upper_edge_dneff": round(PREFACTOR_1075 * 5.25, 4),
        "upper_edge_cmb_s4_sigma": round((PREFACTOR_1075 * 5.25) / 0.030, 3),
        "upper_edge_cmb_s4_tier": classify_tier((PREFACTOR_1075 * 5.25) / 0.030),
        "upper_edge_cmb_hd_sigma": round((PREFACTOR_1075 * 5.25) / 0.014, 3),
        "upper_edge_cmb_hd_tier": classify_tier((PREFACTOR_1075 * 5.25) / 0.014),
    }

    return {
        "prefactor_1075_10675": round(PREFACTOR_1075, 8),
        "n_eff_sm_exact": N_EFF_SM_EXACT,
        "scale_3044_over_3": round(SCALE_3044_OVER_3, 6),
        "relics": rows,
        "defect3_audit": defect3_check,
    }


# ==============================================================================
# PART 2: 9-OBSERVABLE CORRELATED FISHER MATRIX (E1–E4: 2028, 2034, 2041, 2050)
# ==============================================================================

PARAMS = [
    "n_s",          # 0: scalar spectral index
    "dN_eff",       # 1: extra relativistic d.o.f.
    "r",            # 2: tensor-to-scalar ratio
    "n_T",          # 3: tensor spectral tilt
    "alpha_s",      # 4: running of scalar spectral index
    "sum_m_nu",     # 5: neutrino mass sum [eV]
    "log10_sig_SI", # 6: log10(sigma_SI / cm^2), DM direct detection floor
    "log10_OmGW",   # 7: log10(Omega_GW h^2), SGWB amplitude at pivot
    "f_NL_loc",     # 8: local primordial non-Gaussianity
]

CHANNEL_PROVENANCE = [
    {"param": "n_s",          "tag": "[Literature Benchmark]",        "basis": "Planck18 -> SO -> CMB-S4 -> CMB-HD 1D marginalized forecasts"},
    {"param": "dN_eff",       "tag": "[Literature Benchmark]",        "basis": "Planck18 (0.17) -> SO (0.05) -> CMB-S4 (0.030) -> CMB-HD (0.014)"},
    {"param": "r",            "tag": "[Literature Benchmark]",        "basis": "BK18/Planck -> SO/BICEP -> LiteBIRD/CMB-S4 -> CMB-HD/PICO"},
    {"param": "n_T",          "tag": "[Literature Benchmark]",        "basis": "Single-band CMB/GW tilt limits (k_* = 0.05 Mpc^-1)"},
    {"param": "alpha_s",      "tag": "[Literature Benchmark]",        "basis": "Planck18 -> Euclid/DESI -> CMB-S4 -> CMB-HD/21cm"},
    {"param": "sum_m_nu",     "tag": "[Literature Benchmark]",        "basis": "Planck+BAO -> Euclid/DESI -> CMB-S4+DESI-II -> CMB-HD+MegaMapper"},
    {"param": "log10_sig_SI", "tag": "[Literature Benchmark]",        "basis": "LZ/XENONnT -> XLZD/Darwin -> neutrino fog floor (~10^-48 cm^2)"},
    {"param": "log10_OmGW",   "tag": "[Literature Benchmark]",        "basis": "PTA/LVK O4 -> O5/PTA20 -> ET/CE/SKA -> LISA/DECIGO-class"},
    {"param": "f_NL_loc",     "tag": "[Literature Benchmark]",        "basis": "Planck18 -> SPHEREx/Rubin -> MegaMapper/DESI-II -> 21cm/CMB-HD"},
    {"param": "(n_s, dN_eff) corr",  "tag": "[Coupled Multi-Sector Synthesis]", "basis": "Off-diagonal damping-tail correlation across CMB+BAO+LSS epochs"},
    {"param": "(r, n_T) corr",       "tag": "[Coupled Multi-Sector Synthesis]", "basis": "Multi-scale lever-arm correlation (CMB B-mode + LISA/ET/PTA)"},
    {"param": "9D joint Stealth Floor", "tag": "[Coupled Multi-Sector Synthesis]", "basis": "Joint correlated 9D Fisher ellipsoid volume & shrinkage over 1D product"},
]

# 1D marginalized 1-sigma uncertainties at each epoch (literature-anchored order of magnitude)
EPOCHS = {
    "E1_2028": {
        "year": 2028,
        "sigma_marg": np.array([
            0.0040,   # n_s
            0.0700,   # dN_eff (SO Baseline / ACT+SPT era)
            0.0200,   # r
            0.3500,   # n_T
            0.0065,   # alpha_s
            0.0800,   # sum_m_nu [eV]
            0.6000,   # log10_sig_SI (1-sigma dex equiv around frontier)
            0.5000,   # log10_OmGW
            5.0000,   # f_NL_loc
        ]),
        "corr_pairs": {
            (0, 1):  0.72,   # (n_s, dN_eff)
            (2, 3): -0.82,   # (r, n_T)
            (0, 4):  0.30,   # (n_s, alpha_s)
            (1, 5):  0.35,   # (dN_eff, sum_m_nu)
            (1, 7):  0.22,   # (dN_eff, log10_OmGW)
            (3, 7):  0.38,   # (n_T, log10_OmGW)
            (2, 8): -0.18,   # (r, f_NL_loc)
        },
    },
    "E2_2034": {
        "year": 2034,
        "sigma_marg": np.array([
            0.0028,   # n_s
            0.0500,   # dN_eff (SO Goal)
            0.0050,   # r
            0.2200,   # n_T
            0.0040,   # alpha_s
            0.0450,   # sum_m_nu [eV]
            0.4000,   # log10_sig_SI
            0.3500,   # log10_OmGW
            2.5000,   # f_NL_loc
        ]),
        "corr_pairs": {
            (0, 1):  0.65,
            (2, 3): -0.76,
            (0, 4):  0.27,
            (1, 5):  0.32,
            (1, 7):  0.20,
            (3, 7):  0.35,
            (2, 8): -0.16,
        },
    },
    "E3_2041": {
        "year": 2041,
        "sigma_marg": np.array([
            0.0019,   # n_s
            0.0300,   # dN_eff (CMB-S4)
            0.0010,   # r (LiteBIRD + CMB-S4)
            0.1100,   # n_T
            0.0025,   # alpha_s
            0.0200,   # sum_m_nu [eV]
            0.2500,   # log10_sig_SI (XLZD / near neutrino fog)
            0.2200,   # log10_OmGW (ET/CE + SKA)
            1.0000,   # f_NL_loc
        ]),
        "corr_pairs": {
            (0, 1):  0.52,
            (2, 3): -0.62,
            (0, 4):  0.22,
            (1, 5):  0.26,
            (1, 7):  0.16,
            (3, 7):  0.28,
            (2, 8): -0.12,
        },
    },
    "E4_2050": {
        "year": 2050,
        "sigma_marg": np.array([
            0.0012,   # n_s
            0.0140,   # dN_eff (CMB-HD)
            0.0005,   # r (CMB-HD / PICO)
            0.0550,   # n_T (CMB-HD + LISA/DECIGO-class)
            0.0015,   # alpha_s
            0.0120,   # sum_m_nu [eV]
            0.1800,   # log10_sig_SI (neutrino fog boundary)
            0.1200,   # log10_OmGW (LISA/muAres/SKA)
            0.4000,   # f_NL_loc (MegaMapper / 21cm)
        ]),
        "corr_pairs": {
            (0, 1):  0.38,
            (2, 3): -0.48,
            (0, 4):  0.16,
            (1, 5):  0.20,
            (1, 7):  0.12,
            (3, 7):  0.22,
            (2, 8): -0.08,
        },
    },
}

def build_corr_matrix(n: int, corr_pairs: dict) -> np.ndarray:
    R = np.eye(n, dtype=float)
    for (i, j), val in corr_pairs.items():
        R[i, j] = val
        R[j, i] = val
    return R

def run_part2():
    n = len(PARAMS)
    results = {}
    vol_1d_e1 = None
    vol_corr_e1 = None

    for key, spec in EPOCHS.items():
        sig = spec["sigma_marg"]
        R_full = build_corr_matrix(n, spec["corr_pairs"])
        eigvals = np.linalg.eigvalsh(R_full)
        is_pd = bool(np.all(eigvals > 0.0))
        assert is_pd, f"Correlation matrix for {key} is not positive definite! min eig={eigvals.min()}"

        D = np.diag(sig)
        C = D @ R_full @ D
        F = np.linalg.inv(C)

        # Conditional (unmarginalized) errors: 1/sqrt(F_ii)
        sig_cond = 1.0 / np.sqrt(np.diag(F))
        degradation_factor = sig / sig_cond

        # Ellipsoid volumes (up to identical unit-sphere constant omega_n)
        vol_1d_marg = float(np.prod(sig))
        det_R_full = float(np.linalg.det(R_full))
        vol_corr = vol_1d_marg * math.sqrt(det_R_full)
        vol_1d_cond = float(np.prod(sig_cond))

        if vol_1d_e1 is None:
            vol_1d_e1 = vol_1d_marg
            vol_corr_e1 = vol_corr

        # Specific pair isolation
        rho_ns_neff = spec["corr_pairs"][(0, 1)]
        rho_r_nt = spec["corr_pairs"][(2, 3)]

        # 2D area shrinkages
        shrink_ns_neff_2d = 1.0 - math.sqrt(1.0 - rho_ns_neff ** 2)
        shrink_r_nt_2d = 1.0 - math.sqrt(1.0 - rho_r_nt ** 2)

        # Only those two pairs in 9D
        R_two_pairs = build_corr_matrix(n, {(0, 1): rho_ns_neff, (2, 3): rho_r_nt})
        det_R_two = float(np.linalg.det(R_two_pairs))
        shrink_two_pairs_9d = 1.0 - math.sqrt(det_R_two)

        # Full 9D shrinkage vs independent 1D marginalized product
        shrink_full_9d = 1.0 - math.sqrt(det_R_full)
        # Residual shrinkage from secondary correlations beyond the 2 primary pairs
        shrink_secondary_marginal = shrink_full_9d - shrink_two_pairs_9d
        # Effective per-axis linear shrinkage
        linear_shrink_full = 1.0 - (det_R_full ** (1.0 / (2.0 * n)))

        # Total volume eliminated relative to E1 (2028)
        elim_vs_e1_1d = 1.0 - (vol_1d_marg / vol_1d_e1)
        elim_vs_e1_corr = 1.0 - (vol_corr / vol_corr_e1)
        # Also compare correlated volume at Ek directly to E1 1D-marg volume
        elim_corr_vs_e1_1d = 1.0 - (vol_corr / vol_1d_e1)

        # Exact ratio: (V_1D_marg - V_corr) / V_1D_marg = shrink_full_9d
        # And inflation factor of marginalized vs conditional volume = 1/sqrt(det R)
        cond_inflation_factor = 1.0 / math.sqrt(det_R_full)

        results[key] = {
            "year": spec["year"],
            "is_positive_definite": is_pd,
            "min_eigenvalue_R": round(float(eigvals.min()), 6),
            "det_R_full": round(det_R_full, 6),
            "sqrt_det_R_full": round(math.sqrt(det_R_full), 6),
            "rho_ns_dNeff": rho_ns_neff,
            "rho_r_nT": rho_r_nt,
            "shrink_2d_ns_dNeff": round(shrink_ns_neff_2d, 6),
            "shrink_2d_r_nT": round(shrink_r_nt_2d, 6),
            "shrink_9d_two_pairs_only": round(shrink_two_pairs_9d, 6),
            "shrink_9d_full_vs_1D_marg": round(shrink_full_9d, 6),
            "shrink_9d_secondary_incremental": round(shrink_secondary_marginal, 6),
            "linear_shrink_per_axis": round(linear_shrink_full, 6),
            "vol_1d_marg_over_e1": round(vol_1d_marg / vol_1d_e1, 10),
            "vol_corr_over_e1": round(vol_corr / vol_corr_e1, 10),
            "elim_vs_e1_1d_only": round(elim_vs_e1_1d, 10),
            "elim_vs_e1_corr_9d": round(elim_vs_e1_corr, 10),
            "elim_corr_vs_e1_1d": round(elim_corr_vs_e1_1d, 10),
            "cond_to_marg_volume_inflation": round(cond_inflation_factor, 4),
            "marginal_errors": {PARAMS[i]: float(sig[i]) for i in range(n)},
            "conditional_errors": {PARAMS[i]: round(float(sig_cond[i]), 6) for i in range(n)},
            "degradation_factors": {PARAMS[i]: round(float(degradation_factor[i]), 4) for i in range(n)},
        }

    return {
        "params": PARAMS,
        "channel_provenance": CHANNEL_PROVENANCE,
        "epochs": results,
    }


def main():
    part1 = run_part1()
    part2 = run_part2()

    payload = {
        "audit_id": "W41-A7",
        "date": "2026-12-22",
        "part1_dneff_tiering": part1,
        "part2_stealth_floor_9d": part2,
    }

    out_json = OUT_DIR / "w41_a7_results.json"
    out_json.write_text(json.dumps(payload, indent=2))

    # Print crisp summary ledger to stdout
    print("=== PART 1: EXACT DELTA N_eff TIERING (g_*s=106.75, norm=10.75) ===")
    print(f"Prefactor (4/7)*(10.75/106.75)^(4/3) = {part1['prefactor_1075_10675']:.8f}")
    print(f"N_eff^SM = {part1['n_eff_sm_exact']}  (3.044/3 = {part1['scale_3044_over_3']:.6f})\n")
    hdr = f"{'Relic':<34} {'10.75':>7} {'Ref':>6} {'S4(0.030)':>18} {'HD(0.014)':>18} {'SO_G(0.05)':>18} {'P18(0.17)':>18}"
    print(hdr)
    print("-" * len(hdr))
    for r in part1["relics"]:
        s4 = r["experiments"]["CMB_S4"]
        hd = r["experiments"]["CMB_HD"]
        so = r["experiments"]["SO_Goal"]
        p18 = r["experiments"]["Planck18"]
        prefix = "<=" if r["is_upper_bound"] else "  "
        print(
            f"{r['name']:<34} {prefix}{r['dneff_exact_1075']:>5.4f} {r['dneff_paper_ref']:>6.4f} "
            f"{s4['z_exact_1075']:>4.2f}σ {s4['tier_1075']:<12} "
            f"{hd['z_exact_1075']:>4.2f}σ {hd['tier_1075']:<12} "
            f"{so['z_exact_1075']:>4.2f}σ {so['tier_1075']:<12} "
            f"{p18['z_exact_1075']:>4.2f}σ {p18['tier_1075']:<12}"
        )

    print("\n--- DEFECT 3 AUDIT ---")
    print(json.dumps(part1["defect3_audit"], indent=2))

    print("\n=== PART 2: 9D CORRELATED FISHER STEALTH FLOOR (E1–E4) ===")
    hdr2 = f"{'Epoch':<8} {'det(R)':>8} {'sqrt(det)':>9} {'Shr(ns,N)':>9} {'Shr(r,nT)':>9} {'Shr(2p)':>8} {'Shr(9D)':>8} {'Elim(1D)':>12} {'Elim(9D)':>12} {'MinEig':>7}"
    print(hdr2)
    print("-" * len(hdr2))
    for k, v in part2["epochs"].items():
        print(
            f"{k:<8} {v['det_R_full']:>8.4f} {v['sqrt_det_R_full']:>9.4f} "
            f"{v['shrink_2d_ns_dNeff']*100:>8.2f}% {v['shrink_2d_r_nT']*100:>8.2f}% "
            f"{v['shrink_9d_two_pairs_only']*100:>7.2f}% {v['shrink_9d_full_vs_1D_marg']*100:>7.2f}% "
            f"{v['elim_vs_e1_1d_only']*100:>11.6f}% {v['elim_vs_e1_corr_9d']*100:>11.6f}% "
            f"{v['min_eigenvalue_R']:>7.4f}"
        )
    print(f"\nSaved full JSON results to: {out_json}")

if __name__ == "__main__":
    main()
