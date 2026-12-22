#!/usr/bin/env python3
"""
Wave 42 Track A7: 2028-2050 Correlated Multi-Messenger Forecast Matrix
Models M1-M6 across 4 epochs (2028, 2034, 2041, 2050) and 6 observable channels:
  - CMB r (SO / LiteBIRD / CMB-S4)
  - CMB Delta N_eff (SO / CMB-S4 / CMB-HD)
  - Direct Detection sigma_SI (LZ / XLZD / nu-fog)
  - Collider BR(h -> inv) (LHC / HL-LHC / FCC-ee/hh proxy)
  - Axion haloscope (ADMX / MADMAX / ALPHA-plasma)
  - 0nu beta beta / LFV (nEXO / LEGEND-1000 / MEG-II / Mu2e)

Explicitly separates [Literature Benchmark] 1D sensitivities from
[Coupled Synthesis] correlated CMB (n_s, r, Delta N_eff) Fisher block.
"""

import json
import math
import time
import numpy as np
from scipy import linalg

# ---------------------------------------------------------------------------
# Physical constants (GeV, cm)
# ---------------------------------------------------------------------------
HBAR_C_GEV_CM = 1.973269804e-14  # GeV * cm
M_HIGGS = 125.25                 # GeV
V_EW = 246.22                    # GeV
M_NUCLEON = 0.9389187            # GeV
F_N = 0.30                       # Scalar-nucleon coupling (literature std)
GAMMA_H_SM = 4.07e-3             # GeV (SM Higgs total width)

# ---------------------------------------------------------------------------
# Helper physics functions
# ---------------------------------------------------------------------------
def sigma_si_singlet(lam_hs: float, m_s: float) -> float:
    """Tree-level spin-independent Higgs-portal cross section in cm^2."""
    mu_n = (M_NUCLEON * m_s) / (M_NUCLEON + m_s)
    sigma_gev2 = (lam_hs ** 2 * F_N ** 2 * mu_n ** 2 * M_NUCLEON ** 2) / (
        math.pi * M_HIGGS ** 4 * m_s ** 2
    )
    return sigma_gev2 * (HBAR_C_GEV_CM ** 2)


def br_h_inv_singlet(lam_hs: float, m_s: float) -> float:
    """Higgs invisible branching ratio for real scalar singlet S (m_S < m_h/2)."""
    if 2.0 * m_s >= M_HIGGS:
        return 0.0
    beta = math.sqrt(1.0 - (4.0 * m_s ** 2) / (M_HIGGS ** 2))
    gamma_inv = (lam_hs ** 2 * V_EW ** 2) / (32.0 * math.pi * M_HIGGS) * beta
    return gamma_inv / (GAMMA_H_SM + gamma_inv)


def axion_mass_uev(f_a_gev: float) -> float:
    """QCD axion mass in micro-eV."""
    return 5.7e12 / f_a_gev


def axion_freq_ghz(m_a_uev: float) -> float:
    """Photon frequency in GHz corresponding to m_a in micro-eV."""
    # 1 eV = 2.417989e14 Hz -> 1 ueV = 0.2417989 GHz
    return 0.2417989242 * m_a_uev


# ---------------------------------------------------------------------------
# Epoch definitions: [Literature Benchmark] 1-sigma sensitivities
# ---------------------------------------------------------------------------
EPOCHS = [2028, 2034, 2041, 2050]

# CMB 1-sigma marginalized errors (r, n_s, Delta N_eff)
CMB_SIGMA = {
    2028: {"r": 1.80e-3, "n_s": 3.20e-3, "dNeff": 0.060, "label": "SO+BICEP/Keck"},
    2034: {"r": 7.00e-4, "n_s": 2.40e-3, "dNeff": 0.035, "label": "LiteBIRD+SO"},
    2041: {"r": 4.00e-4, "n_s": 1.80e-3, "dNeff": 0.025, "label": "LiteBIRD+CMB-S4"},
    2050: {"r": 2.50e-4, "n_s": 1.20e-3, "dNeff": 0.014, "label": "CMB-S4+CMB-HD"},
}

# CMB correlation matrix R for (n_s, r, Delta N_eff) [Coupled Synthesis]
# Physically motivated: Silk damping tail drives strong positive rho(n_s, dNeff)
CMB_CORR = {
    2028: np.array([
        [ 1.00, -0.10,  0.55],
        [-0.10,  1.00,  0.08],
        [ 0.55,  0.08,  1.00],
    ]),
    2034: np.array([
        [ 1.00, -0.12,  0.60],
        [-0.12,  1.00,  0.09],
        [ 0.60,  0.09,  1.00],
    ]),
    2041: np.array([
        [ 1.00, -0.15,  0.65],
        [-0.15,  1.00,  0.10],
        [ 0.65,  0.10,  1.00],
    ]),
    2050: np.array([
        [ 1.00, -0.18,  0.70],
        [-0.18,  1.00,  0.12],
        [ 0.70,  0.12,  1.00],
    ]),
}

# Direct Detection 90% CL upper limits (cm^2) at representative masses
DD_UL90 = {
    2028: {"m60": 2.0e-48, "m500": 8.0e-48, "label": "LZ/XENONnT"},
    2034: {"m60": 5.0e-49, "m500": 2.0e-48, "label": "XLZD-Phase1"},
    2041: {"m60": 2.0e-49, "m500": 8.0e-49, "label": "XLZD-Full"},
    2050: {"m60": 1.0e-49, "m500": 4.0e-49, "label": "nu-Fog-Floor"},
}

# Collider BR(h -> inv) 95% CL upper limits
COLL_UL95 = {
    2028: {"ul": 0.080,  "label": "LHC-Run3"},
    2034: {"ul": 0.025,  "label": "HL-LHC"},
    2041: {"ul": 0.019,  "label": "HL-LHC-Comb"},
    2050: {"ul": 0.0026, "label": "FCC-ee/hh-proxy"},
}

# Axion haloscope coverage fraction & benchmark SNR for post-inflationary KSVZ target
# f_a in [1.1e10, 2.2e11] GeV -> m_a in [25.9, 518.2] ueV -> nu in [6.26, 125.3] GHz
# Target representative KSVZ benchmark: f_a = 5.0e10 GeV (m_a = 114 ueV, nu = 27.6 GHz)
AXION_BENCH = {
    2028: {"cov_frac": 0.08, "snr_ksvz_rep": 0.6, "snr_dfsz_rep": 0.25, "label": "ADMX/CAPP"},
    2034: {"cov_frac": 0.32, "cov_dfsz": 0.12, "snr_ksvz_rep": 4.2, "snr_dfsz_rep": 1.6, "label": "MADMAX-P1/ALPHA"},
    2041: {"cov_frac": 0.68, "cov_dfsz": 0.40, "snr_ksvz_rep": 7.5, "snr_dfsz_rep": 3.8, "label": "MADMAX+ALPHA-Full"},
    2050: {"cov_frac": 0.90, "cov_dfsz": 0.72, "snr_ksvz_rep": 10.0, "snr_dfsz_rep": 5.5, "label": "Plasma-Haloscope-2050"},
}

# 0nu beta beta effective Majorana mass m_bb 90% CL sensitivity (meV)
# and LFV BR(mu -> e gamma) / CR(mu->e, N) 90% CL sensitivity
ZERO_NUBB_UL90_MEV = {
    2028: {"m_bb": 60.0, "label": "KamLAND-Zen800/LEGEND-200"},
    2034: {"m_bb": 18.0, "label": "LEGEND-1000/nEXO-P1"},
    2041: {"m_bb": 10.0, "label": "nEXO-Full"},
    2050: {"m_bb": 5.0,  "label": "Ton-scale-0nbb"},
}

LFV_MUE_CONV_UL90 = {
    2028: {"cr": 1.0e-14, "label": "Mu2e-early"},
    2034: {"cr": 8.0e-17, "label": "Mu2e/COMET-II"},
    2041: {"cr": 1.0e-17, "label": "Mu2e-II"},
    2050: {"cr": 1.0e-18, "label": "NextGen-LFV"},
}

# ---------------------------------------------------------------------------
# Six Benchmark Models (M1 - M6)
# Fiducial reference for CMB (n_s, r, Delta N_eff): (0.9649, 0.0, 0.0)
# ---------------------------------------------------------------------------
N_S_FID = 0.9649

# Compute exact singlet portal observables
M1_SIGMA_SI = sigma_si_singlet(lam_hs=0.055, m_s=500.0)   # Off-funnel thermal WIMP (~2.9e-45 cm^2)
M1_BR_INV   = br_h_inv_singlet(lam_hs=0.055, m_s=500.0)   # 0.0 (kinematically closed)

M2_SIGMA_SI = sigma_si_singlet(lam_hs=0.0012, m_s=60.0)   # Higgs-funnel metastable WIMP
M2_BR_INV   = br_h_inv_singlet(lam_hs=0.0012, m_s=60.0)   # tiny BR(h->inv)

M3_SIGMA_SI = sigma_si_singlet(lam_hs=1.0e-11, m_s=100.0) # Non-thermal FIMP
M3_BR_INV   = br_h_inv_singlet(lam_hs=1.0e-11, m_s=100.0) # 0.0 (kinematically closed)

M4_SIGMA_SI = sigma_si_singlet(lam_hs=1.0e-11, m_s=100.0) # Deep stealth FIMP
M4_BR_INV   = br_h_inv_singlet(lam_hs=1.0e-11, m_s=100.0) # 0.0

M6_SIGMA_SI = sigma_si_singlet(lam_hs=0.035, m_s=500.0)   # Thermal singlet + resonant seesaw
M6_BR_INV   = br_h_inv_singlet(lam_hs=0.035, m_s=500.0)   # 0.0

# Starobinsky R^2: n_s ≈ 1 - 2/N ≈ 0.9650 (N=57), r ≈ 12/N^2 ≈ 3.7e-3
# Palatini/alpha-attractor (r=1e-5): n_s ≈ 0.9649, r = 1.0e-5
MODELS = {
    "M1": {
        "name": "Starobinsky R^2 + Thermal Singlet WIMP (off-funnel)",
        "category": "Excluded/Ruled-Out Baseline",
        "params": {"m_S_GeV": 500.0, "lam_HS": 0.055, "r": 3.70e-3, "n_s": 0.9650, "dNeff": 0.003},
        "sigma_SI_cm2": M1_SIGMA_SI,
        "br_h_inv": M1_BR_INV,
        "dd_mass_key": "m500",
        "axion_active": False,
        "m_bb_meV": 0.0,
        "cr_mue": 0.0,
        "nu_channel_note": "No active seesaw enhancement (m_bb ~ 0)",
    },
    "M2": {
        "name": "Starobinsky R^2 + Higgs-Funnel Metastable WIMP (m_S ~ 60 GeV)",
        "category": "Narrow Funnel Survival",
        "params": {"m_S_GeV": 60.0, "lam_HS": 0.0012, "r": 3.70e-3, "n_s": 0.9650, "dNeff": 0.003},
        "sigma_SI_cm2": M2_SIGMA_SI,
        "br_h_inv": M2_BR_INV,
        "dd_mass_key": "m60",
        "axion_active": False,
        "m_bb_meV": 0.0,
        "cr_mue": 0.0,
        "nu_channel_note": "No active seesaw enhancement",
    },
    "M3": {
        "name": "Starobinsky R^2 + Non-Thermal FIMP (lam_HS ~ 1e-11)",
        "category": "Surviving Minimal-EFT Bypass (CMB-testable)",
        "params": {"m_S_GeV": 100.0, "lam_HS": 1.0e-11, "r": 3.70e-3, "n_s": 0.9650, "dNeff": 0.003},
        "sigma_SI_cm2": M3_SIGMA_SI,
        "br_h_inv": M3_BR_INV,
        "dd_mass_key": "m60",
        "axion_active": False,
        "m_bb_meV": 0.0,
        "cr_mue": 0.0,
        "nu_channel_note": "No active seesaw enhancement",
    },
    "M4": {
        "name": "Palatini/alpha-Attractor (r = 1e-5) + Non-Thermal FIMP",
        "category": "Deep Stealth Floor",
        "params": {"m_S_GeV": 100.0, "lam_HS": 1.0e-11, "r": 1.0e-5, "n_s": 0.9649, "dNeff": 0.003},
        "sigma_SI_cm2": M4_SIGMA_SI,
        "br_h_inv": M4_BR_INV,
        "dd_mass_key": "m60",
        "axion_active": False,
        "m_bb_meV": 0.0,
        "cr_mue": 0.0,
        "nu_channel_note": "No active seesaw enhancement",
    },
    "M5": {
        "name": "Post-Inflationary PQ Axion (f_a in [1.1e10, 2.2e11] GeV, N_DW=1) + Seesaw",
        "category": "Surviving Minimal-EFT Bypass (Axion+CMB)",
        "params": {
            "f_a_range_GeV": [1.1e10, 2.2e11],
            "f_a_rep_GeV": 5.0e10,
            "m_a_rep_ueV": axion_mass_uev(5.0e10),
            "freq_rep_GHz": axion_freq_ghz(axion_mass_uev(5.0e10)),
            "N_DW": 1,
            "r": 3.70e-3,
            "n_s": 0.9650,
            "dNeff": 0.027,  # Thermal axion decoupling relic contribution
        },
        "sigma_SI_cm2": 0.0,
        "br_h_inv": 0.0,
        "dd_mass_key": "m60",
        "axion_active": True,
        "m_bb_meV": 3.0,   # Normal hierarchy Type-I seesaw benchmark
        "cr_mue": 0.0,
        "nu_channel_note": "NH Type-I seesaw m_bb ~ 3.0 meV (below ton-scale 5 meV 90% CL)",
    },
    "M6": {
        "name": "Low-Scale Resonant Seesaw (M_1 ~ 10 TeV) + Thermal Singlet",
        "category": "Surviving Minimal-EFT Bypass (DD+LFV+CMB)",
        "params": {"M_1_GeV": 1.0e4, "m_S_GeV": 500.0, "lam_HS": 0.035, "r": 3.70e-3, "n_s": 0.9650, "dNeff": 0.004},
        "sigma_SI_cm2": M6_SIGMA_SI,
        "br_h_inv": M6_BR_INV,
        "dd_mass_key": "m500",
        "axion_active": False,
        "m_bb_meV": 15.0,  # Inverted hierarchy / resonant low-scale seesaw benchmark
        "cr_mue": 2.0e-16, # Resonant/quasi-Dirac enhanced LFV (theta^2 ~ 1e-6); canonical Type-I is ~1e-30
        "nu_channel_note": "IH m_bb ~ 15 meV + resonant-enhanced CR(mu->e) ~ 2e-16 (canonical Type-I unobservable)",
    },
}


def compute_cmb_fisher_block(epoch: int):
    """Return 3x3 covariance, Fisher matrix, and volume ratio vs uncorrelated."""
    s = CMB_SIGMA[epoch]
    sig_vec = np.array([s["n_s"], s["r"], s["dNeff"]], dtype=float)
    R = CMB_CORR[epoch]
    C = np.outer(sig_vec, sig_vec) * R
    F = linalg.inv(C)
    # Volume ratio of correlated 1-sigma ellipsoid to uncorrelated product box
    # vol_corr / vol_uncorr = sqrt(det(R))
    vol_ratio = math.sqrt(max(float(linalg.det(R)), 0.0))
    return C, F, sig_vec, vol_ratio


def run_analysis():
    t0 = time.perf_counter()
    results = {
        "metadata": {
            "wave": "W42-A7",
            "date": "2026-12-22",
            "epochs": EPOCHS,
            "attribution_tags": ["[Literature Benchmark]", "[Coupled Synthesis]"],
            "w41_a7_context_2050_9d_vol_ratio": 0.255,
            "axion_band_m_a_ueV": [axion_mass_uev(2.2e11), axion_mass_uev(1.1e10)],
            "axion_band_freq_GHz": [axion_freq_ghz(axion_mass_uev(2.2e11)), axion_freq_ghz(axion_mass_uev(1.1e10))],
        },
        "cmb_fisher_blocks": {},
        "matrix": {},
        "testability_summary": {},
    }

    for ep in EPOCHS:
        C, F, sig_vec, vol_ratio = compute_cmb_fisher_block(ep)
        results["cmb_fisher_blocks"][str(ep)] = {
            "sigma_n_s": CMB_SIGMA[ep]["n_s"],
            "sigma_r": CMB_SIGMA[ep]["r"],
            "sigma_dNeff": CMB_SIGMA[ep]["dNeff"],
            "corr_matrix": CMB_CORR[ep].tolist(),
            "fisher_3x3_vol_ratio": round(vol_ratio, 4),
            "label": CMB_SIGMA[ep]["label"],
            "tag": "[Coupled Synthesis]",
        }

    for mkey, m in MODELS.items():
        results["matrix"][mkey] = {
            "name": m["name"],
            "category": m["category"],
            "sigma_SI_cm2": m["sigma_SI_cm2"],
            "br_h_inv": m["br_h_inv"],
            "epochs": {},
        }
        for ep in EPOCHS:
            # 1. CMB observables [Literature Benchmark] 1D SNR
            sig_r = CMB_SIGMA[ep]["r"]
            sig_ns = CMB_SIGMA[ep]["n_s"]
            sig_neff = CMB_SIGMA[ep]["dNeff"]

            r_val = m["params"]["r"]
            ns_val = m["params"]["n_s"]
            dneff_val = m["params"]["dNeff"]

            snr_r_1d = r_val / sig_r
            snr_ns_1d = (ns_val - N_S_FID) / sig_ns
            snr_dneff_1d = dneff_val / sig_neff

            # 2. CMB correlated (n_s, r, dNeff) Fisher block [Coupled Synthesis]
            _, F_cmb, _, _ = compute_cmb_fisher_block(ep)
            dtheta = np.array([ns_val - N_S_FID, r_val, dneff_val], dtype=float)
            snr2_cmb_corr = float(dtheta.T @ F_cmb @ dtheta)
            snr_cmb_corr = math.sqrt(max(snr2_cmb_corr, 0.0))
            snr_cmb_uncorr = math.sqrt(snr_ns_1d ** 2 + snr_r_1d ** 2 + snr_dneff_1d ** 2)

            # 3. Direct Detection [Literature Benchmark] (1sigma = UL90 / 1.64485)
            dd_ul90 = DD_UL90[ep][m["dd_mass_key"]]
            dd_1sig = dd_ul90 / 1.6448536
            snr_dd = m["sigma_SI_cm2"] / dd_1sig if m["sigma_SI_cm2"] > 0 else 0.0

            # 4. Collider BR(h->inv) [Literature Benchmark] (1sigma = UL95 / 1.95996)
            coll_ul95 = COLL_UL95[ep]["ul"]
            coll_1sig = coll_ul95 / 1.959964
            snr_coll = m["br_h_inv"] / coll_1sig if m["br_h_inv"] > 0 else 0.0

            # 5. Axion haloscope [Literature Benchmark]
            if m["axion_active"]:
                snr_axion = AXION_BENCH[ep]["snr_ksvz_rep"]
                axion_cov = AXION_BENCH[ep]["cov_frac"]
            else:
                snr_axion = 0.0
                axion_cov = 0.0

            # 6. 0nu beta beta / LFV [Literature Benchmark]
            nbb_1sig = ZERO_NUBB_UL90_MEV[ep]["m_bb"] / 1.6448536
            snr_0nbb = m["m_bb_meV"] / nbb_1sig if m["m_bb_meV"] > 0 else 0.0
            lfv_1sig = LFV_MUE_CONV_UL90[ep]["cr"] / 1.6448536
            snr_lfv = m["cr_mue"] / lfv_1sig if m["cr_mue"] > 0 else 0.0
            snr_nu_lfv = math.sqrt(snr_0nbb ** 2 + snr_lfv ** 2)

            # Combined SNRs
            # Uncorrelated sum over all 6 observable channels (treating CMB 3D as uncorr)
            snr_total_uncorr = math.sqrt(
                snr_cmb_uncorr ** 2 + snr_dd ** 2 + snr_coll ** 2 + snr_axion ** 2 + snr_nu_lfv ** 2
            )
            # Coupled Synthesis: correlated CMB 3D block + independent non-CMB channels
            snr_total_coupled = math.sqrt(
                snr_cmb_corr ** 2 + snr_dd ** 2 + snr_coll ** 2 + snr_axion ** 2 + snr_nu_lfv ** 2
            )

            # Cap display clarity while preserving exact raw values
            results["matrix"][mkey]["epochs"][str(ep)] = {
                "channels": {
                    "CMB_r": {"snr": snr_r_1d, "tag": "[Literature Benchmark]"},
                    "CMB_dNeff": {"snr": snr_dneff_1d, "tag": "[Literature Benchmark]"},
                    "CMB_n_s_shift": {"snr": snr_ns_1d, "tag": "[Literature Benchmark]"},
                    "CMB_3D_correlated": {"snr": snr_cmb_corr, "uncorr_snr": snr_cmb_uncorr, "tag": "[Coupled Synthesis]"},
                    "DD_sigma_SI": {"snr": snr_dd, "tag": "[Literature Benchmark]"},
                    "Collider_BR_h_inv": {"snr": snr_coll, "tag": "[Literature Benchmark]"},
                    "Axion_Haloscope": {"snr": snr_axion, "band_cov_frac": axion_cov, "tag": "[Literature Benchmark]"},
                    "0nbb_LFV": {"snr": snr_nu_lfv, "snr_0nbb": snr_0nbb, "snr_lfv": snr_lfv, "tag": "[Literature Benchmark]"},
                },
                "snr_total_uncorr": snr_total_uncorr,
                "snr_total_coupled": snr_total_coupled,
                "cmb_corr_delta_pct": (
                    (snr_cmb_corr - snr_cmb_uncorr) / snr_cmb_uncorr * 100.0
                    if snr_cmb_uncorr > 0 else 0.0
                ),
            }

        snr_2050 = results["matrix"][mkey]["epochs"]["2050"]["snr_total_coupled"]
        if snr_2050 >= 5.0:
            status = "TESTABLE_>=5sigma_BY_2050"
        elif snr_2050 >= 2.0:
            status = "HINT_2-5sigma_BY_2050"
        else:
            status = "IRREDUCIBLE_STEALTH_FLOOR"
        results["testability_summary"][mkey] = {
            "name": m["name"],
            "snr_2028_coupled": round(results["matrix"][mkey]["epochs"]["2028"]["snr_total_coupled"], 3),
            "snr_2034_coupled": round(results["matrix"][mkey]["epochs"]["2034"]["snr_total_coupled"], 3),
            "snr_2041_coupled": round(results["matrix"][mkey]["epochs"]["2041"]["snr_total_coupled"], 3),
            "snr_2050_coupled": round(snr_2050, 3),
            "status_2050": status,
        }

    elapsed = time.perf_counter() - t0
    results["metadata"]["runtime_sec"] = round(elapsed, 4)

    out_path = "/working_dir/c_1976b4d579de6a93/w42_a7_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print dense summary for verification
    print(f"Runtime: {elapsed:.4f} s | Saved: {out_path}")
    print("\n--- CMB 3x3 Fisher Volume Ratio sqrt(det R) [Coupled Synthesis] ---")
    for ep in EPOCHS:
        b = results["cmb_fisher_blocks"][str(ep)]
        print(f"  {ep} ({b['label']}): vol_ratio={b['fisher_3x3_vol_ratio']:.4f} "
              f"(sigma_r={b['sigma_r']:.2e}, sigma_ns={b['sigma_n_s']:.2e}, sigma_dNeff={b['sigma_dNeff']:.3f})")

    print("\n--- Exact Singlet Portal Observables ---")
    for mk in ["M1", "M2", "M3", "M4", "M6"]:
        m = results["matrix"][mk]
        print(f"  {mk}: sigma_SI = {m['sigma_SI_cm2']:.3e} cm^2 | BR(h->inv) = {m['br_h_inv']:.3e}")

    print("\n--- Axion Band (N_DW=1, f_a in [1.1e10, 2.2e11] GeV) ---")
    mb = results["metadata"]["axion_band_m_a_ueV"]
    fb = results["metadata"]["axion_band_freq_GHz"]
    print(f"  m_a = [{mb[0]:.2f}, {mb[1]:.2f}] ueV | nu = [{fb[0]:.2f}, {fb[1]:.2f}] GHz")
    rep = MODELS["M5"]["params"]
    print(f"  Rep KSVZ target f_a = {rep['f_a_rep_GeV']:.1e} GeV -> m_a = {rep['m_a_rep_ueV']:.1f} ueV, nu = {rep['freq_rep_GHz']:.2f} GHz")

    print("\n--- 6x4 Coupled Multi-Messenger SNR Matrix [Coupled Synthesis] ---")
    header = f"{'Model':<6} | {'2028':>10} | {'2034':>10} | {'2041':>10} | {'2050':>10} | Status"
    print(header)
    print("-" * len(header) + "-" * 26)
    for mk in MODELS:
        ts = results["testability_summary"][mk]
        print(f"{mk:<6} | {ts['snr_2028_coupled']:>10.3f} | {ts['snr_2034_coupled']:>10.3f} | "
              f"{ts['snr_2041_coupled']:>10.3f} | {ts['snr_2050_coupled']:>10.3f} | {ts['status_2050']}")

    print("\n--- Per-Channel SNR Breakdown (2028 / 2050) ---")
    for mk in MODELS:
        c28 = results["matrix"][mk]["epochs"]["2028"]["channels"]
        c50 = results["matrix"][mk]["epochs"]["2050"]["channels"]
        print(f"\n[{mk}] {MODELS[mk]['name']}")
        for ch in ["CMB_r", "CMB_dNeff", "CMB_3D_correlated", "DD_sigma_SI", "Collider_BR_h_inv", "Axion_Haloscope", "0nbb_LFV"]:
            print(f"  {ch:<18} {c28[ch]['tag']:<23}: 2028={c28[ch]['snr']:>10.3e} | 2050={c50[ch]['snr']:>10.3e}")


if __name__ == "__main__":
    run_analysis()
