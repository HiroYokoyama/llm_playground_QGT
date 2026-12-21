#!/usr/bin/env python3
"""
Wave 15 Agent 10: Hierarchical Population GW Echo Stacking (5-yr runs)
Monitors: LVK O5, ET+CE (3G ground), LISA (massive BBH, 10^5 - 10^7 M_sun)
Spin priors:
  - Unimodal: chi_rem ~ N(0.68, 0.08^2) truncated to [0, 0.99]
  - Hierarchical bimodal tail: (1 - f_h)*N(0.68, 0.08^2) + f_h*Uniform(0.80, 0.95)
Echo model: Wave 14 Boltzmann-damped reflectivity
  |R(omega)| = R_0 * exp(-|omega - m * Omega_H| / (2 * T_H))
  for dominant l=m=2, n=0 QNM frequency omega_220(a_f).
"""

import json
import numpy as np
from dataclasses import dataclass

RNG_SEED = 20261221
N_MC = 100  # Independent 5-year catalog realizations for 16-50-84 percentiles

# ---------------------------------------------------------------------------
# 1. Exact Kerr QNM & Boltzmann-damped reflectivity kernel (Wave 14)
# ---------------------------------------------------------------------------
def kerr_qnm_and_boltzmann(a_star, m=2):
    """
    Returns omega_220, Omega_H, T_H (all dimensionless in M=1 units)
    and Boltzmann damping factor D(a*) = exp(-|omega_220 - m*Omega_H| / (2*T_H)).
    Berti, Cardoso, Starinets (2009) Table VIII fit for (l=2, m=2, n=0).
    """
    a = np.clip(a_star, 0.0, 0.999)
    sq = np.sqrt(1.0 - a**2)
    r_plus = 1.0 + sq
    Omega_H = a / (2.0 * r_plus)
    T_H = sq / (4.0 * np.pi * r_plus)
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    omega_220 = f1 + f2 * (1.0 - a)**f3
    exponent = np.abs(omega_220 - m * Omega_H) / (2.0 * T_H)
    D_boltz = np.exp(-exponent)
    return omega_220, Omega_H, T_H, D_boltz

# Calibrate single-event echo amplitude factor to Wave 14 anchors:
#   - ET+CE single-event golden (a*=0.90): R_0^(5sigma) = 0.197 => SNR(R_0=1) = 25.381
#   - LISA  single-event golden (a*=0.90): R_0^(5sigma) = 0.030 => SNR(R_0=1) = 166.667
_, _, _, D_090 = kerr_qnm_and_boltzmann(0.90)
_, _, _, D_000 = kerr_qnm_and_boltzmann(0.00)

# Calibration constant kappa_ref = SNR_echo(R_0=1, a*=0.90) / D(0.90)
KAPPA_ETCE_REF = (5.0 / 0.197) / D_090   # 57.110
KAPPA_LISA_REF = (5.0 / 0.030) / D_090   # 375.021

# Interpret kappa_ref = eta_echo * SNR_RD_ref with universal echo transfer efficiency
# eta_echo = 0.50 (conservative single+few-echo matched-filter transfer factor relative to RD)
ETA_ECHO = 0.50
SNR_RD_REF_ETCE = KAPPA_ETCE_REF / ETA_ECHO   # ~114.2 (golden ET+CE BBH ringdown SNR)
SNR_RD_REF_LISA = KAPPA_LISA_REF / ETA_ECHO   # ~750.0 (golden LISA MBH ringdown SNR)

# ---------------------------------------------------------------------------
# 2. Remnant spin distributions
# ---------------------------------------------------------------------------
def sample_remnant_spins(rng, n_events, prior="unimodal", f_hier=0.15):
    """
    Sample dimensionless remnant spins a_f = J_f / M_f^2.
    - unimodal: truncated N(0.68, 0.08^2) on [0.0, 0.99]
    - hierarchical: (1 - f_hier)*unimodal + f_hier*Uniform(0.80, 0.95)
    """
    def draw_unimodal(k):
        out = np.empty(k)
        filled = 0
        while filled < k:
            draws = rng.normal(0.68, 0.08, size=int((k - filled) * 1.2) + 16)
            valid = draws[(draws >= 0.0) & (draws <= 0.99)]
            take = min(len(valid), k - filled)
            out[filled:filled + take] = valid[:take]
            filled += take
        return out

    if prior == "unimodal":
        return draw_unimodal(n_events)
    elif prior == "hierarchical":
        is_hier = rng.random(n_events) < f_hier
        n_h = int(np.sum(is_hier))
        spins = np.empty(n_events)
        spins[~is_hier] = draw_unimodal(n_events - n_h)
        spins[is_hier] = rng.uniform(0.80, 0.95, size=n_h)
        return spins
    else:
        raise ValueError(f"Unknown spin prior: {prior}")

# ---------------------------------------------------------------------------
# 3. Detector 5-year BBH population models (SNR_RD & redshift z)
# ---------------------------------------------------------------------------
@dataclass
class DetectorConfig:
    name: str
    n_events_5yr: int          # Confident BBH detections in 5-year run
    snr_rd_min: float          # Minimum ringdown SNR in catalog
    snr_rd_max: float          # Maximum physical ringdown SNR (golden tail cap)
    power_law_alpha: float     # P(SNR_RD > x) ~ x^(-alpha); Euclidean volume gives alpha=3
    z_min: float
    z_max: float
    z_peak: float
    mass_range_msun: tuple

DETECTORS = {
    "LVK_O5": DetectorConfig(
        name="LVK O5 (5 yr)",
        n_events_5yr=1500,     # ~300/yr confident BBH detections at O5 (A+) sensitivity
        snr_rd_min=3.0,        # Typical SNR_RD ~ SNR_net / 3.5 -> min SNR_RD ~ 3 for SNR_net >= 10
        snr_rd_max=45.0,       # Rare golden nearby GW150914-like event
        power_law_alpha=3.0,   # Euclidean SNR^(-4) differential -> CDF tail SNR^(-3)
        z_min=0.05,
        z_max=1.2,
        z_peak=0.45,
        mass_range_msun=(10.0, 100.0),
    ),
    "ET_CE": DetectorConfig(
        name="ET+CE (5 yr)",
        n_events_5yr=50000,    # Top ringdown-accessible subset (SNR_RD >= 6) out of ~2.5e5 total 5-yr BBHs
        snr_rd_min=6.0,        # Selected ringdown catalog threshold
        snr_rd_max=220.0,      # Rare golden high-SNR nearby BBHs (Wave 14 ref ~114)
        power_law_alpha=3.0,   # Euclidean tail for high-SNR events
        z_min=0.05,
        z_max=6.0,
        z_peak=1.5,
        mass_range_msun=(10.0, 150.0),
    ),
    "LISA": DetectorConfig(
        name="LISA (5 yr)",
        n_events_5yr=100,      # ~20/yr massive BBH mergers (10^5-10^7 M_sun, heavy/mixed seeds)
        snr_rd_min=30.0,       # Nearly all MBH mergers in 10^5-10^7 M_sun have high RD SNR
        snr_rd_max=1800.0,     # Golden z~1-2 MBH merger (Wave 14 ref ~750)
        power_law_alpha=1.65,  # Flatter than Euclidean due to cosmological volume + high-z horizon
        z_min=0.4,
        z_max=10.0,
        z_peak=2.8,
        mass_range_msun=(1e5, 1e7),
    ),
}

def sample_truncated_pareto(rng, n, x_min, x_max, alpha):
    """Inverse-CDF sample from p(x) ~ x^(-(alpha+1)) on [x_min, x_max]."""
    u = rng.random(n)
    lo = x_min**(-alpha)
    hi = x_max**(-alpha)
    return (lo - u * (lo - hi))**(-1.0 / alpha)

def sample_redshifts(rng, n, z_min, z_max, z_peak):
    """Smooth Madau-Dickinson-like gamma distribution truncated to [z_min, z_max]."""
    k = 3.0
    theta = z_peak / (k - 1.0)
    out = np.empty(n)
    filled = 0
    while filled < n:
        draws = rng.gamma(shape=k, scale=theta, size=int((n - filled) * 2.0) + 32)
        valid = draws[(draws >= z_min) & (draws <= z_max)]
        take = min(len(valid), n - filled)
        out[filled:filled + take] = valid[:take]
        filled += take
    return out

def simulate_detector_prior(cfg: DetectorConfig, prior: str, f_hier: float = 0.15,
                            n_mc: int = N_MC, seed: int = RNG_SEED):
    rng = np.random.default_rng(seed)

    r0_pop_coh = np.empty(n_mc)
    r0_pop_inc = np.empty(n_mc)
    r0_best_single = np.empty(n_mc)
    frac_sq_ge85 = np.empty(n_mc)
    frac_sq_80_95 = np.empty(n_mc)
    frac_sq_lt80 = np.empty(n_mc)
    frac_n_ge85 = np.empty(n_mc)
    snr_rd_median = np.empty(n_mc)
    snr_rd_max_obs = np.empty(n_mc)
    unit_snr_pop_coh = np.empty(n_mc)

    for r in range(n_mc):
        n = cfg.n_events_5yr
        a_f = sample_remnant_spins(rng, n, prior=prior, f_hier=f_hier)
        snr_rd = sample_truncated_pareto(rng, n, cfg.snr_rd_min, cfg.snr_rd_max, cfg.power_law_alpha)
        _ = sample_redshifts(rng, n, cfg.z_min, cfg.z_max, cfg.z_peak)

        _, _, _, D_b = kerr_qnm_and_boltzmann(a_f)
        # Unit-R0 echo SNR per event: SNR_i(R0=1) = eta_echo * SNR_RD,i * D_boltz(a_{f,i})
        snr_unit = ETA_ECHO * snr_rd * D_b
        snr_unit_sq = snr_unit**2
        total_sq = np.sum(snr_unit_sq)

        # Coherent (phase-aligned) population stacking: SNR_pop = sqrt(sum SNR_i^2)
        snr_coh = np.sqrt(total_sq)
        unit_snr_pop_coh[r] = snr_coh
        r0_pop_coh[r] = 5.0 / snr_coh

        # Incoherent power stacking (phase-blind conservative bound): SNR_incoh = (sum SNR_i^4)^(1/4)
        snr_inc = (np.sum(snr_unit**4))**0.25
        r0_pop_inc[r] = 5.0 / snr_inc

        # Best single event floor
        r0_best_single[r] = 5.0 / np.max(snr_unit)

        # Exact fraction of SNR_pop^2 (Fisher information / variance weight) carried by spin bins
        m_ge85 = a_f >= 0.85
        m_80_95 = (a_f >= 0.80) & (a_f <= 0.95)
        m_lt80 = a_f < 0.80

        frac_sq_ge85[r] = np.sum(snr_unit_sq[m_ge85]) / total_sq
        frac_sq_80_95[r] = np.sum(snr_unit_sq[m_80_95]) / total_sq
        frac_sq_lt80[r] = np.sum(snr_unit_sq[m_lt80]) / total_sq
        frac_n_ge85[r] = np.mean(m_ge85)

        snr_rd_median[r] = np.median(snr_rd)
        snr_rd_max_obs[r] = np.max(snr_rd)

    def pct(arr):
        return [float(np.percentile(arr, 16)), float(np.median(arr)), float(np.percentile(arr, 84))]

    return {
        "detector": cfg.name,
        "prior": prior,
        "f_hier": f_hier if prior == "hierarchical" else 0.0,
        "n_events_5yr": cfg.n_events_5yr,
        "snr_rd_median": pct(snr_rd_median),
        "snr_rd_max": pct(snr_rd_max_obs),
        "unit_snr_pop_coh": pct(unit_snr_pop_coh),
        "R0_pop_5sigma_coh": pct(r0_pop_coh),
        "R0_pop_5sigma_incoh": pct(r0_pop_inc),
        "R0_best_single_5sigma": pct(r0_best_single),
        "frac_SNR2_af_ge_085": pct(frac_sq_ge85),
        "frac_SNR2_af_80_95": pct(frac_sq_80_95),
        "frac_SNR2_af_lt_080": pct(frac_sq_lt80),
        "frac_N_af_ge_085": pct(frac_n_ge85),
    }

def main():
    print("=" * 90)
    print("WAVE 15 AGENT 10: HIERARCHICAL POPULATION GW ECHO STACKING (5-YR RUNS, N_MC=100)")
    print("=" * 90)
    print(f"Wave 14 Boltzmann Calibration: D(a*=0.00)={D_000:.5f}, D(a*=0.90)={D_090:.5f}, "
          f"ratio={D_090/D_000:.2f}x")
    print(f"Universal echo transfer efficiency eta_echo={ETA_ECHO:.2f} => "
          f"ET+CE ref SNR_RD={SNR_RD_REF_ETCE:.1f} (R0=0.197), "
          f"LISA ref SNR_RD={SNR_RD_REF_LISA:.1f} (R0=0.030)\n")

    results = []
    # Main runs: f_hier = 0.15 baseline
    for det_key in ["LVK_O5", "ET_CE", "LISA"]:
        cfg = DETECTORS[det_key]
        for prior in ["unimodal", "hierarchical"]:
            res = simulate_detector_prior(cfg, prior=prior, f_hier=0.15, n_mc=N_MC,
                                          seed=RNG_SEED + hash((det_key, prior)) % 10000)
            results.append(res)

    print(f"{'Detector':<15} {'Prior':<13} {'N_5yr':>7} {'R0_pop(coh)':>18} "
          f"{'R0_pop(inc)':>12} {'R0_1ev':>10} {'f(a>=0.85)':>12} {'f_N(>=0.85)':>11}")
    print("-" * 106)
    for r in results:
        lo, med, hi = r["R0_pop_5sigma_coh"]
        inc_med = r["R0_pop_5sigma_incoh"][1]
        s1_med = r["R0_best_single_5sigma"][1]
        f85 = r["frac_SNR2_af_ge_085"][1] * 100.0
        fn85 = r["frac_N_af_ge_085"][1] * 100.0
        print(f"{r['detector']:<15} {r['prior']:<13} {r['n_events_5yr']:>7d} "
              f"{med:6.4f} [{lo:.4f},{hi:.4f}] {inc_med:12.4f} {s1_med:10.4f} "
              f"{f85:11.2f}% {fn85:10.2f}%")

    # Sensitivity scan over hierarchical fraction f_hier in [0.05, 0.15, 0.30]
    print("\n--- Sensitivity Scan: Hierarchical Fraction f_hier (5-yr Coherent R0_pop & f_SNR2[a_f>=0.85]) ---")
    scan_results = []
    for det_key in ["LVK_O5", "ET_CE", "LISA"]:
        cfg = DETECTORS[det_key]
        for fh in [0.05, 0.15, 0.30]:
            res = simulate_detector_prior(cfg, prior="hierarchical", f_hier=fh, n_mc=N_MC,
                                          seed=RNG_SEED + int(fh * 1000) + hash(det_key) % 1000)
            scan_results.append(res)
            print(f"  {cfg.name:<15} f_hier={fh:4.2f} -> "
                  f"R0_pop={res['R0_pop_5sigma_coh'][1]:.4f}, "
                  f"f_SNR2(a_f>=0.85)={res['frac_SNR2_af_ge_085'][1]*100:5.2f}%, "
                  f"f_SNR2(0.80-0.95)={res['frac_SNR2_af_80_95'][1]*100:5.2f}%")

    # Save exact JSON outputs for Wave 15 Bayesian Model Selection script
    payload = {
        "calibration": {
            "D_000": float(D_000),
            "D_090": float(D_090),
            "ratio_090_000": float(D_090 / D_000),
            "eta_echo": ETA_ECHO,
            "snr_rd_ref_etce": float(SNR_RD_REF_ETCE),
            "snr_rd_ref_lisa": float(SNR_RD_REF_LISA),
        },
        "main_results": results,
        "f_hier_scan": scan_results,
    }
    with open("wave15_echo_stacking_results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSaved: wave15_echo_stacking_results.json")

if __name__ == "__main__":
    main()
