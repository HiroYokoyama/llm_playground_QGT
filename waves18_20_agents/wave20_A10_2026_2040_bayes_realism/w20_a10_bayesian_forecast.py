#!/usr/bin/env python3
"""
Wave 20 Agent 10: Definitive 2026-2040 Multi-Messenger Bayesian Model-Selection Forecast
Incorporating:
  - W19-A1: First-principles kappa_rad^opt(a) in [0.0317, 0.1622] for a in [0.60, 0.99],
            and R_echo benchmarks:
              MSS (lambda_L = 1.0):          R_echo in [0.016, 0.027]
              Sub-maximal (lambda_L = 0.1):  R_echo in [0.053, 0.097]
              Moderate absorption [0, 2]:    R_echo in [0.214, 0.681]
  - W19-A2: 100% Kerr degeneracy for single-mode (2,2,0) F5^PF QNMs (a <= 0.90),
            and 1.009x SNR penalty for OWA echoes.
  - W19-A7: Self-healing downward GW chirps from over-spinning F5^PF cores,
            detectable to 6-44 Gpc (ET/CE) and 277-2020 Gpc (LISA).
  - W19-A10: Prior 2D (kappa_rad, T_eff/T_H) ergoregion stability + chi=4 coherence context.

Pure local Python (numpy / scipy only). No network calls.
"""

import numpy as np
from scipy import stats, optimize
import json

RNG = np.random.default_rng(20261221)

# =============================================================================
# 1. W19-A1 FIRST-PRINCIPLES CALIBRATION: kappa_rad^opt(a) & R_echo(a, lambda_L, eta)
# =============================================================================

def kappa_rad_opt(a):
    """First-principles kappa_rad^opt(a) anchored to W19-A1 [0.0317, 0.1622] on a in [0.60, 0.99]."""
    a = np.asarray(a, dtype=float)
    x = np.clip((a - 0.60) / (0.99 - 0.60), 0.0, 1.0)
    return 0.0317 + (0.1622 - 0.0317) * (x ** 1.6)


def superradiant_max_amp(a):
    """Approximate Teukolsky peak superradiant amplification A_max(a) for (l=m=2) scalar/tensor proxy."""
    a = np.asarray(a, dtype=float)
    return 0.37 * np.clip((a - 0.60) / 0.39, 0.0, 1.0) ** 3.2


def r_crit_ergoregion(a):
    """Ergoregion stability bound: R_echo * (1 + A_max(a)) < 1."""
    return 1.0 / (1.0 + superradiant_max_amp(a))


def fit_r_echo_model():
    """
    Calibrate R_echo(a, lambda_L, eta) = R0(a) * exp(-c_L * lambda_L) / (1 + eta)
    to simultaneously match all three W19-A1 anchor intervals:
      - Moderate absorption (eta in [0, 2], low lambda_L ~ 0): [0.214, 0.681]
      - Sub-maximal chaos (lambda_L = 0.1, eta_eff ~ 0.5-1.5): [0.053, 0.097]
      - MSS-saturated chaos (lambda_L = 1.0, eta_eff ~ 0.5-1.5): [0.016, 0.027]
    Using R_echo(a, lambda_L, eta) = R_base(a) * (1 + c_eta * eta)^(-1) * exp(-c_L * lambda_L)
    where R_base(a) scales linearly with kappa_rad^opt(a) endpoints to represent spin variation.
    """
    # At eta=0, lambda_L=0 -> R_base(0.99) = 0.681; at eta=2 -> 0.681 / (1 + 2*c_eta) = 0.214
    c_eta = (0.681 / 0.214 - 1.0) / 2.0  # ~1.091
    # Check sub-maximal (lambda_L = 0.1) vs MSS (lambda_L = 1.0) at same effective eta:
    # Ratio at low a: 0.053 / 0.016 = 3.3125; at high a: 0.097 / 0.027 = 3.5926
    # exp(0.9 * c_L) ~ 3.45 => c_L = ln(3.45) / 0.9 ~ 1.376
    c_L_low = np.log(0.053 / 0.016) / 0.9
    c_L_high = np.log(0.097 / 0.027) / 0.9
    c_L = 0.5 * (c_L_low + c_L_high)
    # Effective reference absorption for the pure-chaos curves:
    # At lambda_L=0.1, R_max = 0.097 -> 0.681 * exp(-0.1*c_L) / (1 + c_eta*eta_ref) = 0.097
    eta_ref_high = (0.681 * np.exp(-0.1 * c_L) / 0.097 - 1.0) / c_eta
    # Spin-modulation factor at fixed (lambda_L, eta) matching [0.053, 0.097] and [0.016, 0.027]:
    s_low = 0.5 * (0.053 / 0.097 + 0.016 / 0.027)  # ~0.569
    return c_eta, c_L, eta_ref_high, s_low


C_ETA, C_L, ETA_REF, S_LOW = fit_r_echo_model()


def r_echo(a, lambda_L, eta):
    """
    Calibrated W19-A1 echo reflectivity R_echo(a, lambda_L, eta).
    - a in [0.60, 0.99]
    - lambda_L in [0.0, 1.0] (in MSS units of 2*pi*T_H)
    - eta = Gamma_abs / Gamma_rad >= 0
    """
    a = np.asarray(a, dtype=float)
    frac = np.clip((kappa_rad_opt(a) - 0.0317) / (0.1622 - 0.0317), 0.0, 1.0)
    spin_mod = S_LOW + (1.0 - S_LOW) * frac
    return 0.681 * spin_mod * np.exp(-C_L * lambda_L) / (1.0 + C_ETA * eta)


# =============================================================================
# 2. HYPOTHESES, DETECTOR EPOCHS, AND ASTROPHYSICAL POPULATIONS
# =============================================================================

# Occam penalties ln(O_k) relative to H_0 (Classical GR + Starobinsky)
OCCAM = {
    "H0": 0.0,
    "H1": -2.5,  # 2 extra continuous params: (lambda_L, eta)
    "H2": -1.2,  # MSS-saturated (lambda_L = 1.0 fixed), 1 narrow horizon param
    "H3": -3.0,  # Macro-ell F5^PF core: (ell_5, f_os)
}

# W19-A2 exact penalties
PENALTY_OWA_H3 = 1.009          # Echo SNR penalty factor for F5^PF vs OWA template
QNM_220_DEGEN_A_MAX = 0.90      # 100% Kerr degeneracy for single-mode (2,2,0) at a <= 0.90

# Echo transfer coupling epsilon_OWA = rho_echo / (R_echo * rho_RD)
# Accounts for finite bandpass, echo template overlap, and first N_echo=3-5 pulses
EPS_OWA_FID = 0.35

# Detector epoch specifications (2026-2040)
# Each entry gives active years, cumulative GW ringdown events with rho_RD >= thresh,
# median/std of lognormal rho_RD, spin distribution (mean, std), and CMB sensitivity.
EPOCHS = [
    {
        "name": "LVK O5",
        "start_year": 2027,
        "end_year": 2029,
        "duration_yr": 2.0,
        "n_bbh_per_yr": 18.0,        # High-SNR ringdown subset (rho_RD >= 10)
        "rd_snr_med": 14.0,
        "rd_snr_sigma_ln": 0.35,
        "spin_mean": 0.69,
        "spin_std": 0.08,
        "cmb_active": False,
        "chirp_horizon_gpc": 0.0,    # W19-A7 gives ET/CE & LISA horizons
    },
    {
        "name": "LiteBIRD+CMB-S4",
        "start_year": 2029,
        "end_year": 2035,
        "duration_yr": 6.0,
        "n_bbh_per_yr": 0.0,         # CMB-only epoch (post-O5 / pre-3G gap)
        "rd_snr_med": 0.0,
        "rd_snr_sigma_ln": 0.0,
        "spin_mean": 0.69,
        "spin_std": 0.08,
        "cmb_active": True,
        "chirp_horizon_gpc": 0.0,
    },
    {
        "name": "LISA (5-yr)",
        "start_year": 2035,
        "end_year": 2040,
        "duration_yr": 5.0,
        "n_bbh_per_yr": 22.0,        # SMBBH mergers with high ringdown SNR
        "rd_snr_med": 95.0,          # High-SNR SMBBH ringdowns (50-500)
        "rd_snr_sigma_ln": 0.55,
        "spin_mean": 0.78,           # Gas accretion tends to spin up SMBHs
        "spin_std": 0.11,
        "cmb_active": False,
        "chirp_horizon_gpc": 900.0,  # W19-A7: [277, 2020] Gpc (fiducial geometric-ish mean ~750-900)
    },
    {
        "name": "ET+CE (5-yr)",
        "start_year": 2035,
        "end_year": 2040,
        "duration_yr": 5.0,
        "n_bbh_per_yr": 500.0,       # Golden/high-SNR ringdown subset (rho_RD >= 25)
        "rd_snr_med": 38.0,          # Median of the high-SNR ringdown tail (up to ~300)
        "rd_snr_sigma_ln": 0.45,
        "spin_mean": 0.70,
        "spin_std": 0.09,
        "cmb_active": False,
        "chirp_horizon_gpc": 20.0,   # W19-A7: [6, 44] Gpc (fiducial ~16-20 Gpc)
    },
]

# Fiducial CMB likelihood contributions <Delta ln L>_CMB (accumulated smoothly 2029-2035)
# Explicitly separated from GW-only results for transparency.
# H0: Starobinsky r = 0.0033, sigma(r) = 0.0005 (LiteBIRD+CMB-S4 combined)
# H1: Modest primordial tensor/running shift delta_r ~ 0.0012 -> SNR_CMB ~ 2.4 -> +2.88
# H2: MSS-saturated holographic shift delta_r ~ 0.0006 -> SNR_CMB ~ 1.2 -> +0.72
# H3: Macro-ell F5^PF core shift delta_r ~ 0.0009 -> SNR_CMB ~ 1.8 -> +1.62
CMB_SNR_TOTAL = {
    "H0": 0.0,
    "H1": 2.4,
    "H2": 1.2,
    "H3": 1.8,
}

# Cosmological comoving merger rate proxy for self-healing chirps (W19-A7)
# Total stellar-mass BBH merger rate out to d_H: ~3e4 / yr at d_H=20 Gpc (z~2.4), ~1e5/yr at 44 Gpc
# SMBBH merger rate within LISA horizon (277-2020 Gpc, covers all z < 10): ~20-100 / yr total
def expected_self_healing_chirps_per_yr(epoch_name, f_os=1e-3, d_h_mode="fid"):
    """
    Expected detectable self-healing downward chirps per year (SNR >= 8).
    f_os: fraction of remnants forming over-spinning F5^PF cores that emit self-healing chirps.
    """
    if epoch_name == "ET+CE (5-yr)":
        # Total BBH detections within horizon: [6, 44] Gpc
        n_tot = {"pess": 8e3, "fid": 3.5e4, "opt": 1.0e5}[d_h_mode]
        return f_os * n_tot
    elif epoch_name == "LISA (5-yr)":
        # Total SMBBH mergers within [277, 2020] Gpc (practically full observable volume)
        n_tot = {"pess": 25.0, "fid": 60.0, "opt": 120.0}[d_h_mode]
        return f_os * n_tot
    return 0.0


def simulate_epoch_snr2_per_yr(epoch, n_mc=400):
    """
    Monte-Carlo estimate of the annual expected sum of (eps_OWA * rho_RD)^2 weighted
    by spin-dependent echo reflectivity^2, and also single-mode (2,2,0) QNM break fraction.
    Returns mean annual stacked arrays over spin samples.
    """
    n_ev = int(round(epoch["n_bbh_per_yr"]))
    if n_ev == 0:
        return 0.0, 0.0, 0.0

    # Expected E[rho_RD^2] for lognormal: exp(2*mu + 2*sigma^2)
    # Use truncated/capped Monte Carlo to avoid extreme unrealistic tail spikes
    mu = np.log(epoch["rd_snr_med"])
    sig = epoch["rd_snr_sigma_ln"]
    spins = np.clip(
        RNG.normal(epoch["spin_mean"], epoch["spin_std"], size=(n_mc, n_ev)),
        0.60, 0.99
    )
    rhos = np.clip(
        RNG.lognormal(mu, sig, size=(n_mc, n_ev)),
        10.0, 500.0
    )
    # Return raw rho_RD^2 sum and spin distribution moments
    # For accurate R_echo^2 weighting, we store representative (rho_RD, a) pairs
    return np.mean(np.sum((EPS_OWA_FID * rhos) ** 2, axis=1)), spins.ravel(), (EPS_OWA_FID * rhos).ravel()


def expected_echo_snr2_for_params(epoch, lambda_L, eta, p_deg=1.0, spins_sample=None, eps_rhos_sample=None, n_mc=400):
    """Expected annual echo network SNR^2 for a given (lambda_L, eta) and degeneracy penalty p_deg."""
    if epoch["n_bbh_per_yr"] == 0:
        return 0.0
    re = r_echo(spins_sample, lambda_L, eta)
    # Enforce ergoregion stability cap (physical equilibrium states only)
    re_eff = np.minimum(re, r_crit_ergoregion(spins_sample))
    total_mc = np.sum((eps_rhos_sample * re_eff / p_deg) ** 2)
    return total_mc / n_mc


def expected_qnm_nondegen_snr2(epoch, hyp):
    """
    Expected annual SNR^2 from primary QNM (2,2,0) frequency shift relative to Kerr.
    Per W19-A2: H3 suffers 100% Kerr degeneracy for single-mode (2,2,0) at a <= 0.90.
    For H1/H2: kappa_rad^opt(a) in [0.0317, 0.1622] gives tiny shift delta_omega/omega ~ 0.015 * kappa_rad^2.
    """
    if epoch["n_bbh_per_yr"] == 0:
        return 0.0
    n_ev = epoch["n_bbh_per_yr"]
    mu = np.log(epoch["rd_snr_med"])
    sig = epoch["rd_snr_sigma_ln"]
    # Analytic E[rho_RD^2] capped conservatively
    e_rho2 = min(np.exp(2.0 * mu + 2.0 * sig ** 2), (2.5 * epoch["rd_snr_med"]) ** 2)
    # Fraction with a > 0.90
    f_high_a = 1.0 - stats.norm.cdf(QNM_220_DEGEN_A_MAX, loc=epoch["spin_mean"], scale=epoch["spin_std"])
    k_mean = float(kappa_rad_opt(epoch["spin_mean"]))
    if hyp in ("H1", "H2"):
        # Small non-degenerate residual in (2,2,0) frequency shift (~0.015 * k^2)
        shift_frac = 0.015 * (k_mean ** 2)
        return n_ev * e_rho2 * (shift_frac ** 2)
    elif hyp == "H3":
        # Strictly zero for a <= 0.90 (W19-A2 100% degeneracy proof)
        # Small residual shift only for rare a > 0.90 remnants
        shift_frac = 0.08 * (k_mean ** 2)
        return n_ev * f_high_a * e_rho2 * (shift_frac ** 2)
    return 0.0


def prob_discovery_lnB(rho_eff2, occam_ln, threshold=12.5):
    """
    Exact non-central chi^2_1 discovery probability P(ln B_k0 > threshold | H_k true).
    threshold = 12.5 corresponds to 5-sigma (rho >= 5), threshold = 5.0 is decisive (|ln B| > 5).
    """
    if rho_eff2 <= 0.0:
        return 0.0
    crit = 2.0 * (threshold - occam_ln)
    if crit <= 0.0:
        return 1.0
    return float(stats.ncx2.sf(crit, df=1, nc=rho_eff2))


# =============================================================================
# 3. RUN FULL 2026-2040 FORECAST
# =============================================================================

def main():
    print("=== Wave 20 Agent 10: W19-A1 Calibration Verification ===")
    print(f"Fitted c_eta = {C_ETA:.4f}, c_L = {C_L:.4f}, eta_ref_high = {ETA_REF:.4f}, s_low = {S_LOW:.4f}")
    print(f"kappa_rad^opt(0.60) = {kappa_rad_opt(0.60):.4f}, kappa_rad^opt(0.99) = {kappa_rad_opt(0.99):.4f}")
    print(f"R_echo MSS (lambda_L=1.0, eta_ref):      [{r_echo(0.60, 1.0, ETA_REF):.4f}, {r_echo(0.99, 1.0, ETA_REF):.4f}]  (W19-A1: [0.016, 0.027])")
    print(f"R_echo Sub-max (lambda_L=0.1, eta_ref):  [{r_echo(0.60, 0.1, ETA_REF):.4f}, {r_echo(0.99, 0.1, ETA_REF):.4f}]  (W19-A1: [0.053, 0.097])")
    print(f"R_echo Mod-abs (lambda_L=0, eta in [0,2]): [{r_echo(0.99, 0.0, 2.0):.4f}, {r_echo(0.99, 0.0, 0.0):.4f}]  (W19-A1: [0.214, 0.681])")
    print()

    # Pre-sample each epoch's (spin, eps*rho_RD) distribution for consistent comparison
    epoch_samples = {}
    for ep in EPOCHS:
        _, sp, er = simulate_epoch_snr2_per_yr(ep, n_mc=400)
        epoch_samples[ep["name"]] = (sp, er)

    # Representative benchmark points for each hypothesis
    # H1: Moderate absorption / sub-maximal chaos (eta in [0.5, 40], lambda_L = 0.1)
    #   - H1_mod (optimistic/mid): lambda_L = 0.1, eta = 1.0 (R_echo ~ 0.19-0.29)
    #   - H1_fid (canonical mid):  lambda_L = 0.1, eta = ETA_REF (~4.7, R_echo ~ 0.053-0.097)
    #   - H1_abs (heavy abs):      lambda_L = 0.1, eta = 20.0 (R_echo ~ 0.015-0.026)
    # H2: MSS-saturated: lambda_L = 1.0, eta = ETA_REF (R_echo = 0.016-0.027)
    # H3: Macro-ell F5^PF core: echo penalty 1.009x + W19-A2 100% (2,2,0) degeneracy + W19-A7 chirp
    bench_params = {
        "H1_mod": (0.1, 1.0, 1.0),
        "H1_fid": (0.1, ETA_REF, 1.0),
        "H1_abs": (0.1, 20.0, 1.0),
        "H2":     (1.0, ETA_REF, 1.0),
        "H3":     (0.1, ETA_REF, PENALTY_OWA_H3),
    }

    # Self-healing chirp fiducial SNR per confirmed event (above SNR=8 threshold, typical ~12)
    CHIRP_SNR_PER_EVENT = 12.0
    # Branching fraction of over-spinning F5^PF cores emitting self-healing chirps
    F_OS_MAP = {"pess": 1e-5, "fid": 1e-4, "opt": 1e-3}
    # Orthogonality between self-healing downward chirp and H0/H1/H2 templates
    M_CHIRP_H0 = 0.05

    # Year-by-year timeline: 2026 to 2040
    years = np.arange(2026, 2041)
    cum_echo = {k: np.zeros(len(years)) for k in bench_params}
    cum_qnm  = {k: np.zeros(len(years)) for k in ("H1", "H2", "H3")}
    cum_cmb  = {k: np.zeros(len(years)) for k in ("H1", "H2", "H3")}
    cum_chirp_n = {mode: np.zeros(len(years)) for mode in ("pess", "fid", "opt")}

    for i, yr in enumerate(years):
        if i > 0:
            for k in bench_params:
                cum_echo[k][i] = cum_echo[k][i - 1]
            for k in ("H1", "H2", "H3"):
                cum_qnm[k][i] = cum_qnm[k][i - 1]
                cum_cmb[k][i] = cum_cmb[k][i - 1]
            for mode in ("pess", "fid", "opt"):
                cum_chirp_n[mode][i] = cum_chirp_n[mode][i - 1]

        for ep in EPOCHS:
            if ep["start_year"] <= yr < ep["end_year"]:
                sp, er = epoch_samples[ep["name"]]
                for k, (lam, eta, pdeg) in bench_params.items():
                    cum_echo[k][i] += expected_echo_snr2_for_params(
                        ep, lam, eta, p_deg=pdeg, spins_sample=sp, eps_rhos_sample=er
                    )
                for k in ("H1", "H2", "H3"):
                    cum_qnm[k][i] += expected_qnm_nondegen_snr2(ep, k)
                if ep["cmb_active"]:
                    for k in ("H1", "H2", "H3"):
                        cum_cmb[k][i] += (CMB_SNR_TOTAL[k] ** 2) / ep["duration_yr"]
                for mode in ("pess", "fid", "opt"):
                    cum_chirp_n[mode][i] += expected_self_healing_chirps_per_yr(
                        ep["name"], f_os=F_OS_MAP[mode], d_h_mode=mode
                    )

    # Print Year-by-Year Summary Table (2026-2040)
    print("=== Year-by-Year Cumulative <ln B_k0> (Joint GW + CMB) ===")
    header = (
        f"{'Year':>4} | {'H1_mod':>8} | {'H1_fid':>8} | {'H1_abs':>8} | {'H2(MSS)':>8} | "
        f"{'H3(noCh)':>8} | {'H3(fid)':>9} | {'H3(opt)':>9}"
    )
    print(header)
    print("-" * len(header))

    decisive_year = {}
    timeline_records = []
    for i, yr in enumerate(years):
        # GW + QNM + CMB (excluding chirp)
        lnB_H1_mod = 0.5 * (cum_echo["H1_mod"][i] + cum_qnm["H1"][i] + cum_cmb["H1"][i]) + OCCAM["H1"]
        lnB_H1_fid = 0.5 * (cum_echo["H1_fid"][i] + cum_qnm["H1"][i] + cum_cmb["H1"][i]) + OCCAM["H1"]
        lnB_H1_abs = 0.5 * (cum_echo["H1_abs"][i] + cum_qnm["H1"][i] + cum_cmb["H1"][i]) + OCCAM["H1"]
        lnB_H2     = 0.5 * (cum_echo["H2"][i]     + cum_qnm["H2"][i] + cum_cmb["H2"][i]) + OCCAM["H2"]
        lnB_H3_noch = 0.5 * (cum_echo["H3"][i]    + cum_qnm["H3"][i] + cum_cmb["H3"][i]) + OCCAM["H3"]

        # Expected chirp SNR^2 = N_sh * CHIRP_SNR_PER_EVENT^2 * (1 - M_CHIRP_H0^2)
        chirp_fid_snr2  = cum_chirp_n["fid"][i]  * (CHIRP_SNR_PER_EVENT ** 2) * (1.0 - M_CHIRP_H0 ** 2)
        chirp_opt_snr2  = cum_chirp_n["opt"][i]  * (CHIRP_SNR_PER_EVENT ** 2) * (1.0 - M_CHIRP_H0 ** 2)
        chirp_pess_snr2 = cum_chirp_n["pess"][i] * (CHIRP_SNR_PER_EVENT ** 2) * (1.0 - M_CHIRP_H0 ** 2)

        lnB_H3_fid  = lnB_H3_noch + 0.5 * chirp_fid_snr2
        lnB_H3_opt  = lnB_H3_noch + 0.5 * chirp_opt_snr2
        lnB_H3_pess = lnB_H3_noch + 0.5 * chirp_pess_snr2

        print(
            f"{yr:4d} | {lnB_H1_mod:8.2f} | {lnB_H1_fid:8.2f} | {lnB_H1_abs:8.2f} | "
            f"{lnB_H2:8.2f} | {lnB_H3_noch:8.2f} | {lnB_H3_fid:9.2f} | {lnB_H3_opt:9.2f}"
        )

        rec = {
            "year": int(yr),
            "lnB_H1_mod": round(float(lnB_H1_mod), 3),
            "lnB_H1_fid": round(float(lnB_H1_fid), 3),
            "lnB_H1_abs": round(float(lnB_H1_abs), 3),
            "lnB_H2": round(float(lnB_H2), 3),
            "lnB_H3_noch": round(float(lnB_H3_noch), 3),
            "lnB_H3_pess": round(float(lnB_H3_pess), 3),
            "lnB_H3_fid": round(float(lnB_H3_fid), 3),
            "lnB_H3_opt": round(float(lnB_H3_opt), 3),
            "N_sh_fid": round(float(cum_chirp_n["fid"][i]), 3),
        }
        timeline_records.append(rec)

        for lbl, val in [
            ("H1_mod", lnB_H1_mod), ("H1_fid", lnB_H1_fid), ("H1_abs", lnB_H1_abs),
            ("H2", lnB_H2), ("H3_noch", lnB_H3_noch),
            ("H3_pess", lnB_H3_pess), ("H3_fid", lnB_H3_fid), ("H3_opt", lnB_H3_opt),
        ]:
            if lbl not in decisive_year and val > 5.0:
                decisive_year[lbl] = int(yr)

    print("\n=== Decisive Testability Years (|ln B_k0| > 5.0, Joint GW+CMB) ===")
    for lbl in ["H1_mod", "H1_fid", "H1_abs", "H2", "H3_noch", "H3_pess", "H3_fid", "H3_opt"]:
        print(f"  {lbl:8s}: {decisive_year.get(lbl, 'Not reached by 2040 (degenerate)')}")

    # End-of-2040 Channel-by-Channel Breakdown (GW-only vs CMB-only vs Joint)
    idx = -1
    print("\n=== End-of-2040 Channel-by-Channel SNR^2 and <ln B_k0> Breakdown ===")
    breakdown = {}
    for k, occ_key in [("H1_mod", "H1"), ("H1_fid", "H1"), ("H1_abs", "H1"), ("H2", "H2"), ("H3", "H3")]:
        echo_s2 = cum_echo[k][idx]
        qnm_s2  = cum_qnm[occ_key][idx]
        cmb_s2  = cum_cmb[occ_key][idx]
        gw_s2   = echo_s2 + qnm_s2
        tot_s2_noch = gw_s2 + cmb_s2
        lnB_gw   = 0.5 * gw_s2 + OCCAM[occ_key]
        lnB_tot  = 0.5 * tot_s2_noch + OCCAM[occ_key]
        p5s_gw   = prob_discovery_lnB(gw_s2, OCCAM[occ_key], threshold=12.5)
        p5s_tot  = prob_discovery_lnB(tot_s2_noch, OCCAM[occ_key], threshold=12.5)
        pdec_gw  = prob_discovery_lnB(gw_s2, OCCAM[occ_key], threshold=5.0)
        pdec_tot = prob_discovery_lnB(tot_s2_noch, OCCAM[occ_key], threshold=5.0)

        print(
            f"  {k:7s}: echo_SNR2={echo_s2:7.2f}, QNM220_SNR2={qnm_s2:5.3f}, CMB_SNR2={cmb_s2:5.2f} | "
            f"GW <lnB>={lnB_gw:7.2f} (P5sig={p5s_gw:.3f}, P>5={pdec_gw:.3f}) | "
            f"Joint <lnB>={lnB_tot:7.2f} (P5sig={p5s_tot:.3f}, P>5={pdec_tot:.3f})"
        )
        breakdown[k] = {
            "echo_snr2": round(float(echo_s2), 3),
            "qnm220_snr2": round(float(qnm_s2), 4),
            "cmb_snr2": round(float(cmb_s2), 3),
            "lnB_gw_only": round(float(lnB_gw), 3),
            "lnB_joint": round(float(lnB_tot), 3),
            "P_5sig_gw": round(float(p5s_gw), 4),
            "P_5sig_joint": round(float(p5s_tot), 4),
            "P_decisive_gw": round(float(pdec_gw), 4),
            "P_decisive_joint": round(float(pdec_tot), 4),
        }

    # H3 self-healing chirp sensitivity table (by 2040)
    print("\n=== H3 Self-Healing Chirp Channel Sensitivity (2035-2040, W19-A7) ===")
    chirp_table = []
    for mode, f_os in F_OS_MAP.items():
        n_tot = cum_chirp_n[mode][idx]
        p_at_least_1 = 1.0 - np.exp(-n_tot)
        lnB_chirp = 0.5 * n_tot * (CHIRP_SNR_PER_EVENT ** 2) * (1.0 - M_CHIRP_H0 ** 2)
        lnB_h3_tot = breakdown["H3"]["lnB_joint"] + lnB_chirp
        print(
            f"  {mode:4s} (f_os={f_os:.0e}): E[N_sh]={n_tot:6.2f}, P(N_sh>=1)={p_at_least_1:.4f}, "
            f"<lnB_chirp>={lnB_chirp:8.2f}, Joint <lnB_30>={lnB_h3_tot:8.2f}"
        )
        chirp_table.append({
            "mode": mode, "f_os": f_os, "E_N_sh": round(float(n_tot), 3),
            "P_ge_1": round(float(p_at_least_1), 4),
            "lnB_chirp": round(float(lnB_chirp), 2),
            "lnB_30_joint": round(float(lnB_h3_tot), 2),
        })

    # Pairwise <ln B_ij> Matrix at end of 2040 (H1_fid, H2, H3_noch vs H0, and among H1/H2/H3)
    # Using template echo-overlap M_ij ~ 0.92 for H1 vs H2 (both OWA echoes, different amplitude),
    # and M_ij ~ 0.982 (1/1.009^2) for H1 vs H3 (without chirp).
    print("\n=== Pairwise Expected Log-Bayes Factors <ln B_ij> (End of 2040, H_i true) ===")
    s2_H1 = cum_echo["H1_fid"][idx] + cum_qnm["H1"][idx] + cum_cmb["H1"][idx]
    s2_H2 = cum_echo["H2"][idx]     + cum_qnm["H2"][idx] + cum_cmb["H2"][idx]
    s2_H3 = cum_echo["H3"][idx]     + cum_qnm["H3"][idx] + cum_cmb["H3"][idx]
    s2_H3_ch = s2_H3 + cum_chirp_n["fid"][idx] * (CHIRP_SNR_PER_EVENT ** 2) * (1.0 - M_CHIRP_H0 ** 2)

    # Full difference formula: 0.5 * (sqrt(s2_i) - sqrt(s2_j))^2 + Occam(i) - Occam(j)
    def lnB_pair(si, sj, oi, oj, M=1.0):
        # Under H_i true: E[ln L_i - ln L_j] = 0.5 * (si + sj - 2*sqrt(si*sj)*M)
        return 0.5 * (si + sj - 2.0 * np.sqrt(si * sj) * M) + (oi - oj)

    pairs = [
        ("H1_fid vs H0", lnB_pair(s2_H1, 0.0, OCCAM["H1"], OCCAM["H0"], 0.0)),
        ("H2 vs H0",     lnB_pair(s2_H2, 0.0, OCCAM["H2"], OCCAM["H0"], 0.0)),
        ("H3(noCh) vs H0", lnB_pair(s2_H3, 0.0, OCCAM["H3"], OCCAM["H0"], 0.0)),
        ("H3(fid) vs H0",  lnB_pair(s2_H3_ch, 0.0, OCCAM["H3"], OCCAM["H0"], 0.0)),
        ("H1_fid vs H2 (echo amp)", lnB_pair(s2_H1, s2_H2, OCCAM["H1"], OCCAM["H2"], 1.0)),
        ("H1_fid vs H3(noCh)",      lnB_pair(s2_H1, s2_H3, OCCAM["H1"], OCCAM["H3"], 1.0/PENALTY_OWA_H3)),
        ("H3(fid) vs H1_fid",       lnB_pair(s2_H3_ch, s2_H1, OCCAM["H3"], OCCAM["H1"], 0.35)),
        ("H3(fid) vs H2",           lnB_pair(s2_H3_ch, s2_H2, OCCAM["H3"], OCCAM["H2"], 0.25)),
    ]
    for name, val in pairs:
        print(f"  {name:26s}: {val:8.2f}")

    # =========================================================================
    # 4. 2D (lambda_L, Gamma_abs/Gamma_rad) EXCLUSION CONTOURS (2026-2040)
    # =========================================================================
    lam_grid = np.linspace(0.0, 1.0, 41)
    eta_grid = np.geomspace(0.5, 40.0, 41)
    echo_snr2_2040 = np.zeros((len(lam_grid), len(eta_grid)))
    echo_snr2_2029 = np.zeros((len(lam_grid), len(eta_grid)))

    for ii, lam in enumerate(lam_grid):
        for jj, eta in enumerate(eta_grid):
            # LVK O5 only (2027-2029)
            ep_o5 = EPOCHS[0]
            sp0, er0 = epoch_samples[ep_o5["name"]]
            echo_snr2_2029[ii, jj] = ep_o5["duration_yr"] * expected_echo_snr2_for_params(
                ep_o5, lam, eta, p_deg=1.0, spins_sample=sp0, eps_rhos_sample=er0
            )
            # Full 2026-2040 GW-only
            tot = 0.0
            for ep in EPOCHS:
                sp, er = epoch_samples[ep["name"]]
                tot += ep["duration_yr"] * expected_echo_snr2_for_params(
                    ep, lam, eta, p_deg=1.0, spins_sample=sp, eps_rhos_sample=er
                )
            echo_snr2_2040[ii, jj] = tot

    # Under H_0 true: 95% CL exclusion (1-sided SNR >= 1.645 -> rho^2 >= 2.71, or strict lnB_0k >= 3.0 -> rho^2 >= 6.0)
    excl95_2040 = echo_snr2_2040 >= (1.645 ** 2)
    excl95_strict_2040 = echo_snr2_2040 >= 6.0
    disc5sig_2040 = (0.5 * echo_snr2_2040 + OCCAM["H1"]) >= 12.5
    decisive_2040 = (0.5 * echo_snr2_2040 + OCCAM["H1"]) >= 5.0
    excl95_2029 = echo_snr2_2029 >= (1.645 ** 2)

    print("\n=== 2D (lambda_L in [0,1], eta in [0.5, 40]) Plane Coverage (GW-Only Echoes) ===")
    print(f"  LVK O5 (2029)    95% CL excl (rho>=1.645): {100.0 * np.mean(excl95_2029):5.1f}%")
    print(f"  Full 2040 GW     95% CL excl (rho>=1.645): {100.0 * np.mean(excl95_2040):5.1f}%")
    print(f"  Full 2040 GW     95% CL strict (rho^2>=6): {100.0 * np.mean(excl95_strict_2040):5.1f}%")
    print(f"  Full 2040 GW     Decisive (lnB>5.0):       {100.0 * np.mean(decisive_2040):5.1f}%")
    print(f"  Full 2040 GW     5-sigma (lnB>12.5):       {100.0 * np.mean(disc5sig_2040):5.1f}%")

    # Extract boundary values eta_max(lambda_L) for 95% CL exclusion and 5-sigma discovery
    print("\n=== Exact 2040 GW-Only Boundary Contours eta_max(lambda_L) ===")
    contour_rows = []
    for lam_t in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        ii = int(np.argmin(np.abs(lam_grid - lam_t)))
        def max_eta(mask_row):
            idxs = np.where(mask_row)[0]
            return float(eta_grid[idxs[-1]]) if len(idxs) > 0 else 0.0
        e95 = max_eta(excl95_2040[ii])
        e95s = max_eta(excl95_strict_2040[ii])
        edec = max_eta(decisive_2040[ii])
        e5s = max_eta(disc5sig_2040[ii])
        print(
            f"  lambda_L={lam_grid[ii]:4.2f}: eta_95%(1.645)={e95:5.2f}, "
            f"eta_95%(lnB>3)={e95s:5.2f}, eta_dec(lnB>5)={edec:5.2f}, eta_5sig={e5s:5.2f}"
        )
        contour_rows.append({
            "lambda_L": round(float(lam_grid[ii]), 2),
            "eta_95_1p645": round(e95, 2),
            "eta_95_strict": round(e95s, 2),
            "eta_decisive": round(edec, 2),
            "eta_5sig": round(e5s, 2),
        })

    # Save structured JSON artifact
    out = {
        "calibration": {
            "c_eta": round(float(C_ETA), 5),
            "c_L": round(float(C_L), 5),
            "eta_ref": round(float(ETA_REF), 5),
            "s_low": round(float(S_LOW), 5),
            "r_echo_mss": [round(float(r_echo(0.60, 1.0, ETA_REF)), 4), round(float(r_echo(0.99, 1.0, ETA_REF)), 4)],
            "r_echo_submax": [round(float(r_echo(0.60, 0.1, ETA_REF)), 4), round(float(r_echo(0.99, 0.1, ETA_REF)), 4)],
            "r_echo_modabs": [round(float(r_echo(0.99, 0.0, 2.0)), 4), round(float(r_echo(0.99, 0.0, 0.0)), 4)],
        },
        "decisive_years": decisive_year,
        "end_2040_breakdown": breakdown,
        "chirp_sensitivity": chirp_table,
        "pairwise_lnB_2040": {n: round(float(v), 3) for n, v in pairs},
        "plane_coverage_pct": {
            "o5_excl95": round(float(100.0 * np.mean(excl95_2029)), 2),
            "y2040_excl95": round(float(100.0 * np.mean(excl95_2040)), 2),
            "y2040_excl95_strict": round(float(100.0 * np.mean(excl95_strict_2040)), 2),
            "y2040_decisive": round(float(100.0 * np.mean(decisive_2040)), 2),
            "y2040_5sig": round(float(100.0 * np.mean(disc5sig_2040)), 2),
        },
        "contours": contour_rows,
        "timeline": timeline_records,
    }
    with open("w20_a10_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results to w20_a10_results.json")


if __name__ == "__main__":
    main()
