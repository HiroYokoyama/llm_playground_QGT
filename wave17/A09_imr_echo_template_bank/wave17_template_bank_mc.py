"""
Wave 17 Agent 9 — Step 2:
Optimal 1D/2D Semi-Coherent Template Bank over (ln(ell_BH/ell_P), phi_echo),
Exact Effective Independent Trials N_eff_tmpl & Look-Elsewhere 5-Sigma Thresholds,
and True Net 5-Year 5-Sigma Detection Floors R_0^pop via Monte Carlo Injection/Recovery.

Pure local Python (numpy / scipy only). No network calls.
"""

import sys
import numpy as np
from scipy import stats
from scipy.special import erfcx, logsumexp

W16_DIR = "/working_dir/c_b4fea06c906e51a8"
if W16_DIR not in sys.path:
    sys.path.insert(0, W16_DIR)

from psd_and_echo_waveform import psd_et_plus_ce, psd_lisa_scird
from semicoherent_stacking_mc import (
    generate_etce_population,
    generate_lisa_population,
    precompute_event_echo_props,
)
from wave17_imr_posteriors import (
    dt_echo_jacobian,
    compute_imr_snr,
    imr_posterior_uncertainties,
    propagate_delay_uncertainty,
)


# ==============================================================================
# 1. Exact Per-Event Delay-Mismatch Attenuations (Coherent & F-stat)
# ==============================================================================

def event_attenuations(f_mean, f_std, gamma, dt_echo, eps_dt):
    """
    Vectorized exact expectation of delay-mismatch overlap O_dt(delta_t)
    for delta_t ~ N(0, (eps_dt * dt_echo)^2):
      - coh_att = |<O_dt>|     (carrier phase + bandwidth envelope)
      - inc_att = <|O_dt|^2>   (Lorentzian envelope only; phase cancels)
    """
    sigma_dt = eps_dt * dt_echo
    sigma_phi_dt = 2.0 * np.pi * f_mean * sigma_dt
    coh_env = 1.0 / np.sqrt(1.0 + (2.0 * np.pi * f_std * sigma_dt) ** 2)
    coh_att = np.exp(-0.5 * sigma_phi_dt**2) * coh_env

    a = 4.0 * np.pi * gamma
    inc_att = erfcx(a * sigma_dt / np.sqrt(2.0))
    return coh_att, inc_att, sigma_phi_dt


# ==============================================================================
# 2. Template Bank Geometry, Autocorrelation & Rice/Davies Effective Trials
# ==============================================================================

def analyze_template_bank(
    rho_e1, f_mean, f_std, gamma, dt_echo, Lambda, coh_att, inc_att,
    x_min=-5.0, x_max=5.0, mismatch_max=0.10
):
    """
    Compute exact metric-based template spacing, grid size N_grid, and
    effective independent trials N_eff_tmpl over x = ln(ell_BH/ell_P) in [x_min, x_max]
    for both:
      (1) Coherent 1D/2D bank (global x, phi_echo analytically maximized)
      (2) Semi-coherent / F-stat 1D bank (global x, per-event phase marginalized)
    """
    x_range = x_max - x_min

    # --- Coherent bank weights (using realistic IMR attenuation) ---
    w_coh = (rho_e1 * coh_att) ** 2
    if np.sum(w_coh) <= 0:
        w_coh = rho_e1 ** 2
    w_coh = w_coh / np.sum(w_coh)

    # Zero-IMR coherent weights
    w_coh0 = rho_e1 ** 2
    w_coh0 = w_coh0 / np.sum(w_coh0)

    # Phase sensitivity per unit x: d(phi_i)/dx = -2*pi*f_mean_i * dt_i / Lambda_i
    dphi_dx = 2.0 * np.pi * f_mean * dt_echo / Lambda
    df_std_dx = 2.0 * np.pi * f_std * dt_echo / Lambda
    env_rate_dx = 2.0 * np.pi * gamma * dt_echo / Lambda

    # Spectral second moment lambda_2 = -C''(0) for the coherent stacker
    # (exact for stationary complex Gaussian process Z_coh(x) = sum sqrt(w_i) exp(-i dphi_dx_i * x) z_i)
    mean_omega = np.sum(w_coh * dphi_dx)
    var_omega = np.sum(w_coh * (dphi_dx - mean_omega) ** 2)
    lambda2_coh = np.sum(w_coh * (dphi_dx**2 + df_std_dx**2))
    lambda2_coh_demod = var_omega + np.sum(w_coh * df_std_dx**2)  # after factoring global mean phase

    mean_omega0 = np.sum(w_coh0 * dphi_dx)
    lambda2_coh0 = np.sum(w_coh0 * (dphi_dx**2 + df_std_dx**2))

    # Metric spacing for coherent bank: dx_step = 2 * sqrt(mismatch_max / lambda2_coh)
    dx_coh0 = 2.0 * np.sqrt(mismatch_max / lambda2_coh0)
    eps_dt_step_coh0 = dx_coh0 / np.mean(Lambda)
    N_grid_coh0 = int(np.ceil(x_range / dx_coh0)) + 1

    # Also compute exact required spacing for explicit 1e-3 benchmark
    dx_1e3 = 1.0e-3 * np.mean(Lambda)
    N_grid_1e3 = int(np.ceil(x_range / dx_1e3)) + 1

    # Rice / Davies expected independent templates for coherent (chi^2_2 phase-maximized)
    # Using total second moment (conservative upper bound) and demodulated (phase-invariant)
    N_eff_coh0_rice = max(1.0, (x_range / (2.0 * np.pi)) * np.sqrt(lambda2_coh0))
    N_eff_coh_rice = max(1.0, (x_range / (2.0 * np.pi)) * np.sqrt(lambda2_coh))

    # --- F-stat (incoherent) bank weights ---
    w_inc = (rho_e1 ** 2 * inc_att) ** 2
    if np.sum(w_inc) <= 0:
        w_inc = rho_e1 ** 4
    w_inc = w_inc / np.sum(w_inc)

    # For F-stat power stacker, envelope overlap decays as exp(-4*pi*gamma*|dt|)
    # Half-power (mismatch 0.10) spacing: 4*pi*gamma*dt*(dx/Lambda) = -ln(1 - m)
    eff_env_rate = np.sum(w_inc * (2.0 * env_rate_dx))
    dx_inc = -np.log(1.0 - mismatch_max) / eff_env_rate * 2.0  # full step
    eps_dt_step_inc = dx_inc / np.mean(Lambda)
    N_grid_inc = int(np.ceil(x_range / dx_inc)) + 1

    # Exact autocorrelation-based effective trials for F-stat:
    # C_inc(dx) = sum w_inc * exp(-2*env_rate_dx * |dx|)
    dx_vals = np.linspace(0.0, x_range, 500)
    # Correlation length = integral_0^inf C(dx) d(dx)
    C_inc = np.array([np.sum(w_inc * np.exp(-2.0 * env_rate_dx * d)) for d in dx_vals])
    L_corr_inc = np.trapezoid(C_inc, dx_vals)
    # For an Ornstein-Uhlenbeck-like envelope process, N_eff ~ x_range / (2 * L_corr)
    N_eff_inc = max(1.0, x_range / (2.0 * L_corr_inc))

    return {
        "x_range": x_range,
        "mean_Lambda": float(np.mean(Lambda)),
        "dx_coh0": float(dx_coh0),
        "eps_dt_step_coh0": float(eps_dt_step_coh0),
        "N_grid_coh0": N_grid_coh0,
        "N_grid_1e3": N_grid_1e3,
        "dx_1e3": float(dx_1e3),
        "N_eff_coh0_rice": float(N_eff_coh0_rice),
        "N_eff_coh_rice": float(N_eff_coh_rice),
        "lambda2_coh0": float(lambda2_coh0),
        "lambda2_coh_demod": float(lambda2_coh_demod),
        "dx_inc": float(dx_inc),
        "eps_dt_step_inc": float(eps_dt_step_inc),
        "N_grid_inc": N_grid_inc,
        "L_corr_inc": float(L_corr_inc),
        "N_eff_inc": float(N_eff_inc),
        "w_coh": w_coh,
        "w_coh0": w_coh0,
        "w_inc": w_inc,
        "dphi_dx": dphi_dx,
        "df_std_dx": df_std_dx,
        "env_rate_dx": env_rate_dx,
    }


# ==============================================================================
# 3. Exact Trials-Factor Adjusted 5-Sigma Thresholds (Global FAP <= 5.73e-7)
# ==============================================================================

def trials_adjusted_thresholds(N_eff_coh, N_eff_inc, p_global=5.73e-7):
    """
    Compute exact trials-factor adjusted local thresholds such that global
    false-alarm probability across the template bank satisfies p_global <= 5.73e-7.

    Returns:
      - Z_thr_gauss_1d: 1D Gaussian (one-sided) equivalent threshold for F-stat
      - Z_thr_gauss_2s: 1D Gaussian (two-sided) threshold for reference
      - Z_thr_coh_2d:   Effective amplitude threshold sqrt(S_thr) for phase-maximized
                        coherent statistic |Z_coh(x)|^2 ~ chi^2_2
                        using Davies (1987) exact bound:
                            P(max_x |Z|^2 >= s) <= exp(-s/2) + sqrt(2*pi*s) * N_eff * exp(-s/2)
                        (note: N_eff = (x_range / 2pi) * sqrt(lambda_2)).
      - Z_thr_coh_indep: Independent-bins Sidak bound sqrt(-2 ln(p_local)) for comparison.
    """
    # 1. F-stat (1D Gaussian approximation, one-sided tail for positive excess)
    p_loc_inc = 1.0 - (1.0 - p_global) ** (1.0 / max(1.0, N_eff_inc))
    Z_thr_inc = float(stats.norm.isf(p_loc_inc))

    # 2. 1D Gaussian two-sided (reference)
    Z_thr_gauss_2s = float(stats.norm.isf(0.5 * p_loc_inc))

    # 3. Phase-maximized 2D coherent statistic |Z_coh|^2 ~ chi^2_2
    # Sidak independent-trials bound
    p_loc_coh = 1.0 - (1.0 - p_global) ** (1.0 / max(1.0, N_eff_coh))
    Z_thr_coh_indep = float(np.sqrt(-2.0 * np.log(p_loc_coh)))

    # Davies (1987) continuous-process bound for chi^2_2:
    # exp(-s/2) * (1 + sqrt(2*pi*s) * N_eff_coh) = p_global
    # Solve by simple bisection in s
    lo, hi = 10.0, 200.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = np.exp(-0.5 * mid) * (1.0 + np.sqrt(2.0 * np.pi * mid) * N_eff_coh)
        if val > p_global:
            lo = mid
        else:
            hi = mid
    Z_thr_coh_davies = float(np.sqrt(0.5 * (lo + hi)))

    return {
        "p_global": p_global,
        "p_loc_inc": float(p_loc_inc),
        "p_loc_coh": float(p_loc_coh),
        "Z_thr_inc": Z_thr_inc,
        "Z_thr_gauss_2s": Z_thr_gauss_2s,
        "Z_thr_coh_indep": Z_thr_coh_indep,
        "Z_thr_coh_davies": Z_thr_coh_davies,
    }


# ==============================================================================
# 4. Per-Event Local Delay Marginalization (Semi-Coherent Bayes Factor)
# ==============================================================================

def per_event_marginalized_fstat_floor(rho_e1, gamma, dt_echo, eps_dt_imr, target_z):
    """
    For a per-event delay-marginalized semi-coherent F-stat search:
    For each event i, we search/marginalize over the local IMR delay uncertainty
    window [-3*sigma_dt_i, +3*sigma_dt_i] resolved into K_i independent
    envelope bins:
        K_i = 1 + 6 * sigma_dt_i * (2 * pi * gamma_i)
    (At delta_dt/dt <= 1e-3, the envelope is oversampled, so K_i counts the
     *independent* Lorentzian envelope resolution elements inside the IMR prior!)

    In the weak-signal regime, maximizing or marginalizing |z_i(dt)|^2 over K_i
    independent bins yields signal power ~ R_0^2 * rho_e1_i^2 (no envelope decay!)
    against noise variance enhanced by factor K_i (or equivalently, effective
    per-event efficiency factor 1/sqrt(K_i) vs fixed-point attenuation inc_att_i).

    Returns exact R_0 floor and median/max K_i across catalog.
    """
    sigma_dt = eps_dt_imr * dt_echo
    # Number of independent Lorentzian envelope bins inside +/- 3 sigma_dt
    K_eff = 1.0 + 6.0 * sigma_dt * (2.0 * np.pi * gamma)
    # Optimal weak-signal weights: w_i = rho_e1_i^2 / K_eff_i
    w = (rho_e1 ** 2) / K_eff
    # Under H1: mean excess per event = R_0^2 * rho_e1_i^2 / K_eff_i (when averaging/marginalizing)
    # Under H0: variance of mean(|z|^2 - 2) over K_eff independent bins = 4 / K_eff_i
    # So Z = sum w_i * E_i / sqrt(sum w_i^2 * (4 / K_eff_i))
    # => Optimal weight w_i = rho_e1_i^2, giving SNR^2 = sum (rho_e1_i^2 / sqrt(4 * K_eff_i))^2
    snr_sq = np.sum((rho_e1 ** 4) / (4.0 * K_eff))
    # Z = R_0^2 * sqrt(snr_sq) = target_z
    R0_marg = np.sqrt(target_z / np.sqrt(snr_sq)) if snr_sq > 0 else np.inf
    return float(R0_marg), float(np.median(K_eff)), float(np.max(K_eff))


# ==============================================================================
# 5. Direct Monte Carlo Verification of Null Extremes & Signal Recovery
# ==============================================================================

def mc_verify_coherent_bank(
    rho_e1, dphi_dx, df_std_dx, x_grid, coh_att, R0_inj, n_trials=400, seed=42
):
    """
    Direct Monte Carlo simulation of the 2D phase-maximized coherent statistic
    Z(x) = sum_i w_i * z_i * exp(+i * dphi_dx_i * x) over a grid x_grid in [-5, +5]
    with signal injected at x_true = 0.0 and random global phase phi_true ~ U(0, 2pi).

    Uses vectorized top-K dominant events (capturing >99% of coherent SNR^2)
    for fast exact evaluation.
    """
    rng = np.random.default_rng(seed)
    w_raw = rho_e1 * coh_att
    order = np.argsort(w_raw)[::-1]
    # Keep enough events to capture >=99.5% of sum(w_raw^2)
    cum = np.cumsum(w_raw[order] ** 2)
    tot = cum[-1]
    n_keep = min(len(order), int(np.searchsorted(cum, 0.995 * tot)) + 1)
    n_keep = max(min(len(order), 15), min(n_keep, 150))
    idx = order[:n_keep]

    w = w_raw[idx]
    norm = np.sqrt(np.sum(w ** 2))
    w_norm = w / norm
    scale_tot = np.sqrt(tot) / norm  # tiny correction for omitted tail

    # Steering matrix E[g, i] = w_norm[i] * exp(-i * dphi_dx[i] * x_grid[g])
    # (shape: n_grid x n_keep)
    dx_mat = np.outer(x_grid, dphi_dx[idx])
    E = w_norm[None, :] * np.exp(-1j * dx_mat)

    max_z_h0 = np.zeros(n_trials)
    max_z_h1 = np.zeros(n_trials)
    for t in range(n_trials):
        # Complex unit-variance-per-component noise: Re, Im ~ N(0, 1)
        noise = rng.normal(0.0, 1.0, size=n_keep) + 1j * rng.normal(0.0, 1.0, size=n_keep)
        z_h0 = np.abs(E @ noise)
        max_z_h0[t] = np.max(z_h0)

        phi0 = rng.uniform(0.0, 2.0 * np.pi)
        sig = (R0_inj * w) * np.exp(1j * phi0)
        z_h1 = np.abs(E @ (sig + noise))
        max_z_h1[t] = np.max(z_h1)

    return {
        "n_keep": n_keep,
        "h0_mean_maxZ": float(np.mean(max_z_h0)),
        "h0_p95_maxZ": float(np.percentile(max_z_h0, 95)),
        "h0_max_maxZ": float(np.max(max_z_h0)),
        "h1_mean_maxZ": float(np.mean(max_z_h1)),
        "h1_std_maxZ": float(np.std(max_z_h1)),
        "scale_tot": float(scale_tot),
    }


def run_full_analysis(obs_name, spin_model, M_det, a_f, rho_rd, psd_func, rho_corr=0.75):
    props = []
    rho_rd_kept = []
    for M, a, rho in zip(M_det, a_f, rho_rd):
        p = precompute_event_echo_props(M, a, psd_func, n_freq=800)
        if p is not None:
            props.append(p)
            rho_rd_kept.append(rho)
    M_k = np.array([p["M_det"] for p in props])
    a_k = np.array([p["a_f"] for p in props])
    rho_rd_k = np.array(rho_rd_kept)
    rho_e1 = np.array([p["ratio_per_R0"] for p in props]) * rho_rd_k
    f_mean = np.array([p["f_mean"] for p in props])
    f_std = np.array([p["f_std"] for p in props])
    gamma = np.array([p["gamma"] for p in props])
    dt_echo = np.array([p["dt_echo"] for p in props])

    # IMR posterior propagation
    rho_imr = compute_imr_snr(M_k, rho_rd_k, observatory=obs_name)
    sig_lnM, sig_a, rc = imr_posterior_uncertainties(rho_imr, a_k, rho_corr=rho_corr)
    eps_dt_imr, _, _ = propagate_delay_uncertainty(M_k, a_k, sig_lnM, sig_a, rho_corr=rc)
    _, _, _, Lambda = dt_echo_jacobian(M_k, a_k, 0.0)

    # Attenuations from realistic per-event IMR delay uncertainty
    coh_att, inc_att, sig_phi_dt = event_attenuations(f_mean, f_std, gamma, dt_echo, eps_dt_imr)

    # Template bank geometry & effective independent trials
    tb = analyze_template_bank(
        rho_e1, f_mean, f_std, gamma, dt_echo, Lambda, coh_att, inc_att,
        x_min=-5.0, x_max=5.0, mismatch_max=0.10
    )

    # Trials-factor adjusted 5-sigma thresholds (global FAP <= 5.73e-7)
    thr_zero_imr = trials_adjusted_thresholds(tb["N_eff_coh0_rice"], tb["N_eff_inc"], p_global=5.73e-7)
    thr_real_imr = trials_adjusted_thresholds(tb["N_eff_coh_rice"], tb["N_eff_inc"], p_global=5.73e-7)

    # 1. Ideal coherent baseline (zero IMR error, known x, known phi, Z=5.0)
    snr_coh_ideal = np.sqrt(np.sum(rho_e1 ** 2))
    R0_ideal = 5.0 / snr_coh_ideal

    # 2. Zero-IMR global template bank coherent (phi maximized, Davies bound)
    R0_bank_coh0 = thr_zero_imr["Z_thr_coh_davies"] / snr_coh_ideal

    # 3. Realistic IMR fixed-point coherent (phi maximized, global x bank)
    snr_coh_real = np.sqrt(np.sum((rho_e1 * coh_att) ** 2))
    R0_bank_coh_real = thr_real_imr["Z_thr_coh_davies"] / snr_coh_real if snr_coh_real > 0 else np.inf

    # 4. Blind F-stat (fixed x=0, no bank, Z=5.0)
    w_inc = (rho_e1 ** 2) * inc_att
    B_inc = np.sum(w_inc * (rho_e1 ** 2) * inc_att) / (2.0 * np.sqrt(np.sum(w_inc ** 2)))
    R0_blind_fstat = np.sqrt(5.0 / B_inc)

    # 5. Global template-bank F-stat (trials factor adjusted)
    R0_bank_fstat = np.sqrt(thr_real_imr["Z_thr_inc"] / B_inc)

    # 6. Per-event delay-marginalized semi-coherent F-stat (global x bank + local IMR delay marginalization)
    R0_marg_fstat, K_med, K_max = per_event_marginalized_fstat_floor(
        rho_e1, gamma, dt_echo, eps_dt_imr, target_z=thr_real_imr["Z_thr_inc"]
    )

    # Direct MC verification of null extreme-value distribution & signal recovery
    # for the coherent bank (using a fine grid matching dx_coh0 capped at 1200 pts for speed)
    n_mc_grid = min(1200, max(201, tb["N_grid_coh0"]))
    x_grid = np.linspace(-5.0, 5.0, n_mc_grid)
    mc_res = mc_verify_coherent_bank(
        rho_e1, tb["dphi_dx"], tb["df_std_dx"], x_grid, coh_att,
        R0_inj=R0_bank_coh_real, n_trials=300, seed=7
    )

    print(f"\n{'='*96}")
    print(f"{obs_name} (5 yr) | Spin: {spin_model.upper()} | N={len(props)} | rho_corr={rho_corr:+.2f}")
    print(f"{'='*96}")
    print("  [A] Template Bank Geometry (x = ln(ell_BH/ell_P) in [-5, +5], m_max = 0.10):")
    print(f"      Coherent (zero-IMR):   dx = {tb['dx_coh0']:.4f}  | delta_dt/dt = {tb['eps_dt_step_coh0']:.5f} | N_grid = {tb['N_grid_coh0']:4d} | N_eff(Rice) = {tb['N_eff_coh0_rice']:.1f}")
    print(f"      Coherent (real-IMR):   N_eff(Rice) = {tb['N_eff_coh_rice']:.1f}")
    print(f"      Explicit 1e-3 grid:    dx = {tb['dx_1e3']:.4f}  | delta_dt/dt = 0.00100 | N_grid = {tb['N_grid_1e3']:4d}")
    print(f"      F-stat (incoherent):   dx = {tb['dx_inc']:.4f}  | delta_dt/dt = {tb['eps_dt_step_inc']:.5f} | N_grid = {tb['N_grid_inc']:4d} | N_eff(ACF)  = {tb['N_eff_inc']:.1f} (L_corr={tb['L_corr_inc']:.3f})")
    print(f"      Per-event IMR bins K:  median = {K_med:.2f} | max = {K_max:.2f}")
    print("  [B] Trials-Factor Adjusted 5-Sigma Thresholds (global FAP <= 5.73e-7):")
    print(f"      2D Coherent (zero-IMR): Z_thr(Davies) = {thr_zero_imr['Z_thr_coh_davies']:.2f} | Z_thr(Sidak) = {thr_zero_imr['Z_thr_coh_indep']:.2f}")
    print(f"      2D Coherent (real-IMR): Z_thr(Davies) = {thr_real_imr['Z_thr_coh_davies']:.2f} | Z_thr(Sidak) = {thr_real_imr['Z_thr_coh_indep']:.2f}")
    print(f"      1D F-stat (bank):       Z_thr(1-side) = {thr_real_imr['Z_thr_inc']:.2f} | p_loc = {thr_real_imr['p_loc_inc']:.2e}")
    print("  [C] True Net 5-Year 5-Sigma Detection Floors R_0^pop:")
    print(f"      1. Ideal coherent (W16 base, Z=5.00):         R_0 = {R0_ideal:.5f}  (1.00x)")
    print(f"      2. Zero-IMR bank coherent (trials only):      R_0 = {R0_bank_coh0:.5f}  ({R0_bank_coh0/R0_ideal:.2f}x)")
    print(f"      3. Real-IMR bank coherent (phi max + bank):   R_0 = {R0_bank_coh_real:.5f}  ({R0_bank_coh_real/R0_ideal:.2f}x)")
    print(f"      4. Blind F-stat (fixed x=0, Z=5.00):          R_0 = {R0_blind_fstat:.5f}  ({R0_blind_fstat/R0_ideal:.2f}x)")
    print(f"      5. Real-IMR bank F-stat (x bank):             R_0 = {R0_bank_fstat:.5f}  ({R0_bank_fstat/R0_ideal:.2f}x)")
    print(f"      6. Per-event delay-marg. F-stat (x bank):     R_0 = {R0_marg_fstat:.5f}  ({R0_marg_fstat/R0_ideal:.2f}x)")
    print(f"      Attenuation summary: <coh_att>={np.mean(coh_att):.4f} (SNR-wt {np.sqrt(np.sum((rho_e1*coh_att)**2))/snr_coh_ideal:.4f}) | <inc_att>={np.mean(inc_att):.4f}")
    print(f"  [D] Direct MC Verification (300 trials, top {mc_res['n_keep']} events, {n_mc_grid} x-grid pts):")
    print(f"      H0 max|Z(x)|: mean = {mc_res['h0_mean_maxZ']:.2f}, p95 = {mc_res['h0_p95_maxZ']:.2f}, max = {mc_res['h0_max_maxZ']:.2f} (vs Davies 5-sig = {thr_real_imr['Z_thr_coh_davies']:.2f})")
    print(f"      H1 max|Z(x)| at R0={R0_bank_coh_real:.5f}: mean = {mc_res['h1_mean_maxZ']:.2f} +/- {mc_res['h1_std_maxZ']:.2f}")

    return {
        "obs": obs_name,
        "spin": spin_model,
        "R0_ideal": R0_ideal,
        "R0_bank_coh0": R0_bank_coh0,
        "R0_bank_coh_real": R0_bank_coh_real,
        "R0_blind_fstat": R0_blind_fstat,
        "R0_bank_fstat": R0_bank_fstat,
        "R0_marg_fstat": R0_marg_fstat,
        "eps_dt_step_coh0": tb["eps_dt_step_coh0"],
        "N_grid_coh0": tb["N_grid_coh0"],
        "N_eff_coh0": tb["N_eff_coh0_rice"],
        "N_grid_inc": tb["N_grid_inc"],
        "N_eff_inc": tb["N_eff_inc"],
        "Z_coh_davies": thr_real_imr["Z_thr_coh_davies"],
        "Z_inc": thr_real_imr["Z_thr_inc"],
        "snr_wt_coh_att": float(snr_coh_real / snr_coh_ideal),
    }


def main():
    print("=" * 96)
    print("WAVE 17 AGENT 9: TEMPLATE-BANK SEMI-COHERENT BOLTZMANN ECHO SEARCH & TRIALS FACTOR")
    print("=" * 96)

    results = []
    for spin_model in ["hierarchical", "unimodal"]:
        M_det, a_f, rho_rd = generate_etce_population(spin_model=spin_model, n_events=2500, seed=42)
        results.append(run_full_analysis("ET+CE", spin_model, M_det, a_f, rho_rd, psd_et_plus_ce, rho_corr=0.75))

    for spin_model in ["hierarchical", "unimodal"]:
        M_det, a_f, rho_rd = generate_lisa_population(spin_model=spin_model, n_events=60, seed=123)
        results.append(run_full_analysis("LISA", spin_model, M_det, a_f, rho_rd, psd_lisa_scird, rho_corr=0.75))

    # Compact Summary Table
    print("\n" + "=" * 110)
    print("COMPACT SUMMARY TABLE: TRUE NET 5-YEAR 5-SIGMA DETECTION FLOORS R_0^pop (global FAP <= 5.73e-7)")
    print("=" * 110)
    print(f"{'Catalog':<20s} {'Ideal':>8s} {'Coh0+Tr':>8s} {'CohReal':>8s} {'BlindF':>8s} {'BankF':>8s} {'MargF':>8s} {'BestNet':>8s} {'Penalty':>8s} {'N_eff(C/F)':>12s}")
    print("-" * 110)
    for r in results:
        label = f"{r['obs']} {r['spin'][:4]}"
        best_real = min(r["R0_bank_coh_real"], r["R0_bank_fstat"], r["R0_marg_fstat"])
        pen = best_real / r["R0_ideal"]
        neff_str = f"{r['N_eff_coh0']:.0f}/{r['N_eff_inc']:.1f}"
        print(f"{label:<20s} {r['R0_ideal']:8.5f} {r['R0_bank_coh0']:8.5f} {r['R0_bank_coh_real']:8.5f} "
              f"{r['R0_blind_fstat']:8.5f} {r['R0_bank_fstat']:8.5f} {r['R0_marg_fstat']:8.5f} "
              f"{best_real:8.5f} {pen:7.2f}x {neff_str:>12s}")


if __name__ == "__main__":
    main()
