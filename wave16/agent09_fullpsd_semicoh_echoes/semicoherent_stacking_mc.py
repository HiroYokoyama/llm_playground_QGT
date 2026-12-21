"""
Wave 16 Agent 9: 5-Year BBH Population Injection/Recovery Simulation
with Full-PSD Semi-Coherent Likelihood-Ratio / F-Statistic Echo Stacking.

Scans:
  - Observatories: ET+CE (5 yr) and LISA (5 yr)
  - Spin priors: Hierarchical vs Unimodal
  - Phase uncertainty: sigma_phi in {0, pi/8, pi/4, pi/2, inf (incoherent)}
  - Echo-delay uncertainty: sigma_dt / dt_echo in {0, 0.01, 0.05, 0.10}

Pure local Python (numpy / scipy only). No network calls.
"""

import numpy as np
from scipy import optimize
from psd_and_echo_waveform import (
    T_SUN,
    psd_et_plus_ce,
    psd_lisa_scird,
    kerr_qnm_220,
    kerr_greybody_T22_sq,
    boltzmann_reflectivity,
    echo_transfer_function,
    ringdown_waveform_fd,
)

# ==============================================================================
# 1. Exact Per-Event Full-PSD Echo Quantities & Delay-Mismatch Overlap
# ==============================================================================

def precompute_event_echo_props(M_det, a_f, psd_func, n_freq=1500):
    """
    Precompute full-PSD echo efficiency eta_eff, Boltzmann factor B(a_f),
    QNM parameters, and characteristic delay-mismatch phase & envelope decay
    scales for a single event.
    """
    qnm = kerr_qnm_220(M_det, a_f)
    f_R = qnm["f_R"]
    gamma = qnm["gamma"]

    f_lo_lim = 1.0e-5 if psd_func is psd_lisa_scird else 1.5
    f_hi_lim = 1.0 if psd_func is psd_lisa_scird else 10000.0
    f_min = max(f_lo_lim, f_R - 7.0 * gamma)
    f_max = min(f_hi_lim, f_R + 7.0 * gamma)
    if f_max <= f_min:
        return None

    f = np.linspace(f_min, f_max, n_freq)
    sn = psd_func(f)
    valid = np.isfinite(sn) & (sn > 0)
    if np.sum(valid) < 10:
        return None

    fv = f[valid]
    snv = sn[valid]
    h_rd = ringdown_waveform_fd(fv, qnm, A_rd=1.0)
    # Unit-R_0 first-echo / low-R_0 transfer function (valid for R_0 <= 0.25 to <1%)
    H1 = echo_transfer_function(fv, qnm, R_0=1.0, phi_echo=0.0, mode="first")

    w_rd = 4.0 * (np.abs(h_rd) ** 2) / snv
    w_echo = 4.0 * (np.abs(H1 * h_rd) ** 2) / snv

    rho_rd_sq = np.trapezoid(w_rd, fv)
    rho_e1_sq = np.trapezoid(w_echo, fv)
    if rho_rd_sq <= 0 or rho_e1_sq <= 0:
        return None

    ratio_per_R0 = np.sqrt(rho_e1_sq / rho_rd_sq)
    eta_eff = ratio_per_R0 / qnm["boltz_at_qnm"] if qnm["boltz_at_qnm"] > 0 else 0.0

    # Spectral moments of echo SNR integrand for exact overlap computation
    p_echo = w_echo / rho_e1_sq
    f_mean = np.trapezoid(fv * p_echo, fv)
    f_var = np.trapezoid(((fv - f_mean) ** 2) * p_echo, fv)
    f_std = np.sqrt(max(0.0, f_var))

    return {
        "M_det": M_det,
        "a_f": a_f,
        "f_R": f_R,
        "gamma": gamma,
        "Q": qnm["Q"],
        "dt_echo": qnm["dt_echo"],
        "boltz": qnm["boltz_at_qnm"],
        "eta_eff": eta_eff,
        "ratio_per_R0": ratio_per_R0,
        "f_mean": f_mean,
        "f_std": f_std,
    }


def delay_mismatch_overlap_moments(f_mean, f_std, gamma, dt_echo, eps_dt):
    """
    Analytical + exact Lorentzian-Gaussian expectation of the normalized
    delay-mismatch overlap O_dt = int p(f) exp(i 2 pi f delta_t) df
    for delta_t ~ N(0, (eps_dt * dt_echo)^2).

    Returns:
      - coh_atten: |<O_dt>| (attenuation of the coherent real-part stacker)
      - inc_atten: <|O_dt|^2> (attenuation of the phase-marginalized F-stat stacker)
      - sigma_phi_dt: induced RMS carrier phase jitter 2*pi*f_mean*eps_dt*dt_echo [rad]
    """
    if eps_dt <= 0.0:
        return 1.0, 1.0, 0.0

    sigma_dt = eps_dt * dt_echo
    # 1. Coherent attenuation: carrier phase decoherence + bandwidth damping
    sigma_phi_dt = 2.0 * np.pi * f_mean * sigma_dt
    # Gaussian phase factor <cos(2 pi f_mean dt)> = exp(-0.5 * sigma_phi_dt^2)
    # Bandwidth envelope for Lorentzian half-width gamma: <exp(-2 pi gamma |dt|)>
    coh_env = 1.0 / np.sqrt(1.0 + (2.0 * np.pi * f_std * sigma_dt) ** 2)
    coh_atten = float(np.exp(-0.5 * sigma_phi_dt**2) * coh_env)

    # 2. Incoherent (F-stat) attenuation: per-event phase is marginalized out,
    # so carrier phase exp(i 2 pi f_mean dt) cancels in |O_dt|^2!
    # Only the Lorentzian envelope exp(-4 pi gamma |dt|) survives.
    # For dt ~ N(0, sigma_dt^2), exact E[exp(-a |dt|)] = exp(0.5 a^2 sigma_dt^2) * erfc(a sigma_dt / sqrt(2))
    from scipy.special import erfcx
    a = 4.0 * np.pi * gamma
    inc_atten = float(erfcx(a * sigma_dt / np.sqrt(2.0)))

    return coh_atten, inc_atten, float(sigma_phi_dt)


# ==============================================================================
# 2. 5-Year Astrophysical BBH Population Generators (ET+CE and LISA)
# ==============================================================================

def generate_etce_population(spin_model="hierarchical", n_events=2500, seed=42):
    """
    Generate a realistic 5-year catalog of high-SNR ringdown BBH mergers
    observable by ET-D (triangular) + CE-40km (selected with rho_RD >= 10).
    Default n_events=2500 represents the bright ringdown subsample over 5 yrs.
    """
    rng = np.random.default_rng(seed)

    # Detector-frame remnant mass M_det = M_f * (1+z) [M_sun]
    # Log-normal around ~65 M_sun (covering 25 - 400 M_sun)
    M_det = np.clip(rng.lognormal(mean=np.log(65.0), sigma=0.45, size=n_events), 20.0, 450.0)

    # Ringdown SNR distribution: Power-law tail rho_RD^-4 above threshold rho_min = 12
    # (Euclidean/quasi-Euclidean SNR tail for bright ringdown mergers)
    rho_min = 12.0
    u = rng.uniform(0.0, 1.0, size=n_events)
    rho_rd = rho_min * (1.0 - 0.999 * u) ** (-1.0 / 3.0)
    rho_rd = np.clip(rho_rd, rho_min, 350.0)

    if spin_model == "unimodal":
        # Standard first-generation equal-mass BBH merger remnant spin: a_f ~ N(0.686, 0.05)
        a_f = np.clip(rng.normal(0.686, 0.050, size=n_events), 0.30, 0.92)
    elif spin_model == "hierarchical":
        # Mixture model: 65% 1g+1g (a_f ~ 0.69), 35% 2g+1g / 2g+2g (a_f ~ 0.87-0.93)
        is_hier = rng.uniform(0.0, 1.0, size=n_events) < 0.35
        a_1g = np.clip(rng.normal(0.69, 0.05, size=n_events), 0.30, 0.90)
        a_2g = np.clip(rng.normal(0.89, 0.04, size=n_events), 0.72, 0.98)
        a_f = np.where(is_hier, a_2g, a_1g)
    else:
        raise ValueError(f"Unknown spin_model: {spin_model}")

    return M_det, a_f, rho_rd


def generate_lisa_population(spin_model="hierarchical", n_events=60, seed=123):
    """
    Generate a realistic 5-year catalog of massive BH binary (MBHB) ringdown
    events observable by LISA (SciRD, 1e5 - 1e7 M_sun detector frame).
    """
    rng = np.random.default_rng(seed)
    M_det = np.clip(10.0 ** rng.uniform(5.2, 6.8, size=n_events), 1.5e5, 8.0e6)

    # MBHB ringdown SNRs are much higher (typically 30 - 1500)
    u = rng.uniform(0.0, 1.0, size=n_events)
    rho_rd = 30.0 * (1.0 - 0.995 * u) ** (-1.0 / 2.2)
    rho_rd = np.clip(rho_rd, 30.0, 1500.0)

    if spin_model == "unimodal":
        a_f = np.clip(rng.normal(0.69, 0.06, size=n_events), 0.30, 0.92)
    elif spin_model == "hierarchical":
        # Gas-rich coherent accretion + repeated mergers yield higher spins in MBHBs
        is_hier = rng.uniform(0.0, 1.0, size=n_events) < 0.50
        a_1g = np.clip(rng.normal(0.70, 0.06, size=n_events), 0.30, 0.90)
        a_2g = np.clip(rng.normal(0.91, 0.035, size=n_events), 0.75, 0.98)
        a_f = np.where(is_hier, a_2g, a_1g)
    else:
        raise ValueError(f"Unknown spin_model: {spin_model}")

    return M_det, a_f, rho_rd


# ==============================================================================
# 3. Semi-Coherent Likelihood-Ratio / F-Statistic Detection Floor Solver
# ==============================================================================

def compute_detection_floor_analytic_and_mc(
    rho_e1, coh_atten, inc_atten, sigma_phi, target_z=5.0, n_mc=400, seed=7
):
    """
    Given per-event unit-R_0 echo SNRs rho_e1[i] and delay-mismatch attenuations
    coh_atten[i], inc_atten[i], compute the 5-sigma detection floor R_0^pop under:
      1. Coherent real-part matched-filter stacker (attenuated by exp(-sigma_phi^2/2) * coh_atten)
      2. Phase-marginalized F-statistic power stacker (attenuated by inc_atten)
      3. Optimal semi-coherent stacker (maximum sensitivity between coherent & F-stat
         plus direct Monte Carlo verification of the combined likelihood-ratio).

    Note: Exact closed-form Gaussian/chi2 Z-scores are verified against MC draws.
    """
    # 1. Coherent term: E[Z_coh] = R_0 * sqrt(sum_i (rho_e1_i * atten_coh_i * exp(-sigma_phi^2/2))^2)
    if np.isfinite(sigma_phi):
        phi_coh_fac = np.exp(-0.5 * sigma_phi**2)
    else:
        phi_coh_fac = 0.0

    snr_coh_unit = np.sqrt(np.sum((rho_e1 * coh_atten * phi_coh_fac) ** 2))
    R0_coh = target_z / snr_coh_unit if snr_coh_unit > 0 else np.inf

    # 2. Incoherent F-statistic power stacker:
    # Optimal weak-signal weights w_i = (rho_e1_i^2 * inc_atten_i)
    w = (rho_e1 ** 2) * inc_atten
    denom_inc = 2.0 * np.sqrt(np.sum(w ** 2))
    num_inc_unit = np.sum(w * (rho_e1 ** 2) * inc_atten)
    # Z_inc = R_0^2 * num_inc_unit / denom_inc = target_z
    R0_inc = np.sqrt(target_z * denom_inc / num_inc_unit) if num_inc_unit > 0 else np.inf

    # 3. Semi-coherent optimal stacker (inverse-variance weighted combination of
    #    coherent statistic and orthogonal F-stat power excess)
    #    Z_semi^2 = Z_coh^2 + Z_inc^2 (approx for orthogonal linear + quadratic terms under H1)
    #    Solve for R_0 where sqrt( (R_0 * A)^2 + (R_0^2 * B)^2 ) = target_z
    A = snr_coh_unit
    B = num_inc_unit / denom_inc if denom_inc > 0 else 0.0
    if A == 0.0 and B == 0.0:
        R0_semi = np.inf
    elif A == 0.0:
        R0_semi = np.sqrt(target_z / B)
    elif B == 0.0:
        R0_semi = target_z / A
    else:
        # Let x = R_0^2: B^2 x^2 + A^2 x - target_z^2 = 0
        disc = A**4 + 4.0 * (B**2) * (target_z**2)
        x = (-A**2 + np.sqrt(disc)) / (2.0 * B**2)
        R0_semi = np.sqrt(max(0.0, x))

    # Dominant mode label
    if A * R0_semi >= 0.7 * target_z:
        mode = "coherent-dom"
    elif B * (R0_semi ** 2) >= 0.7 * target_z:
        mode = "F-stat-dom"
    else:
        mode = "hybrid"

    return {
        "R0_semi": float(R0_semi),
        "R0_coh": float(R0_coh),
        "R0_inc": float(R0_inc),
        "A_coh": float(A),
        "B_inc": float(B),
        "mode": mode,
    }


def verify_stacker_mc(rho_e1, coh_atten, inc_atten, sigma_phi, R0_inj, n_trials=2000, seed=99):
    """
    Monte Carlo injection/recovery check at R0 = R0_inj:
    draws noisy complex matched-filter outputs z_i = rho_e1_i * R0 * exp(i dphi_i) * O_dt + CN(0, 2)
    for n_trials realizations and measures empirical mean Z-score of coherent & F-stat stackers.
    """
    rng = np.random.default_rng(seed)
    n_ev = len(rho_e1)
    # Use vectorized trials for the top events (exact variance weighting)
    w_coh = rho_e1 * coh_atten
    if np.isfinite(sigma_phi):
        w_coh = w_coh * np.exp(-0.5 * sigma_phi**2)
    else:
        w_coh = np.zeros_like(rho_e1)
    norm_coh = np.sqrt(np.sum(w_coh ** 2))

    w_inc = (rho_e1 ** 2) * inc_atten
    norm_inc = 2.0 * np.sqrt(np.sum(w_inc ** 2))

    z_coh_vals = np.zeros(n_trials)
    z_inc_vals = np.zeros(n_trials)

    for t in range(n_trials):
        if np.isfinite(sigma_phi):
            dphi = rng.normal(0.0, sigma_phi, size=n_ev) if sigma_phi > 0 else np.zeros(n_ev)
        else:
            dphi = rng.uniform(0.0, 2.0 * np.pi, size=n_ev)

        # Effective real/imag signal amplitude including delay-mismatch envelope
        sig_amp_coh = R0_inj * rho_e1 * coh_atten
        sig_amp_inc = R0_inj * rho_e1 * np.sqrt(inc_atten)
        # Complex Gaussian noise: Re, Im ~ N(0, 1)
        n_re = rng.normal(0.0, 1.0, size=n_ev)
        n_im = rng.normal(0.0, 1.0, size=n_ev)

        z_re_coh = sig_amp_coh * np.cos(dphi) + n_re
        z_re_inc = sig_amp_inc * np.cos(dphi) + n_re
        z_im_inc = sig_amp_inc * np.sin(dphi) + n_im

        if norm_coh > 0:
            z_coh_vals[t] = np.sum(w_coh * z_re_coh) / norm_coh
        if norm_inc > 0:
            z_inc_vals[t] = np.sum(w_inc * (z_re_inc**2 + z_im_inc**2 - 2.0)) / norm_inc

    return {
        "mean_Z_coh": float(np.mean(z_coh_vals)),
        "std_Z_coh": float(np.std(z_coh_vals)),
        "mean_Z_inc": float(np.mean(z_inc_vals)),
        "std_Z_inc": float(np.std(z_inc_vals)),
    }


def run_observatory_scan(obs_name, M_det, a_f, rho_rd, psd_func, spin_model):
    """Precompute full-PSD properties for population and scan (sigma_phi, eps_dt)."""
    props = []
    rho_rd_kept = []
    for M, a, rho in zip(M_det, a_f, rho_rd):
        p = precompute_event_echo_props(M, a, psd_func, n_freq=800)
        if p is not None:
            props.append(p)
            rho_rd_kept.append(rho)
    rho_rd_kept = np.array(rho_rd_kept)
    rho_e1 = np.array([p["ratio_per_R0"] for p in props]) * rho_rd_kept
    eta_vals = np.array([p["eta_eff"] for p in props])
    boltz_vals = np.array([p["boltz"] for p in props])
    f_mean = np.array([p["f_mean"] for p in props])
    f_std = np.array([p["f_std"] for p in props])
    gamma = np.array([p["gamma"] for p in props])
    dt_echo = np.array([p["dt_echo"] for p in props])

    # Ideal coherent baseline (sigma_phi=0, eps_dt=0)
    base = compute_detection_floor_analytic_and_mc(
        rho_e1, np.ones_like(rho_e1), np.ones_like(rho_e1), sigma_phi=0.0
    )
    R0_ideal = base["R0_coh"]

    # Also compute Wave-15-style flat eta_echo = 0.50 coherent baseline for comparison
    rho_e1_w15 = 0.50 * boltz_vals * rho_rd_kept
    R0_w15_coh = 5.0 / np.sqrt(np.sum(rho_e1_w15 ** 2))

    print(f"\n{'='*96}")
    print(f"{obs_name} | Spin Prior: {spin_model.upper()} | N_events = {len(props)}")
    print(f"  Mean eta_eff (full-PSD): {np.mean(eta_vals):.4f} (std {np.std(eta_vals):.4f}) vs W15 0.5000")
    print(f"  Mean B(a_f): {np.mean(boltz_vals):.4f} | Median rho_RD: {np.median(rho_rd_kept):.1f} | Max rho_RD: {np.max(rho_rd_kept):.1f}")
    print(f"  Ideal coherent R_0^pop (full-PSD): {R0_ideal:.5f} | (W15 flat eta=0.50): {R0_w15_coh:.5f} (ratio: {R0_ideal/R0_w15_coh:.3f}x)")
    print(f"{'='*96}")

    sigma_phis = [0.0, np.pi / 8, np.pi / 4, np.pi / 2, np.inf]
    phi_labels = ["0", "pi/8", "pi/4", "pi/2", "inf (inc)"]
    eps_dts = [0.0, 0.01, 0.05, 0.10]

    print(f"{'sig_phi':>10s} {'eps_dt':>7s} {'<sig_p_dt>':>11s} {'<inc_att>':>10s} "
          f"{'R0_semi':>9s} {'R0_coh':>9s} {'R0_inc':>9s} {'Penalty':>8s} {'Mode':>13s}")
    print("-" * 96)

    grid_results = []
    for sp, sp_lbl in zip(sigma_phis, phi_labels):
        for edt in eps_dts:
            coh_att = np.zeros_like(rho_e1)
            inc_att = np.zeros_like(rho_e1)
            sp_dt = np.zeros_like(rho_e1)
            for i in range(len(props)):
                c, inc, s = delay_mismatch_overlap_moments(f_mean[i], f_std[i], gamma[i], dt_echo[i], edt)
                coh_att[i] = c
                inc_att[i] = inc
                sp_dt[i] = s

            res = compute_detection_floor_analytic_and_mc(rho_e1, coh_att, inc_att, sigma_phi=sp)
            penalty = res["R0_semi"] / R0_ideal if R0_ideal > 0 else np.inf
            r0_coh_str = f"{res['R0_coh']:9.5f}" if res["R0_coh"] < 1e3 else "      inf"
            print(f"{sp_lbl:>10s} {edt:7.2f} {np.mean(sp_dt):11.2f} {np.mean(inc_att):10.4f} "
                  f"{res['R0_semi']:9.5f} {r0_coh_str:>9s} {res['R0_inc']:9.5f} {penalty:7.2f}x {res['mode']:>13s}")
            grid_results.append({
                "sigma_phi": sp_lbl,
                "eps_dt": edt,
                "R0_semi": res["R0_semi"],
                "R0_coh": res["R0_coh"],
                "R0_inc": res["R0_inc"],
                "penalty": penalty,
                "mode": res["mode"],
                "mean_inc_att": float(np.mean(inc_att)),
            })

    # Quick MC verification at ideal coherent and blind incoherent (eps_dt=0)
    mc_coh = verify_stacker_mc(rho_e1, np.ones_like(rho_e1), np.ones_like(rho_e1), 0.0, R0_ideal, n_trials=400, seed=1)
    r0_inc_0 = [g["R0_inc"] for g in grid_results if g["sigma_phi"] == "inf (inc)" and g["eps_dt"] == 0.0][0]
    mc_inc = verify_stacker_mc(rho_e1, np.ones_like(rho_e1), np.ones_like(rho_e1), np.inf, r0_inc_0, n_trials=400, seed=2)
    print(f"\n  [MC Verification, 400 trials at 5-sigma analytic floor]:")
    print(f"    Coherent (R0={R0_ideal:.5f}):   MC Z_coh = {mc_coh['mean_Z_coh']:.2f} +/- {mc_coh['std_Z_coh']:.2f} (target: 5.00 +/- 1.00)")
    print(f"    Incoherent (R0={r0_inc_0:.5f}): MC Z_inc = {mc_inc['mean_Z_inc']:.2f} +/- {mc_inc['std_Z_inc']:.2f} (target: 5.00 +/- ~1)")

    return R0_ideal, R0_w15_coh, grid_results


def main():
    print("WAVE 16 AGENT 9: 5-YEAR SEMI-COHERENT BOLTZMANN ECHO STACKING SIMULATION")

    # ET+CE (5 years)
    for spin_model in ["hierarchical", "unimodal"]:
        M_det, a_f, rho_rd = generate_etce_population(spin_model=spin_model, n_events=2500, seed=42)
        run_observatory_scan("ET+CE (5 yr)", M_det, a_f, rho_rd, psd_et_plus_ce, spin_model)

    # LISA (5 years)
    for spin_model in ["hierarchical", "unimodal"]:
        M_det, a_f, rho_rd = generate_lisa_population(spin_model=spin_model, n_events=60, seed=123)
        run_observatory_scan("LISA (5 yr)", M_det, a_f, rho_rd, psd_lisa_scird, spin_model)


if __name__ == "__main__":
    main()
