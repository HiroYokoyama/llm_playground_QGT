"""
stage2_optimizer.py
Baseline single-mode Stage-2 optimizer and upgraded multi-harmonic +
phase-dispersion + bandwidth-matched Stage-2 coherent optimizer, plus
exact end-to-end colored-noise Monte Carlo calibration (Gumbel beta=1).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest, gumbel_r
from physics_models import detector_psd, echo_train_freq_template, dual_mode_freq_template


def build_freq_grid(cfg: dict, n_freq: int = 512):
    """
    Build a detector-appropriate frequency grid covering both (2,2,0) and (3,3,0)
    QNM/echo comb bands with enough resolution to resolve narrow Lorentzian teeth.
    """
    f22 = cfg["f22_Hz"]
    f33 = cfg["f33_Hz"]
    gamma22 = 1.0 / (2.0 * np.pi * cfg["tau22_s"])
    gamma33 = 1.0 / (2.0 * np.pi * cfg["tau33_s"])
    f_lo = max(f22 - 4.0 * gamma22, 1e-4 if cfg["detector"] == "LISA" else 10.0)
    f_hi = f33 + 4.0 * gamma33
    f = np.linspace(f_lo, f_hi, n_freq, dtype=np.float64)
    df = float(f[1] - f[0])
    psd = detector_psd(f, cfg["detector"])
    return f, df, psd


def whiten_template(h: np.ndarray, psd: np.ndarray, df: float) -> np.ndarray:
    """
    Return whitened unit-norm template u such that <u|u> = 2 * sum |u_k|^2 = 1
    under standard complex noise z_k ~ CN(0, 1) (Re, Im ~ N(0, 1/sqrt(2))).
    With whitened data d_k = h_sig_k / sqrt(S_n) * sqrt(4 df) + n_k,
      E[|sum conj(u_k) * d_k|^2] = SNR^2 + 1,
    wait: let's be exact!
    If n_k ~ CN(0, 2) (Re, Im ~ N(0, 1)) and sum |u_k|^2 = 1:
      z = sum conj(u_k) n_k => Re(z), Im(z) ~ N(0, 1)
      |z|^2 = rho^2 ~ chi^2_2
      T = 0.5 * |z|^2 ~ Exp(1)!
    And signal inner product:
      SNR^2 = 4 df * sum |h_k|^2 / S_n(f_k).
    """
    w = h * np.sqrt(4.0 * df / psd)
    norm = np.sqrt(np.sum(np.abs(w) ** 2))
    if norm <= 0.0:
        return np.zeros_like(w)
    return w / norm


def signal_snr_norm(h: np.ndarray, psd: np.ndarray, df: float) -> float:
    return float(np.sqrt(np.sum(4.0 * df * np.abs(h) ** 2 / psd)))


def build_stage2_bank(
    cfg: dict,
    f: np.ndarray,
    df: float,
    psd: np.ndarray,
    mode: str = "upgraded",
):
    """
    Construct the whitened template matrix U of shape (n_templates, n_freq)
    for Stage-2 coherent optimization.

    mode == 'baseline':
        Single-mode (2,2) only, zero dispersion (dphi1=0, dphi2=0),
        fixed moderate-Q template reflectivity (R_tpl=0.75).
        Continuous delay grid around nominal dt_echo.
    mode == 'upgraded':
        Coherent dual-mode (2,2)+(3,3), echo-index phase dispersion dphi1 & dphi2,
        spectral comb bandwidth matching via R_tpl grid.
    """
    dt0 = cfg["dt_echo_s"]
    templates = []
    meta = []

    if mode == "baseline":
        # 41-point delay grid spanning +/- 0.8% around dt_echo
        # Single-mode (2,2), no dispersion, fixed moderate-Q R=0.75
        dt_rel = np.linspace(-0.008, 0.008, 41)
        R_tpl = 0.75
        for dr in dt_rel:
            dt = dt0 * (1.0 + dr)
            h22 = echo_train_freq_template(
                f, cfg["f22_Hz"], cfg["tau22_s"], dt, R_tpl, min(cfg["n_echo"], 16),
                phi0=0.0, dphi1=0.0, dphi2=0.0, bw_scale=1.0,
            )
            u = whiten_template(h22, psd, df)
            templates.append(u)
            meta.append({"dt": dt, "R_tpl": R_tpl, "dphi1": 0.0, "dphi2": 0.0, "bw_scale": 1.0, "dual_mode": False})

    elif mode == "upgraded":
        # Coarse-to-fine coherent multi-harmonic bank covering:
        #   - delay offsets around dt0
        #   - linear echo-index phase dispersion dphi1
        #   - spectral comb bandwidth / effective reflectivity R_tpl
        #   - coherent (2,2)+(3,3) dual-mode stacking
        dt_rel = np.linspace(-0.006, 0.006, 17)
        if cfg["model"] == "IIb":
            R_grid = [0.70, 0.78]
            dphi1_grid = [0.0, 0.08]
            dphi2_val = 0.001
        else:
            R_grid = [0.88, 0.94, 0.965]
            dphi1_grid = [0.0, 0.14, 0.26, 0.34]
            dphi2_val = cfg["dphi2_rad"]

        for dr in dt_rel:
            dt = dt0 * (1.0 + dr)
            for R_tpl in R_grid:
                for dp1 in dphi1_grid:
                    h22, h33 = dual_mode_freq_template(
                        f, cfg, dt, R_tpl,
                        phi0=0.0, dphi1=dp1, dphi2=dphi2_val,
                        bw_scale=1.0, include_33=True,
                    )
                    u = whiten_template(h22 + h33, psd, df)
                    templates.append(u)
                    meta.append({
                        "dt": dt, "R_tpl": R_tpl, "dphi1": dp1, "dphi2": dphi2_val,
                        "bw_scale": 1.0, "dual_mode": True,
                    })
    else:
        raise ValueError(f"Unknown mode: {mode}")

    U = np.vstack(templates).astype(np.complex128)
    return U, meta


def calibrate_null_gumbel(
    U: np.ndarray,
    n_noise: int = 1600,
    seed: int = 42,
    batch_size: int = 400,
):
    """
    End-to-end pure-noise Monte Carlo calibration of T_max = max_j (0.5 * |<u_j|n>|^2)
    on n_noise colored Gaussian realizations (zero analytical N_eff shortcuts).

    In the whitened basis, colored Gaussian noise with PSD S_n(f) has independent
    components Re(n_k), Im(n_k) ~ N(0, 1), so for each unit-norm template u_j,
    Re(<u_j|n>), Im(<u_j|n>) ~ N(0, 1) and T_j = 0.5 * |<u_j|n>|^2 ~ Exp(1).

    Returns a dictionary containing:
      - T_max samples (summary stats)
      - MLE Gumbel (mu_free, beta_free)
      - Exact beta=1 Gumbel location mu_beta1 = mean(T_max) - gamma_EM
      - KS test against Gumbel(mu_beta1, scale=1.0)
      - Calibrated 5-sigma threshold T_5sig = mu_beta1 - ln(-ln(1 - p_5sig))
      - Empirical 3-sigma / 99% quantiles directly from MC samples
    """
    rng = np.random.default_rng(seed)
    n_freq = U.shape[1]
    U_conj_T = np.ascontiguousarray(U.conj().T)  # (n_freq, n_tpl)

    t_max_all = np.empty(n_noise, dtype=np.float64)
    idx = 0
    while idx < n_noise:
        b = min(batch_size, n_noise - idx)
        # Complex white noise in whitened basis: Re, Im ~ N(0, 1)
        n_re = rng.standard_normal((b, n_freq))
        n_im = rng.standard_normal((b, n_freq))
        n_c = n_re + 1j * n_im
        z = n_c @ U_conj_T  # (b, n_tpl)
        t_vals = 0.5 * (z.real ** 2 + z.imag ** 2)
        t_max_all[idx:idx + b] = np.max(t_vals, axis=1)
        idx += b

    # MLE Gumbel fit (free mu, beta)
    mu_free, beta_free = gumbel_r.fit(t_max_all)

    # Exact beta=1 Gumbel location via MLE:
    # For Gumbel(mu, 1), MLE mu = -ln(mean(exp(-T_i)))
    # Also cross-check with method of moments: mu_mom = mean(T) - 0.5772156649
    gamma_em = 0.5772156649015329
    mu_beta1_mle = float(-np.log(np.mean(np.exp(-t_max_all))))
    mu_beta1_mom = float(np.mean(t_max_all) - gamma_em)

    # Kolmogorov-Smirnov test comparing empirical T_max vs Gumbel(mu_beta1, beta=1)
    ks_b1 = kstest(t_max_all, "gumbel_r", args=(mu_beta1_mle, 1.0))
    ks_free = kstest(t_max_all, "gumbel_r", args=(mu_free, beta_free))

    # Effective trials N_eff inferred purely from empirical MC calibration
    n_eff_emp = float(np.exp(mu_beta1_mle))

    # One-sided 5-sigma Gaussian false-alarm probability: p = 2.866515718791933e-7
    p_5sig = 2.866515718791933e-7
    p_3sig = 1.349898031630095e-3
    # Gumbel quantile: F(T) = 1 - p = exp(-exp(-(T - mu)/beta))
    T_5sig_beta1 = float(mu_beta1_mle - np.log(-np.log(1.0 - p_5sig)))
    T_5sig_free = float(mu_free - beta_free * np.log(-np.log(1.0 - p_5sig)))
    T_3sig_beta1 = float(mu_beta1_mle - np.log(-np.log(1.0 - p_3sig)))

    # Empirical quantiles directly from MC
    q99_emp = float(np.quantile(t_max_all, 0.99))
    q998_emp = float(np.quantile(t_max_all, 1.0 - 0.002))

    # Bootstrap uncertainty on beta_free and T_5sig_beta1
    rng_bs = np.random.default_rng(seed + 1000)
    betas_bs = np.empty(200)
    mu1_bs = np.empty(200)
    for k in range(200):
        samp = rng_bs.choice(t_max_all, size=n_noise, replace=True)
        _, b_k = gumbel_r.fit(samp)
        betas_bs[k] = b_k
        mu1_bs[k] = -np.log(np.mean(np.exp(-samp)))

    return {
        "n_noise": int(n_noise),
        "n_templates": int(U.shape[0]),
        "n_eff_empirical": n_eff_emp,
        "mean_T_max": float(np.mean(t_max_all)),
        "std_T_max": float(np.std(t_max_all)),
        "mu_free": float(mu_free),
        "beta_free": float(beta_free),
        "beta_free_se": float(np.std(betas_bs)),
        "mu_beta1_mle": mu_beta1_mle,
        "mu_beta1_mom": mu_beta1_mom,
        "mu_beta1_se": float(np.std(mu1_bs)),
        "ks_stat_beta1": float(ks_b1.statistic),
        "ks_pval_beta1": float(ks_b1.pvalue),
        "ks_stat_free": float(ks_free.statistic),
        "ks_pval_free": float(ks_free.pvalue),
        "T_3sig_beta1": T_3sig_beta1,
        "T_5sig_beta1": T_5sig_beta1,
        "T_5sig_free": T_5sig_free,
        "rho_5sig_beta1": float(np.sqrt(2.0 * T_5sig_beta1)),
        "q99_empirical": q99_emp,
        "q998_empirical": q998_emp,
        "t_max_samples": t_max_all,
    }


def continuous_refine_signal(
    h_sig_w: np.ndarray,
    cfg: dict,
    f: np.ndarray,
    df: float,
    psd: np.ndarray,
    init_meta: dict,
    mode: str = "upgraded",
):
    """
    Continuous local refinement around the best coarse-bank template using
    Nelder-Mead on (dt_echo) for baseline, or (dt_echo, R_tpl, dphi1, dphi2)
    for the upgraded multi-harmonic phase-dispersion optimizer.
    """
    sig_norm = float(np.sqrt(np.sum(np.abs(h_sig_w) ** 2)))

    if mode == "baseline":
        def neg_overlap(x):
            dt = x[0]
            if dt <= 0.5 * cfg["dt_echo_s"] or dt >= 1.5 * cfg["dt_echo_s"]:
                return 0.0
            h22 = echo_train_freq_template(
                f, cfg["f22_Hz"], cfg["tau22_s"], dt, 0.75, min(cfg["n_echo"], 16),
                phi0=0.0, dphi1=0.0, dphi2=0.0, bw_scale=1.0,
            )
            u = whiten_template(h22, psd, df)
            return -float(np.abs(np.vdot(u, h_sig_w)) / max(sig_norm, 1e-30))

        res = minimize(
            neg_overlap,
            x0=[init_meta["dt"]],
            method="Nelder-Mead",
            options={"xatol": cfg["dt_echo_s"] * 1e-5, "fatol": 1e-4, "maxiter": 60},
        )
        return float(-res.fun), {"dt": float(res.x[0]), "R_tpl": 0.75, "dphi1": 0.0, "dphi2": 0.0}

    else:
        def neg_overlap(x):
            dt, R_tpl, dp1, dp2 = x
            if (
                dt <= 0.9 * cfg["dt_echo_s"]
                or dt >= 1.1 * cfg["dt_echo_s"]
                or R_tpl < 0.50
                or R_tpl > 0.985
                or abs(dp1) > 1.0
                or abs(dp2) > 0.1
            ):
                return 0.0
            h22, h33 = dual_mode_freq_template(
                f, cfg, dt, R_tpl,
                phi0=0.0, dphi1=dp1, dphi2=dp2,
                bw_scale=1.0, include_33=True,
            )
            u = whiten_template(h22 + h33, psd, df)
            return -float(np.abs(np.vdot(u, h_sig_w)) / max(sig_norm, 1e-30))

        x0 = [init_meta["dt"], init_meta["R_tpl"], init_meta["dphi1"], init_meta["dphi2"]]
        res = minimize(
            neg_overlap,
            x0=x0,
            method="Nelder-Mead",
            options={"maxiter": 180, "fatol": 1e-4},
        )
        return float(-res.fun), {
            "dt": float(res.x[0]),
            "R_tpl": float(res.x[1]),
            "dphi1": float(res.x[2]),
            "dphi2": float(res.x[3]),
        }
