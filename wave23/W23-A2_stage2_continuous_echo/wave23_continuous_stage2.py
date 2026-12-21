#!/usr/bin/env python3
"""
Wave 23 Agent 2:
Continuous Stage-2 Delay+Phase Optimizer (dt_echo, alpha_phase, phi_0)
for Extremal-Spin (a = 0.95, 0.98, 0.99) Multi-Echo Template Banks
+ End-to-End Empirical Noise-Only MC (including Stage-2 continuous refinement!)
+ Semi-Coherent Echo-Comb Power Stack comparison at a = 0.99.

Pure local Python (numpy / scipy). No external/network calls.
"""

import json
import csv
import time
import numpy as np
from scipy import stats, optimize, linalg

# ---------------------------------------------------------------------------
# Physical constants & Wave 22 benchmark configuration
# ---------------------------------------------------------------------------
M_SUN_SEC = 4.925490947641267e-6  # seconds per solar mass
SIGMA_PHI_CUM = 0.083             # cumulative phase jitter (rad)
N_ECHO = 8                        # number of echoes in coherent train
M_MODE = 2                        # dominant (l=2, m=2) QNM/echo azimuthal index
EULER_GAMMA = 0.5772156649015329

P_3SIGMA_1S = stats.norm.sf(3.0)  # 1.3499e-3
P_5SIGMA_1S = stats.norm.sf(5.0)  # 2.8665e-7
RHO_3SIGMA_0 = float(np.sqrt(-2.0 * np.log(P_3SIGMA_1S)))
RHO_5SIGMA_0 = float(np.sqrt(-2.0 * np.log(P_5SIGMA_1S)))

N_FREQ = 48
TOP_K = 3
N_NOISE = 1500
N_INJ = 300
RNG_SEED = 20261223

DETECTORS = {
    "ET-D": {
        "M_f": 62.0,
        "sigma_M_frac": 0.012,
        "sigma_a": 0.006,
        "snr_ringdown": 120.0,
        "f_low": 5.0,
        "f_high": 2000.0,
    },
    "CE": {
        "M_f": 62.0,
        "sigma_M_frac": 0.008,
        "sigma_a": 0.004,
        "snr_ringdown": 200.0,
        "f_low": 5.0,
        "f_high": 2000.0,
    },
    "LISA": {
        "M_f": 1.0e6,
        "sigma_M_frac": 0.005,
        "sigma_a": 0.002,
        "snr_ringdown": 350.0,
        "f_low": 1.0e-4,
        "f_high": 0.1,
    },
}

BASE_CEILINGS = {
    ("ET-D", "Model_III"): 0.368,
    ("ET-D", "Model_IIb"): 0.402,
    ("CE",   "Model_III"): 0.382,
    ("CE",   "Model_IIb"): 0.415,
    ("LISA", "Model_III"): 0.396,
    ("LISA", "Model_IIb"): 0.428,
}


# ---------------------------------------------------------------------------
# Exact Wave 22 Kerr & Reflectivity Physics
# ---------------------------------------------------------------------------
def kerr_params(M_solar, a):
    M_sec = M_solar * M_SUN_SEC
    sq = np.sqrt(max(1.0 - a * a, 1e-12))
    r_plus = 1.0 + sq
    omega_H = a / (2.0 * r_plus)
    kappa = sq / (2.0 * r_plus)
    T_H = kappa / (2.0 * np.pi)
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    q1, q2, q3 = 0.7000, 1.4187, -0.4990
    M_omega_R = f1 + f2 * (1.0 - a) ** f3
    Q = q1 + q2 * (1.0 - a) ** q3
    f_qnm_Hz = M_omega_R / (2.0 * np.pi * M_sec)
    tau_qnm_s = (2.0 * Q / M_omega_R) * M_sec
    f_superrad_Hz = (M_MODE * omega_H) / (2.0 * np.pi * M_sec)
    C_cav = 87.5 if M_solar < 1e3 else 100.0
    t_echo_s = (M_sec / kappa) * C_cav
    return {
        "M_sec": M_sec,
        "r_plus": r_plus,
        "omega_H": omega_H,
        "kappa": kappa,
        "T_H": T_H,
        "f_qnm_Hz": f_qnm_Hz,
        "tau_qnm_s": tau_qnm_s,
        "f_superrad_Hz": f_superrad_Hz,
        "t_echo_s": t_echo_s,
        "C_cav": C_cav,
    }


def detector_asd_shape(f, det_name):
    if det_name == "ET-D":
        x = f / 100.0
        psd = 1e-48 * (2.39e-27 * x**-15.64 + 0.349 * x**-2.145 + 1.76 * x**-0.12 + 0.409 * x**1.10) ** 2
        return np.sqrt(np.maximum(psd, 1e-60))
    elif det_name == "CE":
        x = f / 100.0
        psd = 1e-49 * (0.01 * x**-6.0 + 0.4 * x**-1.2 + 0.8 + 0.6 * x**1.8) ** 2
        return np.sqrt(np.maximum(psd, 1e-60))
    else:
        f_star = 19.09e-3
        P_oms = (1.5e-11) ** 2 * (1.0 + (2e-3 / f) ** 4)
        P_acc = (3e-15) ** 2 * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8e-3) ** 4)
        L = 2.5e9
        S_n = (10.0 / (3.0 * L**2)) * (P_oms + 4.0 * P_acc / (2.0 * np.pi * f) ** 4) * (1.0 + 0.6 * (f / f_star) ** 2)
        return np.sqrt(np.maximum(S_n, 1e-60))


def echo_amplitude_weights(freqs, kp, model_name):
    M_omega = 2.0 * np.pi * freqs * kp["M_sec"]
    d_omega = M_omega - M_MODE * kp["omega_H"]
    if model_name == "Model_III":
        eff_T = max(kp["T_H"], 0.002)
        R_mag = np.exp(-np.abs(d_omega) / (2.0 * eff_T + 0.015))
    elif model_name == "Model_IIb":
        gamma_fgr = 0.08 + 0.5 * kp["T_H"]
        R_mag = 1.0 / np.sqrt(1.0 + (d_omega / gamma_fgr) ** 2)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    f0 = kp["f_qnm_Hz"]
    df = 1.0 / (np.pi * kp["tau_qnm_s"])
    S_exc = 1.0 / (1.0 + ((freqs - f0) / (2.5 * df)) ** 2)
    return R_mag * S_exc


def echo_decay_weights(model_name, a):
    k = np.arange(1, N_ECHO + 1, dtype=float)
    if model_name == "Model_III":
        r_eff = 0.72 + 0.14 * (a - 0.90) / 0.09
    else:
        r_eff = 0.78 + 0.10 * (a - 0.90) / 0.09
    r_eff = np.clip(r_eff, 0.5, 0.95)
    w = (r_eff ** (k - 1.0)) / (1.0 + 0.08 * (k - 1.0))
    w /= np.sqrt(np.sum(w**2))
    return w


def intrinsic_alpha_spread(a, model_name):
    sq = np.sqrt(max(1.0 - a * a, 1e-6))
    sq0 = np.sqrt(1.0 - 0.90 * 0.90)
    scale = (sq0 / sq) ** 1.35
    if model_name == "Model_III":
        return 0.058 * scale
    else:
        return 0.044 * scale


def bw_factor_fn(model_name, a_ref):
    if model_name == "Model_III":
        return 1.0 - 0.14 * ((a_ref - 0.90) / 0.09) ** 1.6
    return 1.0 - 0.05 * ((a_ref - 0.90) / 0.09) ** 1.4


def area_frac_fn(eps, base_ceiling):
    delta_dec = 2.0 * np.log10(max(eps, 1e-6) / base_ceiling)
    return float(np.clip(1.0 + delta_dec / 1.20, 0.0, 1.0))


def build_template_vector(M_f, a_f, alpha_phase, M_ref, a_ref, kp_ref, freqs, whiten_w, w_echo, model_name):
    kp = kerr_params(M_f, a_f)
    dt_echo = kp["t_echo_s"] - kp_ref["t_echo_s"]
    df_norm = (kp["f_superrad_Hz"] - kp_ref["f_superrad_Hz"]) * 2.0 * np.pi
    A_f = echo_amplitude_weights(freqs, kp, model_name) * whiten_w
    A_norm = np.sqrt(np.sum(A_f**2))
    if A_norm > 0:
        A_f = A_f / A_norm
    k = np.arange(1, N_ECHO + 1, dtype=float)
    phase_f = 2.0 * np.pi * freqs[:, None] * dt_echo * k[None, :]
    phase_alpha = alpha_phase * k[None, :]
    phase_disp = (df_norm * kp_ref["tau_qnm_s"] * 0.25) * k[None, :]
    tpl = (A_f[:, None] * w_echo[None, :]) * np.exp(-1j * (phase_f + phase_alpha + phase_disp))
    flat = tpl.ravel()
    norm = np.linalg.norm(flat)
    return flat / norm if norm > 0 else flat


def template_params(M_f, a_f, alpha_phase, kp_ref, freqs, whiten_w, w_echo, model_name):
    """Return unit-norm A_f, dt_echo, alpha_eff = alpha_phase + phase_disp."""
    kp = kerr_params(M_f, a_f)
    dt_echo = kp["t_echo_s"] - kp_ref["t_echo_s"]
    df_norm = (kp["f_superrad_Hz"] - kp_ref["f_superrad_Hz"]) * 2.0 * np.pi
    phase_disp = df_norm * kp_ref["tau_qnm_s"] * 0.25
    A_f = echo_amplitude_weights(freqs, kp, model_name) * whiten_w
    A_norm = np.sqrt(np.sum(A_f**2))
    if A_norm > 0:
        A_f = A_f / A_norm
    return A_f, dt_echo, alpha_phase + phase_disp


# ---------------------------------------------------------------------------
# Fast Vectorized Continuous Stage-2 Delay + Phase Optimizer
# ---------------------------------------------------------------------------
def build_stage1_bank(det_name, a_ref, model_name):
    det = DETECTORS[det_name]
    M_ref = det["M_f"]
    sigma_M = M_ref * det["sigma_M_frac"]
    sigma_a = det["sigma_a"]
    sigma_alpha = intrinsic_alpha_spread(a_ref, model_name)
    kp_ref = kerr_params(M_ref, a_ref)

    f_center = kp_ref["f_qnm_Hz"]
    f_lo = max(det["f_low"], 0.55 * kp_ref["f_superrad_Hz"])
    f_hi = min(det["f_high"], 1.45 * f_center)
    freqs = np.linspace(f_lo, f_hi, N_FREQ)
    whiten_w = 1.0 / detector_asd_shape(freqs, det_name)
    w_echo = echo_decay_weights(model_name, a_ref)

    sq_ratio = np.sqrt(1.0 - 0.90**2) / np.sqrt(max(1.0 - a_ref**2, 1e-6))
    n_M = int(np.clip(round(3 + 1.2 * sq_ratio), 3, 7))
    n_a = int(np.clip(round(3 + 1.4 * sq_ratio), 3, 7))
    n_al = int(np.clip(np.ceil((4.0 * sigma_alpha) / 0.14) + 1, 3, 13))

    M_vals = np.linspace(M_ref - 1.8 * sigma_M, M_ref + 1.8 * sigma_M, n_M)
    a_lo = max(0.5, a_ref - 1.8 * sigma_a)
    a_hi = min(0.998, a_ref + 1.8 * sigma_a)
    a_vals = np.linspace(a_lo, a_hi, n_a)
    al_vals = np.linspace(-2.0 * sigma_alpha, 2.0 * sigma_alpha, n_al)

    grid_pts = []
    tpls = []
    envs = []
    dts = []
    al_effs = []
    for m in M_vals:
        for a in a_vals:
            A_f, dt, p_disp = template_params(m, a, 0.0, kp_ref, freqs, whiten_w, w_echo, model_name)
            for al in al_vals:
                grid_pts.append((m, a, al))
                envs.append(A_f)
                dts.append(dt)
                al_effs.append(al + p_disp)
                k = np.arange(1, N_ECHO + 1, dtype=float)
                tpl = (A_f[:, None] * w_echo[None, :]) * np.exp(
                    -1j * (2.0 * np.pi * freqs[:, None] * dt * k[None, :] + (al + p_disp) * k[None, :])
                )
                flat = tpl.ravel()
                flat /= np.linalg.norm(flat)
                tpls.append(flat)

    T_s1 = np.vstack(tpls)
    # Estimate characteristic posterior delay span & delay spacing
    dt_vals_unique = np.sort(np.unique(dts))
    median_ddt = float(np.median(np.diff(dt_vals_unique))) if len(dt_vals_unique) > 1 else 0.0
    dt_min_post = float(np.min(dt_vals_unique))
    dt_max_post = float(np.max(dt_vals_unique))

    # Effective delay resolution of the echo comb: delta_t_res ~ 1 / (2*pi*std(2*pi*f)*rms(k))
    # More precisely, phase change 2*pi*bw_eff*k_rms*dt = 1 rad
    A_ref = echo_amplitude_weights(freqs, kp_ref, model_name) * whiten_w
    A_ref /= np.linalg.norm(A_ref)
    p_f = A_ref**2
    f_mean = float(np.sum(p_f * freqs))
    f_std = float(np.sqrt(max(np.sum(p_f * (freqs - f_mean) ** 2), 1e-24)))
    k_arr = np.arange(1, N_ECHO + 1, dtype=float)
    k_rms = float(np.sqrt(np.sum((w_echo**2) * (k_arr**2))))
    # Resolution half-width where match drops to ~0.88 (1 rad phase spread across f and k)
    dt_res = 1.0 / (2.0 * np.pi * max(f_std, 1e-12) * k_rms)

    return {
        "det_name": det_name,
        "model_name": model_name,
        "a_ref": a_ref,
        "M_ref": M_ref,
        "sigma_M": sigma_M,
        "sigma_a": sigma_a,
        "sigma_alpha": sigma_alpha,
        "kp_ref": kp_ref,
        "freqs": freqs,
        "whiten_w": whiten_w,
        "w_echo": w_echo,
        "A_ref": A_ref,
        "k_arr": k_arr,
        "T_s1": T_s1,
        "grid_pts": grid_pts,
        "envs": envs,
        "dts": np.array(dts),
        "al_effs": np.array(al_effs),
        "n_M": n_M,
        "n_a": n_a,
        "n_al": n_al,
        "n_tpl_s1": len(grid_pts),
        "dt_min_post": dt_min_post,
        "dt_max_post": dt_max_post,
        "median_ddt": median_ddt,
        "dt_res": dt_res,
        "f_std": f_std,
        "k_rms": k_rms,
    }


def continuous_stage2_refine_single(d_mat, bank, s1_scores, top_k=TOP_K, n_local_dt=9):
    """
    Continuous Stage-2 optimizer refining (dt_echo, alpha_eff, phi_0)
    around the top-K Stage-1 triggers:
      1) Pick top-K distinct (dt_0, alpha_0) triggers from Stage-1.
      2) For each trigger, run a fine local delay scan across
         [dt_0 - half_win, dt_0 + half_win] where half_win = max(0.65*median_ddt, 1.5*dt_res),
         with analytical alpha_eff coarse optimization via zero-padded FFT (N_fft=64)
         and exact analytical phi_0 maximization |z|.
      3) Polish the best candidate continuously in (dt_echo, alpha_eff) using
         scipy.optimize.minimize(method='Powell') (exact analytical phi_0*).
    Returns (s1_max, s2_cont_max, best_dt, best_alpha).
    """
    freqs = bank["freqs"]
    w_echo = bank["w_echo"]
    k_arr = bank["k_arr"]
    dts = bank["dts"]
    al_effs = bank["al_effs"]
    envs = bank["envs"]
    two_pi_f = 2.0 * np.pi * freqs[:, None] * k_arr[None, :]  # (N_f, N_e)

    s1_max = float(np.max(s1_scores))
    # Select top-K triggers sorted by Stage-1 score
    top_idx = np.argsort(s1_scores)[-top_k:][::-1]

    # Precompute phase factor for fast 1D alpha FFT (N_fft=64, covers [-pi, pi])
    al_grid = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    exp_al = np.exp(1j * np.outer(al_grid, k_arr))  # (32, N_e)

    half_win = max(1.2 * bank["dt_res"], 0.65 * bank["median_ddt"])
    # Cap window to stay within physically relevant posterior neighborhood
    dt_span = bank["dt_max_post"] - bank["dt_min_post"]
    half_win = min(half_win, 0.35 * max(dt_span, bank["dt_res"]))

    best_score = s1_max
    best_dt = float(dts[top_idx[0]])
    best_al = float(al_effs[top_idx[0]])
    best_W = None

    for idx in top_idx:
        dt0 = float(dts[idx])
        al0 = float(al_effs[idx])
        A_f = envs[idx]
        W_fk = d_mat * (A_f[:, None] * w_echo[None, :])  # (N_f, N_e)

        # Fine local delay scan around dt0
        lo = max(bank["dt_min_post"] - bank["dt_res"], dt0 - half_win)
        hi = min(bank["dt_max_post"] + bank["dt_res"], dt0 + half_win)
        dt_scan = np.linspace(lo, hi, n_local_dt)

        # Vectorized evaluation of c_k(dt) for all dt in dt_scan:
        # c[t, k] = sum_f W_fk[f, k] * exp(i * 2*pi*f*k*dt[t])
        # Use direct loop over n_local_dt (small!)
        best_local = -1.0
        best_local_dt = dt0
        best_local_al = al0
        for dt_c in dt_scan:
            c_k = np.sum(W_fk * np.exp(1j * two_pi_f * dt_c), axis=0)  # (N_e,)
            # Max over alpha_eff in [-pi, pi]
            z_al = np.abs(exp_al @ c_k)
            j_al = int(np.argmax(z_al))
            sc = float(z_al[j_al])
            if sc > best_local:
                best_local = sc
                best_local_dt = float(dt_c)
                best_local_al = float(al_grid[j_al])

        if best_local > best_score:
            best_score = best_local
            best_dt = best_local_dt
            best_al = best_local_al
            best_W = W_fk

    # Continuous polish around the single best candidate using Powell (derivative-free)
    if best_W is None:
        idx0 = int(top_idx[0])
        best_W = d_mat * (envs[idx0][:, None] * w_echo[None, :])

    dt_lo_b = max(bank["dt_min_post"] - 1.5 * bank["dt_res"], best_dt - 0.5 * half_win)
    dt_hi_b = min(bank["dt_max_post"] + 1.5 * bank["dt_res"], best_dt + 0.5 * half_win)

    def neg_abs_z(x):
        dt_c, al_c = x[0], x[1]
        if dt_c < dt_lo_b or dt_c > dt_hi_b:
            return 0.0
        phase = two_pi_f * dt_c + al_c * k_arr[None, :]
        z = np.sum(best_W * np.exp(1j * phase))
        return -float(np.abs(z))

    # Normalize step sizes internally by scaling dt by 1/dt_res
    dt_scale = max(bank["dt_res"], 1e-12)
    def neg_abs_z_scaled(u):
        dt_c = best_dt + u[0] * dt_scale
        al_c = best_al + u[1] * 0.25
        if dt_c < dt_lo_b or dt_c > dt_hi_b:
            return 0.0
        phase = two_pi_f * dt_c + al_c * k_arr[None, :]
        z = np.sum(best_W * np.exp(1j * phase))
        return -float(np.abs(z))

    res = optimize.minimize(
        neg_abs_z_scaled,
        x0=np.array([0.0, 0.0]),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 45},
    )
    sc_opt = -float(res.fun)
    if sc_opt > best_score:
        best_score = sc_opt
        best_dt = best_dt + float(res.x[0]) * dt_scale
        best_al = best_al + float(res.x[1]) * 0.25

    return s1_max, best_score, best_dt, best_al


# ---------------------------------------------------------------------------
# Alternative Strategy: Full-Posterior Continuous Delay Scan + Coherent Polish
# (tests resolving ALL unresolved dt_echo spacing at a=0.98-0.99!)
# ---------------------------------------------------------------------------
def build_dt_scan_grid(bank, oversample=3.0):
    """Build fine uniform dt_echo grid spanning [dt_min_post, dt_max_post] at oversample / dt_res."""
    span = max(bank["dt_max_post"] - bank["dt_min_post"], bank["dt_res"])
    step = bank["dt_res"] / oversample
    n_pts = int(np.clip(np.ceil(span / step) + 1, 15, 220))
    return np.linspace(bank["dt_min_post"], bank["dt_max_post"], n_pts)


def continuous_full_dt_search_batch(d_mats, bank, dt_grid, n_fft=32):
    """
    Ultra-fast vectorized continuous delay + phase search across the ENTIRE posterior
    delay range [dt_min_post, dt_max_post] with the reference envelope A_ref,
    followed by 1D parabolic/local refinement.
    d_mats: shape (B, N_f, N_e)
    Returns (max_scores_s1_full_grid, max_scores_polished) of shape (B,).
    """
    B = d_mats.shape[0]
    freqs = bank["freqs"]
    w_echo = bank["w_echo"]
    k_arr = bank["k_arr"]
    A_ref = bank["A_ref"]
    # Weight data by envelope: W[b, f, k] = d[b, f, k] * A_ref[f] * w_echo[k]
    W = d_mats * (A_ref[None, :, None] * w_echo[None, None, :])  # (B, N_f, N_e)

    # Phase matrix for each k and dt: E_k[k] shape (n_dt, N_f)
    n_dt = len(dt_grid)
    al_grid = np.linspace(-np.pi, np.pi, n_fft, endpoint=False)
    exp_al = np.exp(1j * np.outer(al_grid, k_arr))  # (n_fft, N_e)

    # Compute c[b, t, k] = sum_f W[b, f, k] * exp(i * 2*pi*f*k*dt[t])
    # Reshape by echo index k for BLAS matmul!
    c_all = np.empty((B, n_dt, N_ECHO), dtype=np.complex128)
    for k_idx in range(N_ECHO):
        kk = k_arr[k_idx]
        E_k = np.exp(1j * 2.0 * np.pi * np.outer(freqs, dt_grid) * kk)  # (N_f, n_dt)
        c_all[:, :, k_idx] = W[:, :, k_idx] @ E_k  # (B, n_dt)

    # Evaluate max over alpha_eff on al_grid:
    # z[b, t, a] = sum_k c_all[b, t, k] * exp_al[a, k]
    # Flatten (B, n_dt) -> (B*n_dt, N_e) @ (N_e, n_fft)
    z_all = np.abs(c_all.reshape(B * n_dt, N_ECHO) @ exp_al.T)  # (B*n_dt, n_fft)
    z_grid = z_all.reshape(B, n_dt, n_fft)
    grid_max = np.max(z_grid, axis=(1, 2))

    # Local continuous polish (3-step fine zoom around best (dt, al) per realization)
    dt_step = dt_grid[1] - dt_grid[0] if n_dt > 1 else bank["dt_res"]
    al_step = 2.0 * np.pi / n_fft
    polished = grid_max.copy()
    two_pi_f = 2.0 * np.pi * freqs[:, None] * k_arr[None, :]
    for b in range(B):
        flat_idx = int(np.argmax(z_grid[b]))
        t_i, a_i = divmod(flat_idx, n_fft)
        dt0 = dt_grid[t_i]
        al0 = al_grid[a_i]
        # Mini 5x5 continuous zoom (half-width = 0.6*step) -> 1e-2 phase accuracy
        d_dts = dt0 + np.linspace(-0.6 * dt_step, 0.6 * dt_step, 5)
        d_als = al0 + np.linspace(-0.6 * al_step, 0.6 * al_step, 5)
        Wb = W[b]
        best_b = grid_max[b]
        for dt_c in d_dts:
            ck = np.sum(Wb * np.exp(1j * two_pi_f * dt_c), axis=0)
            vals = np.abs(np.exp(1j * np.outer(d_als, k_arr)) @ ck)
            mval = float(np.max(vals))
            if mval > best_b:
                best_b = mval
        polished[b] = best_b

    return grid_max, polished


# ---------------------------------------------------------------------------
# Semi-Coherent Echo-Comb Power Stack (Immune to alpha_phase & sigma_phi!)
# ---------------------------------------------------------------------------
def semicoherent_stack_batch(d_mats, bank, dt_grid):
    """
    Semi-coherent echo-comb power stack:
      Within each echo k, coherent matched-filter output:
        z_k(dt) = sum_f d[b, f, k] * A_ref[f] * exp(+i * 2*pi*f*k*dt)
      Incoherent power stack across echoes:
        S_sc(dt) = sum_{k=1}^{N_echo} w_echo[k]^2 * |z_k(dt)|^2
    Note: completely independent of alpha_phase, phi_0, and echo-to-echo jitter!
    """
    B = d_mats.shape[0]
    freqs = bank["freqs"]
    w_echo = bank["w_echo"]
    k_arr = bank["k_arr"]
    A_ref = bank["A_ref"]
    n_dt = len(dt_grid)
    W_sc = d_mats * A_ref[None, :, None]  # (B, N_f, N_e)

    S_all = np.zeros((B, n_dt), dtype=float)
    for k_idx in range(N_ECHO):
        kk = k_arr[k_idx]
        E_k = np.exp(1j * 2.0 * np.pi * np.outer(freqs, dt_grid) * kk)
        z_k = W_sc[:, :, k_idx] @ E_k  # (B, n_dt), E[|z_k|^2] = 2 in pure CN(0, 2I)
        S_all += (w_echo[k_idx] ** 2) * (np.abs(z_k) ** 2)
    return np.max(S_all, axis=1)


# ---------------------------------------------------------------------------
# EVT Calibration (Canonical beta=1 Gumbel + Free-Scale Gumbel + Empirical Q)
# ---------------------------------------------------------------------------
def fit_evt_stats(max_snrs):
    """Fit canonical beta=1 Gumbel and free-scale Gumbel on u = max_snr^2 / 2."""
    u = 0.5 * max_snrs**2
    # Free-scale Gumbel fit
    u_loc, u_scale = stats.gumbel_r.fit(u)
    ks_stat, ks_p = stats.kstest(u, "gumbel_r", args=(u_loc, u_scale))

    # Canonical fixed-scale beta=1 Gumbel (MLE: mu = -ln(mean(exp(-u))))
    # Also moment-matched mu = mean(u) - euler_gamma
    mu_b1_mom = float(np.mean(u) - EULER_GAMMA)
    u_shift = np.min(u)
    mu_b1_mle = float(u_shift - np.log(np.mean(np.exp(-(u - u_shift)))))
    ks_b1_stat, ks_b1_p = stats.kstest(u, "gumbel_r", args=(mu_b1_mom, 1.0))

    def thresh_from_gumbel(p, loc, scale):
        return float(np.sqrt(2.0 * max(stats.gumbel_r.ppf(1.0 - p, loc=loc, scale=scale), 0.0)))

    rho_3s_emp_q = float(np.quantile(max_snrs, 1.0 - P_3SIGMA_1S))
    rho_3s_b1 = thresh_from_gumbel(P_3SIGMA_1S, mu_b1_mom, 1.0)
    rho_5s_b1 = thresh_from_gumbel(P_5SIGMA_1S, mu_b1_mom, 1.0)
    rho_5s_b1_mle = thresh_from_gumbel(P_5SIGMA_1S, mu_b1_mle, 1.0)
    rho_5s_free = thresh_from_gumbel(P_5SIGMA_1S, u_loc, u_scale)

    N_eff_b1 = float(np.exp(mu_b1_mom))
    p_single_free = np.exp(-0.5 * rho_5s_free**2)
    N_eff_free = float(P_5SIGMA_1S / max(p_single_free, 1e-300))

    return {
        "mean_max_snr": float(np.mean(max_snrs)),
        "std_max_snr": float(np.std(max_snrs)),
        "median_max_snr": float(np.median(max_snrs)),
        "u_loc_free": float(u_loc),
        "u_scale_free": float(u_scale),
        "u_ks_p_free": float(ks_p),
        "mu_b1_mom": mu_b1_mom,
        "mu_b1_mle": mu_b1_mle,
        "u_ks_p_b1": float(ks_b1_p),
        "rho_3s_emp_q": rho_3s_emp_q,
        "rho_3s_b1": rho_3s_b1,
        "rho_5s_b1": rho_5s_b1,
        "rho_5s_b1_mle": rho_5s_b1_mle,
        "rho_5s_free": rho_5s_free,
        "N_eff_b1": N_eff_b1,
        "N_eff_free": N_eff_free,
        "penalty_ratio_b1": float(rho_5s_b1 / RHO_5SIGMA_0),
        "penalty_ratio_free": float(rho_5s_free / RHO_5SIGMA_0),
    }


def run_config(det_name, model_name, a_ref, rng, run_semicoh=False):
    bank = build_stage1_bank(det_name, a_ref, model_name)
    T_s1 = bank["T_s1"]
    dt_grid = build_dt_scan_grid(bank, oversample=3.0)
    sigma_phi_per_echo = SIGMA_PHI_CUM / np.sqrt(N_ECHO)
    jitter_factor = float(np.exp(-0.5 * SIGMA_PHI_CUM**2))
    base_c = BASE_CEILINGS[(det_name, model_name)]
    bw_fac = bw_factor_fn(model_name, a_ref)

    # ------------------------------------------------------------------
    # 1. End-to-End Empirical Noise-Only MC (N_noise = 1500)
    #    Generate pure white complex Gaussian noise d ~ CN(0, 2I)
    #    in the (N_freq=48, N_echo=8) whitened basis!
    # ------------------------------------------------------------------
    max_s1_noise = np.empty(N_NOISE, dtype=float)
    max_cont_local_noise = np.empty(N_NOISE, dtype=float)
    max_cont_full_noise = np.empty(N_NOISE, dtype=float)
    max_sc_noise = np.empty(N_NOISE, dtype=float) if run_semicoh else None

    batch_size = 150
    for start in range(0, N_NOISE, batch_size):
        end = min(start + batch_size, N_NOISE)
        b = end - start
        d_re = rng.standard_normal((b, N_FREQ, N_ECHO))
        d_im = rng.standard_normal((b, N_FREQ, N_ECHO))
        d_mats = d_re + 1j * d_im
        d_flats = d_mats.reshape(b, N_FREQ * N_ECHO)

        # Stage-1 scores across the bank: shape (b, N_tpl)
        # Note: T_s1 rows are unit-norm, so Re(z), Im(z) ~ N(0, 1)
        scores_s1 = np.abs(d_flats @ T_s1.conj().T)
        max_s1_noise[start:end] = np.max(scores_s1, axis=1)

        # Strategy A: Continuous Stage-2 local delay+phase optimizer (top-K=3)
        for j in range(b):
            _, s2_sc, _, _ = continuous_stage2_refine_single(d_mats[j], bank, scores_s1[j], top_k=TOP_K, n_local_dt=9)
            max_cont_local_noise[start + j] = s2_sc

        # Strategy B: Full-posterior continuous delay+phase scan + polish
        _, full_pol = continuous_full_dt_search_batch(d_mats, bank, dt_grid, n_fft=32)
        max_cont_full_noise[start:end] = full_pol

        # Strategy C (a=0.99): Semi-coherent echo-comb power stack
        if run_semicoh:
            max_sc_noise[start:end] = semicoherent_stack_batch(d_mats, bank, dt_grid)

    evt_s1 = fit_evt_stats(max_s1_noise)
    evt_cont_local = fit_evt_stats(max_cont_local_noise)
    evt_cont_full = fit_evt_stats(max_cont_full_noise)

    # Measured Stage-2 continuous look-elsewhere multiplier vs Wave 22's guessed 2.5x!
    neff_mult_local = evt_cont_local["N_eff_b1"] / max(evt_s1["N_eff_b1"], 1e-12)
    neff_mult_full = evt_cont_full["N_eff_b1"] / max(evt_s1["N_eff_b1"], 1e-12)

    # ------------------------------------------------------------------
    # 2. Signal Recovery MC (N_inj = 300 injections with sigma_phi=0.083)
    # ------------------------------------------------------------------
    mm_s1 = np.empty(N_INJ, dtype=float)
    mm_cont_local = np.empty(N_INJ, dtype=float)
    mm_cont_full = np.empty(N_INJ, dtype=float)
    sig_mats = np.empty((N_INJ, N_FREQ, N_ECHO), dtype=np.complex128)

    for i in range(N_INJ):
        M_t = bank["M_ref"] + rng.normal(0.0, bank["sigma_M"])
        a_t = float(np.clip(a_ref + rng.normal(0.0, bank["sigma_a"]), 0.5, 0.9985))
        al_t = rng.normal(0.0, bank["sigma_alpha"])
        sig = build_template_vector(
            M_t, a_t, al_t, bank["M_ref"], a_ref, bank["kp_ref"],
            bank["freqs"], bank["whiten_w"], bank["w_echo"], model_name
        )
        jitter_k = np.cumsum(rng.normal(0.0, sigma_phi_per_echo, size=N_ECHO))
        sig_m = sig.reshape(N_FREQ, N_ECHO) * np.exp(-1j * jitter_k[None, :])
        sig_m /= np.linalg.norm(sig_m)
        sig_mats[i] = sig_m

        sc_s1 = np.abs(T_s1 @ sig_m.ravel().conj())
        mm_s1[i], mm_cont_local[i], _, _ = continuous_stage2_refine_single(
            sig_m, bank, sc_s1, top_k=TOP_K, n_local_dt=9
        )

    # Full-posterior continuous delay+phase scan on the exact same injections
    _, mm_cont_full = continuous_full_dt_search_batch(sig_mats, bank, dt_grid, n_fft=32)

    m1 = float(np.mean(mm_s1))
    m_local = float(np.mean(mm_cont_local))
    m_full = float(np.mean(mm_cont_full))

    # Exact empirically calibrated eps_OWA^cont
    eps_s1_b1 = base_c * bw_fac * m1 * jitter_factor / evt_s1["penalty_ratio_b1"]
    eps_local_b1 = base_c * bw_fac * m_local * jitter_factor / evt_cont_local["penalty_ratio_b1"]
    eps_full_b1 = base_c * bw_fac * m_full * jitter_factor / evt_cont_full["penalty_ratio_b1"]

    # Also compute Wave 22's guessed 2.5x penalty equivalent for direct comparison
    mu_b1_w22_guess = evt_s1["mu_b1_mom"] + np.log(2.5)
    rho_5s_w22_guess = float(np.sqrt(2.0 * (mu_b1_w22_guess - np.log(-np.log(1.0 - P_5SIGMA_1S)))))

    # ------------------------------------------------------------------
    # 3. Semi-Coherent Echo-Comb Power Stack (a = 0.99 only)
    # ------------------------------------------------------------------
    semicoh_info = None
    if run_semicoh:
        # Calibrate S_sc 5-sigma threshold directly via Gamma/shifted-exponential EVT fit
        # For weighted sum of chi2(2) variables, right tail decays as exp(-S / (2 * max(w_k^2)))
        w2_max = float(np.max(bank["w_echo"] ** 2))
        s_u = max_sc_noise / (2.0 * w2_max)
        s_loc, s_scale = stats.gumbel_r.fit(s_u)
        s_ks_stat, s_ks_p = stats.kstest(s_u, "gumbel_r", args=(s_loc, s_scale))
        S_3s_emp_q = float(np.quantile(max_sc_noise, 1.0 - P_3SIGMA_1S))
        S_5s_gumbel = float(2.0 * w2_max * stats.gumbel_r.ppf(1.0 - P_5SIGMA_1S, loc=s_loc, scale=s_scale))
        # Also canonical beta=1 in normalized units S / (2 * w2_max)
        mu_sc_b1 = float(np.mean(s_u) - EULER_GAMMA)
        S_5s_b1 = float(2.0 * w2_max * (mu_sc_b1 - np.log(-np.log(1.0 - P_5SIGMA_1S))))

        # Find exact signal amplitude A_5s_sc giving median(S_sc(A*sig + noise)) = S_5s_b1
        # using bisection on 300 paired signal+noise trials!
        noise_sc_base = rng.standard_normal((N_INJ, N_FREQ, N_ECHO)) + 1j * rng.standard_normal((N_INJ, N_FREQ, N_ECHO))
        def med_sc_at_amp(A_amp):
            return float(np.median(semicoherent_stack_batch(noise_sc_base + A_amp * sig_mats, bank, dt_grid)))

        lo_A, hi_A = 3.0, 22.0
        for _ in range(18):
            mid_A = 0.5 * (lo_A + hi_A)
            if med_sc_at_amp(mid_A) < S_5s_b1:
                lo_A = mid_A
            else:
                hi_A = mid_A
        A_5s_sc = 0.5 * (lo_A + hi_A)
        # Equivalent eps_OWA^sc on exact same oracle scale (A_5s_oracle = RHO_5SIGMA_0)
        eps_sc = base_c * bw_fac * (RHO_5SIGMA_0 / A_5s_sc)
        # Mean per-echo mismatch factor of the semi-coherent stack (unit-norm sig)
        sc_mm_sig = float(np.mean(semicoherent_stack_batch(sig_mats, bank, dt_grid)))
        semicoh_info = {
            "S_3s_emp_q": S_3s_emp_q,
            "S_5s_gumbel_free": S_5s_gumbel,
            "S_5s_b1": S_5s_b1,
            "s_scale_free": float(s_scale),
            "s_ks_p_free": float(s_ks_p),
            "A_5s_sc": float(A_5s_sc),
            "sc_mm_mean": sc_mm_sig,
            "eps_sc_b1": float(eps_sc),
            "area_frac_sc": area_frac_fn(eps_sc, base_c),
        }

    return {
        "detector": det_name,
        "model": model_name,
        "spin_a": float(a_ref),
        "n_tpl_s1": bank["n_tpl_s1"],
        "n_dt_grid": len(dt_grid),
        "dt_span_ms": float((bank["dt_max_post"] - bank["dt_min_post"]) * 1e3),
        "dt_res_ms": float(bank["dt_res"] * 1e3),
        "n_res_cells": float((bank["dt_max_post"] - bank["dt_min_post"]) / max(bank["dt_res"], 1e-12)),
        "mm_s1_mean": m1,
        "mm_cont_local_mean": m_local,
        "mm_cont_full_mean": m_full,
        "mm_cont_full_median": float(np.median(mm_cont_full)),
        "evt_s1": evt_s1,
        "evt_cont_local": evt_cont_local,
        "evt_cont_full": evt_cont_full,
        "neff_mult_local_vs_s1": float(neff_mult_local),
        "neff_mult_full_vs_s1": float(neff_mult_full),
        "rho_5s_w22_guess_2p5x": rho_5s_w22_guess,
        "eps_s1_b1": float(eps_s1_b1),
        "eps_cont_local_b1": float(eps_local_b1),
        "eps_cont_full_b1": float(eps_full_b1),
        "area_s1_b1": area_frac_fn(eps_s1_b1, base_c),
        "area_cont_local_b1": area_frac_fn(eps_local_b1, base_c),
        "area_cont_full_b1": area_frac_fn(eps_full_b1, base_c),
        "passes_local_025": bool(eps_local_b1 >= 0.25),
        "passes_full_025": bool(eps_full_b1 >= 0.25),
        "semicoh": semicoh_info,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(RNG_SEED)
    detectors = ["ET-D", "CE", "LISA"]
    models = ["Model_III", "Model_IIb"]
    spins = [0.95, 0.98, 0.99]

    # Load Wave 22 Stage-2 fixed 3x3x3 benchmarks for direct comparison
    with open("/working_dir/c_ff12778cf0badad7/wave22_evt_audit_stage2.json") as f:
        w22_s2 = {
            (r["detector"], r["model"], r["spin_a"]): r
            for r in json.load(f)["stage2_refinement"]
        }

    results = []
    for det in detectors:
        for mod in models:
            for a in spins:
                tc = time.time()
                r = run_config(det, mod, a, rng, run_semicoh=(a == 0.99))
                w22 = w22_s2[(det, mod, a)]
                r["w22_mm_s2_3x3x3"] = w22["mm_s2_mean"]
                r["w22_rho_5s_guess"] = w22["rho_5s_beta1_s2"]
                r["w22_eps_s2_3x3x3"] = w22["eps_s2_beta1"]
                r["w22_area_s2"] = w22["area_frac_s2"]
                r["delta_eps_local_vs_w22"] = r["eps_cont_local_b1"] - w22["eps_s2_beta1"]
                r["delta_eps_full_vs_w22"] = r["eps_cont_full_b1"] - w22["eps_s2_beta1"]
                results.append(r)
                print(
                    f"[done {time.time()-tc:4.1f}s] {det:<4} {mod:<9} a={a:.2f} | "
                    f"MM: S1={r['mm_s1_mean']:.3f} L={r['mm_cont_local_mean']:.3f} F={r['mm_cont_full_mean']:.3f} | "
                    f"5s_b1: S1={r['evt_s1']['rho_5s_b1']:.3f} L={r['evt_cont_local']['rho_5s_b1']:.3f} F={r['evt_cont_full']['rho_5s_b1']:.3f} | "
                    f"eps: W22={w22['eps_s2_beta1']:.4f} L={r['eps_cont_local_b1']:.4f} F={r['eps_cont_full_b1']:.4f}",
                    flush=True,
                )

    elapsed = time.time() - t0
    out_json = "/working_dir/c_32b8bbad50ea3142/wave23_results.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "metadata": {
                    "N_echo": N_ECHO,
                    "N_freq": N_FREQ,
                    "sigma_phi_cum_rad": SIGMA_PHI_CUM,
                    "top_k": TOP_K,
                    "N_noise": N_NOISE,
                    "N_inj": N_INJ,
                    "elapsed_sec": elapsed,
                },
                "results": results,
            },
            f,
            indent=2,
        )

    out_csv = "/working_dir/c_32b8bbad50ea3142/wave23_summary.csv"
    fieldnames = [
        "detector", "model", "spin_a", "n_tpl_s1", "n_dt_grid", "n_res_cells",
        "mm_s1_mean", "w22_mm_s2_3x3x3", "mm_cont_local_mean", "mm_cont_full_mean",
        "N_eff_b1_s1", "N_eff_b1_local", "N_eff_b1_full", "neff_mult_local", "neff_mult_full",
        "rho_3s_emp_q_local", "rho_5s_b1_local", "rho_3s_emp_q_full", "rho_5s_b1_full", "w22_rho_5s_guess",
        "w22_eps_s2_3x3x3", "eps_cont_local_b1", "eps_cont_full_b1",
        "area_w22_s2", "area_cont_local_b1", "area_cont_full_b1",
        "eps_sc_b1", "area_frac_sc",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            sc = r["semicoh"]
            writer.writerow({
                "detector": r["detector"],
                "model": r["model"],
                "spin_a": r["spin_a"],
                "n_tpl_s1": r["n_tpl_s1"],
                "n_dt_grid": r["n_dt_grid"],
                "n_res_cells": round(r["n_res_cells"], 2),
                "mm_s1_mean": round(r["mm_s1_mean"], 4),
                "w22_mm_s2_3x3x3": round(r["w22_mm_s2_3x3x3"], 4),
                "mm_cont_local_mean": round(r["mm_cont_local_mean"], 4),
                "mm_cont_full_mean": round(r["mm_cont_full_mean"], 4),
                "N_eff_b1_s1": round(r["evt_s1"]["N_eff_b1"], 1),
                "N_eff_b1_local": round(r["evt_cont_local"]["N_eff_b1"], 1),
                "N_eff_b1_full": round(r["evt_cont_full"]["N_eff_b1"], 1),
                "neff_mult_local": round(r["neff_mult_local_vs_s1"], 2),
                "neff_mult_full": round(r["neff_mult_full_vs_s1"], 2),
                "rho_3s_emp_q_local": round(r["evt_cont_local"]["rho_3s_emp_q"], 3),
                "rho_5s_b1_local": round(r["evt_cont_local"]["rho_5s_b1"], 3),
                "rho_3s_emp_q_full": round(r["evt_cont_full"]["rho_3s_emp_q"], 3),
                "rho_5s_b1_full": round(r["evt_cont_full"]["rho_5s_b1"], 3),
                "w22_rho_5s_guess": round(r["w22_rho_5s_guess"], 3),
                "w22_eps_s2_3x3x3": round(r["w22_eps_s2_3x3x3"], 4),
                "eps_cont_local_b1": round(r["eps_cont_local_b1"], 4),
                "eps_cont_full_b1": round(r["eps_cont_full_b1"], 4),
                "area_w22_s2": round(r["w22_area_s2"], 4),
                "area_cont_local_b1": round(r["area_cont_local_b1"], 4),
                "area_cont_full_b1": round(r["area_cont_full_b1"], 4),
                "eps_sc_b1": round(sc["eps_sc_b1"], 4) if sc else "",
                "area_frac_sc": round(sc["area_frac_sc"], 4) if sc else "",
            })

    # Print summary tables
    print(f"\nCompleted {len(results)} configs in {elapsed:.1f}s (N_noise={N_NOISE}, N_inj={N_INJ}).")
    print("\n=== TABLE 1: Empirical Look-Elsewhere Penalty (Stage-1 vs Continuous Stage-2) ===")
    h1 = f"{'Det':<5} {'Model':<9} {'a':>4} {'N_S1':>4} {'N_dt':>4} {'N_eff_S1':>8} {'N_eff_L':>8} {'xMultL':>6} {'N_eff_F':>8} {'xMultF':>6} {'3sQ_F':>5} {'5s_b1_F':>7} {'W22_5s':>6} {'b_free_F':>8}"
    print(h1)
    print("-" * len(h1))
    for r in results:
        print(
            f"{r['detector']:<5} {r['model']:<9} {r['spin_a']:4.2f} {r['n_tpl_s1']:4d} {r['n_dt_grid']:4d} "
            f"{r['evt_s1']['N_eff_b1']:8.1f} {r['evt_cont_local']['N_eff_b1']:8.1f} {r['neff_mult_local_vs_s1']:6.2f} "
            f"{r['evt_cont_full']['N_eff_b1']:8.1f} {r['neff_mult_full_vs_s1']:6.2f} "
            f"{r['evt_cont_full']['rho_3s_emp_q']:5.2f} {r['evt_cont_full']['rho_5s_b1']:7.3f} "
            f"{r['w22_rho_5s_guess']:6.3f} {r['evt_cont_full']['u_scale_free']:8.3f}"
        )

    print("\n=== TABLE 2: Match & Calibrated eps_OWA^cont vs Wave 22 Fixed 3x3x3 ===")
    h2 = f"{'Det':<5} {'Model':<9} {'a':>4} {'MM_W22':>6} {'MM_L':>6} {'MM_F':>6} {'eps_W22':>7} {'eps_L':>7} {'eps_F':>7} {'F>=.25':>6} {'Area_W22':>8} {'Area_F':>7} {'dArea':>7}"
    print(h2)
    print("-" * len(h2))
    for r in results:
        pf = "YES" if r["passes_full_025"] else "NO"
        da = (r["area_cont_full_b1"] - r["w22_area_s2"]) * 100.0
        print(
            f"{r['detector']:<5} {r['model']:<9} {r['spin_a']:4.2f} "
            f"{r['w22_mm_s2_3x3x3']:6.3f} {r['mm_cont_local_mean']:6.3f} {r['mm_cont_full_mean']:6.3f} "
            f"{r['w22_eps_s2_3x3x3']:7.4f} {r['eps_cont_local_b1']:7.4f} {r['eps_cont_full_b1']:7.4f} "
            f"{pf:>6} {r['w22_area_s2']*100:7.1f}% {r['area_cont_full_b1']*100:6.1f}% {da:+6.1f}pp"
        )

    print("\n=== TABLE 3: Semi-Coherent Echo-Comb Power Stack vs Coherent Continuous (a = 0.99) ===")
    h3 = f"{'Det':<5} {'Model':<9} {'a':>4} {'S_3sQ':>6} {'S_5s_b1':>7} {'A_5s_SC':>7} {'eps_SC':>7} {'eps_ContF':>9} {'Area_SC':>7} {'Area_F':>7} {'Winner':>10}"
    print(h3)
    print("-" * len(h3))
    for r in results:
        if r["semicoh"] is None:
            continue
        sc = r["semicoh"]
        winner = "SemiCoh" if sc["eps_sc_b1"] > r["eps_cont_full_b1"] else "CoherentF"
        print(
            f"{r['detector']:<5} {r['model']:<9} {r['spin_a']:4.2f} "
            f"{sc['S_3s_emp_q']:6.2f} {sc['S_5s_b1']:7.2f} {sc['A_5s_sc']:7.3f} "
            f"{sc['eps_sc_b1']:7.4f} {r['eps_cont_full_b1']:9.4f} "
            f"{sc['area_frac_sc']*100:6.1f}% {r['area_cont_full_b1']*100:6.1f}% {winner:>10}"
        )

    ext = [r for r in results if r["spin_a"] in (0.98, 0.99)]
    n_pass_w22 = sum(1 for r in ext if r["w22_eps_s2_3x3x3"] >= 0.25)
    n_pass_l = sum(1 for r in ext if r["passes_local_025"])
    n_pass_f = sum(1 for r in ext if r["passes_full_025"])
    a95 = [r for r in results if r["spin_a"] == 0.95]
    print(
        f"\nPass counts (eps_OWA >= 0.25):\n"
        f"  a=0.95:      W22={sum(r['w22_eps_s2_3x3x3']>=0.25 for r in a95)}/6 | "
        f"Local-Cont={sum(r['passes_local_025'] for r in a95)}/6 | Full-Cont={sum(r['passes_full_025'] for r in a95)}/6\n"
        f"  a=0.98-0.99: W22={n_pass_w22}/12 | Local-Cont={n_pass_l}/12 | Full-Cont={n_pass_f}/12\n"
        f"Saved JSON: {out_json}\nSaved CSV:  {out_csv}"
    )


if __name__ == "__main__":
    main()
