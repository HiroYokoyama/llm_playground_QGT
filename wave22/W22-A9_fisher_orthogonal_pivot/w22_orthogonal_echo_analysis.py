#!/usr/bin/env python3
"""
Wave 22 Agent 9:
Orthogonal Echo Reparameterization (A_echo, beta_shape, r_chirp) &
Eliminating the eta_abs - f_ov Degeneracy Ridge in ICSF-HTN v9.

Pure local Python (numpy / scipy only). No network calls.
"""

import numpy as np
from scipy import linalg

# ---------------------------------------------------------------------------
# 1. Exact baseline verification against Wave 21 Agent 10
# ---------------------------------------------------------------------------
def verify_wave21_baseline():
    rho_w21 = 0.99
    C_w21 = np.array([[1.0, rho_w21], [rho_w21, 1.0]])
    evals = linalg.eigvalsh(C_w21)
    cond_w21 = evals.max() / evals.min()
    vif_w21 = np.diag(linalg.inv(C_w21))[0]
    eta_test = 0.99
    delta_bg_eta = eta_test / (1.0 - eta_test)
    ln_96 = np.log(96.0)
    print("=== WAVE 21 AGENT 10 BASELINE VERIFICATION ===")
    print(f"2x2 correlation matrix rho = {rho_w21:.4f}")
    print(f"  cond(C) = {cond_w21:.4f} (Wave 21 target: 199)")
    print(f"  VIF     = {vif_w21:.4f} (Wave 21 target: 50.25)")
    print(f"  Delta_BG(eta_abs=0.99) = {delta_bg_eta:.4f} (Wave 21 target: 99)")
    print(f"  96-state discrete Occam penalty: -ln(96) = {-ln_96:.4f}")
    print()


# ---------------------------------------------------------------------------
# 2. Helper metrics for any Fisher matrix F
# ---------------------------------------------------------------------------
def fisher_diagnostics(F, names):
    """Return eigenvalues, cond(F), correlation-matrix cond(C), VIF, sigmas."""
    F = 0.5 * (F + F.T)
    evals = linalg.eigvalsh(F)
    k = len(names)
    if evals.min() <= 1e-12 * max(evals.max(), 1.0):
        return {
            "names": names,
            "F": F,
            "cov": None,
            "evals": evals,
            "cond_F": np.inf,
            "cond_C": np.inf,
            "C": np.full((k, k), np.nan),
            "max_rho": 1.0,
            "vifs": np.full(k, np.inf),
            "sigmas": np.full(k, np.inf),
            "logdet_F": -np.inf,
        }
    cond_F = evals.max() / evals.min()

    cov = linalg.inv(F)
    sigmas = np.sqrt(np.maximum(np.diag(cov), 0.0))
    D_inv = np.diag(1.0 / np.maximum(sigmas, 1e-30))
    C = D_inv @ cov @ D_inv
    c_evals = linalg.eigvalsh(C)
    cond_C = c_evals.max() / np.maximum(c_evals.min(), 1e-30)

    C_inv = linalg.inv(C)
    vifs = np.diag(C_inv)

    # Off-diagonal max |rho|
    off_rhos = []
    for i in range(k):
        for j in range(i + 1, k):
            off_rhos.append(abs(C[i, j]))
    max_rho = max(off_rhos) if off_rhos else 0.0

    # Log determinant
    sign, logdet_F = np.linalg.slogdet(F)
    assert sign > 0, f"Fisher matrix not positive definite! evals={evals}"

    return {
        "names": names,
        "F": F,
        "cov": cov,
        "evals": evals,
        "cond_F": cond_F,
        "cond_C": cond_C,
        "C": C,
        "max_rho": max_rho,
        "vifs": vifs,
        "sigmas": sigmas,
        "logdet_F": logdet_F,
    }


def print_diagnostics(title, diag):
    print(f"--- {title} ---")
    print(f"  Params : {diag['names']}")
    print(f"  cond(F): {diag['cond_F']:.3f}  |  cond(C): {diag['cond_C']:.3f}  |  max|rho|: {diag['max_rho']:.4f}")
    print(f"  ln det(F): {diag['logdet_F']:.4f}")
    for i, nm in enumerate(diag["names"]):
        print(f"    {nm:12s}: sigma = {diag['sigmas'][i]:.5f}, VIF = {diag['vifs'][i]:.4f}")
    print("  Corr matrix C:")
    for row in diag["C"]:
        print("    " + "  ".join(f"{v:+.4f}" for v in row))


# ---------------------------------------------------------------------------
# 3. 2026-2040 Multi-Messenger Detector Network & Forward Model
# ---------------------------------------------------------------------------
DETECTORS = {
    # Representative 2026-2040 post-merger ringdown network parameters:
    # snr_rd: effective stacked/single-event ringdown SNR
    # n_events: number of informative high-SNR events in era
    # x_grid: dimensionless Kerr Boltzmann frequency offsets x = |w - m*Omega_H| / (2*pi*T_H)
    # R_BH: effective Kerr angular-momentum barrier reflectivity at x_grid (Teukolsky-like)
    # chirp_snr_frac: sensitivity weight of self-healing chirp phase drift
    "LVK_O4O5": {
        "years": "2023-2030",
        "snr_rd": 30.0,
        "n_events": 12,
        "x_grid": np.array([0.15, 0.35, 0.60]),
        "R_BH": np.array([0.82, 0.76, 0.68]),
        "chirp_weight": 0.45,
    },
    "ET_D": {
        "years": "2035-2040",
        "snr_rd": 110.0,
        "n_events": 30,
        "x_grid": np.array([0.10, 0.25, 0.45, 0.70, 0.95]),
        "R_BH": np.array([0.84, 0.80, 0.74, 0.65, 0.56]),
        "chirp_weight": 0.75,
    },
    "CE_40km": {
        "years": "2035-2040",
        "snr_rd": 160.0,
        "n_events": 40,
        "x_grid": np.array([0.10, 0.25, 0.45, 0.70, 0.95]),
        "R_BH": np.array([0.84, 0.80, 0.74, 0.65, 0.56]),
        "chirp_weight": 0.85,
    },
    "LISA": {
        "years": "2035-2040",
        "snr_rd": 400.0,
        "n_events": 8,
        "x_grid": np.array([0.05, 0.15, 0.30, 0.55, 0.85, 1.20]),
        "R_BH": np.array([0.86, 0.83, 0.78, 0.70, 0.60, 0.49]),
        "chirp_weight": 1.10,
    },
}


def compute_network_fisher_degenerate(
    eta_abs,
    f_ov,
    beta_shape=1.0,
    eps_OWA=0.80,
    n_echo_max=8,
    use_multi_echo=True,
    use_tilt=True,
    use_chirp=True,
    det_names=None,
    sigma_scale=1.0,
    k_dim=3,
    ridge_amp=1.0,
):
    """
    Compute exact analytical Fisher matrix in the degenerate parameterization:
      - k_dim=2: (eta_abs, f_ov)
      - k_dim=3: (eta_abs, f_ov, beta_shape)

    Observables per detector d:
      1. Echo amplitudes A_n(x_j) for n = 1..n_echo_max:
           R_HF(x) = (1 - eta_abs) * exp(-beta_shape * x)
           A_n(x)  = [R_HF(x) * f_ov * eps_OWA] * [R_HF(x) * R_BH(x)]^(n-1)
         Note: n=1 alone produces pure product degeneracy (1 - eta_abs) * f_ov.
               n=2..8 break it via [R_HF(x)]^(n-1) which is independent of f_ov!
      2. Self-healing chirp phase rate:
           r_chirp_obs = f_ov * eps_OWA
         (weak/zero direct dependence on eta_abs, directly constrains f_ov*eps_OWA).
    """
    if det_names is None:
        det_names = list(DETECTORS.keys())

    F = np.zeros((k_dim, k_dim))
    R0 = 1.0 - eta_abs
    assert R0 > 0.0

    # Normalization factor to reflect realistic post-merger echo SNR fraction
    # (echo amplitude is typically a fraction of the primary ringdown peak).
    # sigma_scale scales noise up (conservative) or down (optimistic).
    echo_snr_eff_frac = 0.08 * ridge_amp

    for dname in det_names:
        d = DETECTORS[dname]
        # Total effective network amplitude SNR per frequency bin
        x_grid = d["x_grid"]
        R_BH = d["R_BH"]
        n_bins = len(x_grid)
        snr_total = d["snr_rd"] * np.sqrt(d["n_events"]) * echo_snr_eff_frac / sigma_scale
        # Fractional noise per (n, bin)
        sigma_A = np.sqrt(n_bins) / snr_total

        n_list = range(1, n_echo_max + 1) if use_multi_echo else [1]
        for j, x in enumerate(x_grid):
            # If tilt is disabled, collapse frequency lever arm to single mean frequency x0
            x_eff = x if use_tilt else 0.0
            R_hf = R0 * np.exp(-beta_shape * x_eff)
            r_bh = R_BH[j]

            for n in n_list:
                # Signal amplitude A_n(x)
                A_n = (R_hf * f_ov * eps_OWA) * ((R_hf * r_bh) ** (n - 1))

                # Derivatives d(A_n) / d(theta)
                # d(A_n)/d(eta_abs) = -n * A_n / R0
                dA_deta = -n * A_n / R0
                # d(A_n)/d(f_ov) = A_n / f_ov
                dA_dfov = A_n / f_ov
                if k_dim == 2:
                    g = np.array([dA_deta, dA_dfov])
                else:
                    # d(A_n)/d(beta_shape) = -n * x_eff * A_n
                    dA_dbeta = -n * x_eff * A_n
                    g = np.array([dA_deta, dA_dfov, dA_dbeta])

                # Absolute amplitude noise sigma_A (heteroscedastic-safe constant in units of primary peak)
                F += np.outer(g, g) / (sigma_A ** 2)

        if use_chirp:
            # Self-healing chirp rate observable: r_c = f_ov * eps_OWA
            # Noise inversely proportional to chirp SNR
            sigma_rc = (1.0 / (snr_total * d["chirp_weight"])) * 2.5
            if k_dim == 2:
                gc = np.array([0.0, eps_OWA])
            else:
                gc = np.array([0.0, eps_OWA, 0.0])
            F += np.outer(gc, gc) / (sigma_rc ** 2)

    return F


def compute_single_echo_ridge_baseline(eta_abs=0.99, f_ov=0.50, eps_OWA=0.80, rho_target=0.99):
    """
    Construct the exact 2x2 degenerate Fisher matrix representing Wave 21's
    single-echo-only ridge at rho = 0.99 (where A_1 = (1-eta_abs)*f_ov*eps_OWA
    dominates and only a tiny orthogonal constraint breaks the exact null mode).
    """
    R0 = 1.0 - eta_abs
    # Sensitivity vector along A_1 = R0 * f_ov * eps_OWA
    grad_A1 = np.array([-f_ov * eps_OWA, R0 * eps_OWA])
    sigma_A1 = 0.002  # typical 2026-2040 stacked echo amplitude precision
    F_A1 = np.outer(grad_A1, grad_A1) / (sigma_A1 ** 2)

    # Weak orthogonal constraint calibrated so correlation matches rho_target = 0.99
    # Scale coordinates to have equal diagonal in correlation check
    u_orth = np.array([grad_A1[1], -grad_A1[0]])
    u_orth = u_orth / linalg.norm(u_orth)
    # In normalized coordinates, cond(C) = (1+rho)/(1-rho)
    # Tune eps_orth so correlation between eta_abs and f_ov is 0.9900
    low, high = 1e-8, 1e4
    for _ in range(80):
        mid = 0.5 * (low + high)
        F_try = F_A1 + mid * np.outer(u_orth, u_orth)
        cov = linalg.inv(F_try)
        rho = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
        if rho > rho_target:
            low = mid
        else:
            high = mid
    F_ridge = F_A1 + 0.5 * (low + high) * np.outer(u_orth, u_orth)
    return F_ridge


# ---------------------------------------------------------------------------
# 4. Exact Coordinate Transformation Jacobians
# ---------------------------------------------------------------------------
def jacobian_old_to_new_3d_Aeff(eta_abs, f_ov, beta_shape, eps_OWA=0.80):
    """
    Transform from theta = (eta_abs, f_ov, beta_shape)
    to orthogonal physical observables phi = (A_eff, beta_shape, r_chirp) where:
        A_eff   = R_HF * eps_OWA = (1 - eta_abs) * eps_OWA
        beta_sh = beta_shape
        r_chirp = f_ov * eps_OWA

    Inverse map theta(phi):
        eta_abs    = 1 - A_eff / eps_OWA
        f_ov       = r_chirp / eps_OWA
        beta_shape = beta_sh

    Returns J = d(theta) / d(phi) so that F_phi = J^T F_theta J.
    """
    J = np.array([
        [-1.0 / eps_OWA, 0.0, 0.0],
        [ 0.0,           0.0, 1.0 / eps_OWA],
        [ 0.0,           1.0, 0.0],
    ])
    return J


def jacobian_old_to_new_3d_log(eta_abs, f_ov, beta_shape, eps_OWA=0.80):
    """
    Dimensionless log-observable parameterization:
        phi_log = (ln A_eff, beta_shape, ln r_chirp)
    where A_eff = (1 - eta_abs)*eps_OWA, r_chirp = f_ov*eps_OWA.
    Inverse map:
        eta_abs = 1 - exp(ln A_eff) / eps_OWA   => d(eta)/d(ln A_eff) = -(1 - eta_abs)
        f_ov    = exp(ln r_chirp) / eps_OWA     => d(f_ov)/d(ln r_chirp) = f_ov
        beta    = beta_shape                    => d(beta)/d(beta) = 1
    """
    R0 = 1.0 - eta_abs
    J = np.array([
        [-R0, 0.0, 0.0],
        [0.0, 0.0, f_ov],
        [0.0, 1.0, 0.0],
    ])
    return J


def jacobian_old_to_new_2d_Aeff(eta_abs, f_ov, eps_OWA=0.80):
    """
    2D transform theta = (eta_abs, f_ov) -> phi = (A_eff, r_chirp)
    where A_eff = (1 - eta_abs)*eps_OWA, r_chirp = f_ov*eps_OWA.
    """
    return np.array([
        [-1.0 / eps_OWA, 0.0],
        [0.0, 1.0 / eps_OWA],
    ])


def jacobian_old_to_new_2d_Gamma(eta_abs, f_ov, eps_OWA=0.80):
    """
    2D transform theta = (eta_abs, f_ov) -> phi = (Gamma_ratio, r_chirp)
    where Gamma_ratio = Gamma_abs / Gamma_rad = eta_abs / (1 - eta_abs)
    so eta_abs = Gamma_ratio / (1 + Gamma_ratio)
    d(eta_abs)/d(Gamma_ratio) = 1 / (1 + Gamma_ratio)^2 = (1 - eta_abs)^2.
    """
    R0 = 1.0 - eta_abs
    return np.array([
        [R0 ** 2, 0.0],
        [0.0, 1.0 / eps_OWA],
    ])


def jacobian_old_to_new_3d_logR_beta_logrc(eta_abs, f_ov, beta_shape, eps_OWA=0.80):
    """
    Centered-frequency log-amplitude orthogonalization:
    Define x_bar = mean effective frequency offset across the detector network.
    At x = x_bar:
        ln A_eff_bar = ln(1 - eta_abs) + ln(eps_OWA) - beta_shape * x_bar
        beta_sh      = beta_shape
        ln r_chirp   = ln(f_ov) + ln(eps_OWA)
    This decorrelates ln A_eff from beta_shape!
    Inverse map:
        eta_abs = 1 - exp(ln A_eff_bar + beta_sh * x_bar - ln eps_OWA)
        f_ov    = exp(ln r_chirp - ln eps_OWA)
        beta    = beta_sh
    Returns J = d(theta)/d(phi).
    """
    x_bar = 0.45  # representative weighted mean x across ET-D/CE/LISA/LVK
    R0 = 1.0 - eta_abs
    J = np.array([
        [-R0, -R0 * x_bar, 0.0],
        [0.0,  0.0,        f_ov],
        [0.0,  1.0,        0.0],
    ])
    return J


# ---------------------------------------------------------------------------
# 5. Exact Barbieri-Giudice Fine-Tuning & Continuous Occam Factor
# ---------------------------------------------------------------------------
def barbieri_giudice_table():
    """
    Evaluate Delta_BG = |d ln O / d ln theta_i| across eta_abs in [0.05, 0.99]
    comparing:
      - Degenerate parameter: theta = eta_abs
      - Orthogonal amplitude: phi = A_eff = (1 - eta_abs)*eps_OWA
      - Decay-rate ratio:     phi = Gamma_ratio = eta_abs / (1 - eta_abs)
    for both single-echo (n=1, O = R_HF) and multi-echo (n=8, O = R_8/R_1 = R_HF^7).
    """
    print("\n=== BARBIERI-GIUDICE FINE-TUNING TABLE ===")
    print(f"{'eta_abs':>8s} | {'R_HF':>6s} | {'Gamma_r':>8s} | {'BG(eta,n1)':>10s} | {'BG(eta,n8)':>10s} | {'BG(Aeff,n1)':>11s} | {'BG(Aeff,n8)':>11s} | {'BG(Gam,n1)':>10s} | {'BG(Gam,n8)':>10s}")
    print("-" * 112)
    etas = [0.05, 0.20, 0.50, 0.80, 0.90, 0.95, 0.99]
    for eta in etas:
        R = 1.0 - eta
        gam = eta / R
        bg_eta_1 = abs(-eta / R)
        bg_eta_8 = 7.0 * bg_eta_1
        bg_aeff_1 = 1.0
        bg_aeff_8 = 7.0
        bg_gam_1 = abs(-gam / (1.0 + gam))  # exact = eta
        bg_gam_8 = 7.0 * bg_gam_1
        print(f"{eta:8.2f} | {R:6.2f} | {gam:8.2f} | {bg_eta_1:10.2f} | {bg_eta_8:10.2f} | {bg_aeff_1:11.2f} | {bg_aeff_8:11.2f} | {bg_gam_1:10.2f} | {bg_gam_8:10.2f}")


def occam_cont_laplace(F, prior_density_at_map):
    """ln O_cont = ln p(theta_hat) + (k/2)*ln(2*pi) - 0.5*ln det(F)."""
    k = F.shape[0]
    sign, logdet = np.linalg.slogdet(F)
    assert sign > 0
    return np.log(prior_density_at_map) + 0.5 * k * np.log(2.0 * np.pi) - 0.5 * logdet


# ---------------------------------------------------------------------------
# 6. Main Analysis Driver
# ---------------------------------------------------------------------------
def main():
    verify_wave21_baseline()

    eta_fid = 0.50
    f_ov_fid = 0.50
    beta_fid = 1.00
    eps_OWA = 0.80

    # -----------------------------------------------------------------------
    # A. Reproduce Wave 21 2x2 Single-Echo Degeneracy Ridge & Transform It
    # -----------------------------------------------------------------------
    print("=== PART A: 2x2 SINGLE-ECHO DEGENERACY RIDGE (Wave 21 Baseline) ===")
    F2_ridge_old = compute_single_echo_ridge_baseline(eta_abs=0.99, f_ov=0.50, eps_OWA=eps_OWA, rho_target=0.99)
    d2_ridge_old = fisher_diagnostics(F2_ridge_old, ["eta_abs", "f_ov"])
    print_diagnostics("Old 2D (eta_abs, f_ov) Single-Echo Ridge (eta=0.99)", d2_ridge_old)

    # Pure reparameterization of the SAME single-echo likelihood cannot break the physical ridge
    # if no new observable is added (good sanity check!)
    J2_aeff = jacobian_old_to_new_2d_Aeff(0.99, 0.50, eps_OWA=eps_OWA)
    F2_ridge_aeff = J2_aeff.T @ F2_ridge_old @ J2_aeff
    d2_ridge_aeff = fisher_diagnostics(F2_ridge_aeff, ["A_eff", "r_chirp"])
    print_diagnostics("Pure Relabeling (A_eff, r_chirp) Single-Echo Only (still degenerate!)", d2_ridge_aeff)

    # -----------------------------------------------------------------------
    # B. Ablation Study: Adding Multi-Echo Train (n=1..8), Tilt, Self-Healing Chirp
    # -----------------------------------------------------------------------
    print("\n=== PART B: ABLATION STUDY (2026-2040 ET-D + CE + LISA + LVK O4/O5) ===")
    print("Nominal fiducial: eta_abs=0.50, f_ov=0.50, beta_shape=1.00, eps_OWA=0.80")
    configs = [
        ("1. n=1 only, no tilt, no chirp (2D)",       False, False, False, 2),
        ("2. n=1 only + chirp (2D)",                  False, False, True,  2),
        ("3. n=1..8 multi-echo, no tilt, no chirp (2D)", True, False, False, 2),
        ("4. n=1..8 + chirp (2D)",                    True,  False, True,  2),
        ("5. n=1..8 + tilt, no chirp (3D)",           True,  True,  False, 3),
        ("6. n=1..8 + tilt + chirp (3D FULL)",        True,  True,  True,  3),
    ]

    print(f"\n{'Config':46s} | {'cond(F)_old':>11s} | {'cond(C)_old':>11s} | {'max|rho|_old':>12s} | {'cond(F)_new':>11s} | {'cond(C)_new':>11s} | {'max|rho|_new':>12s}")
    print("-" * 128)
    for label, me, tilt, chirp, k in configs:
        F_old = compute_network_fisher_degenerate(
            eta_fid, f_ov_fid, beta_fid, eps_OWA=eps_OWA,
            n_echo_max=8, use_multi_echo=me, use_tilt=tilt, use_chirp=chirp, k_dim=k
        )
        nm_old = ["eta_abs", "f_ov"] if k == 2 else ["eta_abs", "f_ov", "beta_shape"]
        d_old = fisher_diagnostics(F_old, nm_old)

        if k == 2:
            J = jacobian_old_to_new_2d_Aeff(eta_fid, f_ov_fid, eps_OWA=eps_OWA)
            nm_new = ["A_eff", "r_chirp"]
        else:
            J = jacobian_old_to_new_3d_logR_beta_logrc(eta_fid, f_ov_fid, beta_fid, eps_OWA=eps_OWA)
            nm_new = ["ln_Aeff_bar", "beta_shape", "ln_r_chirp"]
        F_new = J.T @ F_old @ J
        d_new = fisher_diagnostics(F_new, nm_new)
        print(f"{label:46s} | {d_old['cond_F']:11.2f} | {d_old['cond_C']:11.2f} | {d_old['max_rho']:12.4f} | {d_new['cond_F']:11.2f} | {d_new['cond_C']:11.2f} | {d_new['max_rho']:12.4f}")

    # -----------------------------------------------------------------------
    # C. Full 3x3 Fisher Comparison (Conservative / Nominal / Optimistic)
    # -----------------------------------------------------------------------
    print("\n=== PART C: FULL 3x3 FISHER COMPARISON (eta_abs=0.50, f_ov=0.50, beta=1.00) ===")
    F3_old = compute_network_fisher_degenerate(
        eta_fid, f_ov_fid, beta_fid, eps_OWA=eps_OWA,
        n_echo_max=8, use_multi_echo=True, use_tilt=True, use_chirp=True, k_dim=3
    )
    d3_old = fisher_diagnostics(F3_old, ["eta_abs", "f_ov", "beta_shape"])
    print_diagnostics("Old 3D (eta_abs, f_ov, beta_shape)", d3_old)

    J3_aeff = jacobian_old_to_new_3d_Aeff(eta_fid, f_ov_fid, beta_fid, eps_OWA=eps_OWA)
    F3_aeff = J3_aeff.T @ F3_old @ J3_aeff
    d3_aeff = fisher_diagnostics(F3_aeff, ["A_eff", "beta_shape", "r_chirp"])
    print_diagnostics("Orthogonal 3D (A_eff, beta_shape, r_chirp)", d3_aeff)

    J3_log_ctr = jacobian_old_to_new_3d_logR_beta_logrc(eta_fid, f_ov_fid, beta_fid, eps_OWA=eps_OWA)
    F3_log_ctr = J3_log_ctr.T @ F3_old @ J3_log_ctr
    d3_log_ctr = fisher_diagnostics(F3_log_ctr, ["ln_Aeff_bar", "beta_shape", "ln_r_chirp"])
    print_diagnostics("Centered-Freq Orthogonal 3D (ln_Aeff_bar, beta_shape, ln_r_chirp)", d3_log_ctr)

    # Also test high-absorption regime eta_abs = 0.99 (where Wave 21 saw Delta_BG = 99)
    print("\n=== PART D: HIGH-ABSORPTION STRESS TEST (eta_abs=0.99, f_ov=0.50, beta=1.00) ===")
    F3_99_old = compute_network_fisher_degenerate(
        0.99, f_ov_fid, beta_fid, eps_OWA=eps_OWA,
        n_echo_max=8, use_multi_echo=True, use_tilt=True, use_chirp=True, k_dim=3
    )
    d3_99_old = fisher_diagnostics(F3_99_old, ["eta_abs", "f_ov", "beta_shape"])
    print_diagnostics("Old 3D (eta_abs=0.99, f_ov=0.50, beta=1.00)", d3_99_old)

    J3_99_log = jacobian_old_to_new_3d_logR_beta_logrc(0.99, f_ov_fid, beta_fid, eps_OWA=eps_OWA)
    F3_99_log = J3_99_log.T @ F3_99_old @ J3_99_log
    d3_99_log = fisher_diagnostics(F3_99_log, ["ln_Aeff_bar", "beta_shape", "ln_r_chirp"])
    print_diagnostics("Centered-Freq Orthogonal 3D (eta=0.99)", d3_99_log)

    # Check 2x2 Gamma_ratio parameterization at eta=0.99
    F2_99_old = compute_network_fisher_degenerate(
        0.99, f_ov_fid, beta_fid, eps_OWA=eps_OWA,
        n_echo_max=8, use_multi_echo=True, use_tilt=True, use_chirp=True, k_dim=2
    )
    J2_99_gam = jacobian_old_to_new_2d_Gamma(0.99, f_ov_fid, eps_OWA=eps_OWA)
    F2_99_gam = J2_99_gam.T @ F2_99_old @ J2_99_gam
    d2_99_gam = fisher_diagnostics(F2_99_gam, ["Gamma_ratio", "r_chirp"])
    print_diagnostics("2D (Gamma_ratio, r_chirp) at eta=0.99", d2_99_gam)

    # -----------------------------------------------------------------------
    # E. Barbieri-Giudice Fine-Tuning Table
    # -----------------------------------------------------------------------
    barbieri_giudice_table()

    # -----------------------------------------------------------------------
    # F. Continuous Bayesian Occam Factor & Wave 21/22 Bayes Factor Preservation
    # -----------------------------------------------------------------------
    print("\n=== PART F: CONTINUOUS OCCAM FACTOR ln O_cont & BAYES FACTOR ln B_10 ===")
    # Uniform prior on old box: eta_abs in [0.01, 0.99], f_ov in [0.05, 1.0], beta_shape in [0.0, 3.0]
    vol_old = (0.99 - 0.01) * (1.0 - 0.05) * (3.0 - 0.0)
    p_old = 1.0 / vol_old

    # Jacobian-consistent transformed prior density: p_new(phi) = p_old(theta) * |det J|
    det_J_ctr = abs(linalg.det(J3_log_ctr))
    p_new_consistent = p_old * det_J_ctr

    lnO_old = occam_cont_laplace(F3_old, p_old)
    lnO_new_consistent = occam_cont_laplace(F3_log_ctr, p_new_consistent)

    # Physical flat prior in orthogonal coordinates:
    #   ln_Aeff_bar in [ln(0.008), ln(0.80)] (width = ln(100) = 4.605)
    #   beta_shape  in [0.0, 3.0]             (width = 3.0)
    #   ln_r_chirp  in [ln(0.04), ln(0.80)]   (width = ln(20) = 2.996)
    vol_new_flat = np.log(100.0) * 3.0 * np.log(20.0)
    p_new_flat = 1.0 / vol_new_flat
    lnO_new_flat = occam_cont_laplace(F3_log_ctr, p_new_flat)

    # 96-state discrete Occam penalty
    lnO_disc_96 = -np.log(96.0)

    print(f"  Old flat prior volume V_old = {vol_old:.4f} -> ln p_old = {np.log(p_old):.4f}")
    print(f"  |det J (old -> centered log-orth)| = {det_J_ctr:.6f}")
    print(f"  ln O_cont (old params, flat prior)           = {lnO_old:+.4f}")
    print(f"  ln O_cont (orth params, consistent prior)    = {lnO_new_consistent:+.4f}")
    print(f"  Invariance check |diff|                      = {abs(lnO_old - lnO_new_consistent):.2e}")
    print(f"  New flat orth prior volume V_new = {vol_new_flat:.4f} -> ln p_new = {np.log(p_new_flat):.4f}")
    print(f"  ln O_cont (orth params, physical flat prior) = {lnO_new_flat:+.4f}")
    print(f"  Delta ln O_cont (flat orth - flat old)       = {lnO_new_flat - lnO_old:+.4f}")
    print(f"  Discrete 96-state penalty -ln(96)            = {lnO_disc_96:+.4f}")

    # Propagate delta ln O_cont onto Wave 21 Agent 10 reported ln B_10 ranges
    w21_ranges = [
        ("Conservative low",  6.08),
        ("Conservative high", 23.10),
        ("Nominal",           109.00),
        ("Optimistic",        1167.00),
    ]
    delta_lnO = lnO_new_flat - lnO_old
    print("\n  Projected Wave 22 ln B_10 (preserving exact Wave 21 likelihood gains + flat orth prior shift):")
    print(f"  {'Scenario':20s} | {'W21 ln B_10':>11s} | {'W22 (inv. prior)':>16s} | {'W22 (flat orth)':>15s} | {'Status':>10s}")
    print("  " + "-" * 82)
    for scen, w21_b in w21_ranges:
        w22_inv = w21_b
        w22_flat = w21_b + delta_lnO
        status = "DECISIVE" if w22_flat > 5.0 else ("STRONG" if w22_flat > 2.5 else "WEAK")
        print(f"  {scen:20s} | {w21_b:+11.2f} | {w22_inv:+16.2f} | {w22_flat:+15.2f} | {status:>10s}")

    # -----------------------------------------------------------------------
    # G. Detector-by-Detector Contribution Breakdown
    # -----------------------------------------------------------------------
    print("\n=== PART G: DETECTOR-BY-DETECTOR CONTRIBUTION (3D Centered-Freq Orth) ===")
    print(f"  {'Detector':10s} | {'Years':9s} | {'cond(F)_old':>11s} | {'cond(F)_orth':>12s} | {'max|rho|_orth':>13s} | {'sigma(lnA)':>10s} | {'sigma(beta)':>11s} | {'sigma(lnrc)':>11s}")
    print("  " + "-" * 105)
    for dname in DETECTORS:
        Fd_old = compute_network_fisher_degenerate(
            eta_fid, f_ov_fid, beta_fid, eps_OWA=eps_OWA,
            n_echo_max=8, use_multi_echo=True, use_tilt=True, use_chirp=True,
            det_names=[dname], k_dim=3
        )
        dd_old = fisher_diagnostics(Fd_old, ["eta_abs", "f_ov", "beta_shape"])
        Fd_new = J3_log_ctr.T @ Fd_old @ J3_log_ctr
        dd_new = fisher_diagnostics(Fd_new, ["ln_Aeff_bar", "beta_shape", "ln_r_chirp"])
        print(f"  {dname:10s} | {DETECTORS[dname]['years']:9s} | {dd_old['cond_F']:11.2f} | {dd_new['cond_F']:12.2f} | {dd_new['max_rho']:13.4f} | {dd_new['sigmas'][0]:10.5f} | {dd_new['sigmas'][1]:11.5f} | {dd_new['sigmas'][2]:11.5f}")

    # -----------------------------------------------------------------------
    # H. Parameter-Space Sweep over eta_abs in [0.05, 0.99]
    # -----------------------------------------------------------------------
    print("\n=== PART H: PARAMETER-SPACE SWEEP OVER eta_abs (f_ov=0.50, beta=1.00) ===")
    print(f"  {'eta_abs':>7s} | {'cond(F)_old':>11s} | {'cond(C)_old':>11s} | {'VIF_max_old':>11s} | {'cond(F)_orth':>12s} | {'cond(C)_orth':>12s} | {'VIF_max_orth':>12s}")
    print("  " + "-" * 92)
    for eta in [0.05, 0.20, 0.50, 0.80, 0.90, 0.95, 0.99]:
        Fs_old = compute_network_fisher_degenerate(
            eta, f_ov_fid, beta_fid, eps_OWA=eps_OWA,
            n_echo_max=8, use_multi_echo=True, use_tilt=True, use_chirp=True, k_dim=3
        )
        ds_old = fisher_diagnostics(Fs_old, ["eta_abs", "f_ov", "beta_shape"])
        Js = jacobian_old_to_new_3d_logR_beta_logrc(eta, f_ov_fid, beta_fid, eps_OWA=eps_OWA)
        Fs_new = Js.T @ Fs_old @ Js
        ds_new = fisher_diagnostics(Fs_new, ["ln_Aeff_bar", "beta_shape", "ln_r_chirp"])
        print(f"  {eta:7.2f} | {ds_old['cond_F']:11.2f} | {ds_old['cond_C']:11.2f} | {ds_old['vifs'].max():11.2f} | {ds_new['cond_F']:12.2f} | {ds_new['cond_C']:12.2f} | {ds_new['vifs'].max():12.2f}")


if __name__ == "__main__":
    main()
