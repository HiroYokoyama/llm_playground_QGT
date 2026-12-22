#!/usr/bin/env python3
"""
Wave 33 Track A1:
Lorentzian Spectral FRG Graviton Propagator & Kallen-Lehmann Positivity Audit.

Tests:
1. Single-parameter FRG / Callan-Symanzik graviton propagator:
   G_h(p^2) = Z_h^{-1} / [p^2 * (1 + (p^2 / k_0^2)^{eta_h / 2})]
   across eta_h in [-2.0, +2.0] (covering both literal prompt sign convention
   and standard Reuter FRG sign convention via eta_h <-> -eta_h).
2. Exact analytic & numerical spectral function:
   rho_h(omega^2) = (1/pi) Im G_h(-omega^2 - i*0^+)
   plus detection of complex-plane ghost/tachyon poles of 1 + (p^2/k_0^2)^{eta_h/2} = 0.
3. Exact spectral sum rule (Oehme-Zimmermann superconvergence) verification:
   I_0 = int_0^infty d(omega^2) rho_h(omega^2)
   I_1 = lim_{p^2->infty} p^2 G_h(p^2)
   and UV/IR dispersion reconstruction error of G_h(p^2).
4. Generalized 2-parameter spectral ansatz:
   G_{alpha,beta}(p^2) = 1 / [p^2 * (1 + (p^2/k_0^2)^alpha)^beta]
5. Exact Euclidean lattice Osterwalder-Schrader (OS) reflection-positivity
   eigenvalue test for N = 8, 16, 32 across eta_h in [-1.5, +2.0].
6. Multi-cut / dressed-massless-graviton non-negative spectral representation
   optimization test (No-Go bound verification for 1/p^4 UV scaling).

All outputs saved as JSON and CSV in the sandbox workspace.
"""

import csv
import json
import math
import os
import numpy as np
from scipy import integrate, optimize

OUT_DIR = "/working_dir/c_9522c7c6348bd6da"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Propagator and Exact Spectral Function Definitions
# ---------------------------------------------------------------------------

def G_frg_eucl(p2, eta_h, k0=1.0, Z_h=1.0):
    """Euclidean propagator G_h(p^2) = Z_h^{-1} / [p^2 (1 + (p^2/k0^2)^(eta_h/2))]."""
    alpha = 0.5 * eta_h
    p2_arr = np.asarray(p2, dtype=np.complex128)
    ratio = p2_arr / (k0 ** 2)
    return (1.0 / Z_h) / (p2_arr * (1.0 + np.power(ratio, alpha)))


def rho_cont_analytic(omega2, eta_h, k0=1.0, Z_h=1.0):
    """
    Exact analytic continuum spectral density for p^2 = -omega^2 - i*0^+ = omega^2 * exp(-i*pi):
      rho_cont(omega^2) = (1/pi) Im G_h(-omega^2 - i*0^+)
                        = - (1 / (pi * Z_h * omega^2)) * [x^alpha sin(pi*alpha)] / [1 + 2 x^alpha cos(pi*alpha) + x^(2*alpha)]
    where x = omega^2 / k0^2 and alpha = eta_h / 2.
    Note: omits any isolated delta-function poles (at omega^2 = 0 or real negative p^2 poles).
    """
    alpha = 0.5 * eta_h
    w2 = np.asarray(omega2, dtype=np.float64)
    x = w2 / (k0 ** 2)
    sin_pa = np.sin(np.pi * alpha)
    cos_pa = np.cos(np.pi * alpha)
    xa = np.power(x, alpha)
    num = -xa * sin_pa
    den = np.pi * Z_h * w2 * (1.0 + 2.0 * xa * cos_pa + xa * xa)
    return num / den


def rho_cont_numeric(omega2, eta_h, k0=1.0, Z_h=1.0, eps=1e-10):
    """Direct numerical evaluation of (1/pi) Im G_h(-omega^2 - i*eps)."""
    w2 = np.asarray(omega2, dtype=np.float64)
    p2_c = -w2 - 1j * eps * (1.0 + w2)
    return np.imag(G_frg_eucl(p2_c, eta_h, k0=k0, Z_h=Z_h)) / np.pi


def massless_pole_residue(eta_h):
    """Residue of the massless graviton pole at p^2 = 0."""
    if eta_h > 0:
        return 1.0
    elif np.isclose(eta_h, 0.0):
        return 0.5
    else:
        return 0.0


def find_first_sheet_poles(eta_h, k0=1.0):
    """
    Finds poles of G_h(p^2) on the principal sheet arg(p^2) in (-pi, pi]
    solving (p^2 / k0^2)^alpha = -1 = exp(i*(2m+1)*pi).
    A pole lies on the principal sheet iff |(2m+1)*pi / alpha| <= pi,
    i.e., |2m+1| <= |alpha|.
    """
    alpha = 0.5 * eta_h
    poles = []
    if np.isclose(alpha, 0.0):
        return poles
    max_abs = abs(alpha)
    # Check odd integers 2m+1 with |2m+1| <= max_abs
    limit = int(math.floor(max_abs)) + 1
    for n in range(-limit, limit + 1):
        if n % 2 == 0:
            continue
        if abs(n) <= max_abs + 1e-12:
            theta = n * np.pi / alpha
            # Map to (-pi, pi]
            if -np.pi < theta <= np.pi + 1e-12:
                # Avoid double counting -pi and +pi
                if np.isclose(abs(theta), np.pi) and n < 0:
                    continue
                p2_pole = (k0 ** 2) * np.exp(1j * theta)
                # Compute residue: 1 / [p2_pole * alpha * (p2_pole/k0^2)^(alpha-1) / k0^2]
                # = 1 / [alpha * (p2_pole/k0^2)^alpha] = -1 / alpha
                res = -1.0 / alpha
                poles.append({
                    "p2_re": float(np.real(p2_pole)),
                    "p2_im": float(np.imag(p2_pole)),
                    "arg_rad": float(theta),
                    "residue_re": float(np.real(res)),
                    "residue_im": float(np.imag(res)),
                    "is_real_ghost": bool(np.isclose(abs(theta), np.pi) and np.real(res) < 0),
                })
    return poles


# ---------------------------------------------------------------------------
# 2. Spectral Function & Sum Rule Audit across eta_h in [-2.0, +2.0]
# ---------------------------------------------------------------------------

def integrate_rho_cont(eta_h, k0=1.0):
    """
    Computes I_cont = int_0^infty d(omega^2) rho_cont(omega^2) accurately via log substitution
    u = ln(omega^2 / k0^2) so d(omega^2)/omega^2 = du.
    Notice the exact closed form!
      I_cont = -(sin(pi*alpha)/pi) * int_{-infty}^{infty} du * exp(alpha*u) / (1 + 2 exp(alpha*u) cos(pi*alpha) + exp(2*alpha*u))
    With t = exp(alpha*u) (dt/t = |alpha| du):
      I_cont = -(sin(pi*alpha)/(pi*|alpha|)) * int_0^infty dt / (1 + 2 t cos(pi*alpha) + t^2)
    For 0 < |alpha| < 1:
      int_0^infty dt / (1 + 2 t cos(pi*alpha) + t^2) = [alpha_angle / sin(pi*alpha)] = (pi - pi*|alpha|) / sin(pi*|alpha|)
    Let's check carefully with numerical quadrature!
    """
    alpha = 0.5 * eta_h
    if np.isclose(alpha, 0.0) or np.isclose(abs(alpha), 1.0):
        return 0.0

    def integrand_u(u):
        # rho_cont(omega^2) * omega^2 = -(1/pi) * [e^{alpha*u} sin(pi*alpha)] / [1 + 2 e^{alpha*u} cos(pi*alpha) + e^{2*alpha*u}]
        # Clip exponent to avoid overflow
        au = alpha * u
        if au > 300 or au < -300:
            return 0.0
        ea = math.exp(au)
        return -(ea * math.sin(math.pi * alpha)) / (
            math.pi * (1.0 + 2.0 * ea * math.cos(math.pi * alpha) + ea * ea)
        )

    # Choose integration bounds where e^{-|au|} < 1e-14
    u_max = min(40.0 / abs(alpha), 400.0)
    val, err = integrate.quad(integrand_u, -u_max, u_max, epsabs=1e-12, epsrel=1e-10, limit=300)
    return val, err


def run_eta_sweep():
    eta_values = [-2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0,
                  0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    w2_grid = np.logspace(-4, 4, 2001)
    k0 = 1.0
    results = []

    for eta in eta_values:
        alpha = 0.5 * eta
        rho_a = rho_cont_analytic(w2_grid, eta, k0=k0)
        # Verify analytic vs direct numerical Im G(-w^2 - i*0^+) for non-singular points
        if not np.isclose(abs(alpha), 1.0):
            rho_n = rho_cont_numeric(w2_grid, eta, k0=k0, eps=1e-10)
            max_abs_diff = float(np.max(np.abs(rho_a - rho_n)))
            # Relative diff where |rho_a| is non-negligible
            mask = np.abs(rho_a) > 1e-8
            max_rel_diff = float(np.max(np.abs(rho_a[mask] - rho_n[mask]) / np.abs(rho_a[mask]))) if np.any(mask) else 0.0
        else:
            max_abs_diff = None
            max_rel_diff = None

        z0 = massless_pole_residue(eta)
        poles = find_first_sheet_poles(eta, k0=k0)
        pole_res_sum = sum(p["residue_re"] for p in poles)

        if np.isclose(alpha, 0.0):
            I_cont, I_err = 0.0, 0.0
        elif np.isclose(abs(alpha), 1.0):
            I_cont, I_err = 0.0, 0.0
        else:
            I_cont, I_err = integrate_rho_cont(eta, k0=k0)

        I_total = z0 + pole_res_sum + I_cont
        # Theoretical UV limit lim_{p2->infty} p^2 G_h(p^2)
        if eta > 0:
            uv_limit = 0.0
        elif np.isclose(eta, 0.0):
            uv_limit = 0.5
        else:
            uv_limit = 1.0

        sum_rule_err = abs(I_total - uv_limit)

        # Dispersion reconstruction check at test Euclidean points p^2 = [0.1, 0.5, 1.0, 3.0, 10.0, 100.0]
        test_p2 = np.array([0.1, 0.5, 1.0, 3.0, 10.0, 100.0])
        disp_errs = []
        for p2_val in test_p2:
            g_exact = float(np.real(G_frg_eucl(p2_val, eta, k0=k0)))
            g_rec = z0 / p2_val + sum(p["residue_re"] / (p2_val - p["p2_re"]) for p in poles)
            if not (np.isclose(alpha, 0.0) or np.isclose(abs(alpha), 1.0)):
                u_max = min(40.0 / abs(alpha), 400.0)
                def disp_int(u):
                    au = alpha * u
                    if au > 300 or au < -300:
                        return 0.0
                    ea = math.exp(au)
                    w2 = math.exp(u)
                    rho_w2_times_w2 = -(ea * math.sin(math.pi * alpha)) / (
                        math.pi * (1.0 + 2.0 * ea * math.cos(math.pi * alpha) + ea * ea)
                    )
                    return rho_w2_times_w2 / (p2_val + w2)
                c_val, _ = integrate.quad(disp_int, -u_max, u_max, epsabs=1e-12, epsrel=1e-10, limit=300)
                g_rec += c_val
            disp_errs.append(abs(g_rec - g_exact) / max(abs(g_exact), 1e-15))

        max_disp_rel_err = float(max(disp_errs))

        # Positivity classification
        min_rho = float(np.min(rho_a))
        max_rho = float(np.max(rho_a))
        has_neg_cont = bool(min_rho < -1e-12)
        has_ghost_pole = any(p["is_real_ghost"] for p in poles)
        kl_positive = bool((not has_neg_cont) and (not has_ghost_pole) and (z0 >= 0.0))

        # Check closed-form integral formula:
        # For alpha in (0, 1): I_cont = -(1 - alpha)
        # For alpha in (-1, 0): I_cont = 1 + alpha  (so I_total = 1!)
        # For |alpha| = 1: alpha=+1 gives ghost pole residue -1; alpha=-1 gives pole at p2=-1 residue +1 (tachyon!)
        uv_power = 2.0 + eta if eta > 0 else 2.0
        ir_power = 2.0 if eta > 0 else (2.0 + eta)

        results.append({
            "eta_h": eta,
            "alpha": alpha,
            "uv_scaling_power": uv_power,
            "ir_scaling_power": ir_power,
            "Z_massless_pole": z0,
            "num_first_sheet_poles": len(poles),
            "first_sheet_poles": poles,
            "min_rho_cont": min_rho,
            "max_rho_cont": max_rho,
            "I_cont": float(I_cont),
            "I_cont_quad_err": float(I_err),
            "I_pole_res_sum": float(pole_res_sum),
            "I_total": float(I_total),
            "expected_uv_limit": uv_limit,
            "sum_rule_abs_err": float(sum_rule_err),
            "max_disp_rel_err": max_disp_rel_err,
            "max_analytic_vs_num_abs_diff": max_abs_diff,
            "max_analytic_vs_num_rel_diff": max_rel_diff,
            "has_negative_continuum": has_neg_cont,
            "has_ghost_pole": has_ghost_pole,
            "kl_positive": kl_positive,
        })

    return results


# ---------------------------------------------------------------------------
# 3. Generalized 2-Parameter Spectral Ansatz:
#    G_{a,b}(p^2) = 1 / [p^2 * (1 + (p^2/k0^2)^alpha)^beta]
# ---------------------------------------------------------------------------

def run_2param_ansatz():
    cases = [
        # (alpha, beta, label)
        (1.0, 1.0, "Stelle/Pauli-Villars 1/p^4"),
        (0.5, 2.0, "Double-sqrt 1/p^4"),
        (0.25, 4.0, "Quad-quartic 1/p^4"),
        (2.0, 0.5, "Complex-pole sqrt 1/p^4"),
        (1.0, 0.5, "Square-root UV 1/p^3"),
        (0.5, 1.0, "Single-sqrt UV 1/p^3"),
        (0.5, 0.5, "Sub-quartic UV 1/p^2.5"),
        (-0.5, 1.0, "IR-dressed UV 1/p^2"),
        (-0.5, 0.5, "IR-dressed-half UV 1/p^2"),
        (-1.0, 1.0, "Massive/Yukawa 1/(p^2+k0^2)"),
        (-0.25, 2.0, "Double-IR-dressed UV 1/p^2"),
    ]
    w2_grid = np.logspace(-3, 3, 1201)
    eps = 1e-9
    out = []
    for alpha, beta, label in cases:
        p2_c = -w2_grid - 1j * eps * (1.0 + w2_grid)
        g_c = 1.0 / (p2_c * np.power(1.0 + np.power(p2_c, alpha), beta))
        rho = np.imag(g_c) / np.pi
        uv_power = 2.0 + 2.0 * alpha * beta if alpha > 0 else 2.0
        min_rho = float(np.min(rho))
        max_rho = float(np.max(rho))
        # Check for sign change / negativity
        # Check whether p^2 G(p^2) -> 0 (superconvergent)
        p2_uv = 1e6
        uv_p2G = float(np.real(p2_uv / (p2_uv * np.power(1.0 + np.power(p2_uv, alpha), beta))))
        kl_pos = bool((min_rho >= -1e-7) and not (alpha == 1.0 and beta == 1.0))
        # Note: Massive/Yukawa (alpha=-1, beta=1) has pole at p2=-1 with res=+1 (tachyon-like? No, p^2 + k0^2 = 0 has pole at p^2 = -k0^2, which IS physical mass m=k0!)
        # For alpha=1, beta=1: G = 1/[p^2(1+p^2)] = 1/p^2 - 1/(p^2+1), ghost pole at p2=-1 with residue -1.
        if alpha == 1.0 and beta == 1.0:
            kl_pos = False
        out.append({
            "label": label,
            "alpha": alpha,
            "beta": beta,
            "uv_decay_power": uv_power,
            "p2G_at_1e6": uv_p2G,
            "min_rho_cont": min_rho,
            "max_rho_cont": max_rho,
            "kl_positive": kl_pos,
            "superconvergent": bool(uv_p2G < 1e-3),
        })
    return out


# ---------------------------------------------------------------------------
# 4. Euclidean Lattice OS Reflection-Positivity Eigenvalue Test
# ---------------------------------------------------------------------------

def lattice_schwinger_function(eta_h, N, m_ir=0.1, k0=1.0):
    """
    Computes the 1D Euclidean lattice Schwinger function (fixed spatial momentum |p| = m_ir,
    lattice spacing a = 1/k0) via exact DFT of the periodic lattice propagator:
      p0_hat^2(n) = (2/a)^2 * sin^2(pi * n / N)
      p2(n) = p0_hat^2(n) + m_ir^2
      Delta(tau) = (1/N) * sum_{n=0}^{N-1} cos(2*pi*n*tau/N) * G_h(p2(n))
    Using m_ir > 0 regulates the p=0 IR divergence uniformly across all eta_h so the
    comparison between eta_h < 0, = 0, and > 0 is finite and exact.
    """
    a = 1.0
    n = np.arange(N)
    p0_hat2 = (2.0 / a) ** 2 * np.sin(np.pi * n / N) ** 2
    p2 = p0_hat2 + m_ir ** 2
    G_vals = np.real(G_frg_eucl(p2, eta_h, k0=k0))
    tau = np.arange(N)
    # Exact real cosine DFT
    Delta = (1.0 / N) * np.dot(np.cos(2.0 * np.pi * np.outer(tau, n) / N), G_vals)
    return Delta


def os_reflection_matrix(Delta, N):
    """
    Site-reflection OS positivity matrix (does not include tau=0 contact term):
      M_{ij} = Delta(i + j + 1)   for i, j = 0, ..., L-1, where L = N // 2 - 1 (or N // 2).
    On a periodic torus of size N, reflection across the link between tau=0 and tau=N-1
    maps tau_i = i (i=0..L-1) to N-1-i, so distance mod N is (i + j + 1).
    To stay cleanly in the half-torus without wrapping past N/2, use L = N // 2.
    """
    L = N // 2
    M = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        for j in range(L):
            idx = (i + j + 1) % N
            M[i, j] = Delta[idx]
    return M


def run_os_reflection_tests():
    # Also include continuum reference check with m_ir=0.1 and a=0.5 for convergence check
    eta_list = [-1.5, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    N_list = [8, 16, 32]
    m_ir = 0.25
    k0 = 1.0
    results = []

    for N in N_list:
        for eta in eta_list:
            Delta = lattice_schwinger_function(eta, N, m_ir=m_ir, k0=k0)
            M = os_reflection_matrix(Delta, N)
            eigvals = np.linalg.eigvalsh(M)
            lam_min = float(eigvals[0])
            lam_max = float(eigvals[-1])
            n_neg = int(np.sum(eigvals < -1e-12 * max(abs(lam_max), 1.0)))
            ratio = lam_min / max(abs(lam_max), 1e-15)
            # Check monotonicity & positivity of Delta(tau) on [0, N//2]
            half = Delta[: N // 2 + 1]
            delta_min = float(np.min(half))
            os_pass = bool(lam_min >= -1e-12 * max(abs(lam_max), 1.0))
            results.append({
                "N": N,
                "eta_h": eta,
                "m_ir": m_ir,
                "k0": k0,
                "matrix_dim": M.shape[0],
                "lambda_min": lam_min,
                "lambda_max": lam_max,
                "lambda_min_over_max": float(ratio),
                "num_negative_eigs": n_neg,
                "delta_tau_min": delta_min,
                "os_positive": os_pass,
            })

    # Reference comparison: free massless/regulated propagator (eta=0) and IDG (exp(-p^2/M^2)/p^2)
    ref_results = []
    for N in N_list:
        a = 1.0
        n = np.arange(N)
        p2 = (2.0 / a) ** 2 * np.sin(np.pi * n / N) ** 2 + m_ir ** 2
        # IDG Tomboulis/Biswas-Mazumdar-Siegel: G(p^2) = exp(-p^2 / M^2) / p^2 with M = k0
        for name, G_vals in [
            ("Free_IR_reg", 1.0 / p2),
            ("IDG_exp_p2_M1", np.exp(-p2 / (k0 ** 2)) / p2),
            ("Stelle_1_over_p2_1pp2", 1.0 / (p2 * (1.0 + p2 / (k0 ** 2)))),
            ("FQG_1_loop_log_like", 1.0 / (p2 * (1.0 + 0.05 * np.log(1.0 + p2 / (k0 ** 2))))),
        ]:
            tau = np.arange(N)
            Delta = (1.0 / N) * np.dot(np.cos(2.0 * np.pi * np.outer(tau, n) / N), G_vals)
            M = os_reflection_matrix(Delta, N)
            eigvals = np.linalg.eigvalsh(M)
            lam_min = float(eigvals[0])
            lam_max = float(eigvals[-1])
            ref_results.append({
                "model": name,
                "N": N,
                "lambda_min": lam_min,
                "lambda_max": lam_max,
                "lambda_min_over_max": float(lam_min / max(abs(lam_max), 1e-15)),
                "num_negative_eigs": int(np.sum(eigvals < -1e-12 * max(abs(lam_max), 1.0))),
                "os_positive": bool(lam_min >= -1e-12 * max(abs(lam_max), 1.0)),
            })

    return results, ref_results


# ---------------------------------------------------------------------------
# 5. Multi-Cut / Dressed-Massless-Graviton Non-Negative Spectral Optimization
# ---------------------------------------------------------------------------

def run_multicut_nogo_test():
    """
    Attempts to approximate a target 1/p^4 UV-scaling propagator
      G_target(p^2) = 1 / [p^2 * (1 + p^2 / k0^2)]
    using ANY non-negative spectral representation:
      G_KL(p^2) = c_0 / p^2 + sum_{j=1}^M c_j / (p^2 + lambda_j^2),   c_j >= 0,
    with M = 200 log-spaced continuum thresholds lambda_j^2 in [1e-4, 1e6]
    (representing arbitrary multi-cut + dressed-massless-graviton spectra).
    Checks the exact Pareto trade-off between IR normalization (matching G_target at p^2 << k0^2)
    and UV scaling (achieving p^2 G_KL(p^2) -> 0 at p^2 >> k0^2).
    """
    k0 = 1.0
    p2_grid = np.logspace(-2, 4, 300)
    lam2_grid = np.concatenate(([0.0], np.logspace(-4, 6, 200)))
    # Kernel A_{i,j} = 1 / (p2_i + lam2_j)
    A = 1.0 / (p2_grid[:, None] + lam2_grid[None, :])
    g_target = 1.0 / (p2_grid * (1.0 + p2_grid / (k0 ** 2)))

    # Weighted NNLS matching relative error on G(p^2) across IR+UV
    # Multiply rows by p2_grid so residual is on p^2 G(p^2) (emphasizing both IR=1 and UV->0)
    A_w = A * p2_grid[:, None]
    b_w = g_target * p2_grid
    c_opt, res_norm = optimize.nnls(A_w, b_w)
    g_fit = A @ c_opt
    p2G_fit = p2_grid * g_fit
    p2G_target = p2_grid * g_target

    rel_err_full = float(np.sqrt(np.mean(((g_fit - g_target) / g_target) ** 2)))
    max_rel_err_uv = float(np.max(np.abs(g_fit[p2_grid >= 10.0] - g_target[p2_grid >= 10.0]) / g_target[p2_grid >= 10.0]))
    uv_tail_ratio = float(p2G_fit[-1] / p2G_target[-1])
    total_spectral_weight = float(np.sum(c_opt))
    ir_p2G_fit = float(p2G_fit[0])
    uv_p2G_fit = float(p2G_fit[-1])

    # Theorem bound check: for ANY c >= 0, p^2 G_KL(p^2) is strictly non-decreasing in p^2!
    diffs = np.diff(p2G_fit)
    monotone_nondecreasing = bool(np.all(diffs >= -1e-14))

    # Also compute exact analytic lower bound:
    # If p^2 G_KL(p^2) >= Z_IR at p^2 = p_IR^2, then for ALL p^2 >= p_IR^2:
    # p^2 G_KL(p^2) >= Z_IR, so G_KL(p^2) / G_target(p^2) >= Z_IR * (1 + p^2 / k0^2) -> +infty!
    p_ratio_check = {}
    for p2_val in [10.0, 100.0, 1000.0, 10000.0]:
        idx = int(np.argmin(np.abs(p2_grid - p2_val)))
        p_ratio_check[f"p2_{int(p2_val)}"] = {
            "p2G_target": float(p2G_target[idx]),
            "p2G_nnls_best": float(p2G_fit[idx]),
            "G_fit_over_G_target": float(g_fit[idx] / g_target[idx]),
            "theorem_lower_bound_ratio": float(1.0 + p2_grid[idx] / (k0 ** 2)),
        }

    # Test weighted ONLY on UV (p^2 >= 10) vs IR (p^2 = 1): constrained check
    # With fixed Z_IR = p2_IR * G(p2_IR) = 1.0, what is minimum possible G(p^2) at p^2 = 100 k0^2?
    return {
        "M_thresholds": int(len(lam2_grid)),
        "p2_range": [float(p2_grid[0]), float(p2_grid[-1])],
        "total_spectral_weight_Z_tot": total_spectral_weight,
        "ir_p2G_at_0.01": ir_p2G_fit,
        "uv_p2G_at_1e4": uv_p2G_fit,
        "uv_p2G_target_at_1e4": float(p2G_target[-1]),
        "uv_tail_ratio_p2G_fit_over_target": uv_tail_ratio,
        "rms_rel_err_full": rel_err_full,
        "max_rel_err_uv": max_rel_err_uv,
        "p2G_monotone_nondecreasing": monotone_nondecreasing,
        "min_diff_p2G": float(np.min(diffs)),
        "p2_comparison": p_ratio_check,
    }


def main():
    eta_results = run_eta_sweep()
    two_param_results = run_2param_ansatz()
    os_results, os_refs = run_os_reflection_tests()
    nogo_result = run_multicut_nogo_test()

    # Save JSON summary
    summary = {
        "audit": "Wave 33 Track A1 - Lorentzian Spectral FRG Graviton Propagator & Kallen-Lehmann Positivity Audit",
        "date": "2026-12-22",
        "convention_note": (
            "Literal prompt formula G_h(p^2) = Z_h^{-1} / [p^2 (1 + (p^2/k0^2)^{eta_h/2})]. "
            "For eta_h > 0, UV scaling is 1/p^{2+eta_h} (so eta_h = +2 gives 1/p^4 UV scaling). "
            "In standard Reuter FRG sign convention G_h(p^2) ~ 1/p^{2-eta_h}, the UV fixed point "
            "eta_h = -2 maps identically to +2 in the literal formula."
        ),
        "eta_sweep": eta_results,
        "two_param_ansatz": two_param_results,
        "os_reflection_positivity": os_results,
        "os_reference_models": os_refs,
        "multicut_nogo_test": nogo_result,
    }
    json_path = os.path.join(OUT_DIR, "w33_a1_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Save CSV: eta sweep
    csv_eta = os.path.join(OUT_DIR, "w33_a1_eta_sweep.csv")
    with open(csv_eta, "w", newline="") as f:
        cols = [
            "eta_h", "alpha", "uv_scaling_power", "ir_scaling_power",
            "Z_massless_pole", "num_first_sheet_poles", "min_rho_cont", "max_rho_cont",
            "I_cont", "I_pole_res_sum", "I_total", "expected_uv_limit",
            "sum_rule_abs_err", "max_disp_rel_err", "has_negative_continuum",
            "has_ghost_pole", "kl_positive",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in eta_results:
            writer.writerow({k: r[k] for k in cols})

    # Save CSV: OS reflection positivity
    csv_os = os.path.join(OUT_DIR, "w33_a1_os_reflection.csv")
    with open(csv_os, "w", newline="") as f:
        cols = [
            "N", "eta_h", "matrix_dim", "lambda_min", "lambda_max",
            "lambda_min_over_max", "num_negative_eigs", "delta_tau_min", "os_positive",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in os_results:
            writer.writerow({k: r[k] for k in cols})

    # Print concise report to stdout
    print("=== W33-A1 ETA SWEEP (LITERAL PROMPT FORMULA) ===")
    print(f"{'eta_h':>6} {'alpha':>6} {'UV_pow':>6} {'Z0':>5} {'Poles':>5} {'min_rho':>11} {'I_cont':>9} {'I_tot':>7} {'SR_err':>9} {'disp_err':>9} {'KL+':>5}")
    for r in eta_results:
        print(
            f"{r['eta_h']:6.2f} {r['alpha']:6.3f} {r['uv_scaling_power']:6.2f} "
            f"{r['Z_massless_pole']:5.2f} {r['num_first_sheet_poles']:5d} "
            f"{r['min_rho_cont']:11.3e} {r['I_cont']:9.5f} {r['I_total']:7.4f} "
            f"{r['sum_rule_abs_err']:9.2e} {r['max_disp_rel_err']:9.2e} {str(r['kl_positive']):>5}"
        )

    print("\n=== W33-A1 OS REFLECTION POSITIVITY (N=8,16,32; m_ir=0.25) ===")
    for N in [8, 16, 32]:
        print(f"-- N = {N} (L = {N//2}) --")
        for r in [x for x in os_results if x["N"] == N]:
            print(
                f"  eta={r['eta_h']:+5.2f}  lam_min={r['lambda_min']:+11.4e}  "
                f"lam_min/max={r['lambda_min_over_max']:+11.4e}  n_neg={r['num_negative_eigs']:2d}  "
                f"OS+={r['os_positive']}"
            )

    print("\n=== W33-A1 OS REFERENCE MODELS (N=32) ===")
    for r in [x for x in os_refs if x["N"] == 32]:
        print(
            f"  {r['model']:24s}  lam_min={r['lambda_min']:+11.4e}  "
            f"lam_min/max={r['lambda_min_over_max']:+11.4e}  n_neg={r['num_negative_eigs']:2d}  OS+={r['os_positive']}"
        )

    print("\n=== W33-A1 2-PARAM ANSATZ ===")
    for r in two_param_results:
        print(
            f"  {r['label']:28s}  a={r['alpha']:+5.2f} b={r['beta']:4.2f}  "
            f"UV=1/p^{r['uv_decay_power']:4.2f}  min_rho={r['min_rho_cont']:+11.3e}  KL+={r['kl_positive']}"
        )

    print("\n=== W33-A1 MULTI-CUT NO-GO NNLS TEST ===")
    print(json.dumps(nogo_result, indent=2))
    print(f"\nSaved: {json_path}\n       {csv_eta}\n       {csv_os}")


if __name__ == "__main__":
    main()
