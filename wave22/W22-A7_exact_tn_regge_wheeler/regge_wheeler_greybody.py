"""
Wave 22 Agent 7 — Exact Regge-Wheeler s=-2, l=2 Greybody Barrier T_2(omega)
Computes exact Schwarzschild (and Hayward regular BH comparison) axial gravitational
greybody transmission factors T_2(omega) by numerically integrating the radial ODE
in tortoise coordinates r_* with high-order horizon and infinity boundary expansions.

Units: G = c = hbar = k_B = 1 (Planck units; M in units of M_P).
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def r_star_schwarzschild(r, M=1.0):
    return r + 2.0 * M * np.log(r / (2.0 * M) - 1.0)


def r_from_r_star_schwarzschild(rs, M=1.0):
    """Invert r_*(r) = r + 2M ln(r/2M - 1) to machine precision."""
    x = rs / (2.0 * M)
    if x < -10.0:
        eps = np.exp(x - 1.0)
        for _ in range(8):
            f = 1.0 + eps + np.log(eps) - x
            df = 1.0 + 1.0 / eps
            eps = eps - f / df
        return 2.0 * M * (1.0 + eps)
    # Use bracketed root-finding for general x
    r_lo = 2.0 * M * (1.0 + max(1e-14, np.exp(min(0.0, x - 2.0))))
    r_hi = max(4.0 * M, rs + 4.0 * M)
    while r_star_schwarzschild(r_lo, M) > rs:
        r_lo = 2.0 * M + 0.5 * (r_lo - 2.0 * M)
    while r_star_schwarzschild(r_hi, M) < rs:
        r_hi = r_hi * 1.5
    return brentq(lambda r: r_star_schwarzschild(r, M) - rs, r_lo, r_hi, xtol=1e-14, rtol=1e-14)


def V_rw_schwarzschild(r, M=1.0, l=2, s=-2):
    f = 1.0 - 2.0 * M / r
    return f * (l * (l + 1) / (r * r) + (1.0 - s * s) * 2.0 * M / (r ** 3))


def solve_greybody_schwarzschild(wM, l=2, s=-2, eps_h=1e-6, r_max_factor=120.0):
    """
    Solve [d^2/dr_*^2 + omega^2 - V_RW(r)] Psi = 0 for M = 1, omega = wM.
    Integrate from horizon (r = 2(1 + eps_h)) outward to r_max, matching to
    ingoing/outgoing asymptotic expansions.
    Returns dict with T, R, W_err, A_in, A_out.
    """
    M = 1.0
    omega = float(wM)
    r_h = 2.0 * M
    r0 = r_h * (1.0 + eps_h)
    rs0 = r_star_schwarzschild(r0, M)

    # First-order near-horizon correction for ingoing wave e^{-i w r_*} [1 + a1 (r - r_h)]
    # Near r = 2M: V(r) = c1 * (r - 2M) + O((r-2M)^2)
    # where c1 = f'(2M) * [l(l+1)/(4M^2) + (1-s^2)/(4M^2)] = (1/(2M)) * (l(l+1) + 1 - s^2) / (4M^2)
    c1 = (l * (l + 1) + 1.0 - s * s) / (8.0 * M ** 3)
    dr0 = r0 - r_h
    a1 = (2.0 * M * c1) / (1.0 - 4.0 * 1j * M * omega)
    # Psi(r_*) = exp(-i w r_*) * (1 + a1 * dr)
    # d/dr_* = f(r) d/dr
    f0 = 1.0 - 2.0 * M / r0
    phase0 = np.exp(-1j * omega * rs0)
    psi0 = phase0 * (1.0 + a1 * dr0)
    dpsi0 = phase0 * (-1j * omega * (1.0 + a1 * dr0) + f0 * a1)

    # Choose r_max large enough that omega * r_max >= 60 and V(r_max)/omega^2 is tiny
    r_max = max(r_max_factor * M, 80.0 / max(omega, 0.01))
    r_max = min(r_max, 2500.0)
    rs_max = r_star_schwarzschild(r_max, M)

    # Integrate in r instead of r_* using dPsi/dr = (1/f) dPsi/dr_*
    # Wait: writing state vector as [Psi, dPsi/dr_*] with independent variable r:
    # d(Psi)/dr = (1/f) * P
    # d(P)/dr = (1/f) * (V(r) - omega^2) * Psi
    # This avoids inverting r_*(r) inside the ODE RHS!
    def rhs(r, y):
        psi, p = y
        f = 1.0 - 2.0 * M / r
        V = f * (l * (l + 1) / (r * r) + (1.0 - s * s) * 2.0 * M / (r ** 3))
        inv_f = 1.0 / f
        return [inv_f * p, inv_f * (V - omega * omega) * psi]

    # For very low omega, use tighter tolerances because T ~ (omega M)^6 is tiny!
    rtol = 1e-12
    atol = 1e-14
    sol = solve_ivp(
        rhs,
        (r0, r_max),
        np.array([psi0, dpsi0], dtype=np.complex128),
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"ODE failed at wM={wM}: {sol.message}")

    psi_end = sol.y[0, -1]
    p_end = sol.y[1, -1]

    # Check Wronskian conservation: W = psi^* p - psi p^* = -2 i omega
    W0 = np.conj(psi0) * dpsi0 - psi0 * np.conj(dpsi0)
    W_end = np.conj(psi_end) * p_end - psi_end * np.conj(p_end)
    W_rel_err = abs(W_end - W0) / max(abs(W0), 1e-30)

    # Build 4th-order asymptotic expansion at r_max for outgoing/ingoing basis:
    # g_+(r) = e^{+i w r_*} sum_{k=0}^K c_k^+ / r^k
    # g_-(r) = conj(g_+(r))
    # Recurrence from [d^2/dr_*^2 + w^2 - V] g_+ = 0 in powers of 1/r:
    lam = l * (l + 1)
    q = 2.0 * M * (1.0 - s * s)  # 2M(1-s^2) = -6M for s=-2
    # Use explicit symbolic recurrence up to k=6 via derivative operator
    # Let u(r) = sum c_k r^{-k}. Then:
    # 2 i w f u' + f (f u')' - V u = 0
    # Expand in power series in x = 1/r (with f = 1 - 2M x, d/dr = -x^2 d/dx):
    # -2iw(1-2Mx) x^2 u'(x) + (1-2Mx) x^2 d/dx[(1-2Mx) x^2 u'(x)] - (1-2Mx)(lam x^2 + q x^3) u(x) = 0
    # Divide by (1-2Mx) x^2:
    # -2iw u'(x) + x^2 u''(x) + 2x(1-3Mx) u'(x) - (lam + q x) u(x) = 0
    # Wait: let's double-check (1-2Mx) x^2 d/dx[(1-2Mx) x^2 u'(x)] / ((1-2Mx) x^2)
    # = d/dx[(1-2Mx) x^2 u'(x)] = d/dx[(x^2 - 2Mx^3) u'(x)]
    # = (x^2 - 2Mx^3) u''(x) + (2x - 6Mx^2) u'(x).
    # For u(x) = sum_{k>=0} c_k x^k:
    #   u'(x) = sum k c_k x^{k-1}
    #   x^2 u''(x) = sum k(k-1) c_k x^k
    #   -2M x^3 u''(x) = sum -2M k(k-1) c_k x^{k+1}
    #   2x u'(x) = sum 2k c_k x^k
    #   -6M x^2 u'(x) = sum -6M k c_k x^{k+1}
    # Coefficient of x^{n-1} gives equation for c_n (n >= 1):
    #   -2iw n c_n + [(n-1)(n-2) + 2(n-1) - lam] c_{n-1} + [-2M(n-2)(n-3) - 6M(n-2) - q] c_{n-2} = 0
    # Simplify:
    #   (n-1)(n-2) + 2(n-1) = n(n-1)
    #   -2M(n-2)(n-3) - 6M(n-2) = -2M n(n-2)
    # So:
    #   2 i w n c_n = [n(n-1) - lam] c_{n-1} - [2M n(n-2) + q] c_{n-2}
    K = 8
    c = np.zeros(K + 1, dtype=np.complex128)
    c[0] = 1.0
    for n in range(1, K + 1):
        term1 = (n * (n - 1) - lam) * c[n - 1]
        term2 = (2.0 * M * (n - 2) * n + q) * c[n - 2] if n >= 2 else 0.0
        c[n] = (term1 - term2) / (2.0 * 1j * omega * n)

    x_end = 1.0 / r_max
    f_end = 1.0 - 2.0 * M * x_end
    u_plus = sum(c[n] * (x_end ** n) for n in range(K + 1))
    du_plus_dr = sum(-n * c[n] * (x_end ** (n + 1)) for n in range(1, K + 1))

    exp_p = np.exp(1j * omega * rs_max)
    g_plus = exp_p * u_plus
    dg_plus = exp_p * (1j * omega * u_plus + f_end * du_plus_dr)

    g_minus = np.conj(g_plus)
    dg_minus = np.conj(dg_plus)

    # Solve A_in * g_minus + A_out * g_plus = psi_end
    #       A_in * dg_minus + A_out * dg_plus = p_end
    mat = np.array([[g_minus, g_plus], [dg_minus, dg_plus]], dtype=np.complex128)
    rhs_vec = np.array([psi_end, p_end], dtype=np.complex128)
    A_in, A_out = np.linalg.solve(mat, rhs_vec)

    # Transmission using unitarity / flux conservation:
    # W(g_minus, g_plus) = 2 i omega (up to asymptotic truncation)
    T = float(1.0 / (abs(A_in) ** 2))
    R = float((abs(A_out) ** 2) / (abs(A_in) ** 2))
    return {
        "wM": wM,
        "T": T,
        "R": R,
        "unitarity_err": abs(R + T - 1.0),
        "wronskian_rel_err": float(W_rel_err),
        "r_max": float(r_max),
    }


def solve_greybody_hayward(wM, M=1.0, L=1.0, l=2, s=-2):
    """
    Hayward regular black hole metric:
        f_H(r) = 1 - 2 M r^2 / (r^3 + 2 M L^2)
    Effective axial (Regge-Wheeler-like) potential:
        V_H(r) = f_H(r) * [l(l+1)/r^2 + (1 - s^2) * (1 - f_H(r)) / r^2]
    Note: for L -> 0, f_H -> 1 - 2M/r and V_H -> V_RW_Schwarzschild exactly.
    Returns exact greybody transmission T_2(omega) at given (M, L, wM=omega*M).
    """
    omega = float(wM) / M

    def f_H(r):
        return 1.0 - (2.0 * M * r * r) / (r ** 3 + 2.0 * M * L * L)

    def df_H(r):
        denom = r ** 3 + 2.0 * M * L * L
        return -(4.0 * M * r * denom - 2.0 * M * r * r * 3.0 * r * r) / (denom * denom)

    # Find outer event horizon r_+ where f_H(r_+) = 0
    # Check if horizon exists (extremal Hayward at L/M = 4/(3*sqrt(3)) ~ 0.7698)
    r_grid = np.linspace(1e-3 * M, 2.5 * M, 2000)
    f_vals = np.array([f_H(r) for r in r_grid])
    if np.min(f_vals) >= 0.0:
        # Horizonless regular core (super-extremal Hayward for M < 1.299 L)
        return {"wM": wM, "M": M, "L": L, "has_horizon": False, "T": None, "r_plus": None}

    idx = np.where(f_vals < 0.0)[0][-1]
    r_plus = brentq(f_H, r_grid[idx], r_grid[min(idx + 1, len(r_grid) - 1)], xtol=1e-14)
    kappa = 0.5 * df_H(r_plus)  # surface gravity

    # Compute r_* by integrating 1/f_H(r) alongside Psi
    # Use state vector [Psi, dPsi/dr_*, rs]
    r0 = r_plus * (1.0 + 1e-6)
    f0 = f_H(r0)
    dr0 = r0 - r_plus
    c1 = df_H(r_plus) * (l * (l + 1) + 1.0 - s * s) / (r_plus * r_plus)
    a1 = (c1 / (2.0 * kappa)) / (1.0 - 1j * omega / kappa)
    psi0 = 1.0 + a1 * dr0
    dpsi0 = -1j * omega * psi0 + f0 * a1

    r_max = max(120.0 * M, 80.0 / max(omega, 0.01))
    r_max = min(r_max, 2500.0 * M)

    def rhs(r, y):
        psi, p, rs = y
        f = f_H(r)
        V = f * (l * (l + 1) / (r * r) + (1.0 - s * s) * (1.0 - f) / (r * r))
        inv_f = 1.0 / f
        return [inv_f * p, inv_f * (V - omega * omega) * psi, inv_f]

    sol = solve_ivp(
        rhs,
        (r0, r_max),
        np.array([psi0, dpsi0, 0.0], dtype=np.complex128),
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    psi_end = sol.y[0, -1]
    p_end = sol.y[1, -1]
    rs_end = sol.y[2, -1].real

    # Leading-order + 1/r asymptotic match at large r_max
    # At large r, f_H = 1 - 2M/r + O(r^{-4}), so Schwarzschild asymptotic series is exact to O(r^{-4})
    lam = l * (l + 1)
    q = 2.0 * M * (1.0 - s * s)
    K = 6
    c = np.zeros(K + 1, dtype=np.complex128)
    c[0] = 1.0
    for n in range(1, K + 1):
        term1 = (n * (n - 1) - lam) * c[n - 1]
        term2 = (2.0 * M * (n - 2) * n + q) * c[n - 2] if n >= 2 else 0.0
        c[n] = (term1 - term2) / (2.0 * 1j * omega * n)

    x_end = 1.0 / r_max
    f_end = f_H(r_max)
    u_plus = sum(c[n] * (x_end ** n) for n in range(K + 1))
    du_plus_dr = sum(-n * c[n] * (x_end ** (n + 1)) for n in range(1, K + 1))
    exp_p = np.exp(1j * omega * rs_end)
    g_plus = exp_p * u_plus
    dg_plus = exp_p * (1j * omega * u_plus + f_end * du_plus_dr)
    g_minus = np.conj(g_plus)
    dg_minus = np.conj(dg_plus)

    mat = np.array([[g_minus, g_plus], [dg_minus, dg_plus]], dtype=np.complex128)
    A_in, A_out = np.linalg.solve(mat, np.array([psi_end, p_end], dtype=np.complex128))
    T = float(1.0 / (abs(A_in) ** 2))
    R = float((abs(A_out) ** 2) / (abs(A_in) ** 2))
    return {
        "wM": wM,
        "M": M,
        "L": L,
        "has_horizon": True,
        "r_plus": float(r_plus),
        "kappa": float(kappa),
        "T_H": float(kappa / (2.0 * np.pi)),
        "T": T,
        "R": R,
        "unitarity_err": abs(R + T - 1.0),
    }


def main():
    print("=" * 72)
    print("WAVE 22 AGENT 7 — EXACT REGGE-WHEELER s=-2, l=2 GREYBODY FACTOR T_2(w)")
    print("=" * 72)

    # 1. Exact Schwarzschild sweep across omega*M in [0.05, 1.50]
    wM_grid = [0.05, 0.08, 0.10, 0.112204, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
               0.45, 0.50, 0.60, 0.70, 0.80, 1.00, 1.25, 1.50]
    schw_results = []
    print("\n--- Exact Schwarzschild Regge-Wheeler s=-2, l=2 ---")
    print(f"{'omega*M':>9} | {'T_2(omega)':>14} | {'R_2(omega)':>12} | {'|R+T-1|':>10} | {'W_rel_err':>10}")
    print("-" * 68)
    for wM in wM_grid:
        res = solve_greybody_schwarzschild(wM)
        schw_results.append(res)
        print(f"{res['wM']:9.6f} | {res['T']:14.6e} | {res['R']:12.8f} | {res['unitarity_err']:10.2e} | {res['wronskian_rel_err']:10.2e}")

    # 2. Check Regge-Wheeler potential barrier peak
    r_test = np.linspace(2.01, 10.0, 50000)
    V_test = np.array([V_rw_schwarzschild(r) for r in r_test])
    i_peak = np.argmax(V_test)
    r_peak = r_test[i_peak]
    V_peak = V_test[i_peak]
    print(f"\nRW l=2, s=-2 Barrier Peak: r_peak = {r_peak:.5f} M, V_peak = {V_peak:.6f} M^-2, sqrt(V_peak)*M = {np.sqrt(V_peak):.5f}")

    # 3. Hawking peak (hbar*omega = 2.82 k_B T_H -> wM = 2.82 / (8*pi))
    wM_peak = 2.82 / (8.0 * np.pi)
    res_peak = solve_greybody_schwarzschild(wM_peak)
    wM_peak_exact = 2.821439 / (8.0 * np.pi)
    res_peak_exact = solve_greybody_schwarzschild(wM_peak_exact)
    print(f"\nHawking Peak (hbar*w = 2.82 k_B T_H, wM = {wM_peak:.6f}): T_2 = {res_peak['T']:.6e}")
    print(f"Wien Peak    (hbar*w = 2.8214 k_B T_H, wM = {wM_peak_exact:.6f}): T_2 = {res_peak_exact['T']:.6e}")

    # 4. Thermal-averaged <T_2>_N (number-flux weighted), <T_2>_E (energy-flux weighted),
    # and Page graviton power/emission rate integral
    # Using Gauss-like dense quadrature on x = omega / T_H = 8*pi*wM
    wM_quad = np.linspace(0.05, 1.50, 60)
    T_quad = np.array([solve_greybody_schwarzschild(w)["T"] for w in wM_quad])
    x_quad = 8.0 * np.pi * wM_quad

    # Extend smoothly to x -> 0 using exact Page low-freq scaling T_2 ~ C * (wM)^6
    # Anchor C at wM = 0.05
    C_low = T_quad[0] / (wM_quad[0] ** 6)
    wM_low = np.linspace(1e-4, 0.05, 40, endpoint=False)
    T_low = C_low * (wM_low ** 6)
    x_low = 8.0 * np.pi * wM_low

    wM_all = np.concatenate([wM_low, wM_quad])
    T_all = np.concatenate([T_low, T_quad])
    x_all = np.concatenate([x_low, x_quad])

    # Bose-Einstein factor
    be = 1.0 / np.expm1(x_all)
    # Full denominators analytically:
    # int_0^inf x^2 / (e^x - 1) dx = 2 * zeta(3) = 2.4041138063191885
    # int_0^inf x^3 / (e^x - 1) dx = pi^4 / 15 = 6.493939402266829
    denom_N = 2.0 * 1.2020569031595942
    denom_E = (np.pi ** 4) / 15.0

    num_N = np.trapezoid((x_all ** 2) * T_all * be, x_all)
    num_E = np.trapezoid((x_all ** 3) * T_all * be, x_all)
    num_rate = np.trapezoid(T_all * be, x_all)

    T2_avg_N = num_N / denom_N
    T2_avg_E = num_E / denom_E
    # Graviton emission rate for 5 polarizations (l=2):
    # Gamma_2 = (5 / (2*pi)) * int_0^inf T_2(w)/(e^{w/T_H}-1) dw = (5 / (2*pi)) * T_H * num_rate
    # Since T_H = 1/(8*pi*M): Gamma_2 * M = (5 / (16*pi^2)) * num_rate
    Gamma2_times_M = (5.0 / (16.0 * np.pi ** 2)) * num_rate
    # Power P_2 = (5 / (2*pi)) * T_H^2 * num_rate_E (where num_rate_E = int x T_2 / (e^x - 1) dx)
    num_rate_E = np.trapezoid(x_all * T_all * be, x_all)
    P2_times_M2 = (5.0 / (128.0 * np.pi ** 3)) * num_rate_E

    # Also find the ACTUAL graviton emission peak (maximizing x^2 T_2(x)/(e^x-1) and x^3 T_2(x)/(e^x-1))
    i_N_peak = np.argmax((x_all ** 2) * T_all * be)
    i_E_peak = np.argmax((x_all ** 3) * T_all * be)

    print("\n--- Thermal Averages & Actual Graviton Spectral Peaks (Schwarzschild l=2) ---")
    print(f"Page low-freq fit C (T_2 ~ C*(wM)^6 at wM=0.05): C = {C_low:.4f}")
    print(f"Number-weighted <T_2>_N = {T2_avg_N:.6e}")
    print(f"Energy-weighted <T_2>_E = {T2_avg_E:.6e}")
    print(f"Actual graviton NUMBER peak: wM = {wM_all[i_N_peak]:.4f} (hw/kT_H = {x_all[i_N_peak]:.2f}), T_2 = {T_all[i_N_peak]:.6e}")
    print(f"Actual graviton ENERGY peak: wM = {wM_all[i_E_peak]:.4f} (hw/kT_H = {x_all[i_E_peak]:.2f}), T_2 = {T_all[i_E_peak]:.6e}")
    print(f"Dimensionless emission rate  Gamma_2 * M = {Gamma2_times_M:.6e}")
    print(f"Dimensionless graviton power P_2 * M^2   = {P2_times_M2:.6e}  (cf. Page 1976: 3.83e-6)")

    # 5. Hayward regular BH comparison at L = 1.0 M_P for M in {1, 1.5, 2, 3, 5, 10} M_P
    print("\n--- Hayward Regular BH (L = 1.0 M_P) Comparison at wM_peak = 0.1122 ---")
    hayward_results = []
    for M_val in [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]:
        h_res = solve_greybody_hayward(wM_peak, M=M_val, L=1.0)
        hayward_results.append(h_res)
        if not h_res["has_horizon"]:
            print(f"M = {M_val:4.1f} M_P | NO HORIZON (sub-extremal cutoff M_ext = 4/(3*sqrt(3)) = 0.7698*... wait M_min=1.299 L)")
        else:
            print(f"M = {M_val:4.1f} M_P | r_+ = {h_res['r_plus']:.4f} | T_H = {h_res['T_H']:.5f} | T_2(w_peak) = {h_res['T']:.6e} | |R+T-1| = {h_res['unitarity_err']:.2e}")

    # Save JSON artifact
    out = {
        "schwarzschild_sweep": schw_results,
        "barrier_peak": {"r_peak_M": float(r_peak), "V_peak_M2": float(V_peak)},
        "hawking_peak_2p82": res_peak,
        "wien_peak_2p8214": res_peak_exact,
        "thermal_averages": {
            "C_low_freq": float(C_low),
            "T2_avg_N": float(T2_avg_N),
            "T2_avg_E": float(T2_avg_E),
            "actual_N_peak_wM": float(wM_all[i_N_peak]),
            "actual_N_peak_hw_over_kT": float(x_all[i_N_peak]),
            "actual_N_peak_T2": float(T_all[i_N_peak]),
            "actual_E_peak_wM": float(wM_all[i_E_peak]),
            "actual_E_peak_hw_over_kT": float(x_all[i_E_peak]),
            "actual_E_peak_T2": float(T_all[i_E_peak]),
            "Gamma2_times_M": float(Gamma2_times_M),
            "P2_times_M2": float(P2_times_M2),
        },
        "hayward_L1_peak": hayward_results,
    }
    out_path = "/working_dir/c_c9d596897949115f/regge_wheeler_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
