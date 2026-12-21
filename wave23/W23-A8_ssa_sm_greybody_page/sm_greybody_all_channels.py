"""
Wave 23 Agent 8 — Full Standard-Model Multi-Channel Hawking Greybody Audit
Integrates exact radial perturbation equations (DOP853, rtol=1e-11) for ALL
Standard Model spin channels on Schwarzschild (and Hayward L = 1.0 M_P):
  - s = 0   (l = 0, 1, 2)     scalar / Higgs (g_0 = 1 real dof; also note g_0 = 4 doublet)
  - s = 1/2 (l = 1/2, 3/2, 5/2) Weyl fermions via exact Chandrasekhar Dirac potential
                                (neutrino-only g_{1/2} = 6, full SM g_{1/2} = 90)
  - s = 1   (l = 1, 2, 3)     gauge bosons via Regge-Wheeler s=1
                                (photon g_1 = 2, full SM g_1 = 24)
  - s = 2   (l = 2, 3)        gravitons via Regge-Wheeler s=-2 (g_2 = 2, axial+polar)

Cross-checks total dimensionless Page emission power P * M^2 and number flux Gamma * M
against Page (1976) exact benchmarks!
Units: G = c = hbar = k_B = 1 (Planck units; M in units of M_P).
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def r_star_schwarzschild(r, M=1.0):
    return r + 2.0 * M * np.log(r / (2.0 * M) - 1.0)


def potential_schwarzschild(r, spin, l, M=1.0):
    """
    Exact radial scattering potentials in tortoise coordinate r_* on Schwarzschild:
      - s = 0, 1, 2 (integer spin): Regge-Wheeler
          V(r) = f(r) * [l(l+1)/r^2 + (1 - s^2) * 2M/r^3]
      - s = 0.5 (massless Weyl fermion): Chandrasekhar Dirac SUSY potential V_+
          V_+(r) = kappa^2 f(r) / r^2 + kappa sqrt(f(r)) (3M - r) / r^3
        where kappa = l + 1/2 = 1, 2, 3, ... (for l = 1/2, 3/2, 5/2, ...).
    """
    f = 1.0 - 2.0 * M / r
    if spin == 0.5:
        kap = l + 0.5
        return (kap * kap * f) / (r * r) + (kap * np.sqrt(f) * (3.0 * M - r)) / (r ** 3)
    else:
        return f * (l * (l + 1) / (r * r) + (1.0 - spin * spin) * 2.0 * M / (r ** 3))


def solve_greybody_schwarzschild(wM, spin, l, eps_h=1e-6):
    """
    Exact greybody transmission T_{s,l}(wM) on Schwarzschild (M=1) via DOP853.
    Uses ingoing horizon BC and exact high-order asymptotic expansion at r_max.
    """
    M = 1.0
    omega = float(wM)
    r_h = 2.0 * M
    r0 = r_h * (1.0 + eps_h)
    rs0 = r_star_schwarzschild(r0, M)
    f0 = 1.0 - 2.0 * M / r0
    dr0 = r0 - r_h

    if spin == 0.5:
        # Near r = 2M: f ~ dr/(2M), sqrt(f) ~ sqrt(dr/(2M))
        # V_+(r) = kap * sqrt(f) * M / r^3 + O(f) = c_half * sqrt(dr) + O(dr)
        kap = l + 0.5
        c_half = kap / (8.0 * M ** 2 * np.sqrt(2.0 * M))
        # Wait: for Psi = e^{-i w r_*} (1 + b1 * sqrt(dr)), since d/dr_* = f d/dr:
        #   d(sqrt(dr))/dr_* = (dr/(2M)) * (1/(2 sqrt(dr))) = sqrt(dr)/(4M)
        #   d^2(sqrt(dr))/dr_*^2 = sqrt(dr)/(16 M^2)
        # Plugging into (d^2/dr_*^2 + w^2 - V) Psi = 0 at leading O(sqrt(dr)):
        #   [1/(16M^2) - 2iw/(4M)] b1 = c_half
        #   => b1 = c_half / (1/(16M^2) - iw/(2M)) = (16 M^2 c_half) / (1 - 8 i M w)
        b1 = (16.0 * M * M * c_half) / (1.0 - 8.0 * 1j * M * omega)
        sq0 = np.sqrt(dr0)
        phase0 = np.exp(-1j * omega * rs0)
        psi0 = phase0 * (1.0 + b1 * sq0)
        dpsi0 = phase0 * (-1j * omega * (1.0 + b1 * sq0) + f0 * (0.5 * b1 / sq0))
    else:
        c1 = (l * (l + 1) + 1.0 - spin * spin) / (8.0 * M ** 3)
        a1 = (2.0 * M * c1) / (1.0 - 4.0 * 1j * M * omega)
        phase0 = np.exp(-1j * omega * rs0)
        psi0 = phase0 * (1.0 + a1 * dr0)
        dpsi0 = phase0 * (-1j * omega * (1.0 + a1 * dr0) + f0 * a1)

    # Larger r_max needed for spin=1/2 because V_+ ~ -kappa/r^2 has a longer tail!
    r_max = max(140.0 * M, 100.0 / max(omega, 0.01))
    r_max = min(r_max, 2500.0)
    rs_max = r_star_schwarzschild(r_max, M)

    def rhs(r, y):
        psi, p = y
        f = 1.0 - 2.0 * M / r
        V = potential_schwarzschild(r, spin, l, M)
        inv_f = 1.0 / f
        return [inv_f * p, inv_f * (V - omega * omega) * psi]

    # Use rtol=1e-11, atol=1e-13 (strict DOP853)
    sol = solve_ivp(
        rhs,
        (r0, r_max),
        np.array([psi0, dpsi0], dtype=np.complex128),
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    if not sol.success:
        raise RuntimeError(f"ODE failed at spin={spin}, l={l}, wM={wM}: {sol.message}")

    psi_end = sol.y[0, -1]
    p_end = sol.y[1, -1]

    W0 = np.conj(psi0) * dpsi0 - psi0 * np.conj(dpsi0)
    W_end = np.conj(psi_end) * p_end - psi_end * np.conj(p_end)
    W_rel_err = abs(W_end - W0) / max(abs(W0), 1e-30)

    # Asymptotic outgoing/ingoing basis at r_max
    if spin == 0.5:
        # At large r, V_+(r) = (kap^2 - kap) / r^2 + O(1/r^3) = (l(l+1) - 1/4)/r^2 + O(1/r^3)
        # More cleanly: kap^2 - kap = (l+1/2)(l-1/2) = l^2 - 1/4!
        # Check: for l=1/2, kap=1: kap^2 - kap = 0; V_+ ~ 2M/r^3!
        # For l=3/2, kap=2: kap^2 - kap = 2; V_+ ~ 2/r^2!
        # Exact expansion of V_+/(1-2Mx) in x = 1/r:
        #   V_+ = f * [kap^2 x^2 + kap x^3 (3M - 1/x) / sqrt(f)]
        #       = f * [kap^2 x^2 - kap x^2 (1 - 3Mx)(1 + Mx + 1.5 M^2 x^2 + 2.5 M^3 x^3 + ...)]
        # Wait: (1 - 2Mx)^{-1/2} = 1 + Mx + (3/2)M^2 x^2 + (5/2)M^3 x^3 + (35/8)M^4 x^4 + ...
        # Multiply by (1 - 3Mx):
        #   1 - 2Mx - (3/2)M^2 x^2 - 2 M^3 x^3 - ...
        # So V_+/f = x^2 * [lam_eff + q1*x + q2*x^2 + ...]
        # where lam_eff = kap^2 - kap, q1 = 2*M*kap, q2 = 1.5*M^2*kap, q3 = 2.0*M^3*kap
        kap = l + 0.5
        lam_eff = kap * kap - kap
        q_coeffs = [lam_eff, 2.0 * M * kap, 1.5 * M * M * kap, 2.0 * (M ** 3) * kap]
        K = 8
        c = np.zeros(K + 1, dtype=np.complex128)
        c[0] = 1.0
        for n in range(1, K + 1):
            # 2 i w n c_n = [n(n-1)] c_{n-1} - [2M n(n-2)] c_{n-2} - sum_j q_j c_{n-1-j}
            rhs_val = n * (n - 1) * c[n - 1]
            if n >= 2:
                rhs_val -= 2.0 * M * n * (n - 2) * c[n - 2]
            for j, qj in enumerate(q_coeffs):
                idx = n - 1 - j
                if idx >= 0:
                    rhs_val -= qj * c[idx]
            c[n] = rhs_val / (2.0 * 1j * omega * n)
    else:
        lam = l * (l + 1)
        q = 2.0 * M * (1.0 - spin * spin)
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

    mat = np.array([[g_minus, g_plus], [dg_minus, dg_plus]], dtype=np.complex128)
    A_in, A_out = np.linalg.solve(mat, np.array([psi_end, p_end], dtype=np.complex128))
    T = float(1.0 / (abs(A_in) ** 2))
    R = float((abs(A_out) ** 2) / (abs(A_in) ** 2))
    return {
        "T": T,
        "R": R,
        "unitarity_err": abs(R + T - 1.0),
        "W_rel_err": float(W_rel_err),
    }


def hayward_horizon_and_TH(M, L=1.0):
    """Exact outer horizon r_+ and Hawking temperature T_H for Hayward regular BH."""
    def f_H(r):
        return 1.0 - (2.0 * M * r * r) / (r ** 3 + 2.0 * M * L * L)

    def df_H(r):
        denom = r ** 3 + 2.0 * M * L * L
        return -(4.0 * M * r * denom - 2.0 * M * r * r * 3.0 * r * r) / (denom * denom)

    r_grid = np.linspace(1e-3 * M, 2.5 * M, 2000)
    f_vals = np.array([f_H(r) for r in r_grid])
    if np.min(f_vals) >= 0.0:
        return None, 0.0, 0.0
    idx = np.where(f_vals < 0.0)[0][-1]
    r_plus = brentq(f_H, r_grid[idx], r_grid[min(idx + 1, len(r_grid) - 1)], xtol=1e-14)
    kappa = 0.5 * df_H(r_plus)
    T_H = kappa / (2.0 * np.pi)
    return float(r_plus), float(kappa), float(T_H)


def compute_channel_integrals(spin, l_list, wM_grid, T_dict):
    """
    Compute exact single-polarization/single-real-dof Hawking emission integrals
    on Schwarzschild (T_H = 1 / (8 pi M)):
      Gamma_{s,l} * M = [(2l+1)/(16 pi^2)] int_0^inf T_{s,l}(x) / (e^x - (-1)^{2s}) dx
      P_{s,l} * M^2   = [(2l+1)/(128 pi^3)] int_0^inf x T_{s,l}(x) / (e^x - (-1)^{2s}) dx
      <T>_{N,l}       = int x^2 T / (e^x +/- 1) dx / int x^2 / (e^x +/- 1) dx
      <T>_{E,l}       = int x^3 T / (e^x +/- 1) dx / int x^3 / (e^x +/- 1) dx
    """
    is_fermion = (abs(spin - 0.5) < 1e-6)
    # Exact analytical denominators:
    # Bosons: int x^2/(e^x-1) = 2 zeta(3), int x^3/(e^x-1) = pi^4/15
    # Fermions: (3/4)*2*zeta(3) and (7/8)*pi^4/15
    zeta3 = 1.2020569031595942
    denom_N = (1.5 * zeta3) if is_fermion else (2.0 * zeta3)
    denom_E = (7.0 / 8.0) * (np.pi ** 4 / 15.0) if is_fermion else (np.pi ** 4 / 15.0)

    # Low-frequency extension exponents T_{s,l} ~ C * (wM)^alpha:
    #   s=0: alpha = 2l + 2  (l=0 -> 2, l=1 -> 4, l=2 -> 6)
    #   s=1/2: alpha = 2l + 1 (l=1/2 -> 2, l=3/2 -> 4, l=5/2 -> 6)
    #   s=1: alpha = 2l + 2  (l=1 -> 4, l=2 -> 6, l=3 -> 8)
    #   s=2: alpha = 2l + 2  (l=2 -> 6, l=3 -> 8)
    mode_results = {}
    Gamma_sum = 0.0
    P_sum = 0.0

    for l in l_list:
        T_q = np.array(T_dict[l])
        w0 = wM_grid[0]
        if spin == 0.5:
            alpha = int(round(2 * l + 1))
        else:
            alpha = int(round(2 * l + 2))
        C_low = T_q[0] / (w0 ** alpha)
        wM_low = np.linspace(1e-4, w0, 60, endpoint=False)
        T_low = C_low * (wM_low ** alpha)

        # High-frequency extension: T -> 1.0 exponentially past wM_max
        wM_hi = np.linspace(wM_grid[-1], 2.5, 40)[1:]
        T_hi = np.full_like(wM_hi, T_q[-1])

        wM_all = np.concatenate([wM_low, wM_grid, wM_hi])
        T_all = np.concatenate([T_low, T_q, T_hi])
        x_all = 8.0 * np.pi * wM_all

        if is_fermion:
            stat = 1.0 / (np.exp(np.clip(x_all, 0, 500)) + 1.0)
        else:
            stat = 1.0 / np.expm1(np.clip(x_all, 1e-8, 500))

        deg = int(round(2 * l + 1))
        int_rate = float(np.trapezoid(T_all * stat, x_all))
        int_pow = float(np.trapezoid(x_all * T_all * stat, x_all))
        int_N = float(np.trapezoid((x_all ** 2) * T_all * stat, x_all))
        int_E = float(np.trapezoid((x_all ** 3) * T_all * stat, x_all))

        Gamma_l = (deg / (16.0 * np.pi ** 2)) * int_rate
        P_l = (deg / (128.0 * np.pi ** 3)) * int_pow
        T_avg_N = int_N / denom_N
        T_avg_E = int_E / denom_E

        # Value at Hawking peak x = 2.821439 (boson) / 3.13 (fermion)
        Gamma_sum += Gamma_l
        P_sum += P_l

        mode_results[str(l)] = {
            "l": l,
            "deg_2l_plus_1": deg,
            "Gamma_times_M": Gamma_l,
            "P_times_M2": P_l,
            "T_avg_N": T_avg_N,
            "T_avg_E": T_avg_E,
            "T_at_wM_0p1122": float(np.interp(2.821439 / (8.0 * np.pi), wM_all, T_all)),
            "T_at_wM_0p20": float(np.interp(0.20, wM_all, T_all)),
            "low_freq_alpha": alpha,
            "low_freq_C": float(C_low),
        }

    return {
        "spin": spin,
        "modes": mode_results,
        "Gamma_per_dof_times_M": float(Gamma_sum),
        "P_per_dof_times_M2": float(P_sum),
    }


def main():
    print("=" * 108)
    print("WAVE 23 AGENT 8 — FULL STANDARD-MODEL MULTI-CHANNEL HAWKING GREYBODY AUDIT (DOP853, rtol=1e-11)")
    print("=" * 108)

    # Dense quadrature grid covering peak and high-freq turn-on
    wM_grid = np.concatenate([
        np.linspace(0.03, 0.25, 22, endpoint=False),
        np.linspace(0.25, 0.80, 32, endpoint=False),
        np.linspace(0.80, 1.50, 18),
    ])

    channels = [
        ("scalar_s0", 0.0, [0, 1, 2]),
        ("fermion_s1/2", 0.5, [0.5, 1.5, 2.5]),
        ("vector_s1", 1.0, [1, 2, 3]),
        ("graviton_s2", 2.0, [2, 3]),
    ]

    all_channels = {}
    max_unitarity_err = 0.0
    max_W_err = 0.0

    for name, spin, l_list in channels:
        T_dict = {}
        print(f"\nIntegrating {name} (s={spin}, l={l_list})...")
        for l in l_list:
            T_vals = []
            for wM in wM_grid:
                res = solve_greybody_schwarzschild(wM, spin, l)
                T_vals.append(res["T"])
                max_unitarity_err = max(max_unitarity_err, res["unitarity_err"])
                max_W_err = max(max_W_err, res["W_rel_err"])
            T_dict[l] = T_vals

        ch_res = compute_channel_integrals(spin, l_list, wM_grid, T_dict)
        all_channels[name] = ch_res
        for lk, m in ch_res["modes"].items():
            print(
                f"  l={lk:>3} (2l+1={m['deg_2l_plus_1']}) | "
                f"Gamma*M={m['Gamma_times_M']:.4e} | P*M^2={m['P_times_M2']:.4e} | "
                f"<T>_N={m['T_avg_N']:.4e} | <T>_E={m['T_avg_E']:.4e} | T(w_pk)={m['T_at_wM_0p1122']:.4e}"
            )
        print(
            f"  => TOTAL per 1 dof: Gamma*M = {ch_res['Gamma_per_dof_times_M']:.5e} | "
            f"P*M^2 = {ch_res['P_per_dof_times_M2']:.5e}"
        )

    print(f"\nMax ODE unitarity error |R+T-1| = {max_unitarity_err:.2e} | Max Wronskian rel err = {max_W_err:.2e}")

    # Page (1976) exact benchmark cross-check (multiplicity = 1 real scalar, 2 per Weyl/photon/graviton)
    # Page (1976) Phys. Rev. D 13, 198, Table I:
    #   s=0 (g=1):   P*M^2 = 7.4e-5   (or 7.44e-5)   Gamma*M ~ 2.9e-4
    #   s=1/2 (g=2): P*M^2 = 8.18e-5  (4.09e-5/dof)  Gamma*M ~ 1.4e-4 * 2 = 2.8e-4
    #   s=1 (g=2):   P*M^2 = 3.37e-5  (1.685e-5/dof) Gamma*M ~ 6.7e-5 * 2 = 1.34e-4
    #   s=2 (g=2):   P*M^2 = 3.83e-6  (1.915e-6/dof) Gamma*M ~ 5.5e-6 * 2 = 1.1e-5
    P0 = all_channels["scalar_s0"]["P_per_dof_times_M2"]
    P12 = all_channels["fermion_s1/2"]["P_per_dof_times_M2"] * 2.0  # per 1 Weyl species (g=2)
    P1 = all_channels["vector_s1"]["P_per_dof_times_M2"] * 2.0      # per 1 photon (g=2)
    P2 = all_channels["graviton_s2"]["P_per_dof_times_M2"] * 2.0    # per 1 graviton (g=2)

    print("\n--- Page (1976) Benchmark Cross-Check (P * M^2 per standard species) ---")
    print(f"  s = 0   (1 real scalar, g=1):  computed = {P0:.5e} | Page (1976) = 7.44e-5 | ratio = {P0/7.44e-5:.4f}")
    print(f"  s = 1/2 (1 Weyl nu,     g=2):  computed = {P12:.5e} | Page (1976) = 8.18e-5 | ratio = {P12/8.18e-5:.4f}")
    print(f"  s = 1   (1 photon,      g=2):  computed = {P1:.5e} | Page (1976) = 3.37e-5 | ratio = {P1/3.37e-5:.4f}")
    print(f"  s = 2   (1 graviton,    g=2):  computed = {P2:.5e} | Page (1976) = 3.83e-6 | ratio = {P2/3.83e-6:.4f}")

    # Standard Model totals (per dof values * exact SM multiplicities)
    g0_1, g0_4 = 1, 4
    g12_nu, g12_SM = 6, 90
    g1_gam, g1_SM = 2, 24
    g2_grav = 2

    G0_1 = all_channels["scalar_s0"]["Gamma_per_dof_times_M"]
    G12_1 = all_channels["fermion_s1/2"]["Gamma_per_dof_times_M"]
    G1_1 = all_channels["vector_s1"]["Gamma_per_dof_times_M"]
    G2_1 = all_channels["graviton_s2"]["Gamma_per_dof_times_M"]

    P0_1 = all_channels["scalar_s0"]["P_per_dof_times_M2"]
    P12_1 = all_channels["fermion_s1/2"]["P_per_dof_times_M2"]
    P1_1 = all_channels["vector_s1"]["P_per_dof_times_M2"]
    P2_1 = all_channels["graviton_s2"]["P_per_dof_times_M2"]

    totals = {
        "graviton_only_g2": {"g": g2_grav, "Gamma_M": g2_grav * G2_1, "P_M2": g2_grav * P2_1},
        "photon_only_g2": {"g": g1_gam, "Gamma_M": g1_gam * G1_1, "P_M2": g1_gam * P1_1},
        "higgs_real_g1": {"g": g0_1, "Gamma_M": g0_1 * G0_1, "P_M2": g0_1 * P0_1},
        "neutrinos_only_g6": {"g": g12_nu, "Gamma_M": g12_nu * G12_1, "P_M2": g12_nu * P12_1},
        "light_SM_g10": {
            "g": g1_gam + g12_nu + g2_grav,
            "Gamma_M": g1_gam * G1_1 + g12_nu * G12_1 + g2_grav * G2_1,
            "P_M2": g1_gam * P1_1 + g12_nu * P12_1 + g2_grav * P2_1,
        },
        "full_SM_phys_Higgs_g117": {
            "g": g0_1 + g12_SM + g1_SM + g2_grav,
            "Gamma_M": g0_1 * G0_1 + g12_SM * G12_1 + g1_SM * G1_1 + g2_grav * G2_1,
            "P_M2": g0_1 * P0_1 + g12_SM * P12_1 + g1_SM * P1_1 + g2_grav * P2_1,
        },
        "full_SM_unbroken_g120": {
            "g": g0_4 + g12_SM + g1_SM + g2_grav,
            "Gamma_M": g0_4 * G0_1 + g12_SM * G12_1 + g1_SM * G1_1 + g2_grav * G2_1,
            "P_M2": g0_4 * P0_1 + g12_SM * P12_1 + g1_SM * P1_1 + g2_grav * P2_1,
        },
    }

    print("\n--- Total Dimensionless SM Emission Flux (Gamma_total * M) & Power (P_total * M^2) ---")
    for k, v in totals.items():
        print(f"  {k:26s} (g={v['g']:3d}): Gamma*M = {v['Gamma_M']:.5e} | P*M^2 = {v['P_M2']:.5e}")

    # Hayward regular BH (L = 1.0 M_P) exact surface gravity and temperature suppression
    M_min_hay = (3.0 * np.sqrt(3.0) / 4.0) * 1.0  # 1.299038105676658
    print(f"\n--- Hayward Regular BH (L = 1.0 M_P, M_min = {M_min_hay:.5f} M_P) Temperature Suppression ---")
    hayward_table = []
    for M_val in [1.0, 1.35, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0]:
        r_p, kap, T_H = hayward_horizon_and_TH(M_val, L=1.0)
        T_schw = 1.0 / (8.0 * np.pi * M_val)
        ratio = T_H / T_schw if r_p is not None else 0.0
        hayward_table.append({
            "M": M_val, "has_horizon": r_p is not None, "r_plus": r_p,
            "kappa": kap, "T_H": T_H, "T_schw": T_schw, "T_ratio": ratio,
        })
        if r_p is None:
            print(f"  M = {M_val:4.2f} M_P | NO HORIZON (horizonless core)")
        else:
            print(f"  M = {M_val:4.2f} M_P | r_+ = {r_p:.4f} | T_H = {T_H:.5f} | T_schw = {T_schw:.5f} | T_H/T_schw = {ratio:.4f}")

    out_path = "/working_dir/c_423eb8670eaa21fe/sm_greybody_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "channels": all_channels,
            "totals": totals,
            "page_1976_check": {
                "P0_computed": P0, "P0_page": 7.44e-5,
                "P12_computed": P12, "P12_page": 8.18e-5,
                "P1_computed": P1, "P1_page": 3.37e-5,
                "P2_computed": P2, "P2_page": 3.83e-6,
            },
            "hayward_L1_temperature": hayward_table,
            "max_unitarity_err": max_unitarity_err,
            "max_W_err": max_W_err,
        }, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
