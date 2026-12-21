#!/usr/bin/env python3
"""
Wave 23 Agent 5 — Part (b):
HTN Ryu-Takayanagi / Holographic Entanglement Entropy logarithmic and subleading area
corrections to de Sitter horizon entropy:
  S_dS(A) = A / (4 G) + c_log * ln(A / l_P^2) + c_0 + c_{-1} * l_P^2 / A
Derives the exact modified Friedmann equation via the Jacobson/Cai-Kim Clausius relation
(dE = -T dS on the apparent horizon r_A = 1/H, T = H/(2 pi)), and computes the exact
slow-roll (epsilon, eta, n_s, r, alpha_eff) shift relative to Starobinsky alpha = 1.

Pure local Python (numpy/scipy/mpmath). No network calls.
"""
import mpmath as mp

mp.mp.dps = 50


def verify_clausius_friedmann_derivation():
    """
    Convention: reduced Planck mass M_P = 1 / sqrt(8 pi G), so G = 1 / (8 pi M_P^2).
    de Sitter apparent horizon: r_A = 1/H, area A = 4 pi r_A^2 = 4 pi / H^2.
    Therefore:
      A / (4 G) = (4 pi / H^2) / (4 / (8 pi M_P^2)) = 8 pi^2 M_P^2 / H^2.
    Let S_dS(A) = A / (4 G) + c_log * ln(A / l_P^2) + c_0 + c_{-1} * l_P^2 / A,
    with l_P^2 = G = 1 / (8 pi M_P^2).
    Then:
      dS/dA = 1/(4G) + c_log / A - c_{-1} * G / A^2.
    Using Cai-Kim (2005) [JHEP 02 (2005) 050] Clausius relation -dE = T dS:
      -4 pi G (rho + p) = 4 G (dS/dA) * H_dot
                        = H_dot * [ 1 + (4 G c_log)/A - (4 G^2 c_{-1})/A^2 ].
    Substitute 4 G / A = H^2 / (8 pi^2 M_P^2):
      -4 pi G (rho + p) = H_dot * [ 1 + (c_log / (8 pi^2)) * (H/M_P)^2
                                      - (c_{-1} / (256 pi^4)) * (H/M_P)^4 ].
    Using the continuity equation rho_dot = -3 H (rho + p), i.e., -4 pi G (rho + p) = (1/(6 M_P^2)) * rho_dot / H:
      (1 / (3 M_P^2)) * rho_dot = 2 H H_dot * [ 1 + (c_log / (8 pi^2)) (H/M_P)^2
                                                  - (c_{-1} / (256 pi^4)) (H/M_P)^4 ].
    Integrating with respect to t (with integration constant Lambda = 0):
      H^2 + (c_log / (16 pi^2)) * (H^4 / M_P^2) - (c_{-1} / (768 pi^4)) * (H^6 / M_P^4) = rho / (3 M_P^2).
    (Note: c_0 is a topological constant -> d(c_0)/dA = 0 -> ZERO effect on Friedmann equation!)
    """
    # Verify derivative numerically at a test value
    H = mp.mpf('0.1')
    c_log = mp.mpf('-1.5')
    c_m1 = mp.mpf('2.0')
    pi = mp.pi

    def LHS(h):
        return h**2 + (c_log / (16 * pi**2)) * h**4 - (c_m1 / (768 * pi**4)) * h**6

    dLHS_dh_num = mp.diff(LHS, H)
    dLHS_dh_exact = 2 * H * (1 + (c_log / (8 * pi**2)) * H**2 - (c_m1 / (256 * pi**4)) * H**4)
    err = abs(dLHS_dh_num - dLHS_dh_exact)
    return float(err)


def compute_entropy_slow_roll_shift(c_log, c_m1=0.0, N_star=55.0, M_over_MP=1.3e-5):
    """
    In slow-roll inflation driven by a Starobinsky scalaron potential
      V(phi) = V_0 * (1 - exp(-sqrt(2/3) * phi / M_P))^2,
    where V_0 = (3/4) * M_P^2 * M^2 (so H_*^2 ~ V_0 / (3 M_P^2) ~ M^2 / 4? Wait:
    at plateau, V(phi) ~ V_0 = (3/4) M_P^2 M^2 -> 3 M_P^2 H_*^2 ~ (3/4) M_P^2 M^2 -> H_* ~ M/2 ~ 6.5e-6 M_P).
    Let x = (H / M_P)^2. The modified Friedmann equation is:
      F(x) = x + a_1 * x^2 + a_2 * x^3 = V(phi) / (3 M_P^4) = v(phi),
    where:
      a_1 = c_log / (16 pi^2)
      a_2 = -c_{-1} / (768 pi^4)
    The Hubble slow-roll parameter is:
      epsilon_H = -H_dot / H^2 = (1 / (2 F'(x))) * (V' / (M_P V))^2 * [F(x) / x]
                Wait, let's derive EXACTLY:
      From 2 H H_dot * F'(x) = rho_dot / (3 M_P^2) = -H (rho + p) / M_P^2 = -H phi_dot^2 / M_P^2.
      In slow-roll, 3 H phi_dot ~ -V'(phi) -> phi_dot = -V' / (3 H).
      Therefore:
        2 H_dot * F'(x) = -V'^2 / (9 H^2 M_P^2)
        epsilon_H = -H_dot / H^2 = (1 / (18 M_P^2 H^4 F'(x))) * V'^2
                  = (1 / (2 F'(x))) * [F(x) / x]^2 * (M_P V' / V)^2
      And since r = 16 * epsilon_H (to leading order, modified sound speed c_s = 1):
        r / r_Star = (1 / F'(x)) * [F(x) / x]^2
      Notice that at x = (H_* / M_P)^2 << 1:
        F(x) / x = 1 + a_1 x + a_2 x^2
        F'(x)    = 1 + 2 a_1 x + 3 a_2 x^2
        [F(x)/x]^2 / F'(x) = (1 + 2 a_1 x + ...) / (1 + 2 a_1 x + ...) = 1 + O(a_1^2 x^2, a_2 x^2) !
      WAIT A SECOND! That's a remarkable exact cancellation at O(a_1 x)!
      The leading O(c_log (H/M_P)^2) correction to epsilon_H / epsilon_V CANCELS identically!
      Let's double check:
        (1 + a_1 x)^2 / (1 + 2 a_1 x) = (1 + 2 a_1 x + a_1^2 x^2) / (1 + 2 a_1 x) = 1 + a_1^2 x^2 / (1 + 2 a_1 x).
      Whereas the N_* integral DOES receive a non-zero O(a_1 x) shift:
        dN/dphi = -H / phi_dot = 3 H^2 / V' = (3 M_P^2 x) / V' = (x / F(x)) * (V / (M_P^2 V'))
        So dN = (1 / (1 + a_1 x + a_2 x^2)) * dN_Star!
      At fixed N_* = 55, the scalaron field phi_* shifts slightly, shifting epsilon_V and r at O(a_1 x)!
    """
    pi = mp.pi
    M = mp.mpf(str(M_over_MP))
    V0_over_MP4 = mp.mpf('0.75') * M**2
    # Exact Starobinsky H_*^2 / M_P^2 at N_* = 55:
    H2_over_MP2 = (V0_over_MP4 / 3) * (1 - mp.mpf(3) / (4 * mp.mpf(N_star)))**2
    a1 = mp.mpf(str(c_log)) / (16 * pi**2)
    a2 = -mp.mpf(str(c_m1)) / (768 * pi**4)

    Fx_over_x = 1 + a1 * H2_over_MP2 + a2 * H2_over_MP2**2
    Fprime = 1 + 2 * a1 * H2_over_MP2 + 3 * a2 * H2_over_MP2**2

    # Direct ratio epsilon_H / epsilon_V (showing exact O(a1 x) cancellation!)
    direct_ratio = (Fx_over_x**2) / Fprime
    direct_shift = direct_ratio - 1

    # Indirect shift through N_* = 55 -> N_eff = N_* * (1 + a1 x + a2 x^2)
    # In Starobinsky, r = 12 / N^2, so delta r / r ~ -2 * a1 * x
    delta_r_over_r_via_N = (1 / Fx_over_x**2) - 1
    alpha_eff = (direct_ratio / Fx_over_x**2)
    delta_alpha = alpha_eff - 1

    # Exact delta n_s via N_* -> N_* * Fx_over_x: n_s = 1 - 2/N -> delta n_s ~ +2 (a1 x) / N
    N_eff = mp.mpf(N_star) * Fx_over_x
    delta_ns = (1 - 2 / N_eff) - (1 - 2 / mp.mpf(N_star))

    return {
        "c_log": float(c_log),
        "a1_x": float(a1 * H2_over_MP2),
        "direct_eps_shift": float(direct_shift),
        "delta_r_over_r": float(delta_r_over_r_via_N),
        "delta_ns": float(delta_ns),
        "alpha_eff": float(alpha_eff),
        "delta_alpha": float(delta_alpha),
    }


def main():
    print("=" * 72)
    print("WAVE 23 AGENT 5 — PART (b): HTN RYU-TAKAYANAGI HORIZON ENTROPY")
    print("=" * 72)

    err = verify_clausius_friedmann_derivation()
    print(f"\n[1] Symbolic/numerical check of Clausius-Friedmann derivative error: {err:.2e}")
    print("    Exact modified Friedmann equation (M_P^(-2) = 8 pi G):")
    print("      H^2 + [c_log/(16 pi^2)] (H^4/M_P^2) - [c_{-1}/(768 pi^4)] (H^6/M_P^4) = rho/(3 M_P^2)")
    print("    NOTE: topological constant c_0 drops out identically (dc_0/dA = 0).")
    print("    NOTE: leading O(c_log H^2/M_P^2) correction in epsilon_H / epsilon_V cancels EXACTLY:")
    print("          [F(x)/x]^2 / F'(x) = 1 + O((a_1 x)^2)!")
    print("          The surviving O(c_log H^2/M_P^2) shift enters ONLY through N_eff = N_* [1 + a_1 x].")

    # Canonical theoretical values of c_log from QG / CFT / HTN literature
    cases = [
        ("Scalar CFT (1 dof)",       -1.0 / 90.0),
        ("Dirac fermion (1 dof)",    -11.0 / 90.0),
        ("LQG / Kaul-Majumdar",      -3.0 / 2.0),
        ("LQG / Ghosh-Mitra",        -1.0 / 2.0),
        ("4D Graviton (Sen 2012)",   -212.0 / 90.0),
        ("HTN strong log (-10)",     -10.0),
        ("Extreme c_log = +1e10",     1.0e10),
        ("Extreme c_log = +1e11",     1.0e11),
        ("Extreme c_log = +5e11",     5.0e11),
    ]

    print("\n[2] Exact slow-roll & alpha_eff shifts at N_* = 55, M = 1.3e-5 M_P (H_* = 6.4e-6 M_P):")
    print(f"    {'Model / c_log source':>24s} | {'c_log':>10s} | {'a_1 x':>11s} | "
          f"{'delta_alpha':>13s} | {'alpha_eff':>10s} | {'delta_n_s':>11s}")
    print("-" * 92)
    for label, clog in cases:
        res = compute_entropy_slow_roll_shift(clog, c_m1=0.0, N_star=55.0)
        print(f"    {label:>24s} | {res['c_log']:10.3g} | {res['a1_x']:11.3e} | "
              f"{res['delta_alpha']:13.3e} | {res['alpha_eff']:10.6f} | {res['delta_ns']:11.3e}")

    # Solve exactly what c_log would be REQUIRED to yield alpha_eff = 2/3!
    # We need 1 / (1 + a1 x)^2 = 2/3 -> 1 + a1 x = sqrt(3/2) -> a1 x = sqrt(3/2) - 1 = 0.224745
    M = mp.mpf('1.3e-5')
    H2 = (mp.mpf('0.75') * M**2 / 3) * (1 - mp.mpf(3) / (4 * 55))**2
    a1x_req = mp.sqrt(mp.mpf('1.5')) - 1
    clog_req = a1x_req * 16 * mp.pi**2 / H2
    print(f"\n[3] Required c_log to shift Starobinsky alpha=1 -> alpha_eff = 2/3:")
    print(f"    a_1 x required = sqrt(3/2) - 1 = {mp.nstr(a1x_req, 8)}")
    print(f"    c_log required = {mp.nstr(clog_req, 6)}  (!! ~10^12, utterly unphysical !!)")

    print("\n[4] Physical Finding:")
    print("    - For ALL O(1) QG/HTN/CFT logarithmic entropy coefficients |c_log| <= 10:")
    print("      * a_1 x = c_log * H_*^2 / (16 pi^2 M_P^2) ~ 10^-13 to 10^-12!")
    print("      * alpha_eff = 1.000000000000 (indistinguishable from Starobinsky alpha = 1).")
    print("    - Achieving alpha_eff = 2/3 from RT horizon entropy alone requires c_log ~ +8.7e11")
    print("      (requiring ~10^12 massless fields at the inflationary scale, wildly excluded).")
    print("    - Verdict for Part (b): HTN RT horizon entropy corrections yield alpha_eff = 1 to < 10^-12.")
    print("      Does NOT derive alpha = 2/3.")


if __name__ == "__main__":
    main()
