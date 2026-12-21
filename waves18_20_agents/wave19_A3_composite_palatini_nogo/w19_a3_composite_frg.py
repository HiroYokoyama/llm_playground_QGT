"""
Wave 19 Agent 3 - Part (a):
Composite / Strongly-Coupled Scalar Non-Perturbative FRG Escape Route
for Higgs-Starobinsky xi_* ~ 4261 - 6121.

Tests whether large anomalous dimension eta_phi in [-1.5, +2.0] can bypass
the s-factor self-choking mechanism while preserving:
  - Ghost-free stability (f' > 0, f'' >= 0, Z_phi > 0)
  - 4D QFT unitarity bound (Delta_phi = 1 + eta_phi/2 >= 1 <=> eta_phi >= 0)
  - Perturbative/non-perturbative UV initial condition |xi(M_Pl)| <= 10.

Pure local Python (numpy/scipy). No network calls.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Constants (reduced Planck mass M_Pl = 1)
M_PL = 2.435e18  # GeV
K_INF_DEFAULT = 1.0e13  # GeV (typical Starobinsky/Higgs inflation scale H_inf)
DELTA_T = np.log(M_PL / K_INF_DEFAULT)  # ~ 12.403 e-folds of RG running from M_Pl down to k_inf

# Target xi_* window from Waves 17-18
XI_TARGET_LO = 4261.0
XI_TARGET_HI = 6121.0

# Reference SM couplings at M_Pl (approximate high-scale values)
SM_Y_T = 0.48
SM_G2 = 0.51
SM_G1 = 0.46  # GUT-normalized g1 = sqrt(5/3) g'
SM_LAMBDA = 0.01

# One-loop SM combination in beta_xi = (xi - 1/6) * theta_SM / (16 pi^2)
THETA_SM = 6.0 * SM_LAMBDA + 12.0 * SM_Y_T**2 - 4.5 * SM_G2**2 - 0.9 * SM_G1**2


def s_factor_plateau(xi):
    """Inflationary plateau limit (xi * phi^2 / M_Pl^2 >> 1) of the Higgs s-factor."""
    return 1.0 / (1.0 + 6.0 * np.abs(xi))


def s_factor_general(xi, x=1.0):
    """
    General Jordan-frame Higgs radial mode suppression factor:
        s(phi, xi) = (1 + x) / (1 + (1 + 6*xi)*x)
    where x = xi * phi^2 / M_Pl^2.
    For x -> 0 (low field): s -> 1.
    For x -> inf (inflation plateau): s -> 1 / (1 + 6*xi).
    """
    return (1.0 + x) / (1.0 + (1.0 + 6.0 * np.abs(xi)) * x)


def beta_xi_A1(xi, eta_phi, theta=THETA_SM, s_mode="plateau", x=1.0):
    """
    Model A1: Unchoked wave-function anomalous dimension eta_phi + s-choked 1PI SM term.
        beta_xi = k d(xi)/dk = eta_phi * (xi - 1/6) + s(xi) * (theta / (16 pi^2)) * (xi - 1/6)
    Sign check: eta_phi = -k d(ln Z_phi)/dk. Running down to IR (t_tilde = ln(M_Pl/k) > 0),
    d(xi)/d(t_tilde) = -beta_xi = (-eta_phi) * (xi - 1/6) - ...
    So eta_phi < 0 amplifies xi toward the IR.
    """
    s = s_factor_plateau(xi) if s_mode == "plateau" else s_factor_general(xi, x)
    return (eta_phi + s * theta / (16.0 * np.pi**2)) * (xi - 1.0 / 6.0)


def beta_xi_A2(xi, eta_phi, theta=THETA_SM, s_mode="plateau", x=1.0):
    """
    Model A2: Fully s-choked FRG beta function (Einstein-frame / metric-rescaled kinetic sector).
        beta_xi = k d(xi)/dk = s(xi) * [eta_phi * xi + (theta / (16 pi^2)) * (xi - 1/6)]
    """
    s = s_factor_plateau(xi) if s_mode == "plateau" else s_factor_general(xi, x)
    return s * (eta_phi * xi + (theta / (16.0 * np.pi**2)) * (xi - 1.0 / 6.0))


def beta_xi_A3_composite(xi, eta_phi, s_mode="plateau", x=1.0, grav_boost=1.0):
    """
    Model A3: Coupled non-perturbative FRG model with both:
      - anomalous dimension eta_phi (unchoked or partially dressed by s^0.5)
      - W18-A3-like graviton/SM theta_xi boosted by grav_boost
    Tests intermediate screening s(xi)^0.5 on the anomalous dimension term.
    """
    s = s_factor_plateau(xi) if s_mode == "plateau" else s_factor_general(xi, x)
    return (np.sqrt(s) * eta_phi * xi) + s * (grav_boost * THETA_SM / (16.0 * np.pi**2)) * (xi - 1.0 / 6.0)


def integrate_flow(model, xi_0, eta_phi, delta_t=DELTA_T, s_mode="plateau", x=1.0, grav_boost=1.0):
    """
    Integrate downward from k = M_Pl (tau = 0) to k = k_inf (tau = delta_t),
    where tau = ln(M_Pl / k) >= 0, so d(xi)/d(tau) = -beta_xi.
    """
    def rhs(tau, y):
        xi = y[0]
        if not np.isfinite(xi) or abs(xi) > 1e12:
            return [0.0]
        if model == "A1":
            return [-beta_xi_A1(xi, eta_phi, s_mode=s_mode, x=x)]
        elif model == "A2":
            return [-beta_xi_A2(xi, eta_phi, s_mode=s_mode, x=x)]
        elif model == "A3":
            return [-beta_xi_A3_composite(xi, eta_phi, s_mode=s_mode, x=x, grav_boost=grav_boost)]
        else:
            raise ValueError(model)

    sol = solve_ivp(rhs, (0.0, delta_t), [xi_0], method="Radau", rtol=1e-10, atol=1e-12)
    return float(sol.y[0, -1])


def check_stability_and_unitarity(xi_inf, eta_phi, alpha_r2=0.0):
    """
    Check:
      1. 4D QFT unitarity bound: Delta_phi = 1 + eta_phi/2 >= 1  <=>  eta_phi >= 0.
      2. Ghost-free Jordan-frame f(R) conditions for phi >= 0, R >= 0:
         f' = M_Pl^2 + xi * phi^2 + 2 alpha R > 0  (requires xi >= 0 for all phi if alpha=0)
         f'' = 2 alpha >= 0
      3. Perturbative unitarity cutoff in metric frame: Lambda_U = M_Pl / max(1, |xi|).
    """
    delta_phi = 1.0 + 0.5 * eta_phi
    unitary_4d = eta_phi >= 0.0
    ghost_free_fp = xi_inf >= 0.0
    ghost_free_fpp = alpha_r2 >= 0.0
    lambda_u_ratio = 1.0 / max(1.0, abs(xi_inf))  # Lambda_U / M_Pl
    return {
        "Delta_phi": delta_phi,
        "unitary_4d": unitary_4d,
        "ghost_free_fp": ghost_free_fp,
        "ghost_free_fpp": ghost_free_fpp,
        "Lambda_U_GeV": lambda_u_ratio * M_PL,
    }


def main():
    print("=" * 88)
    print("WAVE 19 AGENT 3 - PART (a): COMPOSITE / STRONGLY-COUPLED SCALAR FRG ANALYSIS")
    print("=" * 88)
    print(f"M_Pl = {M_PL:.3e} GeV, k_inf = {K_INF_DEFAULT:.3e} GeV, Delta t = ln(M_Pl/k_inf) = {DELTA_T:.4f}")
    print(f"SM reference at M_Pl: y_t={SM_Y_T}, g2={SM_G2}, g1={SM_G1}, lambda={SM_LAMBDA}")
    print(f"theta_SM = 6*lam + 12*y_t^2 - 4.5*g2^2 - 0.9*g1^2 = {THETA_SM:.5f}")
    print(f"theta_SM / (16 pi^2) = {THETA_SM / (16*np.pi**2):.6f}")
    print(f"Target xi_* window: [{XI_TARGET_LO:.0f}, {XI_TARGET_HI:.0f}]")
    print()

    eta_grid = [-1.5, -1.0, -0.7, -0.6, -0.5, -0.4, -0.2, 0.0, 0.5, 1.0, 1.5, 2.0]
    xi0_list = [1.0, 10.0]

    print("-" * 88)
    print("TABLE 1: xi(k_inf) across eta_phi in [-1.5, +2.0] (s = 1/(1+6|xi|), plateau limit)")
    print("-" * 88)
    header = (
        f"{'eta_phi':>7} | {'Delta_phi':>9} | {'4D Unit?':>8} | "
        f"{'A1(x0=1)':>10} | {'A1(x0=10)':>11} | "
        f"{'A2(x0=1)':>9} | {'A2(x0=10)':>9} | "
        f"{'A3(x0=10)':>9}"
    )
    print(header)
    print("-" * len(header))

    for eta in eta_grid:
        a1_1 = integrate_flow("A1", 1.0, eta, s_mode="plateau")
        a1_10 = integrate_flow("A1", 10.0, eta, s_mode="plateau")
        a2_1 = integrate_flow("A2", 1.0, eta, s_mode="plateau")
        a2_10 = integrate_flow("A2", 10.0, eta, s_mode="plateau")
        a3_10 = integrate_flow("A3", 10.0, eta, s_mode="plateau")
        st = check_stability_and_unitarity(a1_10, eta)
        u_str = "YES" if st["unitary_4d"] else "NO"
        print(
            f"{eta:7.2f} | {st['Delta_phi']:9.2f} | {u_str:>8} | "
            f"{a1_1:10.3e} | {a1_10:11.3e} | "
            f"{a2_1:9.3f} | {a2_10:9.3f} | "
            f"{a3_10:9.3f}"
        )

    print()
    print("-" * 88)
    print("TABLE 2: Critical eta_phi* required to hit xi_* in [4261, 6121] (Delta t = 12.40)")
    print("-" * 88)
    for model in ["A1", "A2", "A3"]:
        for xi0 in xi0_list:
            for target in [XI_TARGET_LO, XI_TARGET_HI]:
                # Check if achievable even at eta = -10
                val_lo = integrate_flow(model, xi0, -10.0, s_mode="plateau")
                if val_lo < target:
                    print(f"Model {model}, xi0={xi0:4.1f}, target={target:6.0f}: NOT achievable for eta_phi >= -10 (xi(-10)={val_lo:.2f})")
                    continue
                eta_star = brentq(
                    lambda e: np.log(max(integrate_flow(model, xi0, e, s_mode="plateau"), 1e-30)) - np.log(target),
                    -10.0, 2.0, xtol=1e-6
                )
                delta_phi = 1.0 + 0.5 * eta_star
                u_str = "YES" if eta_star >= 0 else "NO (violates unitarity)"
                print(f"Model {model}, xi0={xi0:4.1f}, target={target:6.0f}: eta_phi* = {eta_star:+.4f}, Delta_phi = {delta_phi:.4f}, 4D unitary: {u_str}")

    print()
    print("-" * 88)
    print("TABLE 3: Sensitivity to RG running length Delta t = ln(M_Pl/k_inf) for Model A2 (s-choked)")
    print("         Analytic exact solution for pure eta_phi < 0: ln(xi/xi0) + 6(xi - xi0) = |eta_phi| * Delta t")
    print("-" * 88)
    for dt in [10.0, 12.403, 15.0, 20.0, 30.0]:
        vals = []
        for eta in [-1.5, -1.0, -0.5]:
            vals.append(integrate_flow("A2", 10.0, eta, delta_t=dt, s_mode="plateau"))
        print(f"Delta t = {dt:6.3f} (xi0=10):  eta=-1.5 -> xi={vals[0]:7.3f} | eta=-1.0 -> xi={vals[1]:7.3f} | eta=-0.5 -> xi={vals[2]:7.3f}")

    # Check exact Delta t required for Model A2 to reach 4261 from xi0=10 at eta=-1.5
    dt_req_a2 = (np.log(XI_TARGET_LO / 10.0) + 6.0 * (XI_TARGET_LO - 10.0)) / 1.5
    print(f"\nModel A2 (eta_phi=-1.5, xi0=10) would require Delta t = {dt_req_a2:.1f} e-folds "
          f"(i.e. k_inf = M_Pl * exp(-{dt_req_a2:.1f}), absurdly trans-IR, far below H0 ~ 10^-42 GeV!).")

    print()
    print("-" * 88)
    print("TABLE 4: W18-A3 cross-check — s-choked SM boost (eta_phi = 0, theta_SM boosted by B)")
    print("-" * 88)
    for boost in [1, 100, 1432, 6500]:
        def rhs_b(tau, y):
            xi = y[0]
            s = s_factor_plateau(xi)
            return [-s * (boost * THETA_SM / (16.0 * np.pi**2)) * (xi - 1.0 / 6.0)]
        sol = solve_ivp(rhs_b, (0.0, DELTA_T), [10.0], method="Radau", rtol=1e-10, atol=1e-12)
        # Also test negative boost (to amplify toward IR!)
        def rhs_neg(tau, y):
            xi = y[0]
            s = s_factor_plateau(xi)
            return [+s * (boost * THETA_SM / (16.0 * np.pi**2)) * (xi - 1.0 / 6.0)]
        sol_n = solve_ivp(rhs_neg, (0.0, DELTA_T), [10.0], method="Radau", rtol=1e-10, atol=1e-12)
        print(f"boost = {boost:5d}x:  +theta_SM -> xi = {sol.y[0,-1]:7.3f} | -theta_SM (IR-growing) -> xi = {sol_n.y[0,-1]:8.3f}")


if __name__ == "__main__":
    main()
