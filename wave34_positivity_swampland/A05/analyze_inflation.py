"""
Exact numerical slow-roll inflation + self-consistent reheating + perturbative unitarity
analysis for Wave 34 Track A5:
  (a) Threshold-stabilized Singlet + Inverse-Power-Law Hilltop (q=1, 2)
  (b) Metric Higgs-Singlet with R^2 UV-completion (Ema / Gorbunov-Tokareva unitarization)
  (c) Palatini Singlet + threshold jump delta_lam_H = lam_Hphi^2 / (4 * lam_phi) below mu_I
"""
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

M_P = 2.435e18      # Reduced Planck mass [GeV]
A_S_OBS = 2.10e-9   # COBE/Planck scalar amplitude at k_* = 0.05 Mpc^-1
NS_LOW = 0.9709     # P-ACT-LB 1-sigma lower bound
NS_HIGH = 0.9777    # P-ACT-LB 1-sigma upper bound
R_MAX_BK18 = 0.036  # BK18 95% CL upper bound

# Reheating constants (k_* = 0.05 Mpc^-1)
K_STAR_OVER_A0H0 = 0.05 / 2.24e-4  # ~223.2
T0_GEV = 2.7255 * 8.6173e-14       # CMB temp in GeV (~2.348e-13 GeV)
G_STAR_REH = 106.75                # SM dof (+1 for singlet -> 107.75)
G_STAR_S0 = 3.91
H0_GEV = 1.438e-42                 # H0 for h=0.674 in GeV
K_STAR_GEV = 0.05 * 6.397e-39      # 0.05 Mpc^-1 in GeV (a0=1)


def compute_N_star_reheating(V_star, V_end, T_reh=None, w_reh=0.0):
    """
    Self-consistent e-fold number N_*(T_reh) from entropy conservation.
    Uses exact formula:
      N_* = ln(H_* / k_*) + ln(a_0 / a_reh) ... wait, let's use exact:
      k_* / (a_* H_*) = 1 => a_end / a_* = (H_* / (k_*/a_0)) * (a_reh/a_0) * (a_end/a_reh)
      N_* = ln(H_* / k_star) + ln( (g_s0 / g_s_reh)^(1/3) * T0 / T_reh ) - (1/(3*(1+w))) * ln(rho_end / rho_reh)
    For rho_end = (3/2) V_end (at epsilon = 1, kinetic energy = 1/2 V_end).
    If T_reh is None, assumes instantaneous reheating (rho_reh = rho_end).
    """
    H_star = np.sqrt(V_star / (3.0 * M_P**2))
    rho_end = 1.5 * V_end
    if T_reh is None:
        rho_reh = rho_end
        T_reh = (30.0 * rho_reh / (np.pi**2 * (G_STAR_REH + 1.0)))**0.25
    else:
        rho_reh = (np.pi**2 / 30.0) * (G_STAR_REH + 1.0) * T_reh**4
        if rho_reh > rho_end:
            rho_reh = rho_end
            T_reh = (30.0 * rho_reh / (np.pi**2 * (G_STAR_REH + 1.0)))**0.25

    N_star = (
        np.log(H_star / K_STAR_GEV)
        + np.log((G_STAR_S0 / (G_STAR_REH + 1.0))**(1.0 / 3.0) * (T0_GEV / T_reh))
        - (1.0 / (3.0 * (1.0 + w_reh))) * np.log(rho_end / rho_reh)
    )
    return float(N_star), float(T_reh), float(rho_end**0.25)


# ==============================================================================
# (a) Inverse-Power-Law Hilltop (IPLI): V(phi) = V_0 * [1 - (M / phi)^q]
# ==============================================================================
def ipli_observables(q, M_over_MP, w_reh=0.0, T_reh_frac=1.0):
    """
    Exact slow-roll for V(phi) = V_0 * [1 - (M/phi)^q], phi in units of M_P.
    T_reh_frac = T_reh / T_reh_inst in (0, 1].
    """
    m = M_over_MP

    def eps(x):
        f = 1.0 - (m / x)**q
        fp = q * m**q / x**(q + 1)
        return 0.5 * (fp / f)**2

    def eta(x):
        f = 1.0 - (m / x)**q
        fpp = -q * (q + 1) * m**q / x**(q + 2)
        return fpp / f

    def n_integrand(x):
        f = 1.0 - (m / x)**q
        fp = q * m**q / x**(q + 1)
        return f / fp

    # Find x_end where eps(x_end) = 1
    x_end = brentq(lambda x: eps(x) - 1.0, m * (1.0 + 1e-12), m + 20.0)

    # Self-consistent loop for N_*
    N_target = 55.0
    for _ in range(12):
        # Solve int_{x_end}^{x_star} n_integrand(x) dx = N_target
        def f_N(x_hi):
            val, _ = quad(n_integrand, x_end, x_hi, epsabs=1e-10, epsrel=1e-9, limit=200)
            return val - N_target

        x_lo = x_end * 1.0001
        x_hi = max(x_end + 1.0, 2.0)
        while f_N(x_hi) < 0:
            x_hi *= 2.0
        x_star = brentq(f_N, x_lo, x_hi, xtol=1e-10)

        e_s = eps(x_star)
        et_s = eta(x_star)
        ns = 1.0 - 6.0 * e_s + 2.0 * et_s
        r = 16.0 * e_s

        f_star = 1.0 - (m / x_star)**q
        f_end = 1.0 - (m / x_end)**q
        V_star = 24.0 * np.pi**2 * A_S_OBS * e_s * M_P**4
        V_0 = V_star / f_star
        V_end = V_0 * f_end

        rho_end = 1.5 * V_end
        T_inst = (30.0 * rho_end / (np.pi**2 * (G_STAR_REH + 1.0)))**0.25
        T_reh = T_inst * T_reh_frac
        N_new, T_reh_eff, rho_end_q = compute_N_star_reheating(V_star, V_end, T_reh=T_reh, w_reh=w_reh)
        if abs(N_new - N_target) < 1e-4:
            N_target = N_new
            break
        N_target = N_new

    H_star = np.sqrt(V_star / (3.0 * M_P**2))
    V_star_q = V_star**0.25
    # EFT cutoff for operator V_0 (M/phi)^q: non-renormalizable scale is M (or phi_*),
    # and tree-level unitarity without xi is Lambda_UV ~ M_P (with caveat on M vs V_*^{1/4})
    # Coleman-Weinberg shift from Higgs portal (1/2) lam_Hp phi^2 |H|^2:
    #   Delta V_CW ~ (lam_Hp^2 / (64 pi^2)) * phi_*^4 (at 1-loop, log ~ O(1))
    phi_star_gev = x_star * M_P
    cw_pref_030 = (0.30**2 / (64.0 * np.pi**2)) * phi_star_gev**4 / V_star
    cw_pref_0025 = (0.025**2 / (64.0 * np.pi**2)) * phi_star_gev**4 / V_star

    return {
        "model": f"IPLI q={q}",
        "q": q,
        "M_over_MP": float(m),
        "M_GeV": float(m * M_P),
        "phi_star_over_MP": float(x_star),
        "phi_end_over_MP": float(x_end),
        "N_star": float(N_target),
        "w_reh": float(w_reh),
        "T_reh_GeV": float(T_reh_eff),
        "ns": float(ns),
        "r": float(r),
        "eps_star": float(e_s),
        "eta_star": float(et_s),
        "V0_1_4_GeV": float(V_0**0.25),
        "V_star_1_4_GeV": float(V_star_q),
        "H_star_GeV": float(H_star),
        "Lambda_UV_GeV": float(M_P),
        "unitarity_V_pass": bool(M_P > V_star_q),
        "unitarity_H_pass": bool(M_P > H_star),
        "ns_pass": bool(NS_LOW <= ns <= NS_HIGH),
        "r_pass": bool(r < R_MAX_BK18),
        "dV_CW_over_V_lamHp030": float(cw_pref_030),
        "dV_CW_over_V_lamHp0025": float(cw_pref_0025),
        "M_gt_H_star": bool(m * M_P > H_star),
    }


# ==============================================================================
# (b) Metric Higgs-Singlet with R^2 UV-completion (Starobinsky plateau)
#     V_E(sigma) = (M_P^4 / (8 * alpha_eff)) * (1 - exp(-sqrt(2/3) sigma/M_P))^2
#     alpha_eff = alpha + xi^2 / (2 * lam_phi)
# ==============================================================================
def metric_r2_observables(w_reh=0.0, T_reh_frac=1.0, lam_phi=0.01, xi_phi=1e3):
    a = np.sqrt(2.0 / 3.0)

    def eps(x):
        e = np.exp(-a * x)
        return (4.0 / 3.0) * (e / (1.0 - e))**2

    def eta(x):
        e = np.exp(-a * x)
        return -(4.0 / 3.0) * e * (1.0 - 2.0 * e) / (1.0 - e)**2

    def n_integrand(x):
        e = np.exp(-a * x)
        return (3.0 / 4.0) * a * (1.0 - e) / e

    x_end = brentq(lambda x: eps(x) - 1.0, 0.1, 3.0)

    N_target = 55.0
    for _ in range(15):
        def f_N(x_hi):
            val, _ = quad(n_integrand, x_end, x_hi, epsabs=1e-10, epsrel=1e-9)
            return val - N_target

        x_star = brentq(f_N, x_end + 0.01, 15.0, xtol=1e-10)
        e_s = eps(x_star)
        et_s = eta(x_star)
        ns = 1.0 - 6.0 * e_s + 2.0 * et_s
        r = 16.0 * e_s

        f_star = (1.0 - np.exp(-a * x_star))**2
        f_end = (1.0 - np.exp(-a * x_end))**2
        V_star = 24.0 * np.pi**2 * A_S_OBS * e_s * M_P**4
        V_0 = V_star / f_star
        V_end = V_0 * f_end

        rho_end = 1.5 * V_end
        T_inst = (30.0 * rho_end / (np.pi**2 * (G_STAR_REH + 1.0)))**0.25
        T_reh = T_inst * T_reh_frac
        N_new, T_reh_eff, _ = compute_N_star_reheating(V_star, V_end, T_reh=T_reh, w_reh=w_reh)
        if abs(N_new - N_target) < 1e-4:
            N_target = N_new
            break
        N_target = N_new

    alpha_eff = M_P**4 / (8.0 * V_0)
    alpha_r2 = alpha_eff - xi_phi**2 / (2.0 * lam_phi)
    M_s = M_P / np.sqrt(6.0 * alpha_r2) if alpha_r2 > 0 else float("nan")
    H_star = np.sqrt(V_star / (3.0 * M_P**2))
    V_star_q = V_star**0.25

    # Unitarity cutoff: pure Metric (alpha=0) has xi_pure = sqrt(2*lam_phi*alpha_eff)
    xi_pure = np.sqrt(2.0 * lam_phi * alpha_eff)
    Lambda_UV_pure = M_P / xi_pure
    # With R^2 unitarization (alpha >= xi_phi^2), Lambda_UV -> M_P
    unitarized = (alpha_r2 > 0) and (alpha_r2 >= xi_phi**2)
    Lambda_UV_r2 = M_P if unitarized else (M_P / max(xi_phi, 1.0))

    return {
        "model": "Metric Singlet + R^2",
        "w_reh": float(w_reh),
        "T_reh_frac": float(T_reh_frac),
        "T_reh_GeV": float(T_reh_eff),
        "lam_phi": float(lam_phi),
        "xi_phi": float(xi_phi),
        "xi_pure_noR2": float(xi_pure),
        "alpha_eff": float(alpha_eff),
        "alpha_r2": float(alpha_r2),
        "M_scalaron_GeV": float(M_s),
        "sigma_star_over_MP": float(x_star),
        "N_star": float(N_target),
        "ns": float(ns),
        "r": float(r),
        "V_star_1_4_GeV": float(V_star_q),
        "H_star_GeV": float(H_star),
        "Lambda_UV_pure_noR2_GeV": float(Lambda_UV_pure),
        "Lambda_UV_R2_GeV": float(Lambda_UV_r2),
        "R2_unitarized": bool(unitarized),
        "unitarity_V_pass": bool(Lambda_UV_r2 > V_star_q),
        "unitarity_H_pass": bool(Lambda_UV_r2 > H_star),
        "ns_pass": bool(NS_LOW <= ns <= NS_HIGH),
        "r_pass": bool(r < R_MAX_BK18),
    }


def metric_r2_required_N_for_ns(ns_target=NS_LOW):
    """Find exact N_* needed for pure Starobinsky/Metric-R^2 to reach ns_target."""
    a = np.sqrt(2.0 / 3.0)

    def eps(x):
        e = np.exp(-a * x)
        return (4.0 / 3.0) * (e / (1.0 - e))**2

    def eta(x):
        e = np.exp(-a * x)
        return -(4.0 / 3.0) * e * (1.0 - 2.0 * e) / (1.0 - e)**2

    def n_integrand(x):
        e = np.exp(-a * x)
        return (3.0 / 4.0) * a * (1.0 - e) / e

    x_end = brentq(lambda x: eps(x) - 1.0, 0.1, 3.0)
    x_star = brentq(lambda x: (1.0 - 6.0 * eps(x) + 2.0 * eta(x)) - ns_target, x_end + 0.5, 10.0)
    N_req, _ = quad(n_integrand, x_end, x_star, epsabs=1e-10, epsrel=1e-9)
    return float(N_req)


# ==============================================================================
# (c) Palatini Singlet: V_E(chi) = (lam_phi M_P^4 / (4 xi^2)) * tanh^4(sqrt(xi) chi / M_P)
# ==============================================================================
def palatini_observables(lam_phi=0.01, w_reh=0.0, T_reh_frac=1.0):
    """
    Exact slow-roll for Palatini quartic inflation.
    Let u = sqrt(xi) * chi / M_P, so V ~ tanh^4(u), d/d(chi/M_P) = sqrt(xi) d/du.
    """
    def solve_for_xi(xi):
        s_xi = np.sqrt(xi)

        def eps(u):
            # V'/V = 4 * s_xi / (sinh(u) cosh(u)) = 8 s_xi / sinh(2u)
            return 32.0 * xi / np.sinh(2.0 * u)**2

        def eta(u):
            # V''/V = 16 xi (3/sinh^2(u) - 2) / cosh^2(u)? Let's compute exactly:
            # f = tanh^4(u) => f'/f = 8 / sinh(2u)
            # f''/f = (f'/f)' + (f'/f)^2 = -16 cosh(2u)/sinh^2(2u) + 64/sinh^2(2u)
            #       = 16 (4 - cosh(2u)) / sinh^2(2u)
            return 16.0 * xi * (4.0 - np.cosh(2.0 * u)) / np.sinh(2.0 * u)**2

        def n_integrand(u):
            # dN = (V/V') dchi = (1/(8 xi)) sinh(2u) du
            return np.sinh(2.0 * u) / (8.0 * xi)

        # Analytic N(u) = (cosh(2u) - cosh(2u_end)) / (16 xi)
        # x_end: sinh(2 u_end) = sqrt(32 xi)
        sinh_2u_end = np.sqrt(32.0 * xi)
        cosh_2u_end = np.sqrt(1.0 + sinh_2u_end**2)

        N_target = 52.0
        for _ in range(12):
            cosh_2u_s = cosh_2u_end + 16.0 * xi * N_target
            u_star = 0.5 * np.arccosh(cosh_2u_s)
            e_s = eps(u_star)
            et_s = eta(u_star)
            ns = 1.0 - 6.0 * e_s + 2.0 * et_s
            r = 16.0 * e_s

            V_0 = lam_phi * M_P**4 / (4.0 * xi**2)
            V_star = V_0 * np.tanh(u_star)**4
            V_end = V_0 * ( (cosh_2u_end - 1.0) / (cosh_2u_end + 1.0) )**2

            rho_end = 1.5 * V_end
            T_inst = (30.0 * rho_end / (np.pi**2 * (G_STAR_REH + 1.0)))**0.25
            T_reh = T_inst * T_reh_frac
            N_new, T_reh_eff, _ = compute_N_star_reheating(V_star, V_end, T_reh=T_reh, w_reh=w_reh)
            if abs(N_new - N_target) < 1e-4:
                N_target = N_new
                break
            N_target = N_new

        A_s_pred = V_star / (24.0 * np.pi**2 * M_P**4 * e_s)
        return A_s_pred, {
            "N_star": N_target, "ns": ns, "r": r,
            "V_star": V_star, "V_0": V_0, "T_reh": T_reh_eff, "u_star": u_star
        }

    # Solve for xi giving exact COBE normalization A_s = 2.10e-9
    log_xi = brentq(lambda lx: np.log10(solve_for_xi(10.0**lx)[0]) - np.log10(A_S_OBS), 1.0, 12.0)
    xi = 10.0**log_xi
    _, info = solve_for_xi(xi)

    H_star = np.sqrt(info["V_star"] / (3.0 * M_P**2))
    V_star_q = info["V_star"]**0.25
    Lambda_UV = M_P / np.sqrt(xi)

    return {
        "model": "Palatini Singlet",
        "lam_phi": float(lam_phi),
        "xi_phi": float(xi),
        "w_reh": float(w_reh),
        "T_reh_frac": float(T_reh_frac),
        "T_reh_GeV": float(info["T_reh"]),
        "N_star": float(info["N_star"]),
        "ns": float(info["ns"]),
        "r": float(info["r"]),
        "V_star_1_4_GeV": float(V_star_q),
        "H_star_GeV": float(H_star),
        "Lambda_UV_GeV": float(Lambda_UV),
        "unitarity_V_pass": bool(Lambda_UV > V_star_q),
        "unitarity_H_pass": bool(Lambda_UV > H_star),
        "Lambda_over_V14": float(Lambda_UV / V_star_q),
        "ns_pass": bool(NS_LOW <= info["ns"] <= NS_HIGH),
        "r_pass": bool(info["r"] < R_MAX_BK18),
    }


def main():
    out = {"ipli": [], "metric_r2": [], "palatini": []}

    print("=== (a) Inverse-Power-Law Hilltop (IPLI): V_0 [1 - (M/phi)^q] ===")
    for q in [1, 2]:
        for M_over_MP in [1e-3, 1e-2, 0.1, 1.0]:
            for w_reh, t_frac in [(1.0 / 3.0, 1.0), (0.0, 1.0), (0.0, 1e-3)]:
                res = ipli_observables(q, M_over_MP, w_reh=w_reh, T_reh_frac=t_frac)
                out["ipli"].append(res)
                if t_frac == 1.0:
                    print(f"  q={q}, M/MP={M_over_MP:5.0e}, w={w_reh:.2f}: "
                          f"N*={res['N_star']:.2f}, ns={res['ns']:.5f} ({'PASS' if res['ns_pass'] else 'FAIL'}), "
                          f"r={res['r']:.2e}, V*1/4={res['V_star_1_4_GeV']:.2e}, "
                          f"dV_CW/V(0.30)={res['dV_CW_over_V_lamHp030']:.2e}")

    print("\n=== (b) Metric Singlet + R^2 UV-Completion ===")
    N_req_lo = metric_r2_required_N_for_ns(NS_LOW)
    N_req_hi = metric_r2_required_N_for_ns(NS_HIGH)
    print(f"  Required N_* for P-ACT-LB 1-sigma [{NS_LOW}, {NS_HIGH}]: [{N_req_lo:.2f}, {N_req_hi:.2f}]")
    out["metric_r2_required_N"] = {"ns_low": NS_LOW, "N_low": N_req_lo, "ns_high": NS_HIGH, "N_high": N_req_hi}
    for w_reh, t_frac in [(1.0 / 3.0, 1.0), (0.0, 1.0), (0.0, 1e-2), (0.0, 1e-6)]:
        res = metric_r2_observables(w_reh=w_reh, T_reh_frac=t_frac, lam_phi=0.01, xi_phi=1e3)
        out["metric_r2"].append(res)
        print(f"  w={w_reh:.2f}, T/T_inst={t_frac:.0e}: N*={res['N_star']:.2f}, "
              f"ns={res['ns']:.5f} ({'PASS' if res['ns_pass'] else 'FAIL'}), "
              f"r={res['r']:.4f}, V*1/4={res['V_star_1_4_GeV']:.2e}, "
              f"Lam_pure={res['Lambda_UV_pure_noR2_GeV']:.2e}, Lam_R2={res['Lambda_UV_R2_GeV']:.2e}, "
              f"M_s={res['M_scalaron_GeV']:.2e}")

    print("\n=== (c) Palatini Singlet ===")
    for lam_phi in [1e-6, 1e-4, 1e-2, 0.1]:
        for w_reh in [1.0 / 3.0, 0.0]:
            res = palatini_observables(lam_phi=lam_phi, w_reh=w_reh, T_reh_frac=1.0)
            out["palatini"].append(res)
            print(f"  lam={lam_phi:.0e}, w={w_reh:.2f}: xi={res['xi_phi']:.2e}, N*={res['N_star']:.2f}, "
                  f"ns={res['ns']:.5f} ({'PASS' if res['ns_pass'] else 'FAIL'}), "
                  f"r={res['r']:.2e}, V*1/4={res['V_star_1_4_GeV']:.2e}, "
                  f"Lam_UV={res['Lambda_UV_GeV']:.2e} (Lam/V14={res['Lambda_over_V14']:.2f})")

    with open("inflation_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved inflation_results.json")


if __name__ == "__main__":
    main()
