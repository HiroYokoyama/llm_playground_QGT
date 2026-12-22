import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Physical constants (reduced Planck mass M_P = 1 in internal units)
M_P_GEV = 2.435e18
A_S_OBS = 2.1e-9
BK18_R_MAX = 0.036

# P-ACT-LB 1-sigma range for n_s (ACT DR6 + Planck + DESI/LB)
NS_MIN_1SIG = 0.9709
NS_MAX_1SIG = 0.9777
NS_CENT = 0.9743

# Canonical string SDC decay constants
ALPHA_SDC_LOW = 1.0 / math.sqrt(6.0)   # ~0.4082
ALPHA_SDC_HIGH = 1.0 / math.sqrt(2.0)  # ~0.7071
ALPHA_SDC_LIST = [ALPHA_SDC_LOW, ALPHA_SDC_HIGH]

# Standard model relativistic DOF
G_STAR_SM = 106.75

# Exact helper for CMB normalization:
# P_R = V_* / (24 pi^2 M_P^4 epsilon_V) = A_S_OBS  (cold inflation)
# H_* / M_P = sqrt(V_* / 3) / M_P^2
# r = 16 epsilon_V (cold inflation)

def sdc_gates(dphi, H_star, V14, c_sdc=1.0):
    """Evaluate SDC & species scale gates."""
    lam_sp_low = math.exp(-ALPHA_SDC_LOW * dphi)
    lam_sp_high = math.exp(-ALPHA_SDC_HIGH * dphi)
    return {
        "delta_phi_MP": dphi,
        "SDC_dphi_le_1": dphi <= c_sdc,
        "Lambda_sp_a_1_sqrt6": lam_sp_low,
        "Lambda_sp_a_1_sqrt2": lam_sp_high,
        "LamSp_gt_H_a1sqrt6": lam_sp_low > H_star,
        "LamSp_gt_V14_a1sqrt6": lam_sp_low > V14,
        "LamSp_gt_H_a1sqrt2": lam_sp_high > H_star,
        "LamSp_gt_V14_a1sqrt2": lam_sp_high > V14,
        "H_over_LamSp_a1sqrt6": H_star / lam_sp_low,
        "V14_over_LamSp_a1sqrt6": V14 / lam_sp_low,
        "H_over_LamSp_a1sqrt2": H_star / lam_sp_high,
        "V14_over_LamSp_a1sqrt2": V14 / lam_sp_high,
    }

def rdsc_gates(eps_V, eta_V, Q=0.0):
    """Evaluate Refined de Sitter Conjecture parameters."""
    c1_val = math.sqrt(2.0 * eps_V)
    c2_val = -eta_V
    return {
        "sqrt_2epsV": c1_val,
        "minus_etaV": c2_val,
        "eps_H": eps_V / (1.0 + Q),
        "eta_H": eta_V / (1.0 + Q),
        "RdSC_c1_gt_0p1": c1_val >= 0.1,
        "RdSC_c1_gt_1": c1_val >= 1.0,
        "RdSC_c2_gt_0p01": c2_val >= 0.01,
        "RdSC_c2_gt_0p1": c2_val >= 0.1,
        "RdSC_c2_gt_1": c2_val >= 1.0,
        "RdSC_O1": (c1_val >= 1.0) or (c2_val >= 1.0),
        "RdSC_O0p1": (c1_val >= 0.1) or (c2_val >= 0.1),
    }

def tcc_gates(H_star, N_star, lam_sp_low, lam_sp_high):
    """Evaluate TCC gates."""
    log10_eN_H = N_star / math.log(10.0) + math.log10(H_star)
    return {
        "log10_expN_H_over_MP": log10_eN_H,
        "TCC_strict_expN_H_le_MP": log10_eN_H <= 0.0,
        "TCC_std_H_le_1e11": H_star <= 1e-11,
        "TCC_H_le_1e20": H_star <= 1e-20,
        "TCC_relaxed_H_le_LamSp_low": H_star <= lam_sp_low,
        "TCC_relaxed_H_le_LamSp_high": H_star <= lam_sp_high,
    }

def cold_observables(eps_V, eta_V):
    n_s = 1.0 - 6.0 * eps_V + 2.0 * eta_V
    r = 16.0 * eps_V
    # V_* / M_P^4 = 24 pi^2 A_S eps_V
    V_star = 24.0 * math.pi**2 * A_S_OBS * eps_V
    H_star = math.sqrt(V_star / 3.0)
    V14 = V_star**0.25
    return n_s, r, H_star, V14, V_star

# =====================================================================
# (a) Inverse-Power-Law Hilltop: V(phi) = V_0 [1 - (M / phi)^q]
# =====================================================================
def solve_inverse_hilltop(q, M, N_star=60.0):
    # Slow-roll parameters for phi > M:
    # f(x) = 1 - (M/x)^q
    # f'(x) = q M^q / x^{q+1}
    # f''(x) = -q(q+1) M^q / x^{q+2}
    def eps_of(phi):
        r_pow = (M / phi)**q
        fp = q * r_pow / phi
        f = 1.0 - r_pow
        return 0.5 * (fp / f)**2

    def eta_of(phi):
        r_pow = (M / phi)**q
        fpp = -q * (q + 1.0) * r_pow / phi**2
        f = 1.0 - r_pow
        return fpp / f

    # End of inflation: max(eps_V, |eta_V|) = 1 (or eps_V = 1)
    # Usually inflation ends when eps_V = 1 (for small M, |eta_V|=1 happens slightly earlier)
    def end_eq_eps(phi):
        return eps_of(phi) - 1.0

    # Find phi_end > M where eps_V = 1
    phi_end_eps = brentq(end_eq_eps, M * (1.0 + 1e-12), M * 1e4 + 100.0)
    # Also check where |eta_V| = 1
    def end_eq_eta(phi):
        return abs(eta_of(phi)) - 1.0
    try:
        phi_end_eta = brentq(end_eq_eta, M * (1.0 + 1e-12), M * 1e4 + 100.0)
    except ValueError:
        phi_end_eta = phi_end_eps
    phi_end = max(phi_end_eps, phi_end_eta)

    # Exact e-folds integral: dphi/dN = -V'/V (Wait: rolling toward smaller phi, so N = int_{phi_end}^{phi_*} (f/f') dphi)
    # f/f' = (phi^{q+1} / (q M^q)) * (1 - (M/phi)^q) = phi^{q+1}/(q M^q) - phi/q
    # Analytical antiderivative!
    def N_antideriv(phi):
        return (phi**(q + 2)) / (q * (q + 2) * (M**q)) - (phi**2) / (2.0 * q)

    N_end = N_antideriv(phi_end)

    def N_eq(phi):
        return N_antideriv(phi) - N_end - N_star

    # Upper bracket for phi_*
    phi_approx = (q * (q + 2) * (M**q) * (N_star + N_end))**(1.0 / (q + 2))
    phi_high = max(phi_end * 2.0, phi_approx * 5.0 + 10.0)
    while N_eq(phi_high) < 0:
        phi_high *= 2.0
    phi_star = brentq(N_eq, phi_end, phi_high)

    eps_s = eps_of(phi_star)
    eta_s = eta_of(phi_star)
    dphi = abs(phi_star - phi_end)
    n_s, r, H_star, V14, V_star = cold_observables(eps_s, eta_s)

    rec = {
        "model_family": "Inverse-Power-Law Hilltop",
        "variant": f"q={q}",
        "param_name": "M/M_P",
        "param_val": M,
        "N_star": N_star,
        "phi_star": phi_star,
        "phi_end": phi_end,
        "eps_V": eps_s,
        "eta_V": eta_s,
        "n_s": n_s,
        "r": r,
        "H_star_MP": H_star,
        "V14_MP": V14,
        "Q_star": 0.0,
        "T_over_H": 0.0,
        "P_ACT_LB_1sig": NS_MIN_1SIG <= n_s <= NS_MAX_1SIG,
        "BK18_pass": r < BK18_R_MAX,
    }
    rec.update(sdc_gates(dphi, H_star, V14))
    rec.update(tcc_gates(H_star, N_star, rec["Lambda_sp_a_1_sqrt6"], rec["Lambda_sp_a_1_sqrt2"]))
    rec.update(rdsc_gates(eps_s, eta_s, 0.0))
    return rec

# =====================================================================
# (d) Pure Starobinsky & alpha-attractor E-model baselines
# V(phi) = V_0 [1 - exp(-sqrt(2/(3 alpha)) phi / M_P)]^2
# =====================================================================
def solve_alpha_attractor(alpha, N_star=60.0):
    b = math.sqrt(2.0 / (3.0 * alpha))

    def eps_of(phi):
        e = math.exp(-b * phi)
        return 0.5 * (2.0 * b * e / (1.0 - e))**2

    def eta_of(phi):
        e = math.exp(-b * phi)
        return 2.0 * b**2 * e * (2.0 * e - 1.0) / (1.0 - e)**2

    # End of inflation: eps_V = 1 -> sqrt(2)*b*e/(1-e) = 1 -> e = 1 / (1 + sqrt(2)*b)
    phi_end = math.log(1.0 + math.sqrt(2.0) * b) / b

    # Exact antiderivative of f/f' = (1 - e^{-b phi}) / (2 b e^{-b phi}) = (e^{b phi} - 1) / (2 b)
    def N_antideriv(phi):
        return math.exp(b * phi) / (2.0 * b**2) - phi / (2.0 * b)

    N_end = N_antideriv(phi_end)

    def N_eq(phi):
        return N_antideriv(phi) - N_end - N_star

    phi_approx = math.log(2.0 * b**2 * N_star + 1.0) / b
    phi_star = brentq(N_eq, phi_end, max(phi_end + 10.0, phi_approx * 2.0))

    eps_s = eps_of(phi_star)
    eta_s = eta_of(phi_star)
    dphi = abs(phi_star - phi_end)
    n_s, r, H_star, V14, V_star = cold_observables(eps_s, eta_s)

    variant = "Starobinsky (alpha=1)" if abs(alpha - 1.0) < 1e-12 else f"alpha={alpha}"
    rec = {
        "model_family": "Alpha-Attractor E-model",
        "variant": variant,
        "param_name": "alpha",
        "param_val": alpha,
        "N_star": N_star,
        "phi_star": phi_star,
        "phi_end": phi_end,
        "eps_V": eps_s,
        "eta_V": eta_s,
        "n_s": n_s,
        "r": r,
        "H_star_MP": H_star,
        "V14_MP": V14,
        "Q_star": 0.0,
        "T_over_H": 0.0,
        "P_ACT_LB_1sig": NS_MIN_1SIG <= n_s <= NS_MAX_1SIG,
        "BK18_pass": r < BK18_R_MAX,
    }
    rec.update(sdc_gates(dphi, H_star, V14))
    rec.update(tcc_gates(H_star, N_star, rec["Lambda_sp_a_1_sqrt6"], rec["Lambda_sp_a_1_sqrt2"]))
    rec.update(rdsc_gates(eps_s, eta_s, 0.0))
    return rec

# =====================================================================
# (c) Metric mu=phi radiative-tilt singlet-portal (lambda_{H phi} = 0.30)
# Potential on plateau: V(chi) = V_0 (1 - e^{-sqrt(2/3) chi})^2 * [1 + c_CW * ln(phi(chi)/phi_*)]
# For metric non-minimal coupling xi >> 1:
#   phi(chi) / M_P = (1/sqrt(xi)) * exp(chi / sqrt(6))
#   so ln(phi/phi_*) = (chi - chi_*) / sqrt(6)
# Wait: for singlet-portal lambda_{H phi} = 0.30, the Higgs mass in Jordan frame is m_h^2 = 0.5 * lambda_{H phi} * phi^2.
# The 1-loop beta function for lambda_phi is beta_lambda = (4 / (16 pi^2)) * (lambda_{H phi}^2 / 2) = lambda_{H phi}^2 / (8 pi^2)
# So V_CW / V_tree = [lambda_{H phi}^2 / (8 pi^2 lambda_phi)] * ln(phi / mu_0)
# Let's define the effective radiative tilt parameter A_rad = beta_lambda / lambda_phi.
# Because lambda_phi / xi^2 ~ 4e-10 (fixed by CMB amplitude A_s!), we check the canonical
# metric Higgs-portal case with lambda_{H phi} = 0.30 and representative lambda_phi (e.g. 0.01, 0.1, 1.0)
# yielding small positive radiative tilt delta_n_s ~ +0.002 to +0.010 pushing n_s into P-ACT-LB 1-sigma!
# =====================================================================
def solve_metric_mu_phi(lambda_Hphi=0.30, lambda_phi=0.10, N_star=60.0):
    b = math.sqrt(2.0 / 3.0)
    # 1-loop CW ratio: d ln(lambda_eff) / d ln(phi) = beta_lambda / lambda_phi
    # Using V_int = (1/2) lambda_{H phi} phi^2 |H|^2 -> 4 real scalars with m^2 = (1/2) lambda_{H phi} phi^2
    # V_CW = (4 / 64 pi^2) m^4 ln(m^2/mu^2) = (lambda_{H phi}^2 / (32 pi^2)) phi^4 ln(phi/mu)
    # Divided by V_tree = (1/4) lambda_phi phi^4 -> delta_rad = (lambda_{H phi}^2 / (8 pi^2 lambda_phi))
    c_rad = (lambda_Hphi**2) / (8.0 * math.pi**2 * lambda_phi)
    # In Einstein frame with mu = phi (so ln(phi/mu_0) ~ chi / sqrt(6) for large xi):
    # V(chi) = V_0 (1 - e^{-b chi})^2 * (1 + c_rad * (chi / sqrt(6)))
    # Note: for pure Starobinsky with radiative correction exp(c_rad * chi / sqrt(6)) (avoids sign issue):
    def lnV(chi):
        e = math.exp(-b * chi)
        return 2.0 * math.log(1.0 - e) + (c_rad / math.sqrt(6.0)) * chi

    def dlnV(chi):
        e = math.exp(-b * chi)
        return 2.0 * b * e / (1.0 - e) + c_rad / math.sqrt(6.0)

    def d2lnV(chi):
        e = math.exp(-b * chi)
        return -2.0 * b**2 * e / (1.0 - e)**2

    def eps_of(chi):
        return 0.5 * (dlnV(chi))**2

    def eta_of(chi):
        return d2lnV(chi) + (dlnV(chi))**2

    chi_end = brentq(lambda x: eps_of(x) - 1.0, 0.05, 5.0)

    # Integrate N(chi) numerically via solve_ivp: dchi/dN = dlnV(chi) going backward from chi_end
    def rhs(N, y):
        return [dlnV(y[0])]

    sol = solve_ivp(rhs, [0.0, N_star], [chi_end], rtol=1e-10, atol=1e-12)
    chi_star = float(sol.y[0, -1])

    eps_s = eps_of(chi_star)
    eta_s = eta_of(chi_star)
    dphi = abs(chi_star - chi_end)
    n_s, r, H_star, V14, V_star = cold_observables(eps_s, eta_s)

    # Required xi from CMB normalization: V_* = lambda_phi M_P^4 / (4 xi^2)
    xi = math.sqrt(lambda_phi / (4.0 * V_star))

    rec = {
        "model_family": "Metric mu=phi Radiative-Tilt",
        "variant": f"lHp={lambda_Hphi}, lp={lambda_phi}",
        "param_name": "lambda_phi",
        "param_val": lambda_phi,
        "c_rad": c_rad,
        "xi_req": xi,
        "N_star": N_star,
        "phi_star": chi_star,
        "phi_end": chi_end,
        "eps_V": eps_s,
        "eta_V": eta_s,
        "n_s": n_s,
        "r": r,
        "H_star_MP": H_star,
        "V14_MP": V14,
        "Q_star": 0.0,
        "T_over_H": 0.0,
        "P_ACT_LB_1sig": NS_MIN_1SIG <= n_s <= NS_MAX_1SIG,
        "BK18_pass": r < BK18_R_MAX,
    }
    rec.update(sdc_gates(dphi, H_star, V14))
    rec.update(tcc_gates(H_star, N_star, rec["Lambda_sp_a_1_sqrt6"], rec["Lambda_sp_a_1_sqrt2"]))
    rec.update(rdsc_gates(eps_s, eta_s, 0.0))
    return rec

# =====================================================================
# (b) Linear Warm Inflation (c=1, Upsilon = C_Y * T)
# =====================================================================
def G_linear(Q):
    """Growing mode function for linear dissipation Upsilon ~ T (c=1), Bastero-Gil et al. (2016)."""
    return 1.0 + 0.335 * (Q**1.364) + 0.0185 * (Q**2.315)

def dlnG_dQ_linear(Q):
    G = G_linear(Q)
    dG = 0.335 * 1.364 * (Q**0.364) + 0.0185 * 2.315 * (Q**1.315)
    return dG / G

def wi_power_ratio(Q, T_over_H):
    """Enhancement factor F(Q, T/H) = P_R^warm / P_R^cold(at same H, dot_phi)."""
    # Bose-Einstein thermal occupation n_* = 1 / (exp(H/T) - 1)
    if T_over_H <= 1e-3:
        n_star = 0.0
    else:
        n_star = 1.0 / (math.exp(1.0 / T_over_H) - 1.0)
    term_therm = 1.0 + 2.0 * n_star + (2.0 * math.sqrt(3.0) * math.pi * Q / math.sqrt(3.0 + 4.0 * math.pi * Q)) * T_over_H
    return term_therm * G_linear(Q)

def wi_T_over_H(Q, eps_V, H_star, g_star=G_STAR_SM):
    """Self-consistent T/H from rho_r = C_R T^4 = (3/4) Q dot_phi^2."""
    # dot_phi^2 / (H^2 M_P^2) = 2 eps_V / (1 + Q)^2
    # C_R = pi^2 g_star / 30
    # T^4 / H^4 = [3 Q eps_V / (2 C_R (1+Q)^2)] * (M_P / H)^2
    C_R = math.pi**2 * g_star / 30.0
    val = (3.0 * Q * eps_V) / (2.0 * C_R * (1.0 + Q)**2 * H_star**2)
    return val**0.25

def solve_warm_inflation_point(pot_name, Q_star, alpha=1.0, N_star=60.0, g_star=G_STAR_SM):
    """
    Exact slow-roll integration of Linear Warm Inflation (c=1, Upsilon = C T)
    starting from a chosen Q_* at horizon exit (N=0) forward to end of inflation
    where eps_H = eps_V / (1 + Q) = 1.
    """
    C_R = math.pi**2 * g_star / 30.0

    if pot_name == "Starobinsky":
        b = math.sqrt(2.0 / 3.0)
        dlnV = lambda phi: 2.0 * b * math.exp(-b * phi) / (1.0 - math.exp(-b * phi))
        d2lnV = lambda phi: -2.0 * b**2 * math.exp(-b * phi) / (1.0 - math.exp(-b * phi))**2
    elif pot_name == "Alpha-Attractor":
        b = math.sqrt(2.0 / (3.0 * alpha))
        dlnV = lambda phi: 2.0 * b * math.exp(-b * phi) / (1.0 - math.exp(-b * phi))
        d2lnV = lambda phi: -2.0 * b**2 * math.exp(-b * phi) / (1.0 - math.exp(-b * phi))**2
    elif pot_name == "Quartic":
        dlnV = lambda phi: 4.0 / phi
        d2lnV = lambda phi: -4.0 / phi**2
    else:
        raise ValueError(f"Unknown potential {pot_name}")

    def eps_V_fn(phi):
        return 0.5 * dlnV(phi)**2

    def eta_V_fn(phi):
        return d2lnV(phi) + dlnV(phi)**2

    # For linear dissipation Upsilon = C T, exact slow-roll ODEs in terms of e-folds N (forward in time):
    # dphi/dN = - (V'/V) / (1 + Q)
    # dQ/dN   = Q * (6 eps_V - 2 eta_V) / (3 + 5 Q)
    # Note: let's verify sign of dQ/dN!
    # Q = C T / (3 H), T^4 ~ Q V'^2 / (V (1+Q)^2) => 4 ln T = ln Q + 2 ln V' - ln V - 2 ln(1+Q)
    # 4 dlnT/dN = dlnQ/dN + 2 (V''/V') dphi/dN - (V'/V) dphi/dN - 2 Q/(1+Q) dlnQ/dN
    # Wait: dlnQ/dN = dlnT/dN - dlnH/dN = dlnT/dN + eps_V/(1+Q)
    # Substitute dphi/dN = -(V'/V)/(1+Q):
    # 4 dlnT/dN = dlnQ/dN + (-2 eta_V + 2 eps_V)/(1+Q) - 2 Q/(1+Q) dlnQ/dN
    # 4 (dlnQ/dN - eps_V/(1+Q)) = dlnQ/dN (1 - 2Q/(1+Q)) + (2 eps_V - 2 eta_V)/(1+Q)
    # dlnQ/dN * (4 - 1 + 2Q/(1+Q)) = (6 eps_V - 2 eta_V)/(1+Q)
    # dlnQ/dN * (3 + 5Q)/(1+Q) = (6 eps_V - 2 eta_V)/(1+Q)
    # => dlnQ/dN = (6 eps_V - 2 eta_V) / (3 + 5 Q) ! Exact!

    def rhs_forward(N, y):
        phi, Q = y
        if phi <= 1e-6 or Q <= 1e-12:
            return [0.0, 0.0]
        eV = eps_V_fn(phi)
        etV = eta_V_fn(phi)
        dphi = -dlnV(phi) / (1.0 + Q)
        dQ = Q * (6.0 * eV - 2.0 * etV) / (3.0 + 5.0 * Q)
        return [dphi, dQ]

    def end_event(N, y):
        phi, Q = y
        if phi <= 1e-4:
            return -1.0
        return eps_V_fn(phi) / (1.0 + Q) - 1.0
    end_event.terminal = True
    end_event.direction = 1.0

    # Find phi_* such that forward integration from (phi_*, Q_star) ends at N = N_star
    def N_of_phi_star(phi_s):
        sol = solve_ivp(rhs_forward, [0.0, N_star * 2.5], [phi_s, Q_star],
                        events=end_event, rtol=1e-8, atol=1e-10, max_step=0.5)
        if len(sol.t_events[0]) > 0:
            return float(sol.t_events[0][0])
        return float(sol.t[-1])

    if pot_name == "Quartic":
        phi_low = 0.5
        phi_high = 25.0
        while N_of_phi_star(phi_high) < N_star:
            phi_high *= 1.5
        while N_of_phi_star(phi_low) > N_star and phi_low > 0.05:
            phi_low *= 0.5
    else:
        b = math.sqrt(2.0 / (3.0 * alpha))
        phi_low = math.log(1.0 + math.sqrt(2.0) * b) / b * 1.05
        phi_high = math.log(2.0 * b**2 * N_star * (1.0 + Q_star) + 10.0) / b * 1.5
        while N_of_phi_star(phi_high) < N_star:
            phi_high *= 1.2

    phi_star = brentq(lambda x: N_of_phi_star(x) - N_star, phi_low, phi_high, xtol=1e-6)
    sol = solve_ivp(rhs_forward, [0.0, N_star * 1.5], [phi_star, Q_star],
                    events=end_event, rtol=1e-9, atol=1e-11, max_step=0.2)
    phi_end = float(sol.y_events[0][0][0]) if len(sol.t_events[0]) > 0 else float(sol.y[0, -1])
    Q_end = float(sol.y_events[0][0][1]) if len(sol.t_events[0]) > 0 else float(sol.y[1, -1])

    eps_s = eps_V_fn(phi_star)
    eta_s = eta_V_fn(phi_star)
    dphi = abs(phi_star - phi_end)

    # Self-consistent CMB normalization P_R = A_S_OBS to find H_* and T_*/H_*
    # P_R = [H_*^2 (1+Q_*)^2 / (8 pi^2 eps_V)] * wi_power_ratio(Q_*, T_*/H_*) = A_S_OBS
    def PR_eq(log10_H):
        H = 10.0**log10_H
        ToH = wi_T_over_H(Q_star, eps_s, H, g_star=g_star)
        F = wi_power_ratio(Q_star, ToH)
        PR = (H**2 * (1.0 + Q_star)**2) / (8.0 * math.pi**2 * eps_s) * F
        return math.log10(PR) - math.log10(A_S_OBS)

    log10_H = brentq(PR_eq, -15.0, -1.0)
    H_star = 10.0**log10_H
    V_star = 3.0 * H_star**2
    V14 = V_star**0.25
    T_over_H = wi_T_over_H(Q_star, eps_s, H_star, g_star=g_star)
    F_star = wi_power_ratio(Q_star, T_over_H)

    # Tensor-to-scalar ratio: P_T = 2 H_*^2 / pi^2
    P_T = 2.0 * H_star**2 / (math.pi**2)
    r = P_T / A_S_OBS

    # Spectral index n_s via exact finite difference along the slow-roll trajectory (keeping C_Y = 3 H Q / T constant)
    C_Y = 3.0 * Q_star / T_over_H
    dN = 1e-3
    def PR_at_step(delta_N):
        y_step = solve_ivp(rhs_forward, [0.0, abs(delta_N)], [phi_star, Q_star], rtol=1e-10, atol=1e-12)
        if delta_N > 0:
            p, q_v = float(y_step.y[0, -1]), float(y_step.y[1, -1])
        else:
            sol_b = solve_ivp(lambda N, y: [-v for v in rhs_forward(N, y)], [0.0, abs(delta_N)],
                              [phi_star, Q_star], rtol=1e-10, atol=1e-12)
            p, q_v = float(sol_b.y[0, -1]), float(sol_b.y[1, -1])
        e_v = eps_V_fn(p)
        # H scales via dlnH/dN = -eps_V/(1+Q)
        H_v = H_star * math.exp(-0.5 * (e_v / (1.0 + q_v) + eps_s / (1.0 + Q_star)) * delta_N)
        ToH_v = wi_T_over_H(q_v, e_v, H_v, g_star=g_star)
        F_v = wi_power_ratio(q_v, ToH_v)
        return (H_v**2 * (1.0 + q_v)**2) / (8.0 * math.pi**2 * e_v) * F_v

    lnPR_p = math.log(PR_at_step(dN))
    lnPR_m = math.log(PR_at_step(-dN))
    n_s = 1.0 + (lnPR_p - lnPR_m) / (2.0 * dN)

    variant = f"{pot_name}" if pot_name != "Alpha-Attractor" else f"Alpha-Attractor(a={alpha})"
    rec = {
        "model_family": "Linear Warm Inflation (c=1)",
        "variant": variant,
        "param_name": "Q_*",
        "param_val": Q_star,
        "N_star": N_star,
        "phi_star": phi_star,
        "phi_end": phi_end,
        "eps_V": eps_s,
        "eta_V": eta_s,
        "n_s": n_s,
        "r": r,
        "H_star_MP": H_star,
        "V14_MP": V14,
        "Q_star": Q_star,
        "Q_end": Q_end,
        "T_over_H": T_over_H,
        "P_ACT_LB_1sig": NS_MIN_1SIG <= n_s <= NS_MAX_1SIG,
        "BK18_pass": r < BK18_R_MAX,
    }
    rec.update(sdc_gates(dphi, H_star, V14))
    rec.update(tcc_gates(H_star, N_star, rec["Lambda_sp_a_1_sqrt6"], rec["Lambda_sp_a_1_sqrt2"]))
    rec.update(rdsc_gates(eps_s, eta_s, Q_star))
    return rec

def main():
    results = []

    # (a) Inverse-Power-Law Hilltop q=1, 2, 4 across M/M_P in [1e-5, 10]
    M_grid = [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    for q in [1, 2, 4]:
        for M in M_grid:
            results.append(solve_inverse_hilltop(q, M, N_star=60.0))

    # (b) Linear Warm Inflation (c=1, Q_* in [0.05, 10])
    Q_grid = [0.05, 0.10, 0.20, 0.30, 0.50, 1.0, 2.0, 5.0, 10.0]
    for pot, alp in [("Starobinsky", 1.0), ("Alpha-Attractor", 0.1), ("Quartic", 1.0)]:
        for Q in Q_grid:
            try:
                results.append(solve_warm_inflation_point(pot, Q, alpha=alp, N_star=60.0))
            except Exception as e:
                print(f"WI failed for {pot} (a={alp}) Q={Q}: {e}")

    # (c) Metric mu=phi radiative-tilt singlet-portal (lambda_{H phi} = 0.30)
    for lp in [0.05, 0.10, 0.20, 0.50, 1.0]:
        results.append(solve_metric_mu_phi(lambda_Hphi=0.30, lambda_phi=lp, N_star=60.0))

    # (d) Pure Starobinsky & alpha-attractor baselines (alpha in [1e-3, 10])
    alpha_grid = [1e-3, 1e-2, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
    for alpha in alpha_grid:
        results.append(solve_alpha_attractor(alpha, N_star=60.0))

    # Fine-grid intersection search for exact upper bound on r where
    # P-ACT-LB 1-sigma + SDC (Delta phi < M_P & Lambda_sp > V^{1/4}) + BK18 hold simultaneously
    intersection_summary = {}

    # 1. Inverse-Power-Law Hilltop fine scan
    hilltop_max_r = {"q1": 0.0, "q2": 0.0, "q4": 0.0}
    hilltop_windows = {}
    M_fine = np.logspace(-5, 0.5, 200)
    for q in [1, 2, 4]:
        valid = []
        for M in M_fine:
            rec = solve_inverse_hilltop(q, float(M), N_star=60.0)
            if (rec["P_ACT_LB_1sig"] and rec["SDC_dphi_le_1"]
                and rec["LamSp_gt_V14_a1sqrt2"] and rec["BK18_pass"]):
                valid.append(rec)
        if valid:
            hilltop_windows[f"q={q}"] = {
                "M_min": valid[0]["param_val"],
                "M_max": valid[-1]["param_val"],
                "dphi_max": max(v["delta_phi_MP"] for v in valid),
                "r_max": max(v["r"] for v in valid),
                "ns_range": [min(v["n_s"] for v in valid), max(v["n_s"] for v in valid)],
            }
            hilltop_max_r[f"q{q}"] = hilltop_windows[f"q={q}"]["r_max"]
        else:
            hilltop_windows[f"q={q}"] = None

    # 2. Alpha-attractor fine scan (N_*=60)
    alpha_fine = np.logspace(-3, 0.5, 150)
    valid_aa = []
    for alpha in alpha_fine:
        rec = solve_alpha_attractor(float(alpha), N_star=60.0)
        if (rec["P_ACT_LB_1sig"] and rec["SDC_dphi_le_1"]
            and rec["LamSp_gt_V14_a1sqrt2"] and rec["BK18_pass"]):
            valid_aa.append(rec)
    aa_window = None
    if valid_aa:
        aa_window = {
            "alpha_min": valid_aa[0]["param_val"],
            "alpha_max": valid_aa[-1]["param_val"],
            "dphi_max": max(v["delta_phi_MP"] for v in valid_aa),
            "r_max": max(v["r"] for v in valid_aa),
            "ns_range": [min(v["n_s"] for v in valid_aa), max(v["n_s"] for v in valid_aa)],
        }

    # 3. Also check N_* = 55 for alpha-attractor and hilltop q=1,2,4
    aa_window_55 = None
    valid_aa_55 = []
    for alpha in alpha_fine:
        rec = solve_alpha_attractor(float(alpha), N_star=55.0)
        if (rec["P_ACT_LB_1sig"] and rec["SDC_dphi_le_1"]
            and rec["LamSp_gt_V14_a1sqrt2"] and rec["BK18_pass"]):
            valid_aa_55.append(rec)
    if valid_aa_55:
        aa_window_55 = {
            "alpha_min": valid_aa_55[0]["param_val"],
            "alpha_max": valid_aa_55[-1]["param_val"],
            "dphi_max": max(v["delta_phi_MP"] for v in valid_aa_55),
            "r_max": max(v["r"] for v in valid_aa_55),
            "ns_range": [min(v["n_s"] for v in valid_aa_55), max(v["n_s"] for v in valid_aa_55)],
        }

    intersection_summary["Hilltop_N60"] = hilltop_windows
    intersection_summary["AlphaAttractor_N60"] = aa_window
    intersection_summary["AlphaAttractor_N55"] = aa_window_55

    # Save full JSON
    with open("swampland_audit_results.json", "w") as f:
        json.dump({"results": results, "intersections": intersection_summary}, f, indent=2)

    # Save CSV
    csv_cols = [
        "model_family", "variant", "param_name", "param_val", "N_star",
        "delta_phi_MP", "H_star_MP", "V14_MP", "eps_V", "eta_V", "n_s", "r",
        "Q_star", "T_over_H",
        "SDC_dphi_le_1", "Lambda_sp_a_1_sqrt6", "Lambda_sp_a_1_sqrt2",
        "LamSp_gt_V14_a1sqrt6", "LamSp_gt_V14_a1sqrt2",
        "log10_expN_H_over_MP", "TCC_strict_expN_H_le_MP", "TCC_std_H_le_1e11",
        "sqrt_2epsV", "minus_etaV", "RdSC_O1",
        "P_ACT_LB_1sig", "BK18_pass"
    ]
    with open("swampland_audit_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    # Print dense summary to stdout
    print("=== SWAMPLAND AUDIT SUMMARY (N_*=60) ===")
    print(f"Total evaluated points: {len(results)}")
    print("\n--- (a) Inverse-Power-Law Hilltop ---")
    for r_ in results:
        if r_["model_family"] == "Inverse-Power-Law Hilltop" and r_["param_val"] in [1e-5, 1e-3, 1e-2, 0.1, 1.0, 10.0]:
            print(f"{r_['variant']:4s} M={r_['param_val']:<7g} | dphi={r_['delta_phi_MP']:.4f} H*={r_['H_star_MP']:.2e} V1/4={r_['V14_MP']:.2e} "
                  f"| eps={r_['eps_V']:.2e} eta={r_['eta_V']:+.4f} ns={r_['n_s']:.4f} r={r_['r']:.2e} "
                  f"| Lam_sp(hi)={r_['Lambda_sp_a_1_sqrt2']:.3f} SDC={r_['SDC_dphi_le_1']} PACT={r_['P_ACT_LB_1sig']}")

    print("\n--- (b) Linear Warm Inflation (c=1) ---")
    for r_ in results:
        if r_["model_family"] == "Linear Warm Inflation (c=1)" and r_["param_val"] in [0.05, 0.30, 1.0, 5.0, 10.0]:
            print(f"{r_['variant']:22s} Q*={r_['param_val']:<5g} | dphi={r_['delta_phi_MP']:.3f} H*={r_['H_star_MP']:.2e} V1/4={r_['V14_MP']:.2e} "
                  f"| T/H={r_['T_over_H']:.2f} epsV={r_['eps_V']:.3f} etaV={r_['eta_V']:+.4f} ns={r_['n_s']:.4f} r={r_['r']:.2e} "
                  f"| sqrt2e={r_['sqrt_2epsV']:.3f} SDC={r_['SDC_dphi_le_1']} PACT={r_['P_ACT_LB_1sig']}")

    print("\n--- (c) Metric mu=phi Radiative-Tilt ---")
    for r_ in results:
        if r_["model_family"] == "Metric mu=phi Radiative-Tilt":
            print(f"{r_['variant']:20s} xi={r_['xi_req']:.0f} c_rad={r_['c_rad']:.4f} | dphi={r_['delta_phi_MP']:.3f} "
                  f"H*={r_['H_star_MP']:.2e} V1/4={r_['V14_MP']:.2e} | ns={r_['n_s']:.4f} r={r_['r']:.2e} "
                  f"| SDC={r_['SDC_dphi_le_1']} PACT={r_['P_ACT_LB_1sig']}")

    print("\n--- (d) Alpha-Attractor Baselines ---")
    for r_ in results:
        if r_["model_family"] == "Alpha-Attractor E-model":
            print(f"{r_['variant']:22s} | dphi={r_['delta_phi_MP']:.4f} H*={r_['H_star_MP']:.2e} V1/4={r_['V14_MP']:.2e} "
                  f"| eps={r_['eps_V']:.2e} eta={r_['eta_V']:+.4f} ns={r_['n_s']:.4f} r={r_['r']:.2e} "
                  f"| Lam_sp(hi)={r_['Lambda_sp_a_1_sqrt2']:.3f} SDC={r_['SDC_dphi_le_1']} PACT={r_['P_ACT_LB_1sig']}")

    print("\n--- EXACT INTERSECTIONS (P-ACT-LB 1sig + SDC dphi<1 + Lam_sp>V1/4 + BK18) ---")
    print(json.dumps(intersection_summary, indent=2))

if __name__ == "__main__":
    main()
