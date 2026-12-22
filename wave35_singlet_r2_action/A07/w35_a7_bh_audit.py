#!/usr/bin/env python3
"""
Wave 35 Track A7: Black Hole Field Equations Derived Directly from S_W35
- No-Hair Theorem (Jordan & Einstein Frame)
- Linearized Perturbation Stability & Spontaneous Scalarization Threshold
- Exact M_crit Calculation
- Exterior QNM Shifts & Yukawa Suppression
- Singularity & Planck-Curvature Audit

Action:
S_W35 = int sqrt(-g) [ (M_P^2/2)(1 + xi phi^2/M_P^2) R + (alpha/2) R^2
                       - (1/2)(partial phi)^2 - (1/2) m_phi^2 phi^2 - (lambda_phi/4) phi^4 ]
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import minimize_scalar, brentq

# ==============================================================================
# 1. PHYSICAL CONSTANTS (CODATA / PDG exact values)
# ==============================================================================
c_SI = 2.99792458e8          # m/s
hbar_SI = 1.054571817e-34    # J*s
G_SI = 6.67430e-11           # m^3 kg^-1 s^-2
eV_to_J = 1.602176634e-19    # J/eV
GeV_to_J = eV_to_J * 1e9
GeV_to_kg = GeV_to_J / c_SI**2
kg_to_g = 1e3
M_sun_kg = 1.98847e30        # kg
M_sun_g = M_sun_kg * 1e3

# Reduced Planck mass M_P = 1 / sqrt(8 pi G)
M_P_kg = math.sqrt(hbar_SI * c_SI / (8.0 * math.pi * G_SI))
M_P_GeV = M_P_kg / GeV_to_kg
l_P_m = math.sqrt(hbar_SI * G_SI / c_SI**3)  # Planck length (using unreduced G)
t_P_s = l_P_m / c_SI
M_P_full_kg = math.sqrt(hbar_SI * c_SI / G_SI)

# Model parameters (W35 defaults)
M_s_target_GeV = 7.0e13
# M_s = M_P / sqrt(6 alpha) => alpha = M_P^2 / (6 M_s^2)
alpha_W35 = M_P_GeV**2 / (6.0 * M_s_target_GeV**2)
M_s_GeV = M_P_GeV / math.sqrt(6.0 * alpha_W35)
M_phi_GeV = 1.0e3            # 1 TeV singlet lower bound
lambda_phi = 0.1
xi_values = [0.0, 1.0, 100.0, 1.0e4, -1.0, -100.0]

# Compton wavelengths (reduced: lambda_bar = hbar / (M c))
lambda_s_m = hbar_SI / (M_s_GeV * GeV_to_kg * c_SI)
lambda_phi_m = hbar_SI / (M_phi_GeV * GeV_to_kg * c_SI)

# ==============================================================================
# 2. EINSTEIN-FRAME POTENTIAL & FIELD EQUATIONS (STATIC SPHERICALLY SYMMETRIC)
# ==============================================================================
# In reduced Planck units M_P = 1:
BETA = math.sqrt(2.0 / 3.0)

def V_E(s, phi, alpha=alpha_W35, m_phi_hat=M_phi_GeV/M_P_GeV, xi=100.0, lam=lambda_phi):
    eb = np.exp(BETA * s)
    term_R = (1.0 / (8.0 * alpha)) * (eb - 1.0 - xi * phi**2)**2
    term_phi = 0.5 * m_phi_hat**2 * phi**2 + 0.25 * lam * phi**4
    return (term_R + term_phi) / (eb**2)

def dVE_ds(s, phi, alpha=alpha_W35, m_phi_hat=M_phi_GeV/M_P_GeV, xi=100.0, lam=lambda_phi):
    eb = np.exp(BETA * s)
    bracket = eb - 1.0 - xi * phi**2
    term_phi = 0.5 * m_phi_hat**2 * phi**2 + 0.25 * lam * phi**4
    # d/ds [ e^{-2 b s} ( (1/8a) bracket^2 + term_phi ) ]
    # = -2 b V_E + e^{-2 b s} * (1/4a) * bracket * b * eb
    return BETA * (-2.0 * V_E(s, phi, alpha, m_phi_hat, xi, lam) + (eb * bracket) / (4.0 * alpha * eb**2))

def dVE_dphi(s, phi, alpha=alpha_W35, m_phi_hat=M_phi_GeV/M_P_GeV, xi=100.0, lam=lambda_phi):
    eb = np.exp(BETA * s)
    bracket = eb - 1.0 - xi * phi**2
    dterm_R = -(xi * phi / (2.0 * alpha)) * bracket
    dterm_phi = m_phi_hat**2 * phi + lam * phi**3
    return (dterm_R + dterm_phi) / (eb**2)

def field_eq_residuals(r, A, dA, d2A, B, dB, s, ds, d2s, phi, dphi, d2phi,
                       alpha=alpha_W35, m_phi_hat=M_phi_GeV/M_P_GeV, xi=100.0, lam=lambda_phi):
    """
    Compute exact residuals of all 4 independent static, spherically symmetric
    Einstein-frame field equations in units M_P = 1:
      ds^2 = -A(r) dt^2 + B(r) dr^2 + r^2 dOmega^2
    Returns dict of residuals (tt, rr, theta_theta, s_eq, phi_eq).
    """
    embs = np.exp(-BETA * s)
    v = V_E(s, phi, alpha, m_phi_hat, xi, lam)
    vs = dVE_ds(s, phi, alpha, m_phi_hat, xi, lam)
    vp = dVE_dphi(s, phi, alpha, m_phi_hat, xi, lam)

    kin = 0.5 * (ds**2 + embs * dphi**2) / B
    rho = kin + v
    pr = kin - v
    pt = -kin - v  # T^theta_theta = -(1/2B)(s'^2 + e^{-beta s} phi'^2) - V_E

    # Einstein tensor components G^mu_nu for ds^2 = -A dt^2 + B dr^2 + r^2 dOmega^2
    G_tt = (1.0 / r**2) * (1.0 - 1.0 / B) + dB / (r * B**2)          # -G^t_t
    G_rr = (dA / (A * B * r)) - (1.0 / r**2) * (1.0 - 1.0 / B)       #  G^r_r
    # G^theta_theta:
    G_th = (1.0 / (2.0 * B)) * (
        d2A / A - 0.5 * (dA / A)**2 - 0.5 * (dA / A) * (dB / B) + (dA / A - dB / B) / r
    )

    res_tt = G_tt - rho
    res_rr = G_rr - pr
    res_th = G_th - pt

    # Scalar equations: (1 / (r^2 sqrt(AB))) d/dr [ r^2 sqrt(A/B) chi' ]
    coeff = (dA / (2.0 * A) - dB / (2.0 * B) + 2.0 / r)
    res_s = (d2s + coeff * ds) / B + (0.5 * BETA / B) * embs * dphi**2 - vs
    res_phi = embs * (d2phi + (coeff - BETA * ds) * dphi) / B - vp

    return {
        "res_tt": res_tt,
        "res_rr": res_rr,
        "res_theta": res_th,
        "res_s": res_s,
        "res_phi": res_phi,
        "R_E": -( -G_tt + G_rr + 2.0 * G_th ),
    }

# ==============================================================================
# 3. RUN AUDIT 2(a): EXACT SCHWARZSCHILD VERIFICATION & NO-HAIR THEOREM
# ==============================================================================
def audit_schwarzschild_exact():
    r_s = 1.0  # normalized horizon radius
    r_grid = np.geomspace(1.01 * r_s, 1e4 * r_s, 200)
    # Interior test points too (avoiding r=r_s coordinate singularity and r=0)
    r_int = np.geomspace(1e-3 * r_s, 0.99 * r_s, 100)
    r_all = np.concatenate([r_int, r_grid])

    A = 1.0 - r_s / r_all
    dA = r_s / r_all**2
    d2A = -2.0 * r_s / r_all**3
    B = 1.0 / A
    dB = -dA / A**2
    zeros = np.zeros_like(r_all)

    max_residuals = {}
    for xi in xi_values:
        res = field_eq_residuals(r_all, A, dA, d2A, B, dB,
                                 zeros, zeros, zeros, zeros, zeros, zeros, xi=xi)
        max_residuals[f"xi={xi}"] = {k: float(np.max(np.abs(v))) for k, v in res.items()}

    # Verify global minimum & Hessian of V_E at (0,0)
    eps = 1e-6
    H_ss = (V_E(eps, 0) - 2*V_E(0, 0) + V_E(-eps, 0)) / eps**2
    H_pp = (V_E(0, eps) - 2*V_E(0, 0) + V_E(0, -eps)) / eps**2
    H_sp = (V_E(eps, eps) - V_E(eps, -eps) - V_E(-eps, eps) + V_E(-eps, -eps)) / (4*eps**2)

    # Check V_E >= 0 on a dense 2D grid of (s, phi)
    s_vals = np.linspace(-5.0, 5.0, 201)
    p_vals = np.linspace(-1.0, 1.0, 201)
    S, P = np.meshgrid(s_vals, p_vals)
    ve_checks = {}
    for xi in xi_values:
        V_grid = V_E(S, P, xi=xi)
        min_v = float(np.min(V_grid))
        # Check non-zero points strictly positive
        mask_nz = (np.abs(S) > 1e-12) | (np.abs(P) > 1e-12)
        min_nz = float(np.min(V_grid[mask_nz]))
        ve_checks[f"xi={xi}"] = {"min_global": min_v, "min_nonzero_grid": min_nz}

    # Verify pure scalaron Bekenstein condition: s * dVE/ds >= 0 for all s in [-10, 10]
    s_test = np.linspace(-10.0, 10.0, 2001)
    s_dvs = s_test * dVE_ds(s_test, 0.0, xi=0.0)
    min_s_dvs = float(np.min(s_dvs))

    # Check valley behavior for large xi = 1e4 (Higgs-like non-minimal coupling)
    phi_val = np.geomspace(1e-8, 10.0, 500)
    s_val = np.log(1.0 + 1.0e4 * phi_val**2) / BETA
    # Along valley, dVE/ds ~ 0; check phi * dVE/dphi along valley
    p_dvp_valley = phi_val * dVE_dphi(s_val, phi_val, xi=1.0e4)
    min_p_dvp_valley = float(np.min(p_dvp_valley))

    # Check off-valley sign of phi * dVE/dphi when s > 0 and xi = 1e4 (possible non-linear nuance)
    test_s = 0.5
    test_p = 1e-3
    off_valley_sign = float(test_p * dVE_dphi(test_s, test_p, xi=1.0e4))

    return {
        "max_residuals_schwarzschild": max_residuals,
        "V_E_zero_at_origin": float(V_E(0.0, 0.0)),
        "Hessian_at_origin_over_MP2": {
            "H_ss_exact": float(1.0 / (6.0 * alpha_W35)),
            "H_ss_fd": float(H_ss),
            "H_pp_exact": float((M_phi_GeV / M_P_GeV)**2),
            "H_pp_fd": float(H_pp),
            "H_sp_fd": float(H_sp),
        },
        "V_E_positivity_grid": ve_checks,
        "pure_scalaron_bekenstein_min_s_dVs": min_s_dvs,
        "large_xi_valley_min_phi_dVphi": min_p_dvp_valley,
        "off_valley_phi_dVphi_s0.5_p1e-3_xi1e4": off_valley_sign,
    }

# ==============================================================================
# 4. RUN AUDIT 2(b): STABILITY, SPONTANEOUS SCALARIZATION, M_crit & NO-HAIR SHOOTING
# ==============================================================================
def V_eff_scalar(r, r_s, l, mu_hat):
    """
    Schrodinger potential in tortoise coordinate r_* for massive scalar (spin 0)
    on Schwarzschild background:
      d^2 psi / dr_*^2 + (omega^2 - V_eff) psi = 0
    where psi = r * delta_chi, f = 1 - r_s/r, mu_hat = M_field * r_s (dimensionless).
    Note: mu_hat = 2 * (G M M_field / hbar c) = 2 * alpha_g.
    """
    f = 1.0 - r_s / r
    return f * (l * (l + 1.0) / r**2 + r_s / r**3 + (mu_hat / r_s)**2)

def check_static_hair_shooting(mu_hat, l=0, r_max=20.0):
    """
    Integrate static radial ODE for a massive scalar on Schwarzschild from r = 1+eps
    with regular horizon BC: psi(1) = 1, psi'(1) = (l(l+1) + mu_hat^2) (in units r_s = 1).
    If a static hair solution existed, chi(r) would decay to 0 at infinity.
    With V_eff > 0 everywhere, chi(r) and chi'(r) are strictly positive and monotonically growing.
    """
    def ode(r, y):
        chi, dchi = y
        # d/dr [ r(r-1) dchi ] = (l(l+1) + mu_hat^2 r^2) chi
        d2chi = ((l * (l + 1) + mu_hat**2 * r**2) * chi - (2.0 * r - 1.0) * dchi) / (r * (r - 1.0))
        return [dchi, d2chi]

    eps = 1e-6
    # Taylor expansion at horizon r = 1 + eps:
    c1 = l * (l + 1) + mu_hat**2
    y0 = [1.0 + c1 * eps, c1]
    sol = solve_ivp(ode, [1.0 + eps, r_max], y0, method="Radau", rtol=1e-10, atol=1e-12)
    return {
        "mu_hat": float(mu_hat),
        "l": int(l),
        "r_max": float(r_max),
        "chi_at_rmax": float(sol.y[0, -1]),
        "dchi_at_rmax": float(sol.y[1, -1]),
        "strictly_positive_and_growing": bool(np.all(sol.y[0] > 0) and np.all(sol.y[1] > 0)),
    }

def audit_stability_and_mcrit():
    # Exact critical mass definitions for scalaron M_s and singlet M_phi:
    # (1) Naive prompt scale: M_crit_naive = M_P^2 / M_s (reduced M_P)
    # (2) Reduced Compton = gravitational radius (G M = 1/M_s, alpha_g = 1):
    #     M = M_P_full^2 / M_s = 8 pi M_P^2 / M_s
    # (3) Reduced Compton = Schwarzschild radius (r_s = 2GM = 1/M_s, alpha_g = 1/2):
    #     M = 4 pi M_P^2 / M_s
    def mass_scales(M_field_GeV):
        M_naive_GeV = M_P_GeV**2 / M_field_GeV
        M_rs_eq_lambda_GeV = 4.0 * math.pi * M_P_GeV**2 / M_field_GeV  # r_s = hbar/(Mc) => alpha_g = 0.5
        M_GM_eq_lambda_GeV = 8.0 * math.pi * M_P_GeV**2 / M_field_GeV  # GM  = hbar/(Mc) => alpha_g = 1.0
        M_rs_eq_full_lambda_GeV = (2.0 * math.pi) * M_rs_eq_lambda_GeV  # r_s = h/(Mc)
        def pack(m_gev):
            m_g = m_gev * GeV_to_kg * kg_to_g
            return {
                "GeV": m_gev,
                "grams": m_g,
                "M_sun": m_g / M_sun_g,
            }
        return {
            "naive_MP_red_sq_over_M": pack(M_naive_GeV),
            "r_s_eq_reduced_Compton_alpha_g_0.5": pack(M_rs_eq_lambda_GeV),
            "GM_eq_reduced_Compton_alpha_g_1.0": pack(M_GM_eq_lambda_GeV),
            "r_s_eq_full_Compton": pack(M_rs_eq_full_lambda_GeV),
        }

    # Check positivity of V_eff across wide range of mu_hat and l
    r_s = 1.0
    r_test = np.geomspace(1.0 + 1e-8, 1e4, 5000)
    veff_min = {}
    for mu_hat in [0.0, 1e-6, 0.1, 0.5, 1.0, 10.0, 100.0]:
        for l in [0, 1, 2]:
            vals = V_eff_scalar(r_test, r_s, l, mu_hat)
            veff_min[f"mu={mu_hat}_l={l}"] = float(np.min(vals))

    # Shooting tests for static hair (should all diverge monotonically)
    shooting_results = []
    for mu_hat in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]:
        shooting_results.append(check_static_hair_shooting(mu_hat, l=0, r_max=10.0))
        shooting_results.append(check_static_hair_shooting(mu_hat, l=2, r_max=10.0))

    return {
        "M_crit_scalaron": mass_scales(M_s_GeV),
        "M_crit_singlet_1TeV": mass_scales(M_phi_GeV),
        "V_eff_min_values": veff_min,
        "all_V_eff_strictly_positive": all(v > 0 for v in veff_min.values()),
        "static_hair_shooting": shooting_results,
    }

# ==============================================================================
# 5. RUN AUDIT 2(c): EXTERIOR QNM SHIFTS & SINGULARITY AUDIT
# ==============================================================================
def wkb_1st_order_qnm(r_s, l, mu_hat, s_spin=0):
    """
    Find peak of V_eff(r) in tortoise coordinate and compute 1st-order Schutz-Will WKB
    frequency: omega^2 = V_0 - i sqrt(-2 V_0'') (n + 1/2), for n=0.
    For s_spin=2 (gravitational tensor GR mode), use Regge-Wheeler potential (mu_hat=0).
    """
    def V(r):
        f = 1.0 - r_s / r
        return f * (l * (l + 1.0) / r**2 + (1.0 - s_spin**2) * r_s / r**3 + (mu_hat / r_s)**2)

    # Check if a local maximum exists (for massive scalar, if mu_hat is too large, peak disappears!)
    r_grid = np.geomspace(1.001 * r_s, 100.0 * r_s, 5000)
    Vg = V(r_grid)
    idx = np.argmax(Vg)
    if idx == 0 or idx == len(Vg) - 1:
        return {"has_barrier_peak": False, "V_asymptotic": float((mu_hat / r_s)**2)}

    res = minimize_scalar(lambda r: -V(r), bounds=(r_grid[max(0, idx-5)], r_grid[min(len(r_grid)-1, idx+5)]), method="bounded")
    r0 = res.x
    V0 = V(r0)
    # Second derivative w.r.t. tortoise coordinate: d^2 V / dr_*^2 = f * d/dr (f dV/dr)
    h = 1e-5 * r0
    f0 = 1.0 - r_s / r0
    fp = 1.0 - r_s / (r0 + h)
    fm = 1.0 - r_s / (r0 - h)
    dV_p = (V(r0 + h) - V(r0)) / h
    dV_m = (V(r0) - V(r0 - h)) / h
    # More accurate central difference for d^2V/dr^2 and dV/dr
    dV_dr = (V(r0 + h) - V(r0 - h)) / (2.0 * h)
    d2V_dr2 = (V(r0 + h) - 2.0 * V(r0) + V(r0 - h)) / h**2
    df_dr = r_s / r0**2
    d2V_drstar2 = f0**2 * d2V_dr2 + f0 * df_dr * dV_dr

    if d2V_drstar2 >= 0:
        return {"has_barrier_peak": False, "V_asymptotic": float((mu_hat / r_s)**2)}

    omega_sq = V0 - 1j * math.sqrt(-2.0 * d2V_drstar2) * 0.5
    omega = np.sqrt(omega_sq)
    # Return dimensionless M_G * omega = (r_s / 2) * omega
    MG = 0.5 * r_s
    return {
        "has_barrier_peak": True,
        "r_peak_over_rs": float(r0 / r_s),
        "M_omega_Re": float((MG * omega).real),
        "M_omega_Im": float((MG * omega).imag),
    }

def audit_qnm_and_singularity():
    bh_catalog = [
        ("Stellar BH (10 M_sun)", 10.0 * M_sun_g),
        ("Sgr A* (4.3e6 M_sun)", 4.3e6 * M_sun_g),
        ("M87* (6.5e9 M_sun)", 6.5e9 * M_sun_g),
        ("PBH (1e15 g)", 1.0e15),
        ("PBH (1e5 g)", 1.0e5),
        ("PBH (1 g)", 1.0),
        ("Micro BH (M_crit_s)", 4.0 * math.pi * M_P_GeV**2 / M_s_GeV * GeV_to_kg * kg_to_g),
    ]

    rows = []
    for name, m_g in bh_catalog:
        m_kg = m_g * 1e-3
        r_s_m = 2.0 * G_SI * m_kg / c_SI**2
        alpha_g_s = G_SI * m_kg * (M_s_GeV * GeV_to_kg) / (hbar_SI * c_SI)
        mu_hat_s = r_s_m / lambda_s_m  # = 2 * alpha_g_s
        alpha_g_phi = G_SI * m_kg * (M_phi_GeV * GeV_to_kg) / (hbar_SI * c_SI)
        mu_hat_phi = r_s_m / lambda_phi_m

        # log10 of Yukawa suppression exp(-M_s * r_s) and exp(-2 * M_s * r_s)
        log10_yukawa_1 = -mu_hat_s / math.log(10.0)
        log10_yukawa_2 = -2.0 * mu_hat_s / math.log(10.0)
        # Note: exp(-mu_hat_s) underflows IEEE float64 if mu_hat_s > 745
        yukawa_1 = math.exp(-mu_hat_s) if mu_hat_s < 700 else 0.0
        yukawa_2 = math.exp(-2.0 * mu_hat_s) if 2.0 * mu_hat_s < 700 else 0.0

        # Exact GR l=2, n=0 QNM frequency (Leaver 1985 standard value)
        # M * omega_GR = 0.37367 - 0.08896 i
        omega_GR_Hz = (0.37367 * c_SI**3) / (2.0 * math.pi * G_SI * m_kg)
        # Massive scalaron frequency floor: omega_s >= M_s c^2 / hbar
        omega_s_Hz = (M_s_GeV * GeV_to_J) / (2.0 * math.pi * hbar_SI)

        # Planck-curvature radius inside the horizon where K = 48 G^2 M^2 / r^6 = l_P^-4
        # r_UV = (48 G^2 M^2 l_P^4)^(1/6) = (12 r_s^2 l_P^4)^(1/6)
        r_UV_m = (12.0 * r_s_m**2 * l_P_m**4)**(1.0 / 6.0)

        # Kretschmann at horizon r = r_s: K(r_s) = 48 G^2 M^2 / r_s^6 = 12 / r_s^4
        K_horizon_lP4 = 12.0 * (l_P_m / r_s_m)**4

        rows.append({
            "name": name,
            "mass_g": m_g,
            "mass_Msun": m_g / M_sun_g,
            "r_s_m": r_s_m,
            "M_s_r_s": mu_hat_s,
            "alpha_g_scalaron": alpha_g_s,
            "M_phi_r_s": mu_hat_phi,
            "log10_exp_minus_Ms_rs": log10_yukawa_1,
            "log10_exp_minus_2Ms_rs": log10_yukawa_2,
            "exp_minus_Ms_rs": yukawa_1,
            "exp_minus_2Ms_rs": yukawa_2,
            "f_QNM_GR_l2_Hz": omega_GR_Hz,
            "f_scalaron_mass_Hz": omega_s_Hz,
            "r_UV_m": r_UV_m,
            "r_UV_over_rs": r_UV_m / r_s_m,
            "K_horizon_times_lP4": K_horizon_lP4,
        })

    # Benchmark WKB QNM table for GR tensor (l=2) and massive scalar (l=0,2)
    wkb_gr_l2 = wkb_1st_order_qnm(1.0, l=2, mu_hat=0.0, s_spin=2)
    wkb_scalar = []
    for mu_hat in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]:
        wkb_scalar.append({
            "mu_hat": mu_hat,
            "l0": wkb_1st_order_qnm(1.0, l=0, mu_hat=mu_hat, s_spin=0),
            "l2": wkb_1st_order_qnm(1.0, l=2, mu_hat=mu_hat, s_spin=0),
        })

    return {
        "bh_catalog": rows,
        "wkb_gr_l2_n0": wkb_gr_l2,
        "wkb_massive_scalar": wkb_scalar,
    }

# ==============================================================================
# 6. MAIN EXECUTION & OUTPUT SAVING
# ==============================================================================
def main():
    constants = {
        "M_P_reduced_GeV": M_P_GeV,
        "M_P_reduced_kg": M_P_kg,
        "M_P_full_kg": M_P_full_kg,
        "l_P_m": l_P_m,
        "alpha_W35": alpha_W35,
        "M_s_GeV": M_s_GeV,
        "M_phi_GeV": M_phi_GeV,
        "lambda_phi": lambda_phi,
        "lambda_s_reduced_m": lambda_s_m,
        "lambda_phi_reduced_m": lambda_phi_m,
    }

    audit_2a = audit_schwarzschild_exact()
    audit_2b = audit_stability_and_mcrit()
    audit_2c = audit_qnm_and_singularity()

    summary = {
        "track": "W35-A7",
        "date": "2026-12-22",
        "constants": constants,
        "audit_2a_schwarzschild_and_no_hair": audit_2a,
        "audit_2b_stability_and_mcrit": audit_2b,
        "audit_2c_qnm_and_singularity": audit_2c,
    }

    with open("w35_a7_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save BH catalog CSV
    csv_fields = list(audit_2c["bh_catalog"][0].keys())
    with open("w35_a7_bh_catalog.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(audit_2c["bh_catalog"])

    # Print key dense summary to stdout
    print("=== W35-A7 SUMMARY ===")
    print(f"M_P (reduced) = {M_P_GeV:.6e} GeV")
    print(f"alpha_W35     = {alpha_W35:.6e}  (gives M_s = {M_s_GeV:.6e} GeV)")
    print(f"lambda_s_bar  = {lambda_s_m:.6e} m")
    print(f"lambda_phi_bar= {lambda_phi_m:.6e} m")
    print("\n--- 2(a) Schwarzschild Exact Check ---")
    print("Max residual (xi=1e4):", audit_2a["max_residuals_schwarzschild"]["xi=10000.0"])
    print("Hessian at (0,0):", audit_2a["Hessian_at_origin_over_MP2"])
    print("Pure scalaron Bekenstein min(s * dV_E/ds):", audit_2a["pure_scalaron_bekenstein_min_s_dVs"])
    print("Large xi=1e4 valley min(phi * dV_E/dphi):", audit_2a["large_xi_valley_min_phi_dVphi"])
    print("Off-valley phi*dV_E/dphi (s=0.5, phi=1e-3, xi=1e4):", audit_2a["off_valley_phi_dVphi_s0.5_p1e-3_xi1e4"])
    print("V_E positivity grid (xi=1e4):", audit_2a["V_E_positivity_grid"]["xi=10000.0"])

    print("\n--- 2(b) Stability & M_crit ---")
    print("All V_eff strictly positive?", audit_2b["all_V_eff_strictly_positive"])
    print("All static hair shooting modes diverge?", all(x["strictly_positive_and_growing"] for x in audit_2b["static_hair_shooting"]))
    for k, v in audit_2b["M_crit_scalaron"].items():
        print(f"M_crit scalaron [{k}]: {v['grams']:.4e} g  |  {v['M_sun']:.4e} M_sun  |  {v['GeV']:.4e} GeV")
    for k, v in audit_2b["M_crit_singlet_1TeV"].items():
        print(f"M_crit singlet  [{k}]: {v['grams']:.4e} g  |  {v['M_sun']:.4e} M_sun  |  {v['GeV']:.4e} GeV")

    print("\n--- 2(c) QNM & Singularity Catalog ---")
    print(f"{'Name':<24} {'M (g)':>10} {'r_s (m)':>10} {'M_s*r_s':>10} {'log10(e^-Msrs)':>15} {'r_UV (m)':>10} {'r_UV/r_s':>10}")
    for row in audit_2c["bh_catalog"]:
        print(f"{row['name']:<24} {row['mass_g']:10.2e} {row['r_s_m']:10.2e} {row['M_s_r_s']:10.2e} {row['log10_exp_minus_Ms_rs']:15.2e} {row['r_UV_m']:10.2e} {row['r_UV_over_rs']:10.2e}")
    print("\nWKB GR l=2, n=0 (1st order):", audit_2c["wkb_gr_l2_n0"])

if __name__ == "__main__":
    main()
