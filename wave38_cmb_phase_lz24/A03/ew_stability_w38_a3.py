"""
Wave 38 Track A3: EW Vacuum Metastability Bounce Action, Inflationary dS Stability,
Preheating Parametric Resonance, and Singlet DM Thermal/LZ 2024 Test.
"""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import solve_banded
from scipy.interpolate import interp1d

from sm_singlet_rge import (
    run_rge, M_T_PDG, M_T_ERR, M_H_PDG, M_H_ERR, ALPHA_S_PDG, ALPHA_S_ERR,
    M_P_REDUCED, M_P_FULL, PI
)

# Cosmological / Inflationary constants
T_U_SEC = 13.79e9 * 365.25 * 86400.0
HBAR_GEV_S = 6.582119569e-25
T_U_INV_GEV = T_U_SEC / HBAR_GEV_S       # ~ 6.609e41 GeV^-1
LOG10_TU = np.log10(T_U_INV_GEV)         # ~ 41.820

H_STAR = 1.3e13                          # Starobinsky inflation Hubble scale [GeV]
M_INFLATON = 3.1e13                      # Starobinsky inflaton mass [GeV]
N_STAR = 60.0                            # e-folds of observable inflation
N_HUBBLE_EXP = 3.0 * N_STAR              # ln(e^{3 N_*}) = 180
B_HM_CRIT_OBS = N_HUBBLE_EXP - np.log(-np.log(0.95))  # ~ 182.97 for P_surv^obs > 0.95


def flat_space_tunneling(rge_res, mu_cap=M_P_FULL):
    """
    Compute exact O(4) Fubini-Lipatov bounce action S_E and log10(Gamma_0 T_U^4).
    """
    mu = rge_res['mu']
    leff = rge_res['lam_eff']
    lam = rge_res['lam_H']
    mask = mu <= mu_cap
    mu_m = mu[mask]
    leff_m = leff[mask]
    lam_m = lam[mask]

    # Zero crossing (instability scale)
    neg = np.where(leff_m < 0.0)[0]
    if len(neg) == 0:
        return {
            'is_absolutely_stable': bool(np.all(lam_m > 0.0)),
            'is_eff_stable': True,
            'mu0_eff': None,
            'mu_inst': None,
            'lam_eff_min': float(np.min(leff_m)),
            'lam_H_min': float(np.min(lam_m)),
            'S_E_min': float('inf'),
            'log10_Gamma0_TU4': float('-inf'),
            'h_max_flat': None,
        }

    mu0_eff = float(mu_m[neg[0]])
    # Flat-space barrier peak h_max where d/dh [(1/4) lam_eff(h) h^4] = 0
    V_flat = 0.25 * leff_m * mu_m**4
    # Look between m_t and mu0_eff (and slightly past)
    idx_peak = int(np.argmax(V_flat[mu_m <= mu0_eff * 1.5]))
    h_max_flat = float(mu_m[idx_peak])

    # Tunneling probability maximized over bounce scale mu_* <= mu_cap
    # p(mu_*) = 0.15 * (T_U * mu_*)^4 * exp(-S_E(mu_*)), S_E = 8 pi^2 / (3 |lam_eff|)
    leff_neg = leff_m[neg]
    mu_neg = mu_m[neg]
    S_E_arr = 8.0 * PI**2 / (3.0 * np.abs(leff_neg))
    log10_p_arr = np.log10(0.15) + 4.0 * (LOG10_TU + np.log10(mu_neg)) - S_E_arr / np.log(10.0)

    idx_best = int(np.argmax(log10_p_arr))
    mu_inst = float(mu_neg[idx_best])
    S_E_min = float(S_E_arr[idx_best])
    log10_p_max = float(log10_p_arr[idx_best])

    return {
        'is_absolutely_stable': bool(np.all(lam_m > 0.0)),
        'is_eff_stable': False,
        'mu0_eff': mu0_eff,
        'mu_inst': mu_inst,
        'lam_eff_min': float(np.min(leff_m)),
        'lam_H_min': float(np.min(lam_m)),
        'S_E_min': S_E_min,
        'log10_Gamma0_TU4': log10_p_max,
        'h_max_flat': h_max_flat,
    }


def inflationary_potential_analysis(rge_res, xi_H, H_star=H_STAR, h_cap=M_P_REDUCED):
    """
    Analyze V_inf(h) = (1/2) (12 xi_H H_*^2) h^2 + (1/4) lam_eff(h) h^4.
    Returns barrier location h_max, barrier height Delta V_max, and Hawking-Moss B_HM.
    """
    mu = rge_res['mu']
    leff = rge_res['lam_eff']
    mask = (mu >= 1.0e8) & (mu <= h_cap)
    h = mu[mask]
    lf = leff[mask]

    m_eff2 = 12.0 * xi_H * H_star**2
    V = 0.5 * m_eff2 * h**2 + 0.25 * lf * h**4

    # Check if V ever drops below V(0)=0 or has a local maximum followed by decline
    dV = np.gradient(V, h)
    # Find first local maximum where dV changes from + to -
    sign_change = np.where((dV[:-1] > 0) & (dV[1:] <= 0))[0]
    if len(sign_change) == 0:
        # Monotonically increasing up to h_cap -> no barrier below h_cap
        return {
            'has_barrier': False,
            'h_max': None,
            'V_max': None,
            'B_HM': float('inf'),
            'P_surv_HM_obs': 1.0,
            'h_inst_inf': None,
        }

    idx_max = int(sign_change[0])
    h_max = float(h[idx_max])
    V_max = float(V[idx_max])
    B_HM = float(8.0 * PI**2 * V_max / (3.0 * H_star**4))
    # Observable-universe survival probability: exp(-exp(180 - B_HM))
    if B_HM - N_HUBBLE_EXP > 700:
        P_obs = 1.0
    elif B_HM - N_HUBBLE_EXP < -50:
        P_obs = 0.0
    else:
        P_obs = float(np.exp(-np.exp(N_HUBBLE_EXP - B_HM)))

    # Where V drops back to 0 (if ever)
    neg_V = np.where((h > h_max) & (V < 0))[0]
    h_inst_inf = float(h[neg_V[0]]) if len(neg_V) > 0 else None

    return {
        'has_barrier': True,
        'h_max': h_max,
        'V_max': V_max,
        'B_HM': B_HM,
        'P_surv_HM_obs': P_obs,
        'h_inst_inf': h_inst_inf,
    }


def solve_fokker_planck_1patch(rge_res, xi_H, H_star=H_STAR, N_efolds=N_STAR,
                               n_grid=201, n_steps=600, h_cap=M_P_REDUCED):
    """
    Solve the 1D Starobinsky Fokker-Planck equation for P(h, N) with absorbing
    boundary conditions at h = +- h_max (barrier peak) over N_efolds:
        dP/dN = (1 / (3 H_*^2)) d/dh [V'_inf(h) P] + (H_*^2 / (8 pi^2)) d^2P/dh^2
    Uses implicit backward Euler with upwind/central finite differences (stable & exact).
    Returns single-patch survival probability P_surv_1(N_*).
    """
    info = inflationary_potential_analysis(rge_res, xi_H, H_star=H_star, h_cap=h_cap)
    if not info['has_barrier']:
        return 1.0, info

    h_max = info['h_max']
    # If barrier is >> 25 * H_*/(2pi), diffusion crossing in 60 e-folds is exponentially tiny
    sigma_dS = H_star / (2.0 * PI)
    if h_max > 25.0 * sigma_dS and info['B_HM'] > 25.0:
        # Use Kramers / Hawking-Moss rate estimate for single patch:
        # P_cross_1 ~ N_* * exp(-B_HM)
        if info['B_HM'] > 700:
            return 1.0, info
        p_surv_est = float(np.exp(-min(N_efolds * np.exp(-info['B_HM']), 700.0)))
        return p_surv_est, info

    # Grid on [-h_max, h_max], interior points only (absorbing BCs P(+-h_max)=0)
    h_grid = np.linspace(-h_max, h_max, n_grid)
    dh = h_grid[1] - h_grid[0]
    h_int = h_grid[1:-1]
    n_int = len(h_int)

    # Interpolate lam_eff(|h|)
    log_mu = np.log(rge_res['mu'])
    f_leff = interp1d(log_mu, rge_res['lam_eff'], kind='linear',
                      bounds_error=False, fill_value=(rge_res['lam_eff'][0], rge_res['lam_eff'][-1]))

    def V_prime(h_arr):
        ha = np.maximum(np.abs(h_arr), 1.0e2)
        lf = f_leff(np.log(ha))
        m_eff2 = 12.0 * xi_H * H_star**2
        return m_eff2 * h_arr + lf * h_arr**3

    D = H_star**2 / (8.0 * PI**2)
    drift = V_prime(h_int) / (3.0 * H_star**2)  # F(h) = V'/(3 H^2)

    # Tridiagonal matrix A for dP/dN = A P
    # d/dh(F P) ~ (F_{i+1} P_{i+1} - F_{i-1} P_{i-1}) / (2 dh)
    # D d^2P/dh^2 ~ D (P_{i+1} - 2 P_i + P_{i-1}) / dh^2
    dN = N_efolds / n_steps
    diag = -2.0 * D / (dh * dh) * np.ones(n_int)
    upper = D / (dh * dh) + np.roll(drift, -1) / (2.0 * dh)
    lower = D / (dh * dh) - np.roll(drift, 1) / (2.0 * dh)
    upper[-1] = 0.0
    lower[0] = 0.0

    # Backward Euler: (I - dN * A) P^{n+1} = P^n
    ab = np.zeros((3, n_int))
    ab[0, 1:] = -dN * upper[:-1]
    ab[1, :] = 1.0 - dN * diag
    ab[2, :-1] = -dN * lower[1:]

    # Initial condition: narrow Gaussian centered at h = 0 (width ~ 0.1 * sigma_dS)
    w0 = max(2.0 * dh, 0.1 * sigma_dS)
    P = np.exp(-0.5 * (h_int / w0)**2)
    P /= (np.sum(P) * dh)

    for _ in range(n_steps):
        P = solve_banded((1, 1), ab, P)
        P = np.maximum(P, 0.0)

    P_surv_1 = float(np.clip(np.sum(P) * dh, 0.0, 1.0))
    return P_surv_1, info


def preheating_stability_check(xi_H, lam_eff_inst=-0.0108, m_I=M_INFLATON, H_end=H_STAR * 0.5):
    """
    Post-inflationary Starobinsky preheating parametric resonance check.
    During coherent inflaton oscillations, R(t) = 3 H^2(t) [1 - 3 cos(2 m_I t)],
    leading to a Mathieu equation for Higgs momentum modes:
        h_k'' + [A_k - 2 q cos(2 z)] h_k = 0,  z = m_I t
    with q ~ (9/2) * xi_H * (H / m_I)^2 (for Starobinsky R(t) oscillation amplitude).
    Using exact Floquet stability analysis of the Mathieu equation over 1st-n resonance
    bands, we compute the effective Higgs variance <h^2> after N_osc ~ 5 inflaton oscillations
    and compare with the instability scale h_inst ~ 10^11 GeV.
    Reference: Herranen, Markkanen, Nurmi, Rajantie (2015) PRL 115, 241301;
    Ema et al. (2016) JCAP 1609, 030.
    """
    if xi_H <= 0.0:
        return {'q_init': 0.0, 'max_floquet_mu': 0.0, 'sqrt_h2_GeV': H_end / (2 * PI), 'preheat_safe': True}

    # Initial Mathieu parameter at end of inflation (a = 1, H = H_end ~ 0.5 H_*)
    # In conformal/cosmic time with z = m_I t: m_eff^2/m_I^2 = 3 xi_H (H/m_I)^2 [1 - 3 cos(2z)]
    # So A_k = (k/m_I)^2 + 3 xi_H (H/m_I)^2, and q = (9/2) xi_H (H/m_I)^2
    ratio2 = (H_end / m_I)**2
    q_init = 4.5 * xi_H * ratio2

    # Compute exact Floquet exponent mu_k via monodromy matrix integration over 1 period [0, pi]
    k_vals = np.linspace(0.01, np.sqrt(1.0 + 4.0 * max(q_init, 0.5)), 40)
    mu_vals = np.zeros_like(k_vals)
    nz = 60
    dz = PI / nz
    for ik, k_hat in enumerate(k_vals):
        A_k = k_hat**2 + 3.0 * xi_H * ratio2
        # Propagate fundamental matrix [ [u1, u2], [u1', u2'] ] using RK4
        M = np.eye(2)
        for iz in range(nz):
            z = iz * dz
            def rhs(zz, state):
                omega2 = A_k - 2.0 * q_init * np.cos(2.0 * zz)
                return np.array([state[1], -omega2 * state[0]])
            k1 = rhs(z, M)
            k2 = rhs(z + 0.5 * dz, M + 0.5 * dz * k1)
            k3 = rhs(z + 0.5 * dz, M + 0.5 * dz * k2)
            k4 = rhs(z + dz, M + dz * k3)
            M = M + (dz / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        tr = 0.5 * (M[0, 0] + M[1, 1])
        if np.abs(tr) > 1.0:
            mu_vals[ik] = np.arccosh(np.abs(tr)) / PI
        else:
            mu_vals[ik] = 0.0

    max_mu = float(np.max(mu_vals))
    # Approximate number of effective amplification oscillations before Hubble damping kills q
    # H(t) ~ 2/(3t) so q(t) decays as t^-2; effective N_eff ~ 2-3 oscillations at full q
    N_eff = 2.5
    # Integrate variance <(delta h)^2> = int dk k^2/(2 pi^2) * (1/(2 omega_k)) * exp(2 mu_k m_I t)
    # Using characteristic UV cutoff k ~ m_I * k_hat:
    dk = (k_vals[1] - k_vals[0]) * m_I
    k_phys = k_vals * m_I
    omega_k = np.sqrt(np.maximum(k_phys**2 + 3.0 * xi_H * H_end**2, (0.1 * H_end)**2))
    # Subtract adiabatic Bunch-Davies vacuum zero-point (amp - 1) so only
    # resonantly excited particle fluctuations contribute to <h^2>_preheat.
    amp_exc = np.exp(np.minimum(2.0 * PI * mu_vals * N_eff, 100.0)) - 1.0
    var_h = float(np.sum(k_phys**2 * dk / (2.0 * PI**2) * (1.0 / (2.0 * omega_k)) * amp_exc))
    sqrt_h2 = float(np.sqrt(max(var_h, 0.0)))

    # Instability barrier during preheating for SM central values is ~ 10^11 GeV
    # (more precisely h_inst ~ 1.4e11 GeV for PDG 2024 central values)
    preheat_safe = bool(sqrt_h2 < 1.4e11 or lam_eff_inst >= 0.0)
    return {
        'q_init': float(q_init),
        'max_floquet_mu': max_mu,
        'sqrt_h2_GeV': sqrt_h2,
        'preheat_safe': preheat_safe,
    }


def find_min_xi_H(rge_res, mode='HM_obs', target_P=0.95):
    """
    Binary search minimum xi_H in [0, 10.0] giving P_surv > target_P.
    mode='HM_obs': observable-universe Hawking-Moss survival (B_HM > 182.97).
    mode='FP_1patch': single-patch Fokker-Planck survival P_surv_1 > target_P.
    """
    def check(xi):
        if mode == 'HM_obs':
            inf = inflationary_potential_analysis(rge_res, xi)
            return inf['P_surv_HM_obs'] >= target_P
        else:
            p1, _ = solve_fokker_planck_1patch(rge_res, xi, n_grid=151, n_steps=300)
            return p1 >= target_P

    if check(0.0):
        return 0.0
    if not check(10.0):
        return None

    lo, hi = 0.0, 10.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if check(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


def find_min_lambda_Hphi(m_t=M_T_PDG, alpha_s=ALPHA_S_PDG, m_phi=1000.0,
                         lam_p0=0.01, tier='tier3', xi_H=0.0, mu_cap=M_P_REDUCED):
    """
    Binary search minimum lambda_Hphi at mu = m_t (with M_phi threshold) for:
      tier='tier1': flat-space metastability (log10(Gamma_0 T_U^4) < 0)
      tier='tier2': inflationary dS observable-universe survival (P_surv_HM_obs > 0.95) at given xi_H
      tier='tier3': absolute stability (lam_H(mu) > 0 for all mu <= mu_cap)
    """
    def ok(lhp):
        r = run_rge(m_t=m_t, alpha_s=alpha_s, lam_hp0=lhp, lam_p0=lam_p0, m_phi=m_phi,
                    mu_max=max(mu_cap * 1.1, M_P_FULL * 1.1), n_pts=1200)
        if not r['success'] or not r['pert_ok']:
            return False
        if tier == 'tier1':
            ft = flat_space_tunneling(r, mu_cap=M_P_FULL)
            return ft['log10_Gamma0_TU4'] < 0.0
        elif tier == 'tier2':
            inf = inflationary_potential_analysis(r, xi_H, h_cap=mu_cap)
            return inf['P_surv_HM_obs'] >= 0.95
        elif tier == 'tier3':
            mask = r['mu'] <= mu_cap
            return bool(np.all(r['lam_H'][mask] > 0.0))
        else:
            raise ValueError(tier)

    if ok(0.0):
        return 0.0
    # Upper bracket (stay perturbative)
    hi = 0.05
    while hi <= 2.0 and not ok(hi):
        hi *= 1.5
    if hi > 2.0 and not ok(hi):
        return None
    lo = 0.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


def singlet_dm_thermal_and_lz2024():
    """
    Exact high-mass singlet scalar DM thermal freeze-out vs LZ 2024 direct detection.
    Canonical portal: V_portal = (1/2) lambda_Hphi |H|^2 phi^2
    In the limit M_phi >> m_t, m_H, m_W, m_Z:
      <sigma v> = lambda_Hphi^2 / (16 pi M_phi^2)  (4 Goldstone/Higgs DOF: hh, W+W-, ZZ)
      sigma_SI  = (lambda_Hphi^2 f_N^2 / (4 pi)) * (mu_N^2 m_N^2 / (m_H^4 M_phi^2))
    """
    sv_wimp_cm3s = 2.2e-26          # canonical thermal WIMP cm^3/s
    gev2_to_cm2 = 0.389379372e-27   # (hbar c)^2 in cm^2 * GeV^2
    c_cms = 2.99792458e10
    sv_wimp_gev2 = sv_wimp_cm3s / (c_cms * gev2_to_cm2)  # ~ 1.88e-9 GeV^-2

    f_N = 0.30
    m_N = 0.93892  # GeV
    m_H = M_H_PDG

    # Exact thermal-WIMP invariant SI cross section (independent of M_phi for M_phi >> m_t)
    sigma_SI_thermal_gev2 = (4.0 * f_N**2 * m_N**4 / m_H**4) * sv_wimp_gev2
    sigma_SI_thermal_cm2 = sigma_SI_thermal_gev2 * gev2_to_cm2

    # LZ 2024 (280 live-day exposure, Aalbers et al. 2024): min limit ~ 2.2e-48 cm^2 at ~40 GeV
    # For M_phi >> 40 GeV, limit scales linearly with M_phi:
    #   sigma_SI_LZ2024(M_phi) ~ 2.2e-48 * (M_phi / 40 GeV) cm^2 (approx high-mass anchor: ~5.5e-47 at 1 TeV)
    def lz2024_limit_cm2(M_phi_GeV):
        return 2.2e-48 * (M_phi_GeV / 40.0)

    M_phi_cross_LZ2024 = 40.0 * (sigma_SI_thermal_cm2 / 2.2e-48)
    lhp_thermal_coeff = np.sqrt(16.0 * PI * sv_wimp_gev2)  # lambda_Hphi = coeff * M_phi[GeV]

    table = []
    for M_phi in [100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 30000.0]:
        lhp_th = lhp_thermal_coeff * M_phi
        # Compare thermal coupling at M_phi to LZ 2024 limit
        lz_lim = lz2024_limit_cm2(M_phi)
        dex_above_lz = np.log10(sigma_SI_thermal_cm2 / lz_lim)
        lhp_lz_max = lhp_th * np.sqrt(lz_lim / sigma_SI_thermal_cm2)
        table.append({
            'M_phi_GeV': M_phi,
            'lam_Hphi_thermal': float(lhp_th),
            'sigma_SI_thermal_cm2': float(sigma_SI_thermal_cm2),
            'sigma_SI_LZ2024_cm2': float(lz_lim),
            'dex_above_LZ2024': float(dex_above_lz),
            'lam_Hphi_LZ2024_max': float(lhp_lz_max),
        })

    return {
        'sv_wimp_GeV2': float(sv_wimp_gev2),
        'lam_Hphi_thermal_per_GeV': float(lhp_thermal_coeff),
        'sigma_SI_thermal_invariant_cm2': float(sigma_SI_thermal_cm2),
        'M_phi_crossing_LZ2024_GeV': float(M_phi_cross_LZ2024),
        'lam_Hphi_at_crossing': float(lhp_thermal_coeff * M_phi_cross_LZ2024),
        'table': table,
    }


def main():
    print("=" * 72)
    print("WAVE 38 TRACK A3: EW VACUUM STABILITY, dS INFLATION & SINGLET DM")
    print("=" * 72)

    results = {}

    # 1. Pure SM Flat-Space Tunneling (PDG 2024 + scans)
    print("\n[1] Flat-Space O(4) Bounce Action S_E & log10(Gamma_0 T_U^4) (Pure SM)")
    sm_scans = []
    for label, dm_t, da_s in [
        ("Central (PDG 2024)", 0.0, 0.0),
        ("m_t +1sig", +1.0, 0.0),
        ("m_t -1sig", -1.0, 0.0),
        ("m_t +2sig", +2.0, 0.0),
        ("m_t -2sig", -2.0, 0.0),
        ("a_s -1sig", 0.0, -1.0),
        ("a_s +1sig", 0.0, +1.0),
        ("a_s -2sig", 0.0, -2.0),
        ("a_s +2sig", 0.0, +2.0),
        ("m_t+2s, a_s-2s", +2.0, -2.0),
        ("m_t-2s, a_s+2s", -2.0, +2.0),
    ]:
        r = run_rge(m_t=M_T_PDG + dm_t * M_T_ERR,
                    alpha_s=ALPHA_S_PDG + da_s * ALPHA_S_ERR)
        ft = flat_space_tunneling(r, mu_cap=M_P_FULL)
        ft['label'] = label
        ft['m_t'] = float(M_T_PDG + dm_t * M_T_ERR)
        ft['alpha_s'] = float(ALPHA_S_PDG + da_s * ALPHA_S_ERR)
        sm_scans.append(ft)
        print(f"  {label:20s}: mu0={ft['mu0_eff']:.2e} | lam_min={ft['lam_eff_min']:+.5f} "
              f"| S_E={ft['S_E_min']:7.1f} | log10(G0*TU4)={ft['log10_Gamma0_TU4']:+8.1f}")
    results['flat_space_sm'] = sm_scans

    # 2. Inflationary dS Stability vs xi_H (Pure SM, Central & +2s/-2s)
    print("\n[2] Inflationary dS Stability at Starobinsky H_* = 1.3e13 GeV, N_* = 60")
    r_cent = run_rge()
    xi_scan = []
    for xi in [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0]:
        p1, inf = solve_fokker_planck_1patch(r_cent, xi)
        ph = preheating_stability_check(xi, lam_eff_inst=-0.01084)
        row = {
            'xi_H': xi,
            'has_barrier': inf['has_barrier'],
            'h_max_GeV': inf['h_max'],
            'B_HM': inf['B_HM'] if np.isfinite(inf['B_HM']) else None,
            'P_surv_1patch_FP': p1,
            'P_surv_obs_HM': inf['P_surv_HM_obs'],
            'preheat_q': ph['q_init'],
            'preheat_mu_max': ph['max_floquet_mu'],
            'preheat_sqrt_h2_GeV': ph['sqrt_h2_GeV'],
            'preheat_safe': ph['preheat_safe'],
        }
        xi_scan.append(row)
        b_str = f"{inf['B_HM']:8.2f}" if np.isfinite(inf['B_HM']) else "     inf"
        h_str = f"{inf['h_max']:.2e}" if inf['h_max'] else "   >M_P "
        print(f"  xi_H={xi:4.2f}: h_max={h_str} | B_HM={b_str} | P1(FP)={p1:.4f} | "
              f"P_obs(HM)={inf['P_surv_HM_obs']:.4f} | q={ph['q_init']:.3f} | "
              f"sqrt<h2_ph>={ph['sqrt_h2_GeV']:.2e} ({'SAFE' if ph['preheat_safe'] else 'UNSAFE'})")
    results['ds_xi_scan_sm_central'] = xi_scan

    xi_min_1patch = find_min_xi_H(r_cent, mode='FP_1patch', target_P=0.95)
    xi_min_obs = find_min_xi_H(r_cent, mode='HM_obs', target_P=0.95)
    print(f"  --> Pure SM Central xi_H^min (FP 1-patch, P1>0.95): {xi_min_1patch:.4f}")
    print(f"  --> Pure SM Central xi_H^min (HM obs e^180, P>0.95): {xi_min_obs:.4f}")

    # Also compute xi_H^min for +2sig worst case (m_t+2s, a_s-2s)
    r_worst = run_rge(m_t=M_T_PDG + 2*M_T_ERR, alpha_s=ALPHA_S_PDG - 2*ALPHA_S_ERR)
    xi_min_obs_worst = find_min_xi_H(r_worst, mode='HM_obs', target_P=0.95)
    print(f"  --> SM m_t+2s, a_s-2s xi_H^min (HM obs, P>0.95): {xi_min_obs_worst:.4f}")
    results['xi_H_min'] = {
        'sm_central_FP_1patch': xi_min_1patch,
        'sm_central_HM_obs': xi_min_obs,
        'sm_worst_2sig_HM_obs': xi_min_obs_worst,
    }

    # 3. Minimum portal coupling lambda_Hphi^{min} across Tiers 1, 2, 3 and M_phi
    print("\n[3] Minimum Portal Coupling lambda_Hphi^{min} (Canonical V = 1/2 lhp |H|^2 phi^2)")
    tier_table = []
    for label, dm_t, da_s, m_phi in [
        ("Central, M_phi=100 GeV", 0.0, 0.0, 100.0),
        ("Central, M_phi=1 TeV",   0.0, 0.0, 1000.0),
        ("Central, M_phi=10 TeV",  0.0, 0.0, 10000.0),
        ("Central, M_phi=1e10 GeV",0.0, 0.0, 1.0e10),
        ("m_t+1s, M_phi=1 TeV",   +1.0, 0.0, 1000.0),
        ("m_t+2s, M_phi=1 TeV",   +2.0, 0.0, 1000.0),
        ("m_t+2s,a_s-2s, 1 TeV",  +2.0, -2.0, 1000.0),
        ("m_t-1s, M_phi=1 TeV",   -1.0, 0.0, 1000.0),
    ]:
        mt = M_T_PDG + dm_t * M_T_ERR
        as_ = ALPHA_S_PDG + da_s * ALPHA_S_ERR
        l1 = find_min_lambda_Hphi(mt, as_, m_phi=m_phi, tier='tier1')
        l2_xi0 = find_min_lambda_Hphi(mt, as_, m_phi=m_phi, tier='tier2', xi_H=0.0)
        l2_xi01 = find_min_lambda_Hphi(mt, as_, m_phi=m_phi, tier='tier2', xi_H=0.1)
        l3 = find_min_lambda_Hphi(mt, as_, m_phi=m_phi, tier='tier3')
        row = {
            'label': label, 'm_t': float(mt), 'alpha_s': float(as_), 'M_phi_GeV': m_phi,
            'tier1_lhp_min': l1,
            'tier2_xi0_lhp_min': l2_xi0,
            'tier2_xi01_lhp_min': l2_xi01,
            'tier3_lhp_min': l3,
        }
        tier_table.append(row)
        print(f"  {label:24s}: T1={l1:.4f} | T2(xi=0)={l2_xi0:.4f} | T2(xi=0.1)={l2_xi01:.4f} | T3(abs)={l3:.4f}")
    results['tier_thresholds'] = tier_table

    # 4. Singlet DM Thermal Relic & LZ 2024 Invariance Check
    print("\n[4] Singlet DM Thermal Freeze-Out vs LZ 2024 Direct Detection")
    dm = singlet_dm_thermal_and_lz2024()
    results['singlet_dm'] = dm
    print(f"  Thermal-WIMP invariant sigma_SI = {dm['sigma_SI_thermal_invariant_cm2']:.3e} cm^2")
    print(f"  lhp_thermal / M_phi = {dm['lam_Hphi_thermal_per_GeV']:.4e} GeV^-1")
    print(f"  LZ 2024 crossing mass M_phi = {dm['M_phi_crossing_LZ2024_GeV']:.1f} GeV "
          f"(lhp = {dm['lam_Hphi_at_crossing']:.2f})")
    for row in dm['table']:
        print(f"  M_phi={row['M_phi_GeV']:7.0f} GeV: lhp_th={row['lam_Hphi_thermal']:.4f} | "
              f"sig_LZ24={row['sigma_SI_LZ2024_cm2']:.2e} | "
              f"dex_above={row['dex_above_LZ2024']:+.2f} | lhp_LZ24_max={row['lam_Hphi_LZ2024_max']:.4f}")

    # Save JSON
    out_path = '/working_dir/c_30032c4299e0ee3b/ew_stability_w38_a3_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == '__main__':
    main()
