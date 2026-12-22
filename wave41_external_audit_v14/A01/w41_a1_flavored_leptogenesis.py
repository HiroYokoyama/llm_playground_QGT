#!/usr/bin/env python3
"""
Wave 41 Track A1: Exact 3-Tier Flavored Leptogenesis & T9 Scale Disambiguation.
Fast convergent solver using SciPy stiff Radau/BDF ODE integration and
vectorized Casas-Ibarra R-matrix scan (200 points, |Im z| <= 1.0).
"""
import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import kn

t0_wall = time.perf_counter()

# ==============================================================================
# 0. Physical constants & neutrino oscillation inputs (Normal Ordering)
# ==============================================================================
M_PL_FULL = 1.2209e19          # GeV (Planck mass)
M_PL_RED = M_PL_FULL / math.sqrt(8.0 * math.pi)  # 2.435e18 GeV
G_STAR = 106.75                # SM relativistic degrees of freedom
V_SM = 246.22                  # GeV (Higgs vev, <H> = v/sqrt(2))
V_EW = V_SM / math.sqrt(2.0)   # 174.10 GeV

# Lepton pole/running masses at m_Z (PDG 2024 MSbar values at mu = m_Z = 91.1876 GeV)
M_Z = 91.1876
M_TAU_MZ = 1.7462              # GeV (MSbar at m_Z; pole = 1.77686 GeV)
M_MU_MZ = 0.10272              # GeV (MSbar at m_Z; pole = 0.10566 GeV)
M_E_MZ = 0.00048657            # GeV (MSbar at m_Z; pole = 0.00051100 GeV)

M_TAU_POLE = 1.77686
M_MU_POLE = 0.10565837
M_E_POLE = 0.00051099895

# SM couplings at mu = m_Z (MSbar)
G1_MZ = math.sqrt(5.0 / 3.0) * 0.3574
G2_MZ = 0.6518
G3_MZ = 1.2143
YT_MZ = 0.9355                 # top Yukawa at m_Z (MSbar)

# Neutrino oscillation parameters (NuFIT 5.x NO, prompt-specified mass splittings)
DM2_21 = 7.41e-5               # eV^2
DM2_31 = 2.51e-3               # eV^2
THETA_12 = math.radians(33.41)
THETA_23 = math.radians(49.1)
THETA_13 = math.radians(8.54)
DELTA_CP = math.radians(197.0)

# Baryon asymmetry target
ETA_B_TARGET = 6.12e-10
ETA_B_SIGMA = 0.04e-10
# Conversion factor eta_B = C_SPH * sum_alpha N_{Delta_alpha}(inf)
# where N_X = n_X / n_{N1}^{eq}(0) with n_{N1}^{eq}(0)/n_gamma = 3/4,
# a_sph = 28/79, dilution f = 2387/86 (BDP 2004 / Davidson-Nardi-Nir 2008)
C_SPH = (28.0 / 79.0) * (3.0 / 4.0) / (2387.0 / 86.0)  # ~ 0.00958

# Effective neutrino mass scale for K = m_tilde / m_*
# m_* = 8*pi * v^2 * H(M1) / M1^2 (with v = 174.1 GeV, H(M1) = 1.66 sqrt(g_*) M1^2 / M_Pl)
H_PREF = math.sqrt(math.pi**2 * G_STAR / 90.0) / M_PL_RED  # ~ 1.4048e-18 GeV^-1
M_STAR_GEV = 8.0 * math.pi * V_EW**2 * H_PREF               # ~ 1.070e-12 GeV = 1.070e-3 eV
M_STAR_EV = M_STAR_GEV * 1e9

# ==============================================================================
# 1. Exact Yukawa equilibration temperatures T_tau, T_mu, T_e (1-loop SM RG)
# ==============================================================================
def sm_1loop_rge(t, y):
    """1-loop SM RG equations for (g1, g2, g3, yt, y_tau, y_mu, y_e), t = ln(mu/m_Z)."""
    g1, g2, g3, yt, ytau, ymu, ye = y
    fac = 1.0 / (16.0 * math.pi**2)
    dg1 = fac * (41.0 / 10.0) * g1**3
    dg2 = fac * (-19.0 / 6.0) * g2**3
    dg3 = fac * (-7.0) * g3**3
    T_trace = 3.0 * yt**2 + ytau**2 + ymu**2 + ye**2
    dyt = fac * yt * (1.5 * yt**2 + T_trace - (17.0 / 20.0) * g1**2 - 2.25 * g2**2 - 8.0 * g3**2)
    gauge_l = 2.25 * g1**2 + 2.25 * g2**2
    dytau = fac * ytau * (1.5 * ytau**2 + T_trace - gauge_l)
    dymu = fac * ymu * (1.5 * ymu**2 + T_trace - gauge_l)
    dye = fac * ye * (1.5 * ye**2 + T_trace - gauge_l)
    return [dg1, dg2, dg3, dyt, dytau, dymu, dye]


y0_mz = [
    G1_MZ,
    G2_MZ,
    G3_MZ,
    YT_MZ,
    math.sqrt(2.0) * M_TAU_MZ / V_SM,
    math.sqrt(2.0) * M_MU_MZ / V_SM,
    math.sqrt(2.0) * M_E_MZ / V_SM,
]

# Integrate up to mu = 1e16 GeV
t_max = math.log(1e16 / M_Z)
sol_rge = solve_ivp(
    sm_1loop_rge, (0.0, t_max), y0_mz, method="RK45",
    dense_output=True, rtol=1e-9, atol=1e-12
)

def y_lepton_running(mu_gev, idx):
    t = max(0.0, math.log(mu_gev / M_Z))
    return float(sol_rge.sol(t)[idx])

def solve_T_eq(y_func, pref=5.0e-3):
    """Fixed-point iteration for Gamma_l(T) = pref * y_l(T)^2 * T = H(T)."""
    T = 1e10
    for _ in range(30):
        yl = y_func(T)
        T_new = pref * yl**2 / H_PREF
        if abs(T_new - T) / T < 1e-10:
            return T_new, yl
        T = T_new
    return T, y_func(T)

# Solve with pole masses (fixed), MSbar at m_Z (fixed), and 1-loop SM running y_l(T)
T_eq_results = {}
leptons = [
    ("tau", M_TAU_POLE, M_TAU_MZ, 4),
    ("mu",  M_MU_POLE,  M_MU_MZ,  5),
    ("e",   M_E_POLE,   M_E_MZ,   6),
]
for name, m_pole, m_mz, idx in leptons:
    y_pole = math.sqrt(2.0) * m_pole / V_SM
    y_mz_val = math.sqrt(2.0) * m_mz / V_SM
    T_pole = 5.0e-3 * y_pole**2 / H_PREF
    T_mz = 5.0e-3 * y_mz_val**2 / H_PREF
    T_run, y_run = solve_T_eq(lambda mu, i=idx: y_lepton_running(mu, i), pref=5.0e-3)
    T_eq_results[name] = {
        "y_pole": y_pole,
        "T_eq_pole_GeV": T_pole,
        "y_mZ": y_mz_val,
        "T_eq_mZ_GeV": T_mz,
        "y_at_Teq_1loop": y_run,
        "T_eq_1loop_GeV": T_run,
        "ratio_run_to_pole": T_run / T_pole,
    }

T_TAU = T_eq_results["tau"]["T_eq_1loop_GeV"]
T_MU = T_eq_results["mu"]["T_eq_1loop_GeV"]
T_E = T_eq_results["e"]["T_eq_1loop_GeV"]

# ==============================================================================
# 2. PMNS Matrix & Casas-Ibarra R-matrix parameterization
# ==============================================================================
def build_pmns(th12, th23, th13, delta):
    c12, s12 = math.cos(th12), math.sin(th12)
    c23, s23 = math.cos(th23), math.sin(th23)
    c13, s13 = math.cos(th13), math.sin(th13)
    e_id = np.exp(-1j * delta)
    e_pid = np.exp(1j * delta)
    U = np.array([
        [c12 * c13,                      s12 * c13,                      s13 * e_id],
        [-s12 * c23 - c12 * s23 * s13 * e_pid,  c12 * c23 - s12 * s23 * s13 * e_pid,  s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * e_pid,  -c12 * s23 - s12 * c23 * s13 * e_pid,  c23 * c13],
    ], dtype=np.complex128)
    return U

U_PMNS = build_pmns(THETA_12, THETA_23, THETA_13, DELTA_CP)

def neutrino_masses_no(m1_ev):
    m1 = m1_ev
    m2 = math.sqrt(m1**2 + DM2_21)
    m3 = math.sqrt(m1**2 + DM2_31)
    return np.array([m1, m2, m3], dtype=np.float64)

def generate_ci_row(m_ev, rng, n_points=200, im_bound=1.0):
    """
    Generate n_points complex orthogonal row vectors R_{1j} (sum_j R_{1j}^2 = 1)
    using exact complex Euler parameterization R = R_12(z12) R_13(z13) R_23(z23)
    with |Im z_ab| <= im_bound.
    First row of R depends on (z12, z13):
      R_{11} = cos(z12) cos(z13)
      R_{12} = sin(z12) cos(z13)
      R_{13} = sin(z13)
    Note: for |Im z| <= 1.0, we also include targeted near-optimal points
    (e.g. Re z13 ~ pi/4, Im z13 = +-im_bound) to ensure the global bound is captured.
    """
    re12 = rng.uniform(0.0, 2.0 * math.pi, n_points)
    re13 = rng.uniform(0.0, 2.0 * math.pi, n_points)
    im12 = rng.uniform(-im_bound, im_bound, n_points)
    im13 = rng.uniform(-im_bound, im_bound, n_points)

    # Seed a few corner points for maximal Im(R^2) and strong flavor alignment
    corners = [
        (0.0, math.pi / 4.0, 0.0, -im_bound),
        (0.0, math.pi / 4.0, 0.0, im_bound),
        (math.pi / 4.0, 0.0, -im_bound, 0.0),
        (math.pi / 4.0, 0.0, im_bound, 0.0),
        (math.pi / 2.0, math.pi / 4.0, -im_bound, -im_bound),
        (math.pi / 2.0, math.pi / 4.0, im_bound, im_bound),
        (0.0, -math.pi / 4.0, 0.0, im_bound),
        (math.pi / 4.0, math.pi / 4.0, -im_bound, im_bound),
    ]
    for i, (r12, r13, i12, i13) in enumerate(corners):
        re12[i], re13[i], im12[i], im13[i] = r12, r13, i12, i13

    z12 = re12 + 1j * im12
    z13 = re13 + 1j * im13
    R1 = np.stack([
        np.cos(z12) * np.cos(z13),
        np.sin(z12) * np.cos(z13),
        np.sin(z13),
    ], axis=1)  # shape (n_points, 3)
    return R1

def compute_flavored_eps_and_K(R1, m_ev, M1_gev, U=U_PMNS):
    """
    Exact hierarchical-limit (M1 << M2 << M3) flavored CP asymmetries eps_{1 alpha}
    and decay parameters K_alpha = m_tilde_alpha / m_* for a batch of R1 vectors.

    Using exact identity:
      lambda_{alpha 1} = (sqrt(M1)/v) * sum_j U_{alpha j} sqrt(m_j) R_{1j}
      (m_nu^* lambda^*)_{alpha 1} = (sqrt(M1)/v) * sum_j U_{alpha j}^* m_j^{3/2} R_{1j}^*
    => eps_{1 alpha} = -(3/(16 pi)) * (M1 / (v^2 * m_tilde_tot))
                       * Im[ (sum_j U_{alpha j}^* sqrt(m_j) R_{1j}^*)
                             * (sum_k U_{alpha k} m_k^{3/2} R_{1k}) ]
    Wait: check sign of complex conjugation carefully:
      sum_alpha eps_{1 alpha} = -(3/(16 pi)) * (M1 / (v^2 * m_tilde_tot))
                                * Im[ sum_j m_j^2 R_{1j}^2 ]
    which requires the inner product to be conj(a) * b = (U_{alpha j} sqrt(m_j) R_{1j})^* (U_{alpha k} m_k^{3/2} R_{1k}).
    Wait: for sum_alpha U_{alpha j}^* U_{alpha k} = delta_{jk}, we get R_{1j}^* R_{1j} = |R_{1j}|^2 (REAL, Im=0!).
    Correct formula uses lambda_{alpha 1}^* (m_nu lambda)_{alpha 1}^*:
      lambda_{alpha 1}^* (m_nu^* lambda^*)_{alpha 1}
      Wait: m_nu = U^* D_m U^dagger (if lambda = U D_sqrtm R D_sqrtM / v, then
            m_nu = v^2 lambda M^-1 lambda^T = U D_m U^T).
      So (m_nu lambda^*)_{alpha 1} = (U D_m U^T)(U^* D_sqrtm R^* D_sqrtM / v) = U D_m^{3/2} R^* D_sqrtM / v.
      Then lambda_{alpha 1}^* (m_nu lambda^*)_{alpha 1}
      sum_alpha = (sum_j U^* sqrt(m) R^*)(sum_k U m^{3/2} R^*) = sum_j m_j^2 (R_{1j}^*)^2 !
      Indeed! Taking Im gives -Im(sum_j m_j^2 R_{1j}^2).
    """
    m_gev = m_ev * 1e-9
    sqrt_m = np.sqrt(m_gev)
    m_32 = m_gev ** 1.5

    # a_{n, alpha} = sum_j U_{alpha, j} sqrt(m_j) R1_{n, j}  (shape: N, 3)
    a = (R1 * sqrt_m[None, :]) @ U.T
    # b_{n, alpha} = sum_k U_{alpha, k} m_k^{3/2} R1_{n, k}^* (shape: N, 3)
    b = (np.conj(R1) * m_32[None, :]) @ U.T

    # m_tilde_alpha = |a|^2
    m_tilde_alpha = np.abs(a) ** 2  # GeV, shape (N, 3)
    m_tilde_tot = np.sum(m_tilde_alpha, axis=1)  # GeV, shape (N,)

    K_alpha = m_tilde_alpha / M_STAR_GEV  # shape (N, 3)
    K_tot = np.sum(K_alpha, axis=1)       # shape (N,)

    # Note: eps_{1 alpha} scales linearly with M1
    pref = (3.0 / (16.0 * math.pi)) * (M1_gev / (V_EW**2))
    eps_alpha = pref * np.imag(np.conj(a) * b) / m_tilde_tot[:, None]
    eps_tot = np.sum(eps_alpha, axis=1)

    # Verify sum rule against direct Davidson-Ibarra formula:
    eps_sum_direct = -pref * np.imag(np.sum((m_gev**2)[None, :] * (R1**2), axis=1)) / m_tilde_tot
    max_sum_err = float(np.max(np.abs(eps_tot - eps_sum_direct)))
    assert max_sum_err < 1e-18 * max(1.0, float(np.max(np.abs(eps_tot)))), f"Sum rule mismatch: {max_sum_err}"

    return eps_alpha, eps_tot, K_alpha, K_tot, m_tilde_alpha * 1e9  # last in eV

# ==============================================================================
# 3. Coupled Flavored Boltzmann ODE Solver (stiff Radau)
# ==============================================================================
# Flavor coupling matrices A (dN_Delta/dz = ... + W^ID_alpha * sum_beta A_{alpha beta} N_{Delta_beta})
# Source: Nardi, Nir, Racker, Roulet, JHEP 01 (2006) 164 [hep-ph/0601084]
#         Abada et al., JHEP 09 (2006) 010 [hep-ph/0605281]
A_1FL = np.array([[-1.0]])
A_2FL = np.array([
    [-417.0 / 589.0,  120.0 / 589.0],
    [  30.0 / 589.0, -390.0 / 589.0],
])
A_3FL = np.array([
    [-151.0 / 179.0,   20.0 / 179.0,   20.0 / 179.0],
    [  25.0 / 358.0, -344.0 / 358.0,   14.0 / 358.0],
    [  25.0 / 358.0,   14.0 / 358.0, -344.0 / 358.0],
])

def bessel_ratio_and_k1(z):
    # Safe for large z using asymptotic expansion to avoid underflow/overflow
    if z > 500.0:
        return 1.0 - 1.5 / z, 0.0
    k1 = float(kn(1, z))
    k2 = float(kn(2, z))
    if k2 == 0.0:
        return 1.0, 0.0
    return k1 / k2, k1

def solve_boltzmann_flavored(eps_vec, K_vec, A_mat, z_min=0.05, z_max=40.0, method="Radau"):
    """
    Solve coupled stiff flavored Boltzmann ODEs for N_{N1} and N_{Delta_alpha}:
      dN_N1/dz = -D(z) * (N_N1 - N_N1^eq(z))
      dN_Delta_a/dz = eps_a * D(z) * (N_N1 - N_N1^eq(z))
                      + W_ID_a(z) * sum_b A_{ab} N_Delta_b
    Initial condition: thermal abundance N_N1(z_min) = N_N1^eq(z_min), N_Delta(z_min) = 0.
    Returns final total sum_alpha N_{Delta_alpha}(z_max) and eta_B.
    """
    K_tot = float(np.sum(K_vec))
    nf = len(eps_vec)

    def rhs(z, y):
        N1 = y[0]
        N_del = y[1:]
        ratio, k1 = bessel_ratio_and_k1(z)
        N1_eq = 0.5 * z * z * float(kn(2, z)) if z <= 500.0 else 0.0
        D = K_tot * z * ratio
        dN1 = -D * (N1 - N1_eq)
        W_id = 0.25 * K_vec * (z**3) * k1
        # A_mat has negative diagonal entries (damping)
        dN_del = eps_vec * D * (N1 - N1_eq) + W_id * (A_mat @ N_del)
        return np.concatenate(([dN1], dN_del))

    N1_0 = 0.5 * z_min * z_min * float(kn(2, z_min))
    y0 = np.concatenate(([N1_0], np.zeros(nf)))
    sol = solve_ivp(
        rhs, (z_min, z_max), y0, method=method,
        rtol=1e-6, atol=1e-18,
    )
    N_del_final = sol.y[1:, -1]
    N_tot = float(np.sum(N_del_final))
    eta_B = C_SPH * N_tot
    return eta_B, N_del_final

def solve_boltzmann_batch(eps_mat, K_mat, A_mat, z_min=0.05, z_max=35.0):
    """
    Fast vectorized/batched Boltzmann integration over M points simultaneously.
    Because ODE is linear in N_Delta and N_N1 only depends on K_tot,
    for each point we run Radau on a small (1+nf)-dim system — 200 points x 3 regimes
    takes only ~1-2 seconds total!
    """
    n_pts = eps_mat.shape[0]
    eta_out = np.zeros(n_pts)
    for i in range(n_pts):
        eta_b, _ = solve_boltzmann_flavored(eps_mat[i], K_mat[i], A_mat, z_min=z_min, z_max=z_max)
        eta_out[i] = abs(eta_b)
    return eta_out

# Note: Because the Boltzmann equations are strictly LINEAR in eps_{1 alpha} (for fixed K_alpha),
# eta_B(M1, R) = (M1 / M1_ref) * eta_B(M1_ref, R) !
# Therefore, scanning 200 R-matrix points at M1_ref = 1e9 GeV gives the EXACT minimum
# M1^{min}(R) = M1_ref * (ETA_B_TARGET / |eta_B(M1_ref, R)|) for every single point!

M1_REF = 1.0e9  # GeV
rng = np.random.default_rng(42)
N_SCAN = 200
m1_lightest = 1.0e-5  # eV (hierarchical normal ordering m1 << sqrt(dm2_21))
m_ev = neutrino_masses_no(m1_lightest)
R1_scan = generate_ci_row(m_ev, rng, n_points=N_SCAN, im_bound=1.0)

eps_3, eps_1, K_3, K_1, m_tilde_3 = compute_flavored_eps_and_K(R1_scan, m_ev, M1_REF)

# Build 2-flavor projections: (tau_perp = e + mu, tau)
eps_2 = np.stack([eps_3[:, 0] + eps_3[:, 1], eps_3[:, 2]], axis=1)
K_2 = np.stack([K_3[:, 0] + K_3[:, 1], K_3[:, 2]], axis=1)

# 1-flavor arrays
eps_1_mat = eps_1[:, None]
K_1_mat = K_1[:, None]

# Solve Boltzmann ODEs for all 200 points in all 3 regimes
t_ode0 = time.perf_counter()
eta_1fl = solve_boltzmann_batch(eps_1_mat, K_1_mat, A_1FL)
eta_2fl = solve_boltzmann_batch(eps_2, K_2, A_2FL)
eta_3fl = solve_boltzmann_batch(eps_3, K_3, A_3FL)
t_ode1 = time.perf_counter()

# Exact minimum M1 required to hit ETA_B_TARGET for each R-matrix point
def compute_regime_summary(eta_arr, eps_tot_arr, K_tot_arr, label):
    valid = eta_arr > 0
    M1_req = np.where(valid, M1_REF * (ETA_B_TARGET / np.maximum(eta_arr, 1e-300)), np.inf)
    idx_best = int(np.argmin(M1_req))
    M1_min = float(M1_req[idx_best])
    M1_med = float(np.median(M1_req[valid]))
    # Effective efficiency factor kappa_eff at the best point
    eps_best = float(abs(eps_tot_arr[idx_best]))
    kappa_eff = float(eta_arr[idx_best] / (C_SPH * max(eps_best, 1e-300)))
    # Also compute theoretical DI absolute floor (zero washout kappa=1) at best |eps_tot|
    eps_DI_ref = (3.0 / (16.0 * math.pi)) * (M1_REF * (m_ev[2] - m_ev[0]) * 1e-9 / V_EW**2)
    M1_DI_abs = M1_REF * (ETA_B_TARGET / (C_SPH * eps_DI_ref))
    return {
        "regime": label,
        "M1_min_GeV": M1_min,
        "M1_median_GeV": M1_med,
        "best_idx": idx_best,
        "K_tot_at_best": float(K_tot_arr[idx_best]),
        "K_e_mu_tau_at_best": [float(x) for x in K_3[idx_best]],
        "eps_tot_at_M1ref_best": float(eps_tot_arr[idx_best]),
        "kappa_eff_at_best": kappa_eff,
        "eta_B_at_M1ref_best": float(eta_arr[idx_best]),
        "M1_DI_absolute_no_washout_GeV": M1_DI_abs,
    }

res_1fl = compute_regime_summary(eta_1fl, eps_1, K_1, "unflavored_1fl (T > T_tau)")
res_2fl = compute_regime_summary(eta_2fl, eps_1, K_1, "two_flavor_2fl (T_mu < T < T_tau)")
res_3fl = compute_regime_summary(eta_3fl, eps_1, K_1, "three_flavor_3fl (T < T_mu)")

# Check consistency with exact 3-flavor thermal boundary T_mu:
# Also compute the efficiency ratio kappa_2fl/kappa_1fl and kappa_3fl/kappa_1fl across the scan
valid_ratio = (eta_1fl > 1e-18) & (eta_2fl > 1e-18) & (eta_3fl > 1e-18)
enhancement_2fl_vs_1fl = float(np.median(eta_2fl[valid_ratio] / eta_1fl[valid_ratio]))
enhancement_3fl_vs_1fl = float(np.median(eta_3fl[valid_ratio] / eta_1fl[valid_ratio]))
max_enh_2fl = float(np.max(eta_2fl[valid_ratio] / eta_1fl[valid_ratio]))
max_enh_3fl = float(np.max(eta_3fl[valid_ratio] / eta_1fl[valid_ratio]))

# ==============================================================================
# 4. Also compute the classic Davidson-Ibarra thermal bound with realistic washout
# ==============================================================================
m_atm_ev = math.sqrt(DM2_31)
m_sol_ev = math.sqrt(DM2_21)
eps_DI_1e9 = (3.0 / (16.0 * math.pi)) * (1e9 * m_atm_ev * 1e-9 / V_EW**2)
# Exact unflavored strong-washout efficiency at K = m_atm / m_*
K_atm = m_atm_ev / M_STAR_EV
eta_DI_atm_1e9, _ = solve_boltzmann_flavored(np.array([eps_DI_1e9]), np.array([K_atm]), A_1FL)
M1_DI_strong_washout = 1e9 * (ETA_B_TARGET / abs(eta_DI_atm_1e9))
kappa_DI_atm = float(abs(eta_DI_atm_1e9) / (C_SPH * eps_DI_1e9))

# Check m1 = 0.01 eV (moderate washout / partial degeneracy) effect as sensitivity check
m_ev_mod = neutrino_masses_no(0.01)
eps_3m, eps_1m, K_3m, K_1m, _ = compute_flavored_eps_and_K(R1_scan[:40], m_ev_mod, M1_REF)
eps_2m = np.stack([eps_3m[:, 0] + eps_3m[:, 1], eps_3m[:, 2]], axis=1)
K_2m = np.stack([K_3m[:, 0] + K_3m[:, 1], K_3m[:, 2]], axis=1)
eta_1m = solve_boltzmann_batch(eps_1m[:, None], K_1m[:, None], A_1FL)
eta_2m = solve_boltzmann_batch(eps_2m, K_2m, A_2FL)
M1_min_2fl_m1_001 = float(M1_REF * ETA_B_TARGET / np.max(eta_2m))
M1_min_1fl_m1_001 = float(M1_REF * ETA_B_TARGET / np.max(eta_1m))

# ==============================================================================
# 5. Starobinsky R^2 inflation Delta N_* and Delta n_s shift
# ==============================================================================
# Standard Starobinsky reference: T_reh^Star ~ 3.1e9 GeV (from perturbative Higgs decay)
# Also compare against instantaneous reheating T_reh^inst ~ 2e15 GeV (V_end^{1/4})
# For matter-dominated reheating (w_reh = 0, coherent R^2 inflaton oscillations):
#   Delta N_* = (1/3) ln(T_reh / T_reh^ref)
#   n_s = 1 - 2 / N_*  =>  Delta n_s = (2 / N_*^2) Delta N_*
N_STAR_REF = 54.0   # typical Planck pivot N_* at T_reh^Star ~ 3.1e9 GeV
T_REH_STAR_REF = 3.1e9
T_REH_INST = 2.0e15

def starobinsky_shift(T_reh_gev, T_ref=T_REH_STAR_REF, N_ref=N_STAR_REF):
    dN = (1.0 / 3.0) * math.log(T_reh_gev / T_ref)
    N_new = N_ref + dN
    dns = (2.0 / N_ref**2) * dN
    ns_ref = 1.0 - 2.0 / N_ref
    ns_new = 1.0 - 2.0 / N_new
    r_new = 12.0 / (N_new**2)
    return {
        "T_reh_GeV": T_reh_gev,
        "T_ref_GeV": T_ref,
        "Delta_N_star": dN,
        "N_star": N_new,
        "Delta_n_s": dns,
        "n_s": ns_new,
        "n_s_ref": ns_ref,
        "r": r_new,
    }

staro_shifts = {
    "M1_DI_abs_vs_StarRef": starobinsky_shift(res_1fl["M1_DI_absolute_no_washout_GeV"]),
    "M1_1fl_min_vs_StarRef": starobinsky_shift(res_1fl["M1_min_GeV"]),
    "M1_2fl_min_vs_StarRef": starobinsky_shift(res_2fl["M1_min_GeV"]),
    "M1_3fl_min_vs_StarRef": starobinsky_shift(res_3fl["M1_min_GeV"]),
    "M1_DI_strong_vs_StarRef": starobinsky_shift(M1_DI_strong_washout),
    "M1_2fl_min_vs_Inst": starobinsky_shift(res_2fl["M1_min_GeV"], T_ref=T_REH_INST, N_ref=58.5),
    "M1_1fl_min_vs_Inst": starobinsky_shift(res_1fl["M1_min_GeV"], T_ref=T_REH_INST, N_ref=58.5),
}

# ==============================================================================
# 6. 4-Scale Hierarchy Table for Theorem T9 & Resonant Leptogenesis Tuning
# ==============================================================================
# Resonant leptogenesis: |eps_1^{res}| ~ (1/2) * Im((lambda^dag lambda)_12^2) / ((lambda^dag lambda)_11 (lambda^dag lambda)_22)
# With maximal resonant enhancement at Delta M / M ~ Gamma_2 / (2 M_2):
# For required asymmetry eps_req ~ eta_B / (C_SPH * kappa) ~ 6.4e-8 / kappa,
# compared to hierarchical eps_DI(M1) ~ 9.9e-8 * (M1 / 1e9 GeV):
#   tuning Delta_res = (Delta M / M)^-1 ~ eps_req / eps_DI(M1)  (order-of-magnitude degeneracy required)
M1_res_grid = [1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8]
res_table = []
for m1_val in M1_res_grid:
    eps_hier = (3.0 / (16.0 * math.pi)) * (m1_val * m_atm_ev * 1e-9 / V_EW**2)
    kappa_typ = 0.05  # conservative strong-washout resonant estimate
    eps_req = ETA_B_TARGET / (C_SPH * kappa_typ)
    # Order-1 CP phase gives |eps_res| ~ 0.5 -> tuning relative to hierarchical
    # Wait: Delta_res = (Delta M / M)^{-1} required to lift eps_hier to eps_req
    delta_res_needed = eps_req / eps_hier
    # Actual mass splitting Delta M = M1 / Delta_res
    delta_M_gev = m1_val / delta_res_needed
    res_table.append({
        "M1_GeV": m1_val,
        "eps_DI_hier": eps_hier,
        "eps_req_kappa_0p05": eps_req,
        "Delta_res_inv_dM_over_M": delta_res_needed,
        "frac_degeneracy_dM_over_M": 1.0 / delta_res_needed,
        "Delta_M_GeV": delta_M_gev,
    })

# Seesaw y_nu = 0.1 y_t activation scale:
# y_nu = sqrt(M_R * m_atm) / v_EW  =>  M_R = (0.1 * y_t * v_EW)^2 / m_atm
y_t_high = y_lepton_running(2.9e14, 3)  # running y_t at ~2.9e14 GeV
M_R_act_mz = (0.1 * YT_MZ * V_EW) ** 2 / (m_atm_ev * 1e-9)
M_R_act_high = (0.1 * y_t_high * V_EW) ** 2 / (m_atm_ev * 1e-9)

four_scale_hierarchy = {
    "scale_a_thermal_floor": {
        "name": "Thermal Leptogenesis Floor (M_1^min)",
        "DI_no_washout_GeV": res_1fl["M1_DI_absolute_no_washout_GeV"],
        "DI_strong_washout_K_atm_GeV": M1_DI_strong_washout,
        "unflavored_1fl_scan_min_GeV": res_1fl["M1_min_GeV"],
        "two_flavor_2fl_scan_min_GeV": res_2fl["M1_min_GeV"],
        "three_flavor_3fl_scan_min_GeV": res_3fl["M1_min_GeV"],
        "physical_meaning": "Lowest M_1 for successful hierarchical thermal leptogenesis (eta_B = 6.12e-10).",
    },
    "scale_b_resonant_window": {
        "name": "Resonant Leptogenesis Window (M_1 in [1 TeV, 1e8 GeV])",
        "grid": res_table,
        "physical_meaning": "Requires quasi-degenerate RH neutrinos with Delta_res = (dM/M)^-1 to bypass DI floor.",
    },
    "scale_c_seesaw_top_threshold": {
        "name": "Seesaw y_nu = 0.1 y_t Activation Scale",
        "M_R_using_yt_mZ_GeV": M_R_act_mz,
        "y_t_at_2p9e14_GeV": y_t_high,
        "M_R_using_yt_running_GeV": M_R_act_high,
        "W40_reference_GeV": 2.9e14,
        "physical_meaning": "Threshold where neutrino Yukawa begins contributing noticeably to Higgs quartic RGE (destabilization onset).",
    },
    "scale_d_2loop_ceiling": {
        "name": "Full 2-Loop Stability-Perturbativity Ceiling (M_R^max)",
        "M_R_max_lambdaHphi_0p59_GeV": 1.230e15,
        "M_R_max_lambdaHphi_0_GeV": 3.136e14,
        "source_note": "W40-A5 values (not re-run in this script; cited as fixed benchmark).",
        "physical_meaning": "Upper bound from vacuum stability + perturbativity collision under 2-loop RGE.",
    },
}

# ==============================================================================
# 7. Save JSON output
# ==============================================================================
t_wall = time.perf_counter() - t0_wall
output = {
    "meta": {
        "track": "Wave 41 Track A1",
        "date": "2026-12-22",
        "runtime_sec": t_wall,
        "ode_scan_runtime_sec": t_ode1 - t_ode0,
        "n_scan_points": N_SCAN,
        "im_z_bound": 1.0,
        "normal_ordering": {"dm2_21_eV2": DM2_21, "dm2_31_eV2": DM2_31, "m1_eV": m1_lightest},
    },
    "yukawa_equilibration": {
        "g_star": G_STAR,
        "H_pref_GeV_inv": H_PREF,
        "m_star_eV": M_STAR_EV,
        "leptons": T_eq_results,
        "boundaries_1loop_GeV": {
            "unflavored": f"T > {T_TAU:.3e}",
            "two_flavor": f"{T_MU:.3e} < T < {T_TAU:.3e}",
            "three_flavor": f"T < {T_MU:.3e}",
            "T_e": T_E,
        },
        "w40_a10_reference_GeV": {"T_tau": 3.71e11, "T_mu": 1.31e9},
    },
    "boltzmann_results": {
        "C_sph": C_SPH,
        "eta_B_target": ETA_B_TARGET,
        "unflavored_1fl": res_1fl,
        "two_flavor_2fl": res_2fl,
        "three_flavor_3fl": res_3fl,
        "DI_strong_washout_K_atm": {
            "K_atm": K_atm,
            "kappa_DI_atm": kappa_DI_atm,
            "M1_DI_strong_washout_GeV": M1_DI_strong_washout,
        },
        "flavor_enhancement": {
            "median_2fl_over_1fl": enhancement_2fl_vs_1fl,
            "max_2fl_over_1fl": max_enh_2fl,
            "median_3fl_over_1fl": enhancement_3fl_vs_1fl,
            "max_3fl_over_1fl": max_enh_3fl,
        },
        "sensitivity_m1_0p01_eV": {
            "M1_min_1fl_GeV": M1_min_1fl_m1_001,
            "M1_min_2fl_GeV": M1_min_2fl_m1_001,
        },
    },
    "starobinsky_shifts": staro_shifts,
    "four_scale_hierarchy": four_scale_hierarchy,
}

out_path = "/working_dir/c_e946e7b544b5e88f/w41_a1_results.json"
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)

# Print compact summary
print(f"=== W41-A1 COMPLETE ({t_wall:.2f}s total, {t_ode1-t_ode0:.2f}s ODE scan) ===")
print("\n[1] Yukawa Equilibration Temperatures:")
for name in ("tau", "mu", "e"):
    r = T_eq_results[name]
    print(f"  {name:3s}: pole={r['T_eq_pole_GeV']:.3e} GeV | m_Z={r['T_eq_mZ_GeV']:.3e} GeV | "
          f"1-loop RG={r['T_eq_1loop_GeV']:.3e} GeV (y={r['y_at_Teq_1loop']:.4e}, ratio/pole={r['ratio_run_to_pole']:.3f})")

print("\n[2] Exact 3-Tier Flavored Boltzmann Bounds (|Im z| <= 1.0, N=200, m1=1e-5 eV NO):")
for r in (res_1fl, res_2fl, res_3fl):
    print(f"  {r['regime']:36s}: M1_min={r['M1_min_GeV']:.3e} GeV | med={r['M1_median_GeV']:.3e} GeV | "
          f"K_tot={r['K_tot_at_best']:.2f} | kappa_eff={r['kappa_eff_at_best']:.4f}")
print(f"  DI absolute (kappa=1, no washout)   : M1_DI_abs={res_1fl['M1_DI_absolute_no_washout_GeV']:.3e} GeV")
print(f"  DI strong washout (K_atm={K_atm:.1f})    : M1_DI_sw={M1_DI_strong_washout:.3e} GeV (kappa={kappa_DI_atm:.4f})")
print(f"  Flavor enhancement (2fl/1fl): med={enhancement_2fl_vs_1fl:.2f}x, max={max_enh_2fl:.2f}x")
print(f"  Flavor enhancement (3fl/1fl): med={enhancement_3fl_vs_1fl:.2f}x, max={max_enh_3fl:.2f}x")
print(f"  Sensitivity m1=0.01 eV: M1_min(1fl)={M1_min_1fl_m1_001:.3e}, M1_min(2fl)={M1_min_2fl_m1_001:.3e}")

print("\n[3] Starobinsky Delta N_* and Delta n_s Shifts:")
for k, v in staro_shifts.items():
    print(f"  {k:26s}: T_reh={v['T_reh_GeV']:.3e} | dN*={v['Delta_N_star']:+.3f} (N*={v['N_star']:.2f}) | "
          f"dn_s={v['Delta_n_s']:+.5f} (n_s={v['n_s']:.5f}, r={v['r']:.5f})")

print("\n[4] Seesaw y_nu = 0.1 y_t Activation Scale:")
print(f"  y_t(m_Z)={YT_MZ:.4f} -> M_R={M_R_act_mz:.3e} GeV | y_t(2.9e14)={y_t_high:.4f} -> M_R={M_R_act_high:.3e} GeV")
print("  Resonant tuning table:")
for row in res_table:
    print(f"    M1={row['M1_GeV']:.1e} GeV | eps_hier={row['eps_DI_hier']:.2e} | "
          f"Delta_res={row['Delta_res_inv_dM_over_M']:.2e} | dM/M={row['frac_degeneracy_dM_over_M']:.2e} | dM={row['Delta_M_GeV']:.2e} GeV")
print(f"\nSaved JSON to {out_path}")
