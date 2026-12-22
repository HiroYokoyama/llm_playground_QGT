#!/usr/bin/env python3
"""
Wave 40 Track A1: 3-Flavor Leptogenesis & Resonant Fine-Tuning Audit for Theorem T9.
Self-contained numerical Python/SciPy audit of:
  1. 3-flavor / 2-flavor / 1-flavor Boltzmann equations (hierarchical Type-I seesaw)
  2. Flavored vs unflavored Davidson-Ibarra lower bounds M_1^{flav} vs M_1^{DI}
  3. Starobinsky R^2 reheating shift: T_reh^{min} -> N_* -> (n_s, r)
  4. Resonant leptogenesis Barbieri-Giudice fine-tuning Delta_res = (Delta M / M_1)^{-1}
     across M_1 in [1 TeV, 10^8 GeV] and comparison with W39-A10's 6.6e-14 at 1 TeV
  5. Hierarchical window [M_1^{flav}, M_R^{max} = 1.145e15 GeV] & top-destabilization
     threshold M_R = 2.90e14 GeV
"""

import json
import math
import time
import numpy as np
from scipy.special import kn
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

# =============================================================================
# 1. PHYSICAL CONSTANTS & NORMAL-ORDERING NEUTRINO PARAMETERS
# =============================================================================
V_EW = 174.1036             # Higgs VEV v in GeV (<H^0> = v / sqrt(2) -> 246.22 / sqrt(2))
M_PL = 1.22089e19           # Unreduced Planck mass in GeV
M_P_RED = 2.43536e18        # Reduced Planck mass in GeV
G_STAR = 106.75             # SM relativistic degrees of freedom
Y_TOP_EW = 0.935            # MS-bar top Yukawa at EW scale (reference)
Y_TOP_HIGH = 0.45           # Approximate running top Yukawa around 10^14 GeV

# Neutrino oscillation parameters (Normal Ordering)
DM2_21 = 7.41e-5            # eV^2 (given)
DM2_31 = 2.51e-3            # eV^2 (given)
SIN2_TH12 = 0.303           # NuFIT 5.2 NO
SIN2_TH23 = 0.572           # NuFIT 5.2 NO
SIN2_TH13 = 0.02203         # NuFIT 5.2 NO
DELTA_CP_DEFAULT = np.deg2rad(197.0)  # NuFIT 5.2 NO best fit

# Equilibrium neutrino mass m_* = 16 pi^(5/2) sqrt(g_*) / (3 sqrt(5)) * v^2 / M_Pl
M_STAR_GEV = (16.0 * (np.pi ** 2.5) * np.sqrt(G_STAR) / (3.0 * np.sqrt(5.0))) * (V_EW ** 2) / M_PL
M_STAR_EV = M_STAR_GEV * 1e9

# Baryon asymmetry conversion factor d = a_sph / f = (28/79) * (3/4) / (2387/86)
A_SPH = 28.0 / 79.0
F_DILUTION = 2387.0 / 86.0
D_CONV = A_SPH * 0.75 / F_DILUTION  # ~ 0.9577e-2 (standard BDP/DNN ~ 0.96e-2)

ETA_B_OBS = 6.12e-10
ETA_B_ERR = 0.04e-10

# Flavor coupling matrices A (in basis where N_{l_alpha} = - sum_beta A_{alpha beta} N_{Delta_beta})
# Note: diagonal entries are negative, so +W_alpha * (A @ N_Delta)_alpha damps N_Delta.
A_1FL = np.array([[-1.0]])

# 2-flavor (tau equilibrated, 10^9 < T < 10^12 GeV), basis: (Delta_2 = Delta_e + Delta_mu, Delta_tau)
# Ref: Nardi, Nir, Roulet, Racker (hep-ph/0601084), Eq. (2.11); Davidson, Nardi, Nir (arXiv:0802.2962)
A_2FL = np.array([
    [-417.0 / 589.0, 120.0 / 589.0],
    [  30.0 / 589.0, -390.0 / 589.0],
])

# 3-flavor (mu, tau equilibrated, T < 10^9 GeV), basis: (Delta_e, Delta_mu, Delta_tau)
# Ref: Nardi, Nir, Roulet, Racker (hep-ph/0601084), Eq. (2.12); Davidson, Nardi, Nir (arXiv:0802.2962)
A_3FL = np.array([
    [-151.0 / 179.0,   20.0 / 179.0,   20.0 / 179.0],
    [  25.0 / 358.0, -344.0 / 537.0,   14.0 / 537.0],
    [  25.0 / 358.0,   14.0 / 537.0, -344.0 / 537.0],
])

# =============================================================================
# 2. PMNS MATRIX & CASAS-IBARRA PARAMETERIZATION
# =============================================================================
def pmns_matrix(delta_cp=DELTA_CP_DEFAULT, alpha1=0.0, alpha2=0.0):
    s12 = np.sqrt(SIN2_TH12)
    c12 = np.sqrt(1.0 - SIN2_TH12)
    s23 = np.sqrt(SIN2_TH23)
    c23 = np.sqrt(1.0 - SIN2_TH23)
    s13 = np.sqrt(SIN2_TH13)
    c13 = np.sqrt(1.0 - SIN2_TH13)
    eid = np.exp(-1j * delta_cp)
    eid_p = np.exp(1j * delta_cp)

    U = np.array([
        [c12 * c13, s12 * c13, s13 * eid],
        [-s12 * c23 - c12 * s23 * s13 * eid_p, c12 * c23 - s12 * s23 * s13 * eid_p, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * eid_p, -c12 * s23 - s12 * c23 * s13 * eid_p, c23 * c13],
    ], dtype=np.complex128)
    P = np.diag([np.exp(0.5j * alpha1), np.exp(0.5j * alpha2), 1.0])
    return U @ P


def neutrino_masses_ev(m1_ev):
    m2_ev = np.sqrt(m1_ev ** 2 + DM2_21)
    m3_ev = np.sqrt(m1_ev ** 2 + DM2_31)
    return np.array([m1_ev, m2_ev, m3_ev])


def complex_rot(i, j, omega):
    R = np.eye(3, dtype=np.complex128)
    c = np.cos(omega)
    s = np.sin(omega)
    R[i, i] = c
    R[j, j] = c
    R[i, j] = s
    R[j, i] = -s
    return R


def casas_ibarra_yukawa(m1_ev, M_R, z12, z13, z23, delta_cp=DELTA_CP_DEFAULT, alpha1=0.0, alpha2=0.0):
    """
    Returns 3x3 Yukawa matrix Y_nu in basis where m_nu = -v^2 Y_nu M_R^{-1} Y_nu^T.
    Indices: Y_nu[alpha, i] couples L_alpha to N_i.
    """
    U = pmns_matrix(delta_cp, alpha1, alpha2)
    m_gev = neutrino_masses_ev(m1_ev) * 1e-9
    R = complex_rot(1, 2, z23) @ complex_rot(0, 2, z13) @ complex_rot(0, 1, z12)
    # Orthogonal check: R @ R^T = I
    Y = (1j / V_EW) * (U * np.sqrt(m_gev)[None, :]) @ R.T * np.sqrt(M_R)[None, :]
    return Y


# =============================================================================
# 3. CP ASYMMETRIES (EXACT 1-LOOP COVI-ROULET-VISSANI)
# =============================================================================
def loop_g(x):
    """Exact 1-loop function g(x) = sqrt(x) * [1/(1-x) + 1 - (1+x)*ln((1+x)/x)]."""
    if x > 1e6:
        # Asymptotic expansion to avoid cancellation in ln(1 + 1/x)
        return -1.5 / np.sqrt(x) - 0.5 / (x ** 1.5)
    return np.sqrt(x) * (1.0 / (1.0 - x) + 1.0 - (1.0 + x) * np.log((1.0 + x) / x))


def cp_asymmetries_flavored(Y, M_R):
    """
    Computes exact flavored CP asymmetries eps_{1,alpha} for alpha = e, mu, tau
    and total eps_1 = sum_alpha eps_{1,alpha}.
    """
    H = Y.conj().T @ Y  # H[i,j] = (Y^\dagger Y)_{ij}
    H11 = H[0, 0].real
    eps = np.zeros(3, dtype=np.float64)
    for j in (1, 2):
        xj = (M_R[j] / M_R[0]) ** 2
        gx = loop_g(xj)
        fx = 1.0 / (1.0 - xj)
        for a in range(3):
            term1 = np.imag(Y[a, 0].conj() * Y[a, j] * H[0, j]) * gx
            term2 = np.imag(Y[a, 0].conj() * Y[a, j] * H[j, 0]) * fx
            eps[a] += (term1 + term2)
    eps /= (8.0 * np.pi * H11)
    return eps, float(np.sum(eps))


def decay_parameters(Y, M_R):
    """Returns K_alpha (alpha = e, mu, tau) and total K_1 = sum K_alpha, plus m_tilde in eV."""
    m_tilde_alpha_ev = (np.abs(Y[:, 0]) ** 2) * (V_EW ** 2) / M_R[0] * 1e9
    K_alpha = m_tilde_alpha_ev / M_STAR_EV
    return K_alpha, float(np.sum(K_alpha)), m_tilde_alpha_ev, float(np.sum(m_tilde_alpha_ev))


def davidson_ibarra_bound(M1_gev, m1_ev=0.0):
    m_gev = neutrino_masses_ev(m1_ev) * 1e-9
    return (3.0 / (16.0 * np.pi)) * M1_gev * (m_gev[2] - m_gev[0]) / (V_EW ** 2)


# =============================================================================
# 4. STIFF 3-FLAVOR / 2-FLAVOR / 1-FLAVOR BOLTZMANN SOLVER
# =============================================================================
def n_eq_N1(z):
    if z > 80.0:
        return 0.0
    return 0.5 * (z ** 2) * float(kn(2, z))


def D_rate(z, K):
    if z > 80.0:
        # Asymptotic K_1(z) / K_2(z) -> 1 - 3/(2z)
        return K * z * (1.0 - 1.5 / z)
    return K * z * float(kn(1, z) / kn(2, z))


def W_ID_rate(z, K_alpha):
    if z > 80.0:
        return 0.0
    return 0.25 * K_alpha * (z ** 3) * float(kn(1, z))


def solve_boltzmann(eps_vec, K_vec, A_mat, initial_thermal=True, z0=0.01, zf=50.0, rtol=1e-9, atol=1e-18):
    """
    Solves the coupled stiff Boltzmann equations in z = M_1 / T for N_1 and N_{Delta_alpha}.
    Returns:
      eta_B (float), N_BL_final (float), kappa_eff (float), N_Delta_final (array)
    """
    n_fl = len(eps_vec)
    K_tot = float(np.sum(K_vec))
    eps_tot = float(np.sum(eps_vec))

    def rhs(z, y):
        N1 = y[0]
        ND = y[1:]
        neq = n_eq_N1(z)
        D = D_rate(z, K_tot)
        dN1 = -D * (N1 - neq)
        # Washout term: + W_alpha^{ID}(z) * (A @ N_Delta)_alpha  (since A has negative diagonal)
        W_vec = np.array([W_ID_rate(z, Ka) for Ka in K_vec])
        AN = A_mat @ ND
        dND = -eps_vec * D * (N1 - neq) + W_vec * AN
        return np.concatenate(([dN1], dND))

    y0 = np.zeros(1 + n_fl, dtype=np.float64)
    y0[0] = n_eq_N1(z0) if initial_thermal else 0.0

    sol = solve_ivp(
        rhs,
        (z0, zf),
        y0,
        method="Radau",
        rtol=rtol,
        atol=atol,
        max_step=1.0,
    )
    ND_final = sol.y[1:, -1]
    N_BL_final = float(np.sum(ND_final))
    eta_B = D_CONV * N_BL_final
    kappa_eff = (-N_BL_final / eps_tot) if abs(eps_tot) > 1e-30 else 0.0
    return eta_B, N_BL_final, kappa_eff, ND_final


def bdp_analytic_efficiency(K):
    """Classic Buchmüller-Di Bari-Plümacher (hep-ph/0401240) analytic fit for thermal initial N1."""
    zB = 2.0 + 4.0 * (K ** 0.13) * np.exp(-2.5 / K) if K > 1e-4 else 2.0
    return (2.0 / (K * zB)) * (1.0 - np.exp(-0.5 * K * zB)) if K > 1e-4 else 1.0


# Precompute graded z grid for fast Crank-Nicolson scan (exact Radau used for verification)
_Z_GRID = np.unique(np.concatenate([
    np.geomspace(0.01, 0.5, 40),
    np.linspace(0.5, 10.0, 100),
    np.geomspace(10.0, 50.0, 40),
]))
_NEQ_GRID = np.array([n_eq_N1(z) for z in _Z_GRID])
_K1_K2_RATIO = np.array([
    (1.0 - 1.5 / z) if z > 80.0 else float(kn(1, z) / kn(2, z))
    for z in _Z_GRID
])
_W_UNIT_GRID = np.array([
    0.0 if z > 80.0 else 0.25 * (z ** 3) * float(kn(1, z))
    for z in _Z_GRID
])
_I_CACHE = {1: np.eye(1), 2: np.eye(2), 3: np.eye(3)}


def solve_boltzmann_fast(eps_vec, K_vec, A_mat, initial_thermal=True):
    """
    Fast Crank-Nicolson (trapezoidal) solver for the coupled stiff Boltzmann ODEs.
    Returns (eta_B, N_BL_final, kappa_eff, ND_final).
    Validated against scipy.integrate.solve_ivp('Radau') at all final minima.
    """
    n_fl = len(eps_vec)
    I_mat = _I_CACHE[n_fl]
    K_tot = float(np.sum(K_vec))
    eps_tot = float(np.sum(eps_vec))

    N1 = _NEQ_GRID[0] if initial_thermal else 0.0
    ND = np.zeros(n_fl, dtype=np.float64)

    for i in range(len(_Z_GRID) - 1):
        z0, z1 = _Z_GRID[i], _Z_GRID[i + 1]
        dz = z1 - z0
        half_dz = 0.5 * dz

        D0 = K_tot * z0 * _K1_K2_RATIO[i]
        D1 = K_tot * z1 * _K1_K2_RATIO[i + 1]
        neq0, neq1 = _NEQ_GRID[i], _NEQ_GRID[i + 1]

        # Exact Crank-Nicolson step for scalar N1
        N1_new = (N1 * (1.0 - half_dz * D0) + half_dz * (D0 * neq0 + D1 * neq1)) / (1.0 + half_dz * D1)
        src0 = -D0 * (N1 - neq0)
        src1 = -D1 * (N1_new - neq1)
        src_avg = half_dz * (src0 + src1) * eps_vec

        # Matrix step for ND: (I - h/2 M1) ND_new = (I + h/2 M0) ND + src_avg
        # where M = diag(W) @ A
        M0 = (K_vec * _W_UNIT_GRID[i])[:, None] * A_mat
        M1 = (K_vec * _W_UNIT_GRID[i + 1])[:, None] * A_mat
        rhs = (I_mat + half_dz * M0) @ ND + src_avg
        ND = np.linalg.solve(I_mat - half_dz * M1, rhs)
        N1 = N1_new

    N_BL_final = float(np.sum(ND))
    eta_B = D_CONV * N_BL_final
    kappa_eff = (-N_BL_final / eps_tot) if abs(eps_tot) > 1e-30 else 0.0
    return eta_B, N_BL_final, kappa_eff, ND


def solve_all_regimes_fast(eps3, K3, initial_thermal=True):
    eps1 = np.array([np.sum(eps3)])
    K1 = np.array([np.sum(K3)])
    eps2 = np.array([eps3[0] + eps3[1], eps3[2]])
    K2 = np.array([K3[0] + K3[1], K3[2]])
    eta1, nbl1, kap1, _ = solve_boltzmann_fast(eps1, K1, A_1FL, initial_thermal=initial_thermal)
    eta2, nbl2, kap2, _ = solve_boltzmann_fast(eps2, K2, A_2FL, initial_thermal=initial_thermal)
    eta3, nbl3, kap3, _ = solve_boltzmann_fast(eps3, K3, A_3FL, initial_thermal=initial_thermal)
    return {
        "1fl": {"eta_B": eta1, "N_BL": nbl1, "kappa_eff": kap1},
        "2fl": {"eta_B": eta2, "N_BL": nbl2, "kappa_eff": kap2},
        "3fl": {"eta_B": eta3, "N_BL": nbl3, "kappa_eff": kap3},
    }


def solve_all_regimes(eps3, K3, initial_thermal=True):
    """Evaluates 1-flavor, 2-flavor, and 3-flavor Boltzmann equations with exact Radau ODE solver."""
    eps1 = np.array([np.sum(eps3)])
    K1 = np.array([np.sum(K3)])

    eps2 = np.array([eps3[0] + eps3[1], eps3[2]])
    K2 = np.array([K3[0] + K3[1], K3[2]])

    eta1, nbl1, kap1, _ = solve_boltzmann(eps1, K1, A_1FL, initial_thermal=initial_thermal)
    eta2, nbl2, kap2, _ = solve_boltzmann(eps2, K2, A_2FL, initial_thermal=initial_thermal)
    eta3, nbl3, kap3, _ = solve_boltzmann(eps3, K3, A_3FL, initial_thermal=initial_thermal)
    return {
        "1fl": {"eta_B": eta1, "N_BL": nbl1, "kappa_eff": kap1},
        "2fl": {"eta_B": eta2, "N_BL": nbl2, "kappa_eff": kap2},
        "3fl": {"eta_B": eta3, "N_BL": nbl3, "kappa_eff": kap3},
    }


# =============================================================================
# 5. CASAS-IBARRA SCAN FOR EXACT M_1^{flav} vs M_1^{DI}
# =============================================================================
def run_ci_scan(im_bound=1.0, n_samples=1500, seed=42, m1_grid=None):
    rng = np.random.default_rng(seed)
    if m1_grid is None:
        m1_grid = [0.0, 1e-4, 1e-3, 5e-3, 1e-2, 0.03, 0.05]

    M1_ref = 1.0e9
    M_R_ref = np.array([M1_ref, 1.0e12, 1.0e14])  # hierarchical M1 << M2 << M3

    best_results = {
        "im_bound": im_bound,
        "M_R_ref": M_R_ref.tolist(),
        "by_m1": {},
        "global_min": {
            "1fl_thermal": {"M1_min": float("inf")},
            "2fl_thermal": {"M1_min": float("inf")},
            "3fl_thermal": {"M1_min": float("inf")},
            "1fl_zero": {"M1_min": float("inf")},
            "2fl_zero": {"M1_min": float("inf")},
            "3fl_zero": {"M1_min": float("inf")},
        },
    }

    for m1_ev in m1_grid:
        best_m1 = {
            k: {"M1_min": float("inf"), "K_tot": None, "m_tilde_ev": None, "eps1": None, "eps3": None, "K3": None, "kappa_eff": None}
            for k in ["1fl_thermal", "2fl_thermal", "3fl_thermal", "1fl_zero", "2fl_zero", "3fl_zero"]
        }

        for _ in range(n_samples):
            x12, x13, x23 = rng.uniform(0.0, 2.0 * np.pi, size=3)
            y12, y13, y23 = rng.uniform(-im_bound, im_bound, size=3)
            delta_cp = rng.uniform(0.0, 2.0 * np.pi)
            alpha1, alpha2 = rng.uniform(0.0, 2.0 * np.pi, size=2)

            Y = casas_ibarra_yukawa(
                m1_ev, M_R_ref,
                x12 + 1j * y12, x13 + 1j * y13, x23 + 1j * y23,
                delta_cp, alpha1, alpha2,
            )
            eps3, eps1 = cp_asymmetries_flavored(Y, M_R_ref)
            K3, K_tot, mt3, mt_tot = decay_parameters(Y, M_R_ref)

            # Skip numerically trivial points
            if max(abs(eps3)) < 1e-18:
                continue

            for init_tag, is_th in [("thermal", True), ("zero", False)]:
                res = solve_all_regimes_fast(eps3, K3, initial_thermal=is_th)
                for reg in ("1fl", "2fl", "3fl"):
                    eta_abs = abs(res[reg]["eta_B"])
                    if eta_abs <= 1e-30:
                        continue
                    M1_req = M1_ref * (ETA_B_OBS / eta_abs)
                    key = f"{reg}_{init_tag}"
                    if M1_req < best_m1[key]["M1_min"]:
                        best_m1[key] = {
                            "M1_min": float(M1_req),
                            "K_tot": float(K_tot),
                            "m_tilde_ev": float(mt_tot),
                            "eps1_at_ref": float(eps1),
                            "eps3_at_ref": [float(v) for v in eps3],
                            "K3": [float(v) for v in K3],
                            "kappa_eff": float(res[reg]["kappa_eff"]),
                            "params": {
                                "m1_ev": float(m1_ev),
                                "z12": [float(x12), float(y12)],
                                "z13": [float(x13), float(y13)],
                                "z23": [float(x23), float(y23)],
                                "delta_cp": float(delta_cp),
                                "alpha1": float(alpha1),
                                "alpha2": float(alpha2),
                            },
                        }

        best_results["by_m1"][f"{m1_ev:.1e}"] = best_m1
        for key in best_m1:
            if best_m1[key]["M1_min"] < best_results["global_min"][key]["M1_min"]:
                best_results["global_min"][key] = best_m1[key]

    return best_results


def refine_minimum(seed_record, reg, initial_thermal=True, im_bound=1.0):
    """Local Nelder-Mead refinement around the best random-scan point to tighten M1_min."""
    p = seed_record["params"]
    m1_ev = p["m1_ev"]
    M1_ref = 1.0e9
    M_R_ref = np.array([M1_ref, 1.0e12, 1.0e14])

    x0 = np.array([
        p["z12"][0], p["z12"][1],
        p["z13"][0], p["z13"][1],
        p["z23"][0], p["z23"][1],
        p["delta_cp"], p["alpha1"], p["alpha2"],
    ])

    def objective(x):
        y12, y13, y23 = x[1], x[3], x[5]
        if max(abs(y12), abs(y13), abs(y23)) > im_bound:
            return 1e30
        Y = casas_ibarra_yukawa(
            m1_ev, M_R_ref,
            x[0] + 1j * y12, x[2] + 1j * y13, x[4] + 1j * y23,
            x[6], x[7], x[8],
        )
        eps3, eps1 = cp_asymmetries_flavored(Y, M_R_ref)
        K3, K_tot, _, _ = decay_parameters(Y, M_R_ref)
        if reg == "1fl":
            eta, _, _, _ = solve_boltzmann_fast(np.array([eps1]), np.array([K_tot]), A_1FL, initial_thermal=initial_thermal)
        elif reg == "2fl":
            eta, _, _, _ = solve_boltzmann_fast(np.array([eps3[0] + eps3[1], eps3[2]]), np.array([K3[0] + K3[1], K3[2]]), A_2FL, initial_thermal=initial_thermal)
        else:
            eta, _, _, _ = solve_boltzmann_fast(eps3, K3, A_3FL, initial_thermal=initial_thermal)
        if abs(eta) < 1e-30:
            return 1e30
        return M1_ref * (ETA_B_OBS / abs(eta))

    opt = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e5})
    x = opt.x
    Y = casas_ibarra_yukawa(
        m1_ev, M_R_ref,
        x[0] + 1j * x[1], x[2] + 1j * x[3], x[4] + 1j * x[5],
        x[6], x[7], x[8],
    )
    eps3, eps1 = cp_asymmetries_flavored(Y, M_R_ref)
    K3, K_tot, mt3, mt_tot = decay_parameters(Y, M_R_ref)
    res_fast = solve_all_regimes_fast(eps3, K3, initial_thermal=initial_thermal)[reg]
    res = solve_all_regimes(eps3, K3, initial_thermal=initial_thermal)[reg]
    M1_req = M1_ref * (ETA_B_OBS / abs(res["eta_B"]))
    return {
        "M1_min": float(M1_req),
        "m1_ev": float(m1_ev),
        "K_tot": float(K_tot),
        "m_tilde_ev": float(mt_tot),
        "eps1_at_ref": float(eps1),
        "eps3_at_ref": [float(v) for v in eps3],
        "K3": [float(v) for v in K3],
        "kappa_eff": float(res["kappa_eff"]),
        "radau_vs_cn_rel_diff": float((res["eta_B"] - res_fast["eta_B"]) / res["eta_B"]),
        "eps_DI_at_M1_min": float(davidson_ibarra_bound(M1_req, m1_ev)),
        "max_abs_im_z": float(max(abs(x[1]), abs(x[3]), abs(x[5]))),
        "im_z": [float(x[1]), float(x[3]), float(x[5])],
    }


# =============================================================================
# 6. STAROBINSKY R^2 REHEATING SHIFT (T_reh -> N_* -> n_s, r)
# =============================================================================
def starobinsky_observables(T_reh_gev, N_star_ref=56.0, T_ref_gev=1.0e9):
    """
    Starobinsky R^2 inflation with matter-dominated scalaron reheating (w_reh = 0).
    Using exact differential scaling Delta N_* = (1/3) ln(T_reh / T_ref)
    and standard Starobinsky slow-roll relations:
      n_s = 1 - 2/N_*,  r = 12/N_*^2
    Also computes the full Liddle-Leach formula for cross-check:
      M_scalaron ~ 1.3e-5 M_P_red => V_*^(1/4) ~ 7.9e15 GeV, rho_end^(1/4) ~ 6.0e15 GeV.
    """
    # Exact Liddle-Leach (k_* = 0.05 Mpc^-1, ln(k_*/a0 H0) ~ 5.4, g_* = 106.75)
    # N_* = 66.89 - 5.4 - 1/4 ln(M_P^4 / V_*) - 1/12 ln(rho_end / rho_reh)
    V_star_14 = 7.9e15
    rho_end_14 = 6.0e15
    rho_reh_14 = (np.pi ** 2 * G_STAR / 30.0) ** 0.25 * T_reh_gev
    N_LL = (
        66.89
        - 5.40
        - np.log(M_P_RED / V_star_14)
        - (1.0 / 3.0) * np.log(rho_end_14 / rho_reh_14)
    )
    N_rel = N_star_ref + (1.0 / 3.0) * np.log(T_reh_gev / T_ref_gev)
    ns_rel = 1.0 - 2.0 / N_rel
    r_rel = 12.0 / (N_rel ** 2)
    ns_LL = 1.0 - 2.0 / N_LL
    r_LL = 12.0 / (N_LL ** 2)
    return {
        "T_reh_gev": float(T_reh_gev),
        "N_star_ref56": float(N_rel),
        "ns_ref56": float(ns_rel),
        "r_ref56": float(r_rel),
        "N_star_LL": float(N_LL),
        "ns_LL": float(ns_LL),
        "r_LL": float(r_LL),
    }


# =============================================================================
# 7. RESONANT LEPTOGENESIS & BARBIERI-GIUDICE FINE-TUNING
# =============================================================================
def resonant_leptogenesis_audit(M1_values_gev=None):
    """
    Computes exact Pilaftsis-Underwood resonant leptogenesis fine-tuning:
      Delta_res = (Delta M / M_1)^{-1}
    across M_1 in [1 TeV, 10^8 GeV] for:
      - Benchmark A (typical NO strong washout): m_tilde_1 = m_tilde_2 = m_atm = 0.0501 eV
      - Benchmark B (optimal intermediate washout): m_tilde_1 = m_tilde_2 = m_* = 1.08e-3 eV
      - Benchmark C (solar scale): m_tilde_1 = m_tilde_2 = m_sol = 8.61e-3 eV
    Compares explicitly against W39-A10's Delta M / M ~ 6.6e-14 at 1 TeV.
    """
    if M1_values_gev is None:
        M1_values_gev = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8]

    m_atm_ev = np.sqrt(DM2_31)
    m_sol_ev = np.sqrt(DM2_21)
    benchmarks = {
        "atm_0.050eV": m_atm_ev,
        "sol_0.0086eV": m_sol_ev,
        "m_star_0.00108eV": M_STAR_EV,
    }

    results = {}
    for bname, m_ev in benchmarks.items():
        K = m_ev / M_STAR_EV
        # For two quasi-degenerate RHNs (N1 + N2 both contributing), total washout uses K_tot = 2*K
        # or single-flavor effective efficiency kappa(K_tot) with 2 species.
        # Compute exact Boltzmann efficiency at z_f = 50 for K_eff = 2*K (resonant sum)
        _, _, kappa_2K, _ = solve_boltzmann(np.array([1.0]), np.array([2.0 * K]), A_1FL, initial_thermal=True)
        # Note: in resonant regime, both N1 and N2 contribute => factor of 2 in N_BL (or same with K_tot = 2*K)
        # eps_req needed per species so that d * (2 * eps_req) * kappa(2K) = eta_B
        # (conservatively we also report single-species d * eps_req * kappa(K) = eta_B)
        _, _, kappa_1K, _ = solve_boltzmann(np.array([1.0]), np.array([K]), A_1FL, initial_thermal=True)
        eps_req_1 = ETA_B_OBS / (D_CONV * kappa_1K)
        eps_req_2 = ETA_B_OBS / (D_CONV * 2.0 * kappa_2K)

        rows = []
        for M1 in M1_values_gev:
            m_gev = m_ev * 1e-9
            # Tree-level decay width: Gamma_N2 = (Y^dag Y)_22 * M2 / (8 pi) = m_tilde_2 * M2^2 / (8 pi v^2)
            gamma_over_M = (m_gev * M1) / (8.0 * np.pi * (V_EW ** 2))
            # Exact Pilaftsis-Underwood peak condition: Delta M = Gamma_N2 / 2
            delta_M_peak = 0.5 * gamma_over_M

            # Solving eps_1^res = sin(phi) * (Delta M * Gamma / 2) / (Delta M^2 + Gamma^2 / 4) = eps_req
            # Assuming maximal CP phase sin(phi) = 1, solve quadratic for the LARGER (less fine-tuned) root:
            #   eps_req * x^2 - (gamma_over_M / 2) * x + eps_req * (gamma_over_M / 2)^2 = 0
            #   where x = Delta M / M_1
            if eps_req_1 <= 1.0:
                disc = 1.0 - eps_req_1 ** 2
                dM_over_M_1 = (gamma_over_M / (2.0 * eps_req_1)) * (1.0 + np.sqrt(max(disc, 0.0)))
                delta_res_1 = 1.0 / dM_over_M_1
            else:
                dM_over_M_1 = None
                delta_res_1 = None

            if eps_req_2 <= 1.0:
                disc2 = 1.0 - eps_req_2 ** 2
                dM_over_M_2 = (gamma_over_M / (2.0 * eps_req_2)) * (1.0 + np.sqrt(max(disc2, 0.0)))
                delta_res_2 = 1.0 / dM_over_M_2
            else:
                dM_over_M_2 = None
                delta_res_2 = None

            rows.append({
                "M1_gev": float(M1),
                "Gamma_over_M": float(gamma_over_M),
                "dM_over_M_peak": float(delta_M_peak),
                "Delta_res_peak": float(1.0 / delta_M_peak),
                "dM_over_M_req_1N": float(dM_over_M_1) if dM_over_M_1 is not None else None,
                "Delta_res_req_1N": float(delta_res_1) if delta_res_1 is not None else None,
                "dM_over_M_req_2N": float(dM_over_M_2) if dM_over_M_2 is not None else None,
                "Delta_res_req_2N": float(delta_res_2) if delta_res_2 is not None else None,
            })

        results[bname] = {
            "m_tilde_ev": float(m_ev),
            "K": float(K),
            "kappa_1K": float(kappa_1K),
            "kappa_2K": float(kappa_2K),
            "eps_req_1N": float(eps_req_1),
            "eps_req_2N": float(eps_req_2),
            "rows": rows,
        }
    return results


# =============================================================================
# 8. HIERARCHICAL WINDOW & TOP-DESTABILIZATION CHECK
# =============================================================================
def yukawa_window_check(M1_flav_gev):
    m3_gev = np.sqrt(DM2_31) * 1e-9
    M_R_max = 1.145e15
    M_R_top10 = 2.90e14

    def y_nu_of_MR(MR):
        return float(np.sqrt(m3_gev * MR) / V_EW)

    y_max = y_nu_of_MR(M_R_max)
    y_top10 = y_nu_of_MR(M_R_top10)
    y_flav = y_nu_of_MR(M1_flav_gev)

    return {
        "M1_flav_gev": float(M1_flav_gev),
        "M_R_top10_gev": M_R_top10,
        "M_R_max_gev": M_R_max,
        "log10_width_full": float(np.log10(M_R_max / M1_flav_gev)),
        "log10_width_safe": float(np.log10(M_R_top10 / M1_flav_gev)),
        "y_nu_at_M1_flav": y_flav,
        "y_nu_at_2.90e14": y_top10,
        "y_nu_at_1.145e15": y_max,
        "y_nu_sq_ratio_topEW_at_2.90e14": float((y_top10 / Y_TOP_EW) ** 2),
        "y_nu_sq_ratio_topHigh_at_2.90e14": float((y_top10 / Y_TOP_HIGH) ** 2),
        "y_nu_4_ratio_topEW_at_2.90e14": float((y_top10 / Y_TOP_EW) ** 4),
        "y_nu_4_ratio_topHigh_at_2.90e14": float((y_top10 / Y_TOP_HIGH) ** 4),
        "y_nu_4_ratio_topEW_at_1.145e15": float((y_max / Y_TOP_EW) ** 4),
        "y_nu_4_ratio_topHigh_at_1.145e15": float((y_max / Y_TOP_HIGH) ** 4),
    }


def main():
    t0 = time.time()
    print("=== Wave 40 Track A1: 3-Flavor Leptogenesis & Resonant Fine-Tuning Audit ===")
    print(f"m_* = {M_STAR_EV:.4e} eV | d = {D_CONV:.5e} | eta_B_obs = {ETA_B_OBS:.2e}")
    print(f"m_2 = {np.sqrt(DM2_21):.5e} eV | m_3 = {np.sqrt(DM2_31):.5e} eV")

    # 1. Sanity check: 1-flavor Boltzmann efficiency vs BDP analytic fit
    bdp_check = []
    for K in [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]:
        _, _, kap_num, _ = solve_boltzmann(np.array([1.0]), np.array([K]), A_1FL, initial_thermal=True)
        kap_bdp = bdp_analytic_efficiency(K)
        bdp_check.append({
            "K": K,
            "kappa_num": float(kap_num),
            "kappa_bdp": float(kap_bdp),
            "rel_diff": float((kap_num - kap_bdp) / kap_bdp),
        })
    print("\n[1] Boltzmann vs BDP analytic efficiency check (1-flavor thermal):")
    for r in bdp_check:
        print(f"  K={r['K']:5.1f}  kappa_num={r['kappa_num']:.5f}  kappa_bdp={r['kappa_bdp']:.5f}  rel={r['rel_diff']:+.2%}")

    # 2. Casas-Ibarra scan with |Im z| <= 1.0 (as requested)
    print("\n[2] Running Casas-Ibarra scan (|Im z| <= 1.0, 200 samples x 7 m_1 values)...", flush=True)
    scan_im1 = run_ci_scan(im_bound=1.0, n_samples=200, seed=42)

    print("\n[3] Refining global minima (|Im z| <= 1.0) via Nelder-Mead...", flush=True)
    refined_im1 = {}
    for key in ["1fl_thermal", "2fl_thermal", "3fl_thermal", "1fl_zero", "2fl_zero", "3fl_zero"]:
        reg, init_tag = key.split("_")
        is_th = (init_tag == "thermal")
        refined_im1[key] = refine_minimum(scan_im1["global_min"][key], reg, initial_thermal=is_th, im_bound=1.0)
        r = refined_im1[key]
        print(
            f"  {key:12s}: M1_min = {r['M1_min']:.3e} GeV  "
            f"(m1={r['m1_ev']:.1e} eV, K={r['K_tot']:.2f}, kappa={r['kappa_eff']:.4f}, "
            f"max|Im z|={r['max_abs_im_z']:.3f}, CN_err={r['radau_vs_cn_rel_diff']:+.3%})",
            flush=True,
        )

    # 3. Also run a brief unconstrained/wide check (|Im z| <= 3.0) to compare against true DI limit
    print("\n[4] Running wide Casas-Ibarra check (|Im z| <= 3.0, 100 samples x 5 m_1 values)...", flush=True)
    scan_im3 = run_ci_scan(im_bound=3.0, n_samples=100, seed=123, m1_grid=[0.0, 1e-3, 1e-2, 0.03, 0.05])
    refined_im3 = {}
    for key in ["1fl_thermal", "2fl_thermal", "3fl_thermal"]:
        reg, init_tag = key.split("_")
        refined_im3[key] = refine_minimum(scan_im3["global_min"][key], reg, initial_thermal=True, im_bound=3.0)
        r = refined_im3[key]
        print(
            f"  {key:12s} (|Im z|<=3): M1_min = {r['M1_min']:.3e} GeV  "
            f"(m1={r['m1_ev']:.1e} eV, K={r['K_tot']:.2f}, kappa={r['kappa_eff']:.4f}, "
            f"max|Im z|={r['max_abs_im_z']:.3f}, CN_err={r['radau_vs_cn_rel_diff']:+.3%})",
            flush=True,
        )

    # 4. Flavor enhancement factor & Starobinsky reheating shift
    M1_unfl = refined_im1["1fl_thermal"]["M1_min"]
    M1_2fl = refined_im1["2fl_thermal"]["M1_min"]
    M1_3fl = refined_im1["3fl_thermal"]["M1_min"]
    M1_flav_min = min(M1_2fl, M1_3fl)

    # Standard thermal leptogenesis requires T_reh >= M1 (or T_reh >= M1/z_B ~ M1/5 in strong washout)
    star_unfl = starobinsky_observables(M1_unfl, N_star_ref=56.0, T_ref_gev=M1_unfl)
    star_2fl = starobinsky_observables(M1_2fl, N_star_ref=56.0, T_ref_gev=M1_unfl)
    star_3fl = starobinsky_observables(M1_3fl, N_star_ref=56.0, T_ref_gev=M1_unfl)
    star_1e9 = starobinsky_observables(1.0e9, N_star_ref=56.0, T_ref_gev=M1_unfl)

    print("\n[5] Starobinsky R^2 reheating shift (relative to M1_unfl = {:.3e} GeV, N_*=56.0):".format(M1_unfl))
    for label, s in [("1fl (M1_DI)", star_unfl), ("2fl (M1_2fl)", star_2fl), ("3fl (M1_3fl)", star_3fl), ("T_reh=1e9", star_1e9)]:
        print(
            f"  {label:14s}: T_reh={s['T_reh_gev']:.3e} GeV  "
            f"N_*={s['N_star_ref56']:.3f}  n_s={s['ns_ref56']:.6f}  r={s['r_ref56']:.5f}  "
            f"(LL: N_*={s['N_star_LL']:.3f}, n_s={s['ns_LL']:.6f})"
        )

    # 5. Resonant leptogenesis audit
    print("\n[6] Resonant leptogenesis fine-tuning Delta_res = (Delta M / M_1)^{-1}:")
    res_audit = resonant_leptogenesis_audit()
    for bname in ["atm_0.050eV", "m_star_0.00108eV"]:
        b = res_audit[bname]
        print(f"  Benchmark {bname} (K={b['K']:.2f}, kappa_1K={b['kappa_1K']:.4f}, eps_req_1N={b['eps_req_1N']:.3e}):")
        for row in b["rows"]:
            print(
                f"    M1={row['M1_gev']:.0e} GeV | Gamma/M={row['Gamma_over_M']:.3e} | "
                f"peak dM/M={row['dM_over_M_peak']:.3e} (Delta={row['Delta_res_peak']:.2e}) | "
                f"req dM/M(1N)={row['dM_over_M_req_1N']:.3e} (Delta={row['Delta_res_req_1N']:.2e}) | "
                f"req dM/M(2N)={row['dM_over_M_req_2N']:.3e} (Delta={row['Delta_res_req_2N']:.2e})"
            )

    # 6. Hierarchical window & top destabilization
    win = yukawa_window_check(M1_flav_min)
    print("\n[7] Hierarchical Window & Top-Destabilization Threshold:")
    print(f"  M1_flav = {win['M1_flav_gev']:.3e} GeV | M_R_top10 = {win['M_R_top10_gev']:.2e} GeV | M_R_max = {win['M_R_max_gev']:.3e} GeV")
    print(f"  Window width (full): {win['log10_width_full']:.2f} decades | (safe < 2.90e14): {win['log10_width_safe']:.2f} decades")
    print(f"  y_nu(M1_flav) = {win['y_nu_at_M1_flav']:.4e} | y_nu(2.90e14) = {win['y_nu_at_2.90e14']:.4f} | y_nu(1.145e15) = {win['y_nu_at_1.145e15']:.4f}")
    print(f"  (y_nu / y_t_EW)^2 at 2.90e14 = {win['y_nu_sq_ratio_topEW_at_2.90e14']:.4f} | (y_nu / y_t_high)^2 = {win['y_nu_sq_ratio_topHigh_at_2.90e14']:.4f}")
    print(f"  (y_nu / y_t_EW)^4 at 2.90e14 = {win['y_nu_4_ratio_topEW_at_2.90e14']:.5f} | (y_nu / y_t_high)^4 = {win['y_nu_4_ratio_topHigh_at_2.90e14']:.4f}")

    # Save JSON artifact
    output = {
        "metadata": {
            "track": "Wave 40 Track A1",
            "date": "2026-12-22",
            "v_ew_gev": V_EW,
            "m_pl_gev": M_PL,
            "m_star_ev": M_STAR_EV,
            "d_conv": D_CONV,
            "eta_b_obs": ETA_B_OBS,
            "eta_b_err": ETA_B_ERR,
            "dm2_21_ev2": DM2_21,
            "dm2_31_ev2": DM2_31,
            "sin2_th12": SIN2_TH12,
            "sin2_th23": SIN2_TH23,
            "sin2_th13": SIN2_TH13,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "bdp_validation": bdp_check,
        "scan_im1_refined": refined_im1,
        "scan_im1_by_m1_summary": {
            m1k: {k: v["M1_min"] for k, v in md.items()}
            for m1k, md in scan_im1["by_m1"].items()
        },
        "scan_im3_refined": refined_im3,
        "starobinsky_shift": {
            "unflavored": star_unfl,
            "2fl": star_2fl,
            "3fl": star_3fl,
            "ref_1e9": star_1e9,
            "delta_N_star_2fl_vs_1fl": float(star_2fl["N_star_ref56"] - star_unfl["N_star_ref56"]),
            "delta_ns_2fl_vs_1fl": float(star_2fl["ns_ref56"] - star_unfl["ns_ref56"]),
            "delta_N_star_3fl_vs_1fl": float(star_3fl["N_star_ref56"] - star_unfl["N_star_ref56"]),
            "delta_ns_3fl_vs_1fl": float(star_3fl["ns_ref56"] - star_unfl["ns_ref56"]),
        },
        "resonant_audit": res_audit,
        "hierarchical_window": win,
    }
    with open("wave40_a1_leptogenesis_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved wave40_a1_leptogenesis_results.json in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
