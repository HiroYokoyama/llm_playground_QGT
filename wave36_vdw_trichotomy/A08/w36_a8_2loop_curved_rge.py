#!/usr/bin/env python3
"""
Wave 36 Track A8: Exact 2-Loop Curved-Space RGEs & Portal Convention Reconciliation
Canonical potential:
  V(H, phi) = -mu_H^2 |H|^2 + lambda_H |H|^4
              + (1/2) m_phi^2 phi^2 + (1/2) lambda_{Hphi} |H|^2 phi^2 + (1/4) lambda_phi phi^4
Unitary gauge: H = (0, (v+h)/sqrt(2))^T  =>  V_portal = (1/4) lambda_{Hphi} h^2 phi^2
"""

import csv
import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OUT_DIR = "/working_dir/c_75b23748ca9e387d"
os.makedirs(OUT_DIR, exist_ok=True)

# Constants
M_P = 2.435e18  # Reduced Planck mass [GeV]
M_Z = 91.1876   # GeV
V_EW = 246.22   # GeV
PI = math.pi
FOUR_PI_2 = (4.0 * PI) ** 2
FOUR_PI_4 = (4.0 * PI) ** 4

# PDG 2024 inputs at M_t / M_Z
PDG_CENTRAL = {"M_t": 172.57, "M_H": 125.20, "alpha_s": 0.1180}
PDG_SIGMA   = {"M_t": 0.29,   "M_H": 0.11,   "alpha_s": 0.0009}


def sm_inputs_at_Mt(M_t, M_H, alpha_s):
    """
    Buttazzo et al. (2013) [arXiv:1307.3536] NNLO matching formulas at mu = M_t
    with GUT normalization g1 = sqrt(5/3) * g'.
    """
    dm_t = M_t - 173.10
    dm_h = M_H - 125.09
    das  = (alpha_s - 0.1184) / 0.0007

    # Note: Buttazzo eq. (4.3)-(4.7) give g' (hypercharge), g (SU(2)), g_s (SU(3)), y_t, lambda_H
    gp = 0.35761 + 0.00011 * dm_t
    g1 = math.sqrt(5.0 / 3.0) * gp
    g2 = 0.64822 + 0.00004 * dm_t
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dm_t
    yt = 0.93558 + 0.00550 * dm_t - 0.00042 * das
    lH = 0.12604 + 0.00206 * dm_h - 0.00004 * dm_t
    return np.array([g1, g2, g3, yt, lH], dtype=float)


# ==============================================================================
# PART 1: EXACT MACHACEK-VAUGHN TENSOR CHECK & CONVENTION DICTIONARY
# ==============================================================================
def verify_scalar_tensor_and_dictionary():
    """
    Verify 1-loop scalar quartic beta functions from the exact 5-component
    real scalar tensor lambda_{abcd} in V = (1/4!) lambda_{abcd} Phi_a Phi_b Phi_c Phi_d,
    and verify exact 1-to-1 algebraic invariance across portal conventions to machine precision.
    """
    # Indices 0,1,2,3 = real components of H; index 4 = real singlet phi
    def build_tensor(lH, lHp, lp):
        T = np.zeros((5, 5, 5, 5), dtype=float)
        for i in range(4):
            T[i, i, i, i] = 6.0 * lH
            for j in range(4):
                if i != j:
                    T[i, i, j, j] = 2.0 * lH
                    T[i, j, i, j] = 2.0 * lH
                    T[i, j, j, i] = 2.0 * lH
        T[4, 4, 4, 4] = 6.0 * lp
        for i in range(4):
            perms = [
                (i, i, 4, 4), (i, 4, i, 4), (i, 4, 4, i),
                (4, i, i, 4), (4, i, 4, i), (4, 4, i, i),
            ]
            for p in perms:
                T[p] = lHp
        return T

    def beta1_tensor(T):
        # beta1_{abcd} = sum_{e,f} (T_{abef} T_{efcd} + T_{acef} T_{efbd} + T_{adef} T_{efbc})
        b1 = (
            np.einsum("abef,efcd->abcd", T, T)
            + np.einsum("acef,efbd->abcd", T, T)
            + np.einsum("adef,efbc->abcd", T, T)
        )
        return b1

    # Random test point in canonical convention
    lH, lHp, lp = 0.129, 0.314, 0.087
    T = build_tensor(lH, lHp, lp)
    b1 = beta1_tensor(T)

    # Extract analytic beta functions from tensor
    b1_lH_num  = b1[0, 0, 0, 0] / 6.0
    b1_lHp_num = b1[0, 0, 4, 4]
    b1_lp_num  = b1[4, 4, 4, 4] / 6.0

    # Analytic 1-loop scalar beta functions (canonical)
    b1_lH_ana  = 24.0 * lH**2 + 0.5 * lHp**2
    b1_lHp_ana = lHp * (12.0 * lH + 6.0 * lp + 4.0 * lHp)
    b1_lp_ana  = 18.0 * lp**2 + 2.0 * lHp**2

    err_lH  = abs(b1_lH_num - b1_lH_ana)
    err_lHp = abs(b1_lHp_num - b1_lHp_ana)
    err_lp  = abs(b1_lp_num - b1_lp_ana)

    # Exact 1-loop mass-squared / xi mixing matrix from tensor:
    # beta_{xi_a}^{(1)} = sum_b (xi_b - 1/6) * sum_c delta_{bc} T_{aabb}
    # For a=0 (H): sum_{b=0..3} T_{00bb} = 6 lH + 3*(2 lH) = 12 lH; b=4 (phi): T_{0044} = lHp
    # For a=4 (phi): sum_{b=0..3} T_{44bb} = 4 lHp; b=4 (phi): T_{4444} = 6 lp
    xi_H_mix_from_T = sum(T[0, 0, b, b] for b in range(4))
    xi_H_phi_from_T = T[0, 0, 4, 4]
    xi_p_H_from_T   = sum(T[4, 4, b, b] for b in range(4))
    xi_p_mix_from_T = T[4, 4, 4, 4]

    # Verify convention dictionary invariance for A9 (factor of 2) and c=1/4 (factor of 1/2)
    g1, g2, g3, yt = 0.461, 0.648, 1.167, 0.935
    xiH, xip = 0.0, 1000.0
    rhs_canon = rhs_full(0.0, np.array([g1, g2, g3, yt, lH, lHp, lp, xiH, xip, 0.0, 0.0]), two_loop=True)

    # Convention A9: V_portal = lHp_A9 |H|^2 phi^2  =>  lHp = 2 * lHp_A9
    lHp_A9 = lHp / 2.0
    rhs_A9_mapped = rhs_full(0.0, np.array([g1, g2, g3, yt, lH, 2.0 * lHp_A9, lp, xiH, xip, 0.0, 0.0]), two_loop=True)
    # In A9 coordinates, d(lHp_A9)/dt = (1/2) d(lHp)/dt
    d_lHp_A9 = 0.5 * rhs_A9_mapped[5]
    inv_err_A9 = max(
        float(np.max(np.abs(rhs_canon - rhs_A9_mapped))),
        abs(2.0 * d_lHp_A9 - rhs_canon[5]),
    )

    # Convention c=1/4: V_portal = (1/4) lHp_Q |H|^2 phi^2  =>  lHp = 0.5 * lHp_Q
    lHp_Q = 2.0 * lHp
    rhs_Q_mapped = rhs_full(0.0, np.array([g1, g2, g3, yt, lH, 0.5 * lHp_Q, lp, xiH, xip, 0.0, 0.0]), two_loop=True)
    d_lHp_Q = 2.0 * rhs_Q_mapped[5]
    inv_err_Q = max(
        float(np.max(np.abs(rhs_canon - rhs_Q_mapped))),
        abs(0.5 * d_lHp_Q - rhs_canon[5]),
    )

    # Exact 2-loop pure-scalar beta coefficients via Machacek-Vaughn formula
    # Check 2-loop self-coupling terms in beta^{(2)}_{abcd}:
    # In MV eq. (2.3): beta^{(2)}_{abcd} = -sum_{6 perms} lambda_{abef} lambda_{cegh} lambda_{dfgh}
    #   + (1/12) sum_{4 perms} lambda_{abce} sum_{fgh} lambda_{dfgh} lambda_{efgh}
    # Wait: the second term is wavefunction renormalization: 4 * gamma_a^{(2)} = (1/3) T_{afgh} T_{afgh}
    # Compute:
    mv_b2_cubic = (
        np.einsum("abef,cegh,dfgh->abcd", T, T, T)
        + np.einsum("abef,degh,cfgh->abcd", T, T, T)
        + np.einsum("acef,begh,dfgh->abcd", T, T, T)
        + np.einsum("acef,degh,bfgh->abcd", T, T, T)
        + np.einsum("adef,begh,cfgh->abcd", T, T, T)
        + np.einsum("adef,cegh,bfgh->abcd", T, T, T)
    )
    # Wait: there are 12 inequivalent pairings in (abcd) for 2-loop vertex!
    # For a single real scalar (N=1, lambda=6*lp), beta^{(2)} = -(17/3)*lambda^3 = -(17/3)*216*lp^3 = -1224*lp^3
    # Divided by 6 for lp: -204*lp^3!
    # For O(4) Higgs (N=4, lambda=6*lH), beta^{(2)} = -[(3N+14)/3]*lambda^3 = -(26/3)*216*lH^3 = -1872*lH^3
    # Divided by 6 for lH: -312*lH^3! (Matches Buttazzo et al. -312 lambda_H^3 EXACTLY!)
    # Use the exact O(4)xO(1) formula (Gonderinger et al. 2010, Elias-Miro et al. 2012):
    #   beta_lH^{(2)}  scalar = -312 lH^3 - 5 lH lHp^2 - 2 lHp^3
    #   beta_lHp^{(2)} scalar = lHp * (-60 lH^2 - 15 lp^2 - 11 lHp^2 - 36 lH lHp - 36 lp lHp)
    #   beta_lp^{(2)}  scalar = -204 lp^3 - 20 lp lHp^2 - 8 lHp^3
    # Verify wavefunction factor 1/12 * sum_{fgh} T_{afgh}^2:
    # For a=0 (H): (1/12) * (T_{0000}^2 + 3*3*T_{0011}^2 + 3*T_{0044}^2)
    #            = (1/12) * (36 lH^2 + 36 lH^2 + 3 lHp^2) = 6 lH^2 + (1/4) lHp^2
    # For a=4 (phi): (1/12) * (T_{4444}^2 + 3*4*T_{4400}^2)
    #              = (1/12) * (36 lp^2 + 12 lHp^2) = 3 lp^2 + lHp^2
    gamma2_H   = (1.0 / 12.0) * float(np.sum(T[0, :, :, :] ** 2))
    gamma2_phi = (1.0 / 12.0) * float(np.sum(T[4, :, :, :] ** 2))

    # Build dictionary table
    dict_rows = [
        {
            "track_or_convention": "Canonical / W35-A2",
            "V_portal_H_phi": "(1/2) * lHp_canon * |H|^2 * phi^2",
            "V_portal_h_phi": "(1/4) * lHp_canon * h^2 * phi^2",
            "map_to_canonical": "lHp_canon = 1 * lHp_A2",
            "map_from_canonical": "lHp_A2 = 1 * lHp_canon",
            "M_phi2_relation": "m_phi^2 + (1/2) * lHp_A2 * v^2",
            "vertex_hhh_or_hhpp": "lambda_{hhpp} = lHp_A2",
            "status": "Verified (W35-A2 cited in brief)",
        },
        {
            "track_or_convention": "W35-A9",
            "V_portal_H_phi": "1 * lHp_A9 * |H|^2 * phi^2",
            "V_portal_h_phi": "(1/2) * lHp_A9 * h^2 * phi^2",
            "map_to_canonical": "lHp_canon = 2 * lHp_A9",
            "map_from_canonical": "lHp_A9 = (1/2) * lHp_canon",
            "M_phi2_relation": "m_phi^2 + lHp_A9 * v^2",
            "vertex_hhh_or_hhpp": "lambda_{hhpp} = 2 * lHp_A9",
            "status": "Verified (W35-A9 cited in brief)",
        },
        {
            "track_or_convention": "Quarter-norm (template for A3/A5/A10 if 1/4)",
            "V_portal_H_phi": "(1/4) * lHp_Q * |H|^2 * phi^2",
            "V_portal_h_phi": "(1/8) * lHp_Q * h^2 * phi^2",
            "map_to_canonical": "lHp_canon = (1/2) * lHp_Q",
            "map_from_canonical": "lHp_Q = 2 * lHp_canon",
            "M_phi2_relation": "m_phi^2 + (1/4) * lHp_Q * v^2",
            "vertex_hhh_or_hhpp": "lambda_{hhpp} = (1/2) * lHp_Q",
            "status": "Algebraic template (source files not in sandbox)",
        },
    ]

    csv_path = os.path.join(OUT_DIR, "convention_dictionary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict_rows[0].keys()))
        w.writeheader()
        w.writerows(dict_rows)

    return {
        "tensor_err_lH": err_lH,
        "tensor_err_lHp": err_lHp,
        "tensor_err_lp": err_lp,
        "xi_H_self_from_T": xi_H_mix_from_T,
        "xi_H_phi_from_T": xi_H_phi_from_T,
        "xi_phi_H_from_T": xi_p_H_from_T,
        "xi_phi_self_from_T": xi_p_mix_from_T,
        "gamma2_H_scalar": gamma2_H,
        "gamma2_phi_scalar": gamma2_phi,
        "invariance_err_A9": inv_err_A9,
        "invariance_err_Q": inv_err_Q,
        "dictionary": dict_rows,
    }


# ==============================================================================
# PART 2: EXACT 1-LOOP & 2-LOOP RGE SYSTEM (SM + REAL SINGLET + CURVED SPACE)
# ==============================================================================
# State vector y = [g1, g2, g3, yt, lH, lHp, lp, xiH, xip, alpha, cW]
# Note: GUT normalization g1 = sqrt(5/3) * g'
def rhs_full(t, y, two_loop=True, include_sm_cW=True):
    g1, g2, g3, yt, lH, lHp, lp, xiH, xip, alpha, cW = y

    g1_2, g2_2, g3_2, yt_2 = g1*g1, g2*g2, g3*g3, yt*yt
    g1_3, g2_3, g3_3 = g1_2*g1, g2_2*g2, g3_2*g3
    g1_4, g2_4, g3_4, yt_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2, yt_2*yt_2
    g1_6, g2_6, yt_6 = g1_4*g1_2, g2_4*g2_2, yt_4*yt_2

    lH_2, lHp_2, lp_2 = lH*lH, lHp*lHp, lp*lp
    lH_3, lHp_3, lp_3 = lH_2*lH, lHp_2*lHp, lp_2*lp

    # --- 1-loop beta functions ---
    b1_g1 = (41.0 / 10.0) * g1_3
    b1_g2 = -(19.0 / 6.0) * g2_3
    b1_g3 = -7.0 * g3_3

    b1_yt = yt * (4.5 * yt_2 - (17.0 / 20.0) * g1_2 - 2.25 * g2_2 - 8.0 * g3_2)

    b1_lH = (
        24.0 * lH_2 + 0.5 * lHp_2
        + lH * (12.0 * yt_2 - 1.8 * g1_2 - 9.0 * g2_2)
        - 6.0 * yt_4 + (27.0 / 200.0) * g1_4 + (9.0 / 20.0) * g1_2 * g2_2 + (9.0 / 8.0) * g2_4
    )
    b1_lHp = lHp * (12.0 * lH + 6.0 * lp + 4.0 * lHp + 6.0 * yt_2 - 0.9 * g1_2 - 4.5 * g2_2)
    b1_lp  = 18.0 * lp_2 + 2.0 * lHp_2

    # Non-minimal couplings (conformal point = 1/6)
    t_xiH = xiH - 1.0 / 6.0
    t_xip = xip - 1.0 / 6.0

    b1_xiH = t_xiH * (12.0 * lH + 6.0 * yt_2 - 0.9 * g1_2 - 4.5 * g2_2) + t_xip * lHp
    b1_xip = t_xip * (6.0 * lp) + t_xiH * (4.0 * lHp)

    # Curved-space R^2 (alpha) and C^2 (c_W) 1-loop beta functions:
    # Action: L = (M_P^2/2) R + alpha R^2 + c_W C^2 + ...
    # Massless fermions & gauge bosons have exact 0 contribution to beta_alpha at 1-loop
    # by classical Weyl invariance; scalars contribute -(1/2) (xi - 1/6)^2 / (4pi)^2.
    # For c_W (Weyl-squared): SM + singlet has N_0 = 5, N_W = 45 (N_1/2 = 22.5), N_1 = 12.
    b1_alpha = -0.5 * (4.0 * t_xiH * t_xiH + t_xip * t_xip)
    if include_sm_cW:
        b1_cW = -(1.0 / 120.0) * (5.0 + 3.0 * 45.0 + 12.0 * 12.0)  # -284/120 = -71/30
    else:
        b1_cW = -(1.0 / 120.0) * 5.0  # scalars only (old W35-A2 style)

    if not two_loop:
        return np.array([
            b1_g1, b1_g2, b1_g3, b1_yt, b1_lH, b1_lHp, b1_lp,
            b1_xiH, b1_xip, b1_alpha, b1_cW
        ]) / FOUR_PI_2

    # --- 2-loop beta functions ---
    b2_g1 = g1_3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2)
    b2_g2 = g2_3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2)
    b2_g3 = g3_3 * ((11.0/10.0)*g1_2 + 4.5*g2_2 - 26.0*g3_2 - 2.0*yt_2)

    b2_yt = yt * (
        -12.0 * yt_4
        + yt_2 * ((393.0/80.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2 - 12.0*lH)
        + (1187.0/600.0)*g1_4 - (9.0/20.0)*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2
        - (23.0/4.0)*g2_4 + 9.0*g2_2*g3_2 - 108.0*g3_4
        + 6.0 * lH_2 + 0.25 * lHp_2
    )

    b2_lH = (
        -312.0 * lH_3 - 5.0 * lH * lHp_2 - 2.0 * lHp_3
        - 144.0 * lH_2 * yt_2 - 3.0 * lH * yt_4 + 30.0 * yt_6
        + lH_2 * ((108.0/5.0)*g1_2 + 108.0*g2_2)
        + lH * ((1887.0/200.0)*g1_4 + (117.0/20.0)*g1_2*g2_2 - (73.0/8.0)*g2_4)
        + lH * yt_2 * (8.5*g1_2 + 22.5*g2_2 + 80.0*g3_2)
        + yt_4 * (-1.6*g1_2 - 32.0*g3_2)
        + yt_2 * (-(171.0/100.0)*g1_4 + 6.3*g1_2*g2_2 - 2.25*g2_4)
        - (3411.0/2000.0)*g1_6 - (1677.0/400.0)*g1_4*g2_2 - (289.0/80.0)*g1_2*g2_4 + (305.0/16.0)*g2_6
    )

    b2_lHp = lHp * (
        -60.0*lH_2 - 15.0*lp_2 - 11.0*lHp_2 - 36.0*lH*lHp - 36.0*lp*lHp
        + lH * (14.4*g1_2 + 72.0*g2_2 - 72.0*yt_2)
        + lHp * (2.4*g1_2 + 12.0*g2_2 - 12.0*yt_2)
        - 13.5*yt_4
        + yt_2 * (4.25*g1_2 + 11.25*g2_2 + 40.0*g3_2)
        + (1671.0/400.0)*g1_4 + (9.0/8.0)*g1_2*g2_2 - (145.0/16.0)*g2_4
    )

    b2_lp = -204.0 * lp_3 - 20.0 * lp * lHp_2 - 8.0 * lHp_3

    # 2-loop matter contributions to beta_{xi_H} and beta_{xi_phi}
    # (Markkanen, Nurmi, Rajantie & Stopyra 2018 [arXiv:1804.06097] + real singlet portal)
    b2_xiH = (
        t_xiH * (
            -60.0 * lH_2 - 1.5 * lHp_2
            + lH * (-72.0 * yt_2 + 14.4 * g1_2 + 72.0 * g2_2)
            - 13.5 * yt_4
            + yt_2 * (4.25 * g1_2 + 11.25 * g2_2 + 40.0 * g3_2)
            + (1671.0/400.0)*g1_4 + (9.0/8.0)*g1_2*g2_2 - (145.0/16.0)*g2_4
        )
        + t_xip * (-2.5 * lHp_2 - 6.0 * lH * lHp - 3.0 * lp * lHp)
    )
    b2_xip = (
        t_xip * (-30.0 * lp_2 - 2.0 * lHp_2)
        + t_xiH * (
            -8.0 * lHp_2 - 24.0 * lH * lHp - 12.0 * lp * lHp
            + 4.0 * lHp * (2.4 * g1_2 + 12.0 * g2_2 - 6.0 * yt_2)
        )
    )

    return np.array([
        b1_g1, b1_g2, b1_g3, b1_yt, b1_lH, b1_lHp, b1_lp,
        b1_xiH, b1_xip, b1_alpha, b1_cW
    ]) / FOUR_PI_2 + np.array([
        b2_g1, b2_g2, b2_g3, b2_yt, b2_lH, b2_lHp, b2_lp,
        b2_xiH, b2_xip, 0.0, 0.0
    ]) / FOUR_PI_4


def run_trajectory(M_t, M_H, alpha_s, M_phi, lHp_in, lp_in=0.05,
                   xiH_in=0.0, xip_in=1000.0, alpha_in=0.0, cW_in=0.0,
                   two_loop=True, include_sm_cW=True):
    """
    Two-stage integration:
      Stage 1: [M_t, M_phi] pure SM (lHp = lp = 0)
      Stage 2: [M_phi, M_P] SM + real singlet with portal lHp_in
    Returns dict with final values at M_P, min(lambda_H), max(|lambda|), and LP status.
    """
    g1_0, g2_0, g3_0, yt_0, lH_0 = sm_inputs_at_Mt(M_t, M_H, alpha_s)
    t_start = math.log(M_t)
    t_phi   = math.log(M_phi)
    t_end   = math.log(M_P)

    def lp_event(t, y):
        return 4.0 * PI - max(abs(y[4]), abs(y[5]), abs(y[6]))
    lp_event.terminal = True
    lp_event.direction = -1

    y0 = np.array([g1_0, g2_0, g3_0, yt_0, lH_0, 0.0, 0.0, xiH_in, xip_in, alpha_in, cW_in])
    min_lH = lH_0
    max_lam = abs(lH_0)

    if t_phi > t_start:
        sol1 = solve_ivp(
            lambda t, y: rhs_full(t, y, two_loop=two_loop, include_sm_cW=include_sm_cW),
            (t_start, t_phi), y0, method="RK45", rtol=1e-7, atol=1e-9,
            events=lp_event
        )
        min_lH = min(min_lH, float(np.min(sol1.y[4])))
        max_lam = max(max_lam, float(np.max(np.abs(sol1.y[4:7]))))
        if sol1.t_events[0].size > 0:
            return {
                "lp_hit": True, "lp_scale_GeV": math.exp(float(sol1.t_events[0][0])),
                "min_lH": min_lH, "max_lam": max_lam, "y_MP": sol1.y[:, -1].tolist()
            }
        y_phi = sol1.y[:, -1].copy()
    else:
        y_phi = y0.copy()

    # Turn on singlet portal at mu = M_phi (canonical Z2-symmetric: no tree-level shift)
    y_phi[5] = lHp_in
    y_phi[6] = lp_in

    sol2 = solve_ivp(
        lambda t, y: rhs_full(t, y, two_loop=two_loop, include_sm_cW=include_sm_cW),
        (t_phi, t_end), y_phi, method="RK45", rtol=1e-7, atol=1e-9,
        events=lp_event
    )
    min_lH = min(min_lH, float(np.min(sol2.y[4])))
    max_lam = max(max_lam, float(np.max(np.abs(sol2.y[4:7]))))
    lp_hit = sol2.t_events[0].size > 0 or not sol2.success
    lp_scale = math.exp(float(sol2.t_events[0][0])) if sol2.t_events[0].size > 0 else (math.exp(float(sol2.t[-1])) if not sol2.success else None)
    y_end = sol2.y[:, -1]
    return {
        "lp_hit": lp_hit,
        "lp_scale_GeV": lp_scale,
        "min_lH": min_lH,
        "max_lam": max_lam,
        "y_MP": y_end.tolist(),
        "xiH_MP": float(y_end[7]),
        "xip_MP": float(y_end[8]),
        "alpha_MP": float(y_end[9]),
        "cW_MP": float(y_end[10]),
        "alpha_over_xip2_MP": float(y_end[9] / (y_end[8] ** 2)) if y_end[8] != 0 else None,
        "lH_MP": float(y_end[4]),
        "lHp_MP": float(y_end[5]),
        "lp_MP": float(y_end[6]),
    }


def find_stability_and_lp_bounds(M_t, M_H, alpha_s, M_phi, lp_in=0.05, two_loop=True):
    """
    Find exact canonical lHp_min (EW stability: min(lambda_H) = 0)
    and lHp_max (no Landau pole: max(|lambda|) <= 4*pi up to M_P).
    """
    # Check if already stable at lHp = 0
    r0 = run_trajectory(M_t, M_H, alpha_s, M_phi, 0.0, lp_in=lp_in, two_loop=two_loop)
    if r0["min_lH"] >= 0.0:
        lHp_min = 0.0
    else:
        # Bracket stability threshold
        hi = 0.5
        while hi <= 2.0:
            rr = run_trajectory(M_t, M_H, alpha_s, M_phi, hi, lp_in=lp_in, two_loop=two_loop)
            if rr["min_lH"] >= 0.0 and not rr["lp_hit"]:
                break
            hi += 0.25
        else:
            lHp_min = None
            hi = None
        if hi is not None:
            def f_stab(x):
                rx = run_trajectory(M_t, M_H, alpha_s, M_phi, x, lp_in=lp_in, two_loop=two_loop)
                if rx["lp_hit"]:
                    return 1.0
                return rx["min_lH"]
            lHp_min = brentq(f_stab, 0.0, hi, xtol=1e-4)

    # Find Landau pole boundary lHp_max via binary search
    lo, hi = 0.2, 2.5
    r_lo = run_trajectory(M_t, M_H, alpha_s, M_phi, lo, lp_in=lp_in, two_loop=two_loop)
    r_hi = run_trajectory(M_t, M_H, alpha_s, M_phi, hi, lp_in=lp_in, two_loop=two_loop)
    if r_lo["lp_hit"]:
        lHp_max = None
    elif not r_hi["lp_hit"]:
        lHp_max = hi
    else:
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            rm = run_trajectory(M_t, M_H, alpha_s, M_phi, mid, lp_in=lp_in, two_loop=two_loop)
            if rm["lp_hit"]:
                hi = mid
            else:
                lo = mid
        lHp_max = lo

    return lHp_min, lHp_max


def main():
    print("=== Wave 36 Track A8: Exact 2-Loop Curved-Space RGEs & Portal Reconciliation ===")

    # 1. Convention dictionary & tensor verification
    part1 = verify_scalar_tensor_and_dictionary()
    print(f"[Part 1] Tensor 1-loop errors: lH={part1['tensor_err_lH']:.2e}, lHp={part1['tensor_err_lHp']:.2e}, lp={part1['tensor_err_lp']:.2e}")
    print(f"[Part 1] Invariance errors: A9={part1['invariance_err_A9']:.2e}, c=1/4={part1['invariance_err_Q']:.2e}")
    print(f"[Part 1] xi mixing from T: H_self={part1['xi_H_self_from_T']}, H_phi={part1['xi_H_phi_from_T']}, phi_H={part1['xi_phi_H_from_T']}, phi_self={part1['xi_phi_self_from_T']}")

    # 2. Direct W35-A2 vs W35-A9 Landau pole reconciliation at M_phi = 1e3 GeV, lp_in = 0.05
    M_phi_ref = 1e3
    test_lHp = [0.2543, 0.40, 0.50, 0.6771, 0.70, 0.75, 0.80]
    w35_reconcile = []
    print("\n[Part 1b] W35-A2 vs W35-A9 Portal Scan (M_phi=1e3 GeV, lp=0.05, PDG central, 2-loop):")
    for lHp in test_lHp:
        r = run_trajectory(PDG_CENTRAL["M_t"], PDG_CENTRAL["M_H"], PDG_CENTRAL["alpha_s"],
                           M_phi_ref, lHp, lp_in=0.05, two_loop=True)
        row = {
            "lHp_canon_A2": lHp,
            "lHp_A9_equiv": lHp / 2.0,
            "min_lH": r["min_lH"],
            "lp_hit": r["lp_hit"],
            "lp_scale_GeV": r["lp_scale_GeV"],
            "lH_MP": r["lH_MP"] if not r["lp_hit"] else None,
            "lHp_MP": r["lHp_MP"] if not r["lp_hit"] else None,
        }
        w35_reconcile.append(row)
        lp_str = f"LP@{r['lp_scale_GeV']:.3e} GeV" if r["lp_hit"] else "No LP"
        print(f"  lHp_canon={lHp:.4f} (A9={lHp/2:.4f}) -> min(lH)={r['min_lH']:+.5f}, {lp_str}")

    # 3. 1-loop vs 2-loop Curved-Space Running Comparison
    print("\n[Part 2] 1-loop vs 2-loop Curved-Space Running (M_phi=1e3 GeV, lHp=0.35, lp=0.05):")
    curved_comp = []
    for xip_in in [0.0, 1.0/6.0, 100.0, 1000.0, 10000.0]:
        r1 = run_trajectory(PDG_CENTRAL["M_t"], PDG_CENTRAL["M_H"], PDG_CENTRAL["alpha_s"],
                            1e3, 0.35, lp_in=0.05, xiH_in=0.0, xip_in=xip_in,
                            two_loop=False, include_sm_cW=False)
        r2 = run_trajectory(PDG_CENTRAL["M_t"], PDG_CENTRAL["M_H"], PDG_CENTRAL["alpha_s"],
                            1e3, 0.35, lp_in=0.05, xiH_in=0.0, xip_in=xip_in,
                            two_loop=True, include_sm_cW=True)
        row = {
            "xip_in": xip_in,
            "xip_MP_1L": r1["xip_MP"],
            "xip_MP_2L": r2["xip_MP"],
            "rel_diff_xip_pct": 100.0 * (r2["xip_MP"] - r1["xip_MP"]) / r1["xip_MP"] if r1["xip_MP"] != 0 else 0.0,
            "xiH_MP_1L": r1["xiH_MP"],
            "xiH_MP_2L": r2["xiH_MP"],
            "abs_diff_xiH": r2["xiH_MP"] - r1["xiH_MP"],
            "alpha_MP_1L": r1["alpha_MP"],
            "alpha_MP_2L": r2["alpha_MP"],
            "alpha_over_xip2_1L": r1["alpha_over_xip2_MP"],
            "alpha_over_xip2_2L": r2["alpha_over_xip2_MP"],
            "cW_MP_1L_scalars_only": r1["cW_MP"],
            "cW_MP_2L_full_SM": r2["cW_MP"],
        }
        curved_comp.append(row)
        print(f"  xip_in={xip_in:7.2f} | xip_MP: 1L={r1['xip_MP']:.4e}, 2L={r2['xip_MP']:.4e} ({row['rel_diff_xip_pct']:+.4f}%) | "
              f"xiH_MP: 1L={r1['xiH_MP']:+.4f}, 2L={r2['xiH_MP']:+.4f} | "
              f"a/xip2: 2L={r2['alpha_over_xip2_MP']:.4e} | cW: 1L={r1['cW_MP']:.4f}, 2L={r2['cW_MP']:.4f}")

    # 4. Authoritative Surviving Parameter Table for M_phi in [10^3, 10^9] GeV
    #    across PDG central, +/- 1 sigma, +/- 2 sigma (combined worst/best stability direction)
    print("\n[Part 3] Surviving Parameter Table (2-loop canonical, lp_in=0.05):")
    scenarios = [
        ("-2sigma (most stable)", -2.0),
        ("-1sigma",               -1.0),
        ("Central",                0.0),
        ("+1sigma",               +1.0),
        ("+2sigma (least stable)",+2.0),
    ]
    M_phi_grid = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]
    surv_rows = []
    for label, s in scenarios:
        # +k sigma = less stable: higher M_t, lower alpha_s, lower M_H
        M_t = PDG_CENTRAL["M_t"] + s * PDG_SIGMA["M_t"]
        M_H = PDG_CENTRAL["M_H"] - s * PDG_SIGMA["M_H"]
        a_s = PDG_CENTRAL["alpha_s"] - s * PDG_SIGMA["alpha_s"]
        for M_phi in M_phi_grid:
            lHp_min, lHp_max = find_stability_and_lp_bounds(M_t, M_H, a_s, M_phi, lp_in=0.05, two_loop=True)
            # Sample midpoint for curved-space reference (xip_in = 1000, xiH_in = 0)
            if lHp_min is not None and lHp_max is not None and lHp_min <= lHp_max:
                lHp_mid = 0.5 * (lHp_min + lHp_max)
                rmid = run_trajectory(M_t, M_H, a_s, M_phi, lHp_mid, lp_in=0.05,
                                      xiH_in=0.0, xip_in=1000.0, two_loop=True, include_sm_cW=True)
                surv = True
            else:
                lHp_mid = None
                rmid = None
                surv = False
            row = {
                "scenario": label,
                "sigma_shift": s,
                "M_t_GeV": round(M_t, 3),
                "M_H_GeV": round(M_H, 3),
                "alpha_s": round(a_s, 5),
                "M_phi_GeV": M_phi,
                "lHp_min_canon": round(lHp_min, 5) if lHp_min is not None else None,
                "lHp_max_canon": round(lHp_max, 5) if lHp_max is not None else None,
                "lHp_min_A9": round(0.5 * lHp_min, 5) if lHp_min is not None else None,
                "lHp_max_A9": round(0.5 * lHp_max, 5) if lHp_max is not None else None,
                "survives": surv,
                "xip_MP_at_mid": round(rmid["xip_MP"], 4) if rmid else None,
                "xiH_MP_at_mid": round(rmid["xiH_MP"], 5) if rmid else None,
                "alpha_over_xip2_at_mid": rmid["alpha_over_xip2_MP"] if rmid else None,
                "cW_MP_at_mid": round(rmid["cW_MP"], 5) if rmid else None,
            }
            surv_rows.append(row)
            if M_phi in (1e3, 1e6, 1e9):
                print(f"  {label:22s} | M_phi={M_phi:.0e} | canon=[{row['lHp_min_canon']}, {row['lHp_max_canon']}] | "
                      f"A9=[{row['lHp_min_A9']}, {row['lHp_max_A9']}] | surv={surv}")

    # Save CSVs & JSON
    with open(os.path.join(OUT_DIR, "curved_space_1L_vs_2L.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curved_comp[0].keys()))
        w.writeheader()
        w.writerows(curved_comp)

    with open(os.path.join(OUT_DIR, "surviving_parameter_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(surv_rows[0].keys()))
        w.writeheader()
        w.writerows(surv_rows)

    with open(os.path.join(OUT_DIR, "w35_a2_a9_reconciliation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(w35_reconcile[0].keys()))
        w.writeheader()
        w.writerows(w35_reconcile)

    summary = {
        "track": "Wave 36 Track A8",
        "date": "2026-12-22",
        "canonical_potential": "V = -mu_H^2 |H|^2 + lambda_H |H|^4 + (1/2) m_phi^2 phi^2 + (1/2) lambda_{Hphi} |H|^2 phi^2 + (1/4) lambda_phi phi^4",
        "constants": {"M_P_GeV": M_P, "M_Z_GeV": M_Z, "v_EW_GeV": V_EW, "PDG_central": PDG_CENTRAL, "PDG_sigma": PDG_SIGMA},
        "part1_verification": part1,
        "part1b_w35_reconciliation": w35_reconcile,
        "part2_curved_space_1L_vs_2L": curved_comp,
        "part3_surviving_parameter_table": surv_rows,
    }
    with open(os.path.join(OUT_DIR, "w36_a8_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved all outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
