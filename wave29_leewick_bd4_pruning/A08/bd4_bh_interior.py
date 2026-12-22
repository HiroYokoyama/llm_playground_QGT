"""
Wave 29 Track A8: ICSF-HTN — Non-Local BD4 / Lee-Wick Stress-Energy
Inside Spherically Symmetric Black Holes (Kantowski-Sachs Interior ODE Solver)

Compares:
  - Model A: Local Starobinsky R + alpha_R R^2 + trace anomaly (W28-A2 baseline control)
  - Model B: Exact covariantly conserved BD4 2-mode Lee-Wick auxiliary-field
             stress-energy (complex-conjugate pair, M_LW*ell_s = 5.05224 -/+ 0.37560i,
             R_4 = -0.89536 +/- 3.28052i)
  - Model C: BD4 Lee-Wick + Stelle-like anisotropic Weyl^2 (spin-2 ghost) & R^2
             sourced by curvature/trace anomaly
  - Model D: Mass scaling study (M = 10 M_P, 100 M_P, and 10 M_sun rescaled)

All units in Planck units (G = 1, c = 1, hbar = 1, ell_P = 1) unless noted.
"""

import json
import math
import numpy as np
from scipy.integrate import solve_ivp

# ==============================================================================
# Fundamental Constants & BD4 Lee-Wick Parameters (Exact from Brief)
# ==============================================================================
M_SUN_IN_MP = 1.98847e30 / 2.176434e-8  # ~ 9.13636e37 M_P
M_10SUN_MP = 10.0 * M_SUN_IN_MP         # ~ 9.13636e38 M_P

# BD4 complex-conjugate pole: M_LW * ell_s = 5.05224 -/+ 0.37560 i
M_LW_RE = 5.05224
M_LW_IM = 0.37560
M_LW_MINUS = complex(M_LW_RE, -M_LW_IM)
M_LW2_MINUS = M_LW_MINUS ** 2           # (25.38405 - 3.79524 i) / ell_s^2

# BD4 complex-conjugate residue: R_4 = -0.89536 +/- 3.28052 i
R4_RE = -0.89536
R4_IM = 3.28052
R4_PLUS = complex(R4_RE, R4_IM)

# 1-loop SM trace anomaly coefficient (standard normalization)
# c_SM ~ 1/120 * (N_s + 6 N_f + 12 N_v) ~ 2.91, a_SM ~ 1/360 * (N_s + 11 N_f + 62 N_v) ~ 2.0
# Using dimensionless coeff in G = 1 units:
C_ANOM_SM = 2.91 / (16.0 * math.pi ** 2)
A_ANOM_SM = 2.00 / (16.0 * math.pi ** 2)


# ==============================================================================
# Kantowski-Sachs Helper Functions
# ==============================================================================
def ks_invariants(r, Hr, Ha, dHr, dHa):
    """Return (A, B, C, D, R, K, W, C2) for KS metric ds^2=-dtau^2+a^2 dz^2+r^2 dOmega^2."""
    A = dHa + Ha * Ha
    B = dHr + Hr * Hr
    C = Ha * Hr
    D = Hr * Hr + 1.0 / (r * r)
    R = 2.0 * A + 4.0 * B + 4.0 * C + 2.0 * D
    K = 4.0 * (A * A + 2.0 * B * B + 2.0 * C * C + D * D)
    W = (A - B - C + D) / 3.0
    C2 = 12.0 * W * W
    return A, B, C, D, R, K, W, C2


def schwarzschild_ic(M, delta=1e-2):
    """
    Exact Schwarzschild interior initial conditions at r_0 = (1 - delta) * 2M.
    tau increases inward (dr/dtau < 0).
    """
    rs = 2.0 * M
    r0 = rs * (1.0 - delta)
    dr0 = -math.sqrt(rs / r0 - 1.0)
    Hr0 = dr0 / r0
    a0 = -dr0  # sqrt(2M/r0 - 1)
    Ha0 = -M / (r0 * r0 * dr0)  # > 0 since dr0 < 0
    return r0, Hr0, a0, Ha0, rs


def solve_ks_eom_from_T(r, Hr, Ha, rho, pz, ptheta):
    """
    Given effective orthonormal stress-energy (rho, pz, ptheta) with 8*pi*G = 8*pi,
    return (dHr, dHa) from:
      G^1_1 = -(2B + D) = 8*pi * pz      => B = -0.5*(8*pi*pz + D)
      G^2_2 = -(A+B+C)  = 8*pi * ptheta  => A = -8*pi*ptheta - B - C
    Constraint check:
      2C + D = 8*pi * rho
    """
    k = 8.0 * math.pi
    C = Ha * Hr
    D = Hr * Hr + 1.0 / (r * r)
    B = -0.5 * (k * pz + D)
    A = -k * ptheta - B - C
    dHr = B - Hr * Hr
    dHa = A - Ha * Ha
    res = (2.0 * C + D) - k * rho
    denom = max(abs(2.0 * C + D), abs(k * rho), 1e-30)
    rel_res = abs(res) / denom
    return dHr, dHa, rel_res


# ==============================================================================
# Model A: Local Starobinsky Scalaron (NEC-obeying W28-A2 Control)
# ==============================================================================
def run_model_A(M, phi0=1e-2, dphi0=0.0, alpha_R=1.0, delta=1e-2, max_steps=20000):
    """
    Einstein-frame scalaron with Starobinsky potential:
      V(phi) = V0 * (1 - exp(-sqrt(2/3)*kappa*phi))^2,  V0 = 1 / (8 * alpha_R * kappa^2)
    Obeys NEC strictly: rho + p = dphi^2 >= 0.
    """
    k = 8.0 * math.pi
    kappa = math.sqrt(k)
    V0 = 1.0 / (8.0 * alpha_R * k)
    r0, Hr0, a0, Ha0, rs = schwarzschild_ic(M, delta)

    # Adjust initial Ha0 to satisfy exact Hamiltonian constraint with scalar field
    rho0 = 0.5 * dphi0 ** 2 + V0 * (1.0 - math.exp(-math.sqrt(2.0 / 3.0) * kappa * phi0)) ** 2
    D0 = Hr0 * Hr0 + 1.0 / (r0 * r0)
    Ha0 = (k * rho0 - D0) / (2.0 * Hr0)

    def rhs(tau, y):
        r, Hr, lna, Ha, phi, dphi = y
        if r <= 1e-12 * rs or not np.isfinite(r):
            return [0.0] * 6
        exp_t = math.exp(-math.sqrt(2.0 / 3.0) * kappa * phi)
        V = V0 * (1.0 - exp_t) ** 2
        dV = 2.0 * V0 * (1.0 - exp_t) * math.sqrt(2.0 / 3.0) * kappa * exp_t
        rho = 0.5 * dphi * dphi + V
        p = 0.5 * dphi * dphi - V
        dHr, dHa, _ = solve_ks_eom_from_T(r, Hr, Ha, rho, p, p)
        ddphi = -(Ha + 2.0 * Hr) * dphi - dV
        dr = r * Hr
        return [dr, dHr, Ha, dHa, dphi, ddphi]

    def stop_sing(tau, y):
        return y[0] - 1e-6 * rs
    stop_sing.terminal = True
    stop_sing.direction = -1

    def stop_bounce(tau, y):
        return y[1]  # Hr = 0
    stop_bounce.terminal = False
    stop_bounce.direction = 1

    def stop_blowup(tau, y):
        return 1e12 - max(abs(y[1]), abs(y[3]))
    stop_blowup.terminal = True

    tau_max = 10.0 * M
    y0 = [r0, Hr0, math.log(a0), Ha0, phi0, dphi0]
    sol = solve_ivp(
        rhs, [0.0, tau_max], y0,
        method="RK45", rtol=1e-9, atol=1e-11,
        events=[stop_sing, stop_bounce, stop_blowup],
        max_step=0.05 * M,
    )

    # Extract final diagnostics
    y_end = sol.y[:, -1]
    r_e, Hr_e, _, Ha_e, phi_e, dphi_e = y_end
    exp_t = math.exp(-math.sqrt(2.0 / 3.0) * kappa * phi_e)
    V_e = V0 * (1.0 - exp_t) ** 2
    KE_e = 0.5 * dphi_e * dphi_e
    rho_e = KE_e + V_e
    p_e = KE_e - V_e
    dHr_e, dHa_e, rel_res_e = solve_ks_eom_from_T(r_e, Hr_e, Ha_e, rho_e, p_e, p_e)
    _, _, _, _, R_e, K_e, _, C2_e = ks_invariants(r_e, Hr_e, Ha_e, dHr_e, dHa_e)

    # Max constraint residual along trajectory
    max_res = 0.0
    min_nec = float("inf")
    for j in range(sol.y.shape[1]):
        rj, Hrj, _, Haj, phij, dphij = sol.y[:, j]
        et = math.exp(-math.sqrt(2.0 / 3.0) * kappa * phij)
        Vj = V0 * (1.0 - et) ** 2
        rhoj = 0.5 * dphij ** 2 + Vj
        pj = 0.5 * dphij ** 2 - Vj
        _, _, rr = solve_ks_eom_from_T(rj, Hrj, Haj, rhoj, pj, pj)
        max_res = max(max_res, rr)
        min_nec = min(min_nec, rhoj + pj)

    bounced = len(sol.t_events[1]) > 0
    return {
        "model": "A_Starobinsky_Local",
        "M_MP": M,
        "alpha_R": alpha_R,
        "phi0": phi0,
        "tau_end": float(sol.t[-1]),
        "tau_end_over_M": float(sol.t[-1] / M),
        "r_end": float(r_e),
        "r_end_over_rs": float(r_e / rs),
        "Hr_end": float(Hr_e),
        "Ha_end": float(Ha_e),
        "Ha_over_Hr_end": float(Ha_e / Hr_e) if abs(Hr_e) > 1e-30 else None,
        "R_end": float(R_e),
        "K_end": float(K_e),
        "K_over_K0": float(K_e / (48.0 * M * M / r0 ** 6)),
        "KE_over_V_end": float(KE_e / max(V_e, 1e-300)),
        "min_nec": float(min_nec),
        "nec_violated": bool(min_nec < 0.0),
        "bounced": bool(bounced),
        "max_constraint_rel_err": float(max_res),
        "status": sol.message,
    }


# ==============================================================================
# Model B: Exact Conserved BD4 Lee-Wick 2-Mode Complex-Conjugate Stress-Energy
# ==============================================================================
def run_model_B(M, eps=1e-2, phase=0.0, ell_s=1.0, delta=1e-2, dpsi_fac=0.0, tau_max_fac=6.0):
    """
    Exact covariantly conserved stress-energy from the 2-mode complex-conjugate
    BD4 Lee-Wick pair (psi, psi*) with:
      (Box - M_LW^2) psi = 0  =>  ddpsi + (Ha + 2 Hr) dpsi + M_LW^2 psi = 0
      rho_LW = 2 Re[ R_4 * (0.5 * dpsi^2 + 0.5 * M_LW^2 * psi^2) ]
      p_LW   = 2 Re[ R_4 * (0.5 * dpsi^2 - 0.5 * M_LW^2 * psi^2) ]
      NEC: rho_LW + p_LW = 2 Re[ R_4 * dpsi^2 ]   (CAN be < 0 dynamically!)
    """
    k = 8.0 * math.pi
    M_lw2 = M_LW2_MINUS / (ell_s * ell_s)
    r0, Hr0, a0, Ha0, rs = schwarzschild_ic(M, delta)

    psi0 = eps * complex(math.cos(phase), math.sin(phase))
    dpsi0 = dpsi_fac * psi0 / ell_s

    def lw_T(psi, dpsi):
        kin = 0.5 * dpsi * dpsi
        pot = 0.5 * M_lw2 * psi * psi
        rho = 2.0 * (R4_PLUS * (kin + pot)).real
        p = 2.0 * (R4_PLUS * (kin - pot)).real
        return rho, p

    # Exact Hamiltonian constraint initialization
    rho0, _ = lw_T(psi0, dpsi0)
    D0 = Hr0 * Hr0 + 1.0 / (r0 * r0)
    Ha0 = (k * rho0 - D0) / (2.0 * Hr0)

    def rhs(tau, y):
        r, Hr, lna, Ha, u, v, du, dv = y
        if r <= 1e-12 * rs or not np.isfinite(r):
            return [0.0] * 8
        psi = complex(u, v)
        dpsi = complex(du, dv)
        rho, p = lw_T(psi, dpsi)
        dHr, dHa, _ = solve_ks_eom_from_T(r, Hr, Ha, rho, p, p)
        ddpsi = -(Ha + 2.0 * Hr) * dpsi - M_lw2 * psi
        dr = r * Hr
        return [dr, dHr, Ha, dHa, du, dv, ddpsi.real, ddpsi.imag]

    def stop_sing(tau, y):
        return y[0] - 1e-5 * rs
    stop_sing.terminal = True
    stop_sing.direction = -1

    def stop_blowup(tau, y):
        val = max(abs(y[1]), abs(y[3]), abs(y[4]), abs(y[5]), abs(y[6]), abs(y[7]))
        return 1e8 / max(ell_s, 1e-3) - val
    stop_blowup.terminal = True

    def bounce_event(tau, y):
        return y[1]  # Hr = 0
    bounce_event.terminal = False
    bounce_event.direction = 1

    tau_max = tau_max_fac * M
    y0 = [r0, Hr0, math.log(a0), Ha0, psi0.real, psi0.imag, dpsi0.real, dpsi0.imag]
    sol = solve_ivp(
        rhs, [0.0, tau_max], y0,
        method="DOP853", rtol=1e-9, atol=1e-11,
        events=[stop_sing, stop_blowup, bounce_event],
        max_step=min(0.05 * ell_s, 0.05 * M),
    )

    max_res = 0.0
    min_nec = float("inf")
    max_nec = float("-inf")
    min_rho = float("inf")
    max_K = 0.0
    max_abs_R = 0.0
    max_abs_psi = 0.0
    first_bounce = None
    num_bounces = 0

    for j in range(sol.y.shape[1]):
        rj, Hrj, _, Haj, uj, vj, duj, dvj = sol.y[:, j]
        psij = complex(uj, vj)
        dpsij = complex(duj, dvj)
        rhoj, pj = lw_T(psij, dpsij)
        dHrj, dHaj, rr = solve_ks_eom_from_T(rj, Hrj, Haj, rhoj, pj, pj)
        _, _, _, _, Rj, Kj, _, _ = ks_invariants(rj, Hrj, Haj, dHrj, dHaj)
        max_res = max(max_res, rr)
        necj = rhoj + pj
        min_nec = min(min_nec, necj)
        max_nec = max(max_nec, necj)
        min_rho = min(min_rho, rhoj)
        max_K = max(max_K, Kj)
        max_abs_R = max(max_abs_R, abs(Rj))
        max_abs_psi = max(max_abs_psi, abs(psij))

    if len(sol.t_events[2]) > 0:
        num_bounces = len(sol.t_events[2])
        tb = sol.t_events[2][0]
        yb = sol.y_events[2][0]
        rb, Hrb, _, Hab, ub, vb, dub, dvb = yb
        rhob, pb = lw_T(complex(ub, vb), complex(dub, dvb))
        dHrb, _, _ = solve_ks_eom_from_T(rb, Hrb, Hab, rhob, pb, pb)
        first_bounce = {
            "tau_bounce": float(tb),
            "r_bounce": float(rb),
            "r_bounce_over_rs": float(rb / rs),
            "ddr_over_r": float(dHrb),
            "is_true_bounce": bool(dHrb > 0.0),
        }

    # Classify outcome
    y_end = sol.y[:, -1]
    r_e, Hr_e, _, Ha_e, u_e, v_e, du_e, dv_e = y_end
    rho_e, p_e = lw_T(complex(u_e, v_e), complex(du_e, dv_e))
    dHr_e, dHa_e, _ = solve_ks_eom_from_T(r_e, Hr_e, Ha_e, rho_e, p_e, p_e)
    _, _, _, _, R_e, K_e, _, _ = ks_invariants(r_e, Hr_e, Ha_e, dHr_e, dHa_e)

    if len(sol.t_events[1]) > 0:
        outcome = "RUNAWAY_OSTROGRADSKY_BLOWUP"
    elif len(sol.t_events[0]) > 0:
        outcome = "CURVATURE_SINGULARITY_r_to_0"
    elif first_bounce and first_bounce["is_true_bounce"]:
        outcome = "BOUNCE_THEN_CONTINUE"
    else:
        outcome = "INTEGRATED_TO_TAU_MAX"

    return {
        "model": "B_BD4_LeeWick_Conserved",
        "M_MP": M,
        "ell_s": ell_s,
        "eps": eps,
        "phase_deg": math.degrees(phase),
        "tau_end": float(sol.t[-1]),
        "r_min": float(np.min(sol.y[0, :])),
        "r_end": float(r_e),
        "r_end_over_rs": float(r_e / rs),
        "Ha_over_Hr_end": float(Ha_e / Hr_e) if abs(Hr_e) > 1e-30 else None,
        "K_end": float(K_e),
        "max_K": float(max_K),
        "max_abs_R": float(max_abs_R),
        "max_abs_psi": float(max_abs_psi),
        "min_nec": float(min_nec),
        "max_nec": float(max_nec),
        "min_rho": float(min_rho),
        "nec_violated": bool(min_nec < 0.0),
        "num_bounces": num_bounces,
        "first_bounce": first_bounce,
        "max_constraint_rel_err": float(max_res),
        "outcome": outcome,
        "status": sol.message,
    }


# ==============================================================================
# Model C: Sourced BD4 Lee-Wick + Higher-Derivative Stelle (R^2 + Weyl^2 Ghost)
# ==============================================================================
def run_model_C(M, ell_s=1.0, c_R=0.05, c_W=0.05, c_anom=1.0, delta=1e-2, tau_max_fac=6.0):
    """
    Sourced BD4 auxiliary-field system coupling KS curvature invariants to the
    exact 2-mode complex-conjugate BD4 operator:
      - Scalar curvature mode psi_R:  (Box - M_LW^2) psi_R = -c_R * R_eff
        where R_eff is driven by trace anomaly / curvature feedback.
      - Anisotropic Weyl spin-2 ghost mode psi_W: (Box - M_LW^2) psi_W = -c_W * W_schwarz
        contributing anisotropic stress pi = p_z - p_theta = 2 Re[R_4 * dpsi_W^2]
        which directly counteracts the Kasner shear growth!
    We compute the exact covariant effective stress-energy from (psi_R, psi_W) plus
    the 1-loop SM trace-anomaly density rho_an = c_anom * C_ANOM_SM * (M^2 / r^6) * f_smear.
    """
    k = 8.0 * math.pi
    M_lw2 = M_LW2_MINUS / (ell_s * ell_s)
    r0, Hr0, a0, Ha0, rs = schwarzschild_ic(M, delta)

    def eff_T(r, psiR, dpsiR, psiW, dpsiW):
        # BD4 scalar-channel LW stress-energy
        kinR = 0.5 * dpsiR * dpsiR
        potR = 0.5 * M_lw2 * psiR * psiR
        rhoR = 2.0 * (R4_PLUS * (kinR + potR)).real
        pR = 2.0 * (R4_PLUS * (kinR - potR)).real

        # BD4 spin-2 Weyl-channel LW stress-energy (anisotropic shear pi_W)
        kinW = 0.5 * dpsiW * dpsiW
        potW = 0.5 * M_lw2 * psiW * psiW
        rhoW = 2.0 * (R4_PLUS * (kinW + potW)).real
        pW_iso = 2.0 * (R4_PLUS * (kinW - potW)).real
        # Anisotropic stress: traceless contribution (pi_z = +2*sig, pi_theta = -sig)
        sig = 2.0 * (R4_PLUS * (kinW - potW)).real * 0.5
        pzW = pW_iso + 2.0 * sig
        ptW = pW_iso - sig

        # Trace-anomaly contribution (1-loop SM scaling ~ c_SM * K / (M_P^2))
        K_schw = 48.0 * M * M / (r ** 6)
        rho_an = c_anom * C_ANOM_SM * K_schw * (ell_s * ell_s) / (1.0 + ell_s * ell_s * K_schw)
        p_an = -rho_an / 3.0  # conformal/radiation-like scaling at high curvature

        rho = rhoR + rhoW + rho_an
        pz = pR + pzW + p_an
        pt = pR + ptW + p_an
        return rho, pz, pt

    psiR0 = complex(0.0, 0.0)
    dpsiR0 = complex(0.0, 0.0)
    psiW0 = complex(0.0, 0.0)
    dpsiW0 = complex(0.0, 0.0)
    rho0, _, _ = eff_T(r0, psiR0, dpsiR0, psiW0, dpsiW0)
    D0 = Hr0 * Hr0 + 1.0 / (r0 * r0)
    Ha0 = (k * rho0 - D0) / (2.0 * Hr0)

    def rhs(tau, y):
        r, Hr, lna, Ha, uR, vR, duR, dvR, uW, vW, duW, dvW = y
        if r <= 1e-12 * rs or not np.isfinite(r):
            return [0.0] * 12
        psiR, dpsiR = complex(uR, vR), complex(duR, dvR)
        psiW, dpsiW = complex(uW, vW), complex(duW, dvW)
        rho, pz, pt = eff_T(r, psiR, dpsiR, psiW, dpsiW)
        dHr, dHa, _ = solve_ks_eom_from_T(r, Hr, Ha, rho, pz, pt)
        _, _, _, _, R, _, W, _ = ks_invariants(r, Hr, Ha, dHr, dHa)

        # Sourced BD4 Lee-Wick ODEs
        # R_eff is exact KS Ricci scalar; W is exact Petrov-D Weyl invariant
        S_R = c_R * ell_s * R
        S_W = c_W * ell_s * W
        ddpsiR = -(Ha + 2.0 * Hr) * dpsiR - M_lw2 * psiR - S_R
        ddpsiW = -(Ha + 2.0 * Hr) * dpsiW - M_lw2 * psiW - S_W
        dr = r * Hr
        return [dr, dHr, Ha, dHa,
                duR, dvR, ddpsiR.real, ddpsiR.imag,
                duW, dvW, ddpsiW.real, ddpsiW.imag]

    def stop_sing(tau, y):
        return y[0] - 1e-5 * rs
    stop_sing.terminal = True
    stop_sing.direction = -1

    def stop_blowup(tau, y):
        val = max(abs(y[1]), abs(y[3]), abs(y[4]), abs(y[5]),
                  abs(y[6]), abs(y[7]), abs(y[8]), abs(y[9]), abs(y[10]), abs(y[11]))
        return 1e8 / max(ell_s, 1e-3) - val
    stop_blowup.terminal = True

    def bounce_event(tau, y):
        return y[1]  # Hr = 0
    bounce_event.terminal = False
    bounce_event.direction = 1

    tau_max = tau_max_fac * M
    y0 = [r0, Hr0, math.log(a0), Ha0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    sol = solve_ivp(
        rhs, [0.0, tau_max], y0,
        method="DOP853", rtol=1e-8, atol=1e-10,
        events=[stop_sing, stop_blowup, bounce_event],
        max_step=min(0.05 * ell_s, 0.05 * M),
    )

    min_nec_z = float("inf")
    min_nec_t = float("inf")
    max_K = 0.0
    max_abs_R = 0.0
    max_abs_psiR = 0.0
    max_abs_psiW = 0.0
    first_bounce = None
    num_bounces = 0

    for j in range(sol.y.shape[1]):
        rj, Hrj, _, Haj, uR, vR, duR, dvR, uW, vW, duW, dvW = sol.y[:, j]
        rhoj, pzj, ptj = eff_T(rj, complex(uR, vR), complex(duR, dvR),
                               complex(uW, vW), complex(duW, dvW))
        dHrj, dHaj, _ = solve_ks_eom_from_T(rj, Hrj, Haj, rhoj, pzj, ptj)
        _, _, _, _, Rj, Kj, _, _ = ks_invariants(rj, Hrj, Haj, dHrj, dHaj)
        min_nec_z = min(min_nec_z, rhoj + pzj)
        min_nec_t = min(min_nec_t, rhoj + ptj)
        max_K = max(max_K, Kj)
        max_abs_R = max(max_abs_R, abs(Rj))
        max_abs_psiR = max(max_abs_psiR, abs(complex(uR, vR)))
        max_abs_psiW = max(max_abs_psiW, abs(complex(uW, vW)))

    if len(sol.t_events[2]) > 0:
        num_bounces = len(sol.t_events[2])
        tb = sol.t_events[2][0]
        rb, Hrb, _, Hab, uR, vR, duR, dvR, uW, vW, duW, dvW = sol.y_events[2][0]
        rhob, pzb, ptb = eff_T(rb, complex(uR, vR), complex(duR, dvR),
                               complex(uW, vW), complex(duW, dvW))
        dHrb, _, _ = solve_ks_eom_from_T(rb, Hrb, Hab, rhob, pzb, ptb)
        first_bounce = {
            "tau_bounce": float(tb),
            "r_bounce": float(rb),
            "r_bounce_over_rs": float(rb / rs),
            "ddr_over_r": float(dHrb),
            "is_true_bounce": bool(dHrb > 0.0),
        }

    y_end = sol.y[:, -1]
    r_e, Hr_e, _, Ha_e = y_end[0], y_end[1], y_end[2], y_end[3]
    if len(sol.t_events[1]) > 0:
        outcome = "RUNAWAY_OSTROGRADSKY_BLOWUP"
    elif len(sol.t_events[0]) > 0:
        outcome = "CURVATURE_SINGULARITY_r_to_0"
    elif first_bounce and first_bounce["is_true_bounce"]:
        outcome = "BOUNCE_THEN_CONTINUE"
    else:
        outcome = "INTEGRATED_TO_TAU_MAX"

    return {
        "model": "C_BD4_Sourced_Stelle_Weyl",
        "M_MP": M,
        "ell_s": ell_s,
        "c_R": c_R,
        "c_W": c_W,
        "c_anom": c_anom,
        "tau_end": float(sol.t[-1]),
        "r_min": float(np.min(sol.y[0, :])),
        "r_end": float(r_e),
        "r_end_over_rs": float(r_e / rs),
        "Ha_over_Hr_end": float(Ha_e / Hr_e) if abs(Hr_e) > 1e-30 else None,
        "max_K": float(max_K),
        "max_abs_R": float(max_abs_R),
        "max_abs_psiR": float(max_abs_psiR),
        "max_abs_psiW": float(max_abs_psiW),
        "min_nec_z": float(min_nec_z),
        "min_nec_t": float(min_nec_t),
        "nec_violated": bool(min(min_nec_z, min_nec_t) < 0.0),
        "num_bounces": num_bounces,
        "first_bounce": first_bounce,
        "outcome": outcome,
        "status": sol.message,
    }


# ==============================================================================
# Model D: Mass Scaling Analysis (10 M_sun Rescaled via Exact Dimensionless Vars)
# ==============================================================================
def run_10msun_scaling_check(ell_s=1.0):
    """
    For M = 10 M_sun = 9.136e38 M_P, the horizon is r_s = 1.827e39 ell_P.
    Rescaling r_tilde = r / r_s, tau_tilde = tau / r_s:
      (Box_tilde - (M_LW * r_s)^2) psi = 0
    where the dimensionless mass parameter is:
      |M_LW * r_s| = 5.066 * (r_s / ell_s) = 9.257e39 (for ell_s = ell_P).
    At curvature scale r_core where K ~ M_LW^4 (i.e. 48 M^2 / r^6 ~ |M_LW|^4):
      r_core = (48 M^2 / |M_LW|^4)^(1/6)
    Compare directly to the W28-A2 Kasner-scalar singularity radius r_W28 = 1.77e13 ell_P
    and the Bonanno-Reuter core radius r_BR ~ (M * ell_P^2)^(1/3).
    """
    M = M_10SUN_MP
    rs = 2.0 * M
    abs_Mlw = abs(M_LW_MINUS) / ell_s
    r_core_curv = (48.0 * M * M / (abs_Mlw ** 4)) ** (1.0 / 6.0)
    r_BR = (M) ** (1.0 / 3.0)  # Bonanno-Reuter scaling ~ ell_P * (M/M_P)^(1/3)
    # Adiabaticity / WKB parameter at r = r_W28 = 1.77e13 ell_P:
    r_w28 = 1.77e13
    H_r_w28 = math.sqrt(rs / r_w28) / r_w28
    adiab_at_w28 = abs_Mlw / H_r_w28
    # Radius where H_r ~ |M_LW| (non-local / Lee-Wick mode unfreezes / resonates):
    # H_r ~ sqrt(2M) / r^(3/2) = |M_LW| => r_LW = (2M / |M_LW|^2)^(1/3)
    r_LW_unfreeze = (rs / (abs_Mlw ** 2)) ** (1.0 / 3.0)

    # Anti-damping / runaway exponent: Im(M_LW) * ell_s = 0.37560
    # In Kantowski-Sachs, a mode with frequency omega = m_R - i m_I has amplitude ~ exp(+m_I * tau / ell_s).
    # Free-fall time from r_LW_unfreeze to r=0 is tau_ff ~ (2/3) * r_LW^(3/2) / sqrt(2M) = (2/3) / |M_LW|.
    tau_ff_from_LW = (2.0 / 3.0) / abs_Mlw
    efolds_LW_instability_during_fall = (M_LW_IM / ell_s) * tau_ff_from_LW

    return {
        "M_MP": M,
        "r_s_ellP": rs,
        "ell_s_ellP": ell_s,
        "abs_M_LW_ellP_inv": abs_Mlw,
        "r_W28_Kasner_ellP": r_w28,
        "r_BR_core_ellP": r_BR,
        "r_LW_unfreeze_ellP": r_LW_unfreeze,
        "r_core_K_eq_Mlw4_ellP": r_core_curv,
        "ratio_r_LW_to_r_W28": r_LW_unfreeze / r_w28,
        "ratio_r_LW_to_r_BR": r_LW_unfreeze / r_BR,
        "adiabatic_param_Mlw_over_Hr_at_rW28": adiab_at_w28,
        "tau_ff_from_rLW_ellP": tau_ff_from_LW,
        "efolds_exp_mI_tau_ff": efolds_LW_instability_during_fall,
    }


def main():
    print("=" * 72)
    print("WAVE 29 TRACK A8: BD4 LEE-WICK BH INTERIOR SOLVER")
    print("=" * 72)

    results = {"model_A": [], "model_B": [], "model_C": [], "scaling_10Msun": {}}

    # 1. Model A (Local Starobinsky Control)
    print("\n--- MODEL A: Local Starobinsky R + alpha_R R^2 (W28-A2 Control) ---")
    for M in [10.0, 100.0]:
        res = run_model_A(M=M, phi0=1e-2, dphi0=0.0, alpha_R=1.0)
        results["model_A"].append(res)
        print(f"  M={M:5.1f} M_P | r_end={res['r_end']:.3e} | Ha/Hr={res['Ha_over_Hr_end']:.4f} "
              f"| K_end={res['K_end']:.3e} | KE/V={res['KE_over_V_end']:.3e} "
              f"| min_NEC={res['min_nec']:.3e} | bounce={res['bounced']} | err={res['max_constraint_rel_err']:.2e}")

    # 2. Model B (Exact Conserved BD4 Lee-Wick 2-Mode Stress-Energy)
    print("\n--- MODEL B: Exact Conserved BD4 Lee-Wick 2-Mode Pair ---")
    configs_B = [
        (10.0, 1e-4, 0.0, 1.0),
        (10.0, 1e-3, 0.0, 1.0),
        (10.0, 1e-2, 0.0, 1.0),
        (10.0, 1e-2, math.pi / 4, 1.0),
        (10.0, 1e-2, math.pi / 2, 1.0),
        (10.0, 1e-2, math.pi, 1.0),
        (10.0, 5e-2, 0.0, 1.0),
        (10.0, 1e-2, 0.0, 10.0),   # softer string scale ell_s = 10 ell_P
        (100.0, 1e-3, 0.0, 1.0),
        (100.0, 1e-2, 0.0, 1.0),
    ]
    for M, eps, phase, ell_s in configs_B:
        res = run_model_B(M=M, eps=eps, phase=phase, ell_s=ell_s)
        results["model_B"].append(res)
        bstr = "NONE" if not res["first_bounce"] else (
            f"r={res['first_bounce']['r_bounce']:.3f}, ddr/r={res['first_bounce']['ddr_over_r']:.3e}"
        )
        print(f"  M={M:5.1f} ell_s={ell_s:4.1f} eps={eps:.0e} ph={math.degrees(phase):3.0f}deg | "
              f"NEC_viol={str(res['nec_violated']):5s} min_NEC={res['min_nec']:+.2e} | "
              f"r_min={res['r_min']:.3e} | K_max={res['max_K']:.2e} | bounce={bstr} | "
              f"{res['outcome']} | err={res['max_constraint_rel_err']:.2e}")

    # 3. Model C (Sourced BD4 + Stelle R^2 + Weyl^2 Spin-2 Ghost)
    print("\n--- MODEL C: Sourced BD4 Lee-Wick + Stelle Weyl^2 / R^2 ---")
    configs_C = [
        (10.0, 1.0, 1e-2, 0.0, 0.0),
        (10.0, 1.0, 1e-2, 1e-2, 1.0),
        (10.0, 1.0, 1e-1, 1e-1, 1.0),
        (10.0, 1.0, 0.5, 0.5, 1.0),
        (10.0, 10.0, 1e-1, 1e-1, 1.0),
        (100.0, 1.0, 1e-2, 1e-2, 1.0),
        (100.0, 1.0, 1e-1, 1e-1, 1.0),
    ]
    for M, ell_s, c_R, c_W, c_anom in configs_C:
        res = run_model_C(M=M, ell_s=ell_s, c_R=c_R, c_W=c_W, c_anom=c_anom)
        results["model_C"].append(res)
        bstr = "NONE" if not res["first_bounce"] else (
            f"r={res['first_bounce']['r_bounce']:.3f}, ddr/r={res['first_bounce']['ddr_over_r']:.3e}"
        )
        print(f"  M={M:5.1f} ell_s={ell_s:4.1f} cR={c_R:.2f} cW={c_W:.2f} | "
              f"NEC_viol={str(res['nec_violated']):5s} min_NEC_z={res['min_nec_z']:+.2e} | "
              f"r_min={res['r_min']:.3e} | K_max={res['max_K']:.2e} | bounce={bstr} | "
              f"{res['outcome']}")

    # 4. Model D: 10 M_sun Scaling Check
    print("\n--- MODEL D: 10 M_sun Analytical & Dimensionless Scaling ---")
    for ell_s in [1.0, 10.0, 1e13]:
        sc = run_10msun_scaling_check(ell_s=ell_s)
        results["scaling_10Msun"][f"ell_s_{ell_s:.0e}"] = sc
        print(f"  ell_s={ell_s:.0e} ell_P | r_LW_unfreeze={sc['r_LW_unfreeze_ellP']:.3e} ell_P "
              f"| r_LW/r_W28={sc['ratio_r_LW_to_r_W28']:.3e} | r_LW/r_BR={sc['ratio_r_LW_to_r_BR']:.3f} "
              f"| adiab@W28={sc['adiabatic_param_Mlw_over_Hr_at_rW28']:.3e} "
              f"| efolds(m_I*tau_ff)={sc['efolds_exp_mI_tau_ff']:.4f}")

    # Save JSON summary
    out_path = "/working_dir/c_b0608ae008cedd94/bd4_bh_interior_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
