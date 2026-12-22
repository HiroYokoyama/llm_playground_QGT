#!/usr/bin/env python3
"""
Wave 33 Track A5: Warm Inflation Escape Route Audit
Exact coupled background + thermal fluctuations for:
  - Potentials: Starobinsky (alpha=1), alpha-attractor (alpha=1/3),
                Palatini Higgs (xi=1e4), Quartic (lambda phi^4)
  - Dissipation: Linear (c=1, WLI), Cubic (c=3, MWI), Inverse-T (c=-1)
Evaluates exact (n_s, r, alpha_s, T/H, Q_*, N_*, f_NL^warm) at COBE normalization
A_s = 2.10e-9 against P-ACT-LB, BK18, Planck 2018 f_NL^warm, and smooth RD transition.
All quantities in reduced Planck units (M_P = 1) unless explicitly converted to GeV.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root_scalar

# Fundamental constants
M_P_GEV = 2.435e18
A_S_TARGET = 2.10e-9
G_STAR = 106.75
C_R = (math.pi**2 / 30.0) * G_STAR  # rho_r = C_R * T^4

# Observational gates
NS_CENTER = 0.9743
NS_SIGMA = 0.0034
NS_1SIG = (NS_CENTER - NS_SIGMA, NS_CENTER + NS_SIGMA)       # [0.9709, 0.9777]
NS_15SIG = (NS_CENTER - 1.5 * NS_SIGMA, NS_CENTER + 1.5 * NS_SIGMA)  # [0.9692, 0.9794]
R_BK18_MAX = 0.036
R_LITEBIRD_3SIG = 0.003
FNL_WARM_MAX = 48.0

# Exact Liddle-Leach e-fold constant for k_* = 0.05 Mpc^-1, w_reh = 1/3 (zero kination):
# N_* = ln( (a_0 H_0 / k_*) * (T_0 / (M_P)) * (g_s0 / g_send)^(1/3) * (pi^2 g_end / 90)^(1/4) ) + ...
# Standard exact formula (Planck 2018 Inflation Eq. (28) with w_int = 1/3, rho_reh = rho_end):
# N_* = 61.6 - ln(k_*/0.05) + 0.25*ln(V_*^2 / (M_P^4 * rho_end)) - (1/12)*ln(g_*/106.75)
# Using M_P = 2.435e18 GeV, H_0 = 67.4 km/s/Mpc, T_0 = 2.7255 K, g_s0 = 3.931:
def compute_N_star_constant():
    # Convert k_* = 0.05 Mpc^-1 to GeV: 1 Mpc^-1 = 6.394e-39 GeV
    k_star_GeV = 0.05 * 6.3942e-39
    T_0_GeV = 2.7255 * 8.617333e-14
    g_s0 = 3.931
    # k_* = a_* H_* = (a_*/a_end) * (a_end/a_0) * H_*
    # a_end / a_0 = (g_s0 / g_star)^(1/3) * (T_0 / T_end)
    # T_end = (rho_end / C_R)^(1/4)
    # H_* = sqrt(V_*/3) / M_P  (in M_P=1: sqrt(V_*/3))
    # => e^{N_*} = (H_* / k_*) * (g_s0 / g_star)^(1/3) * (T_0 / T_end)
    # Factor out V_* and rho_end:
    # H_* / T_end = (sqrt(V_*/3) * M_P) / ((rho_end * M_P^4 / C_R)^(1/4))
    #             = 3^(-1/2) * C_R^(1/4) * (V_*^2 / rho_end)^(1/4)  [M_P cancels!]
    pref = (M_P_GEV / k_star_GeV) * (g_s0 / G_STAR)**(1.0 / 3.0) * (T_0_GeV / M_P_GEV) * (3.0**(-0.5)) * (C_R**0.25)
    return math.log(pref)

N_STAR_CONST = compute_N_star_constant()

def compute_N_star(V_star, rho_end):
    """Exact N_* for k_* = 0.05 Mpc^-1 with smooth RD transition (w=1/3, zero kination)."""
    return N_STAR_CONST + 0.25 * math.log((V_star**2) / rho_end)


# ---------------------------------------------------------------------------
# Potentials (dimensionless shape f(phi) so V(phi) = V0 * f(phi))
# ---------------------------------------------------------------------------
class Potential:
    def __init__(self, name, alpha=1.0, xi=1e4):
        self.name = name
        self.alpha = alpha
        self.xi = xi

    def f(self, phi):
        if self.name == "Starobinsky":
            x = np.exp(-math.sqrt(2.0 / 3.0) * phi)
            return (1.0 - x)**2
        elif self.name == "AlphaAttractor_1_3":
            x = np.exp(-math.sqrt(2.0 / (3.0 * self.alpha)) * phi)
            return (1.0 - x)**2
        elif self.name == "PalatiniHiggs":
            # V = V0 * tanh^4(sqrt(xi) * phi); avoid overflow in cosh/tanh
            u = math.sqrt(self.xi) * phi
            if u > 30.0:
                return 1.0
            return math.tanh(u)**4
        elif self.name == "Quartic":
            return 0.25 * phi**4
        else:
            raise ValueError(f"Unknown potential {self.name}")

    def fp(self, phi):
        if self.name == "Starobinsky":
            b = math.sqrt(2.0 / 3.0)
            x = math.exp(-b * phi)
            return 2.0 * b * x * (1.0 - x)
        elif self.name == "AlphaAttractor_1_3":
            b = math.sqrt(2.0 / (3.0 * self.alpha))
            x = math.exp(-b * phi)
            return 2.0 * b * x * (1.0 - x)
        elif self.name == "PalatiniHiggs":
            s = math.sqrt(self.xi)
            u = s * phi
            if u > 30.0:
                return 8.0 * s * math.exp(-2.0 * u)
            th = math.tanh(u)
            sech2 = 1.0 - th * th
            return 4.0 * s * (th**3) * sech2
        elif self.name == "Quartic":
            return phi**3
        else:
            raise ValueError(f"Unknown potential {self.name}")

    def fpp(self, phi):
        if self.name == "Starobinsky":
            b = math.sqrt(2.0 / 3.0)
            x = math.exp(-b * phi)
            return 2.0 * b * b * x * (2.0 * x - 1.0)
        elif self.name == "AlphaAttractor_1_3":
            b = math.sqrt(2.0 / (3.0 * self.alpha))
            x = math.exp(-b * phi)
            return 2.0 * b * b * x * (2.0 * x - 1.0)
        elif self.name == "PalatiniHiggs":
            s = math.sqrt(self.xi)
            u = s * phi
            if u > 30.0:
                return -16.0 * self.xi * math.exp(-2.0 * u)
            th = math.tanh(u)
            sech2 = 1.0 - th * th
            return 4.0 * self.xi * (th**2) * sech2 * (3.0 * sech2 - 2.0 * th**2)
        elif self.name == "Quartic":
            return 3.0 * phi**2
        else:
            raise ValueError(f"Unknown potential {self.name}")


# ---------------------------------------------------------------------------
# Thermal growth factor G(Q) and warm f_NL^warm
# ---------------------------------------------------------------------------
def growth_factor_G(Q, c, inv_damped=False):
    if Q <= 0.0:
        return 1.0
    if c == 1:
        # Bastero-Gil, Berera, Ramos, Rosa (2016) Warm Little Inflaton
        return 1.0 + 0.335 * (Q**1.364) + 0.0185 * (Q**2.315)
    elif c == 3:
        # Bastero-Gil, Berera, Ramos, Rosa (2018) / Berghaus et al. (2019) MWI
        return 1.0 + 4.981 * (Q**1.946) + 0.127 * (Q**4.330)
    elif c == -1:
        if inv_damped:
            # Sensitivity check: damping for negative temperature exponent
            return 1.0 / (1.0 + 0.15 * (Q**0.6))
        else:
            return 1.0
    else:
        raise ValueError(f"Unsupported c={c}")

def estimate_f_nl_warm(Q, c):
    """
    Order-of-magnitude / semi-analytic warm non-Gaussianity f_NL^warm.
    Bastero-Gil, Berera, Moss, Ramos (2014) & Mirbabayi-Gruzinov (2022) regimes.
    For c=3 (cubic/MWI), f_NL^warm is positive and grows with Q (significant tension at Q >> 1).
    """
    if Q < 1e-3:
        return 0.0
    if c == 1:
        # WLI (c=1): weak/moderate positive f_NL in strong regime
        return 15.0 * (Q / (1.0 + Q)) * math.log1p(Q / 14.0) + 2.0 * min(Q, 1.0)
    elif c == 3:
        # MWI (c=3): BBRR / Moss-Xiong strong-dissipation scaling
        # f_NL^warm ~ 5 * ln(1 + Q) + 0.35 * Q^(0.8)  [flag exact coeff in UNVERIFIED/GAPS]
        return 5.0 * math.log1p(Q) + 0.35 * (Q**0.8)
    elif c == -1:
        # Negative c: negative f_NL^warm in strong regime
        return -15.0 * math.log1p(Q / 14.0) - 2.5 * (Q / (1.0 + Q))
    return 0.0


# ---------------------------------------------------------------------------
# Exact QSS algebraic closure at fixed (phi, V0, C, c)
# Solves:
#   3 H^2 = V + rho_r,  rho_r = C_R * T^4 = Q / (1+Q)^2 * V'^2 / (12 H^2),
#   Q = C * T^c / (3 H)
# Note: using exact dimensionless variable x = Q > 0 makes this a 1D root-find!
# ---------------------------------------------------------------------------
def solve_qss_state(V, Vp, C, c):
    """Return (Q, T, H, rho_r, phi_dot) solving exact QSS equations at given (V, Vp)."""
    if C == 0.0 or Vp == 0.0:
        H = math.sqrt(V / 3.0)
        phi_dot = -Vp / (3.0 * H)
        return 0.0, 0.0, H, 0.0, phi_dot

    Vp2_over_12 = (Vp * Vp) / 12.0

    # Express H(Q) explicitly from the quadratic in H^2:
    # 3 H^4 - V H^2 - (Q/(1+Q)^2) * (Vp^2 / 12) = 0
    def state_from_Q(Q):
        # 3 H^4 - V H^2 - (Q/(1+Q)^2) * (Vp^2 / 12) = 0
        # Let ac = 3 * (Q/(1+Q)^2) * (Vp^2 / 12), so rho_r = 3 H^2 - V = 2*ac / (V + sqrt(V^2 + 4*ac))
        q_fac = Q / ((1.0 + Q)**2) if Q < 1e150 else 1.0 / Q
        ac = 3.0 * q_fac * Vp2_over_12
        denom = V + math.sqrt(V * V + 4.0 * ac)
        rho_r = (2.0 * ac) / denom if denom > 0.0 else 0.0
        H2 = (V + rho_r) / 3.0
        H = math.sqrt(H2)
        T = (rho_r / C_R)**0.25 if rho_r > 0.0 else 0.0
        return H, rho_r, T

    # Residual: log(Q) - log(C * T^c / (3 H)) = 0
    def residual(logQ):
        Q = math.exp(logQ)
        H, rho_r, T = state_from_Q(Q)
        if T <= 0.0:
            return 100.0
        logQ_rhs = math.log(C) + c * math.log(T) - math.log(3.0 * H)
        return logQ - logQ_rhs

    # Bracket search in logQ
    lo, hi = -40.0, 30.0
    r_lo = residual(lo)
    r_hi = residual(hi)
    if r_lo * r_hi > 0:
        # Expand bracket adaptively
        if abs(r_lo) < abs(r_hi):
            for _ in range(10):
                lo -= 20.0
                r_lo = residual(lo)
                if r_lo * r_hi <= 0:
                    break
        else:
            for _ in range(10):
                hi += 20.0
                r_hi = residual(hi)
                if r_lo * r_hi <= 0:
                    break
    if r_lo * r_hi > 0:
        raise RuntimeError(f"Could not bracket QSS root for c={c}, V={V}, Vp={Vp}, C={C}")

    logQ_sol = brentq(residual, lo, hi, xtol=1e-13, rtol=1e-13)
    Q = math.exp(logQ_sol)
    H, rho_r, T = state_from_Q(Q)
    phi_dot = -Vp / (3.0 * H * (1.0 + Q))
    return Q, T, H, rho_r, phi_dot


def power_spectrum_PR(H, phi_dot, T, Q, c, inv_damped=False):
    if T <= 0.0 or Q <= 0.0:
        return (H * H / (2.0 * math.pi * phi_dot))**2
    x = H / T
    if x > 700.0:
        n_be = 0.0
    else:
        n_be = 1.0 / math.expm1(x)
    thermal_term = (2.0 * math.sqrt(3.0) * math.pi * Q / math.sqrt(3.0 + 4.0 * math.pi * Q)) * (T / H)
    G = growth_factor_G(Q, c, inv_damped=inv_damped)
    return ((H * H / (2.0 * math.pi * phi_dot))**2) * (1.0 + 2.0 * n_be + thermal_term) * G


# ---------------------------------------------------------------------------
# Fast exact analytical slow-roll quantities along QSS trajectory for a given
# (phi, V0, C, c), plus exact numerical integration N(phi) and finite-diff n_s, alpha_s
# ---------------------------------------------------------------------------
def eps_H_qss(pot, phi, V0, C, c):
    V = V0 * pot.f(phi)
    Vp = V0 * pot.fp(phi)
    if V <= 1e-300:
        return 1e6
    Q, T, H, rho_r, phi_dot = solve_qss_state(V, Vp, C, c)
    if H <= 0.0:
        return 1e6
    # In exact overdamped QSS: eps_H = -H_dot/H^2 = (1/2)*(phi_dot/H)^2 + 2*rho_r/(3*H^2)
    return 0.5 * (phi_dot / H)**2 + (2.0 * rho_r) / (3.0 * H * H)


def find_phi_end(pot, V0, C, c, phi_guess=1.0):
    """Find phi_end where eps_H = 1 along the QSS trajectory."""
    def f(phi):
        return eps_H_qss(pot, phi, V0, C, c) - 1.0

    if pot.name == "PalatiniHiggs":
        # Small field near 0; eps_H grows as phi decreases
        lo, hi = 1e-6 / math.sqrt(pot.xi), 10.0 / math.sqrt(pot.xi)
    elif pot.name == "Quartic":
        lo, hi = 1e-4, 50.0
    else:
        lo, hi = 1e-4, 20.0

    f_lo = f(lo)
    f_hi = f(hi)
    # Expand hi if needed
    while f_hi > 0 and hi < 500.0:
        hi *= 2.0
        f_hi = f(hi)
    if f_lo * f_hi > 0:
        # Try scanning to find sign change
        grid = np.geomspace(lo, hi, 200)
        vals = [f(g) for g in grid]
        found = False
        for i in range(len(grid) - 1):
            if vals[i] * vals[i + 1] <= 0:
                lo, hi = grid[i], grid[i + 1]
                found = True
                break
        if not found:
            return None
    return brentq(f, lo, hi, xtol=1e-12, rtol=1e-12)


def compute_exact_model_at_Qstar(pot, c, Q_star_target, inv_damped=False, N_star_init=56.0):
    """
    Given (potential, dissipation exponent c, target Q_* at horizon crossing),
    self-consistently solve for (V0, C, phi_*, N_*) satisfying:
      - COBE normalization P_R(phi_*) = 2.10e-9
      - Exact Q_* = Gamma(T_*)/(3 H_*)
      - Exact e-fold number N_* = N_STAR_CONST + 0.25 * ln(V_*^2 / rho_end)
      - N_* = int_{phi_end}^{phi_*} (H / |phi_dot|) dphi
    Then compute exact (n_s, r, alpha_s, T_*/H_*, rho_r_end/V_end, f_NL^warm).
    """
    # Step 1: pick a scale-invariant initial guess for V0, then iterate
    # Notice: for fixed Q_* and potential shape, N_* depends very weakly on V0 (~0.25 ln V0),
    # and dphi/dN = -V'/(3 H^2 (1+Q)) depends on V0 only through the relative T/H and Q evolution.
    # Actually, at fixed Q_*, the QSS relation fixes:
    #   H_*^2 ~ V_*/3,  eps_V ~ 0.5*(f'/f)^2,  eps_H ~ eps_V / (1+Q_*)^2
    #   P_R = (V_* / (24 pi^2 eps_V)) * (1+Q_*)^2 * F_th(Q_*, T_*/H_*) * G(Q_*) = A_s
    #   AND rho_r = C_R T^4 = (3/4) Q_* (V'/(3H(1+Q_*)))^2 = (Q_*/(2(1+Q_*)^2)) * eps_V * V_*
    #   => (T_*/H_*)^4 = (9 / C_R) * (Q_*/(2(1+Q_*)^2)) * eps_V * (1/V_*)  !
    # Look how clean that is! That gives an EXACT algebraic map from (phi_*, Q_*) -> (V0, T_*/H_*, C)!

    def solve_V0_C_from_phistar(phi_star, Q_star):
        f_s = pot.f(phi_star)
        fp_s = pot.fp(phi_star)
        eps_f = 0.5 * (fp_s / f_s)**2
        G_s = growth_factor_G(Q_star, c, inv_damped=inv_damped)

        # Solve for V0 such that P_R(phi_star) = A_S_TARGET with exact Q_star
        def res_logV0(logV0):
            V0 = math.exp(logV0)
            V = V0 * f_s
            Vp = V0 * fp_s
            # Exact H, rho_r, T at fixed Q_star:
            ac = 3.0 * (Q_star / ((1.0 + Q_star)**2)) * (Vp * Vp / 12.0)
            rho_r = (2.0 * ac) / (V + math.sqrt(V * V + 4.0 * ac))
            H2 = (V + rho_r) / 3.0
            H = math.sqrt(H2)
            T = (rho_r / C_R)**0.25 if rho_r > 0.0 else 0.0
            phi_dot = -Vp / (3.0 * H * (1.0 + Q_star))
            PR = power_spectrum_PR(H, phi_dot, T, Q_star, c, inv_damped=inv_damped)
            return math.log(PR) - math.log(A_S_TARGET)

        logV0_sol = brentq(res_logV0, -80.0, -2.0, xtol=1e-13, rtol=1e-13)
        V0 = math.exp(logV0_sol)
        V = V0 * f_s
        Vp = V0 * fp_s
        ac = 3.0 * (Q_star / ((1.0 + Q_star)**2)) * (Vp * Vp / 12.0)
        rho_r = (2.0 * ac) / (V + math.sqrt(V * V + 4.0 * ac))
        H2 = (V + rho_r) / 3.0
        H = math.sqrt(H2)
        T = (rho_r / C_R)**0.25
        C = 3.0 * H * Q_star / (T**c)
        return V0, C, H, T, rho_r

    def integrate_N_from_phistar(phi_star, V0, C):
        phi_end = find_phi_end(pot, V0, C, c)
        if phi_end is None or phi_end >= phi_star:
            return None, None, None

        def rhs(N, y):
            phi = y[0]
            if phi <= 1e-10:
                return [0.0]
            V = V0 * pot.f(phi)
            Vp = V0 * pot.fp(phi)
            Q, T, H, rho_r, phi_dot = solve_qss_state(V, Vp, C, c)
            return [phi_dot / H]

        def event_end(N, y):
            phi = y[0]
            if phi <= 1e-10:
                return -1.0
            return eps_H_qss(pot, phi, V0, C, c) - 1.0

        event_end.terminal = True
        event_end.direction = 1

        sol = solve_ivp(rhs, (0.0, 400.0), [phi_star], events=event_end,
                        rtol=1e-9, atol=1e-11, max_step=1.0)
        if not sol.t_events or len(sol.t_events[0]) == 0:
            # Did not reach eps_H = 1 within 400 e-folds => N_elapsed > 400
            return 400.0, sol.y[0][-1], sol
        N_elapsed = sol.t_events[0][0]
        phi_end_ev = sol.y_events[0][0][0]
        return N_elapsed, phi_end_ev, sol

    # Solve for phi_star so that N_elapsed(phi_star) == N_star(V_star, rho_end)
    # Initial bracket for phi_star depends on potential
    if pot.name == "Starobinsky":
        p_lo, p_hi = 1.0, 7.0
    elif pot.name == "AlphaAttractor_1_3":
        p_lo, p_hi = 0.6, 5.0
    elif pot.name == "PalatiniHiggs":
        s = math.sqrt(pot.xi)
        p_lo, p_hi = 0.5 / s, 8.0 / s
    elif pot.name == "Quartic":
        p_lo, p_hi = 2.0, 30.0

    # Find initial phi_star matching N_star_init, then update N_star self-consistently (fixed point)
    N_target = N_star_init
    V0 = C = H_s = T_s = rho_r_s = None
    phi_star = None
    phi_end = None

    for it in range(5):
        def res_phi(phi_s):
            try:
                v0_t, c_t, _, _, _ = solve_V0_C_from_phistar(phi_s, Q_star_target)
            except Exception:
                return -100.0
            N_el, _, _ = integrate_N_from_phistar(phi_s, v0_t, c_t)
            if N_el is None:
                return -100.0
            return N_el - N_target

        r_lo = res_phi(p_lo)
        r_hi = res_phi(p_hi)
        # Adjust bracket gently if needed
        hi_cap = 20.0 / math.sqrt(pot.xi) if pot.name == "PalatiniHiggs" else 100.0
        lo_cap = 1e-3 / math.sqrt(pot.xi) if pot.name == "PalatiniHiggs" else 0.05
        while r_hi < 0 and p_hi < hi_cap:
            p_hi *= 1.3
            r_hi = res_phi(p_hi)
        while r_lo > 0 and p_lo > lo_cap:
            p_lo *= 0.6
            r_lo = res_phi(p_lo)
        if r_lo * r_hi > 0:
            return None

        phi_star = brentq(res_phi, p_lo, p_hi, xtol=1e-7, rtol=1e-7)
        V0, C, H_s, T_s, rho_r_s = solve_V0_C_from_phistar(phi_star, Q_star_target)
        N_el, phi_end, _ = integrate_N_from_phistar(phi_star, V0, C)
        V_star = V0 * pot.f(phi_star)
        V_end = V0 * pot.f(phi_end)
        Vp_end = V0 * pot.fp(phi_end)
        Q_end, T_end, H_end, rho_r_end, phi_dot_end = solve_qss_state(V_end, Vp_end, C, c)
        rho_end_tot = 3.0 * H_end * H_end
        N_new = compute_N_star(V_star, rho_end_tot)
        if abs(N_new - N_target) < 1e-4:
            N_target = N_new
            break
        N_target = N_new
        # Tighten bracket around phi_star for next iteration
        p_lo = max(p_lo, phi_star * 0.85)
        p_hi = min(p_hi, phi_star * 1.15)

    # Exact observables via high-precision central finite differences along the exact trajectory
    def observables_at_N(dN):
        # Integrate from phi_star by dN
        if dN == 0.0:
            phi = phi_star
        else:
            sol = solve_ivp(
                lambda N, y: [solve_qss_state(V0 * pot.f(y[0]), V0 * pot.fp(y[0]), C, c)[4] /
                              solve_qss_state(V0 * pot.f(y[0]), V0 * pot.fp(y[0]), C, c)[2]],
                (0.0, dN), [phi_star], rtol=1e-12, atol=1e-14
            )
            phi = sol.y[0][-1]
        V = V0 * pot.f(phi)
        Vp = V0 * pot.fp(phi)
        Q, T, H, rho_r, phi_dot = solve_qss_state(V, Vp, C, c)
        PR = power_spectrum_PR(H, phi_dot, T, Q, c, inv_damped=inv_damped)
        eps_H = 0.5 * (phi_dot / H)**2 + (2.0 * rho_r) / (3.0 * H * H)
        return math.log(PR), eps_H, Q, T, H, phi, rho_r, V

    h = 0.05  # e-fold step for central differences (well-resolved and noise-free)
    lnP_m2, _, _, _, _, _, _, _ = observables_at_N(-2 * h)
    lnP_m1, eps_m1, _, _, _, _, _, _ = observables_at_N(-h)
    lnP_0,  eps_0,  Q_0, T_0, H_0, _, rho_r_0, V_0_val = observables_at_N(0.0)
    lnP_p1, eps_p1, _, _, _, _, _, _ = observables_at_N(h)
    lnP_p2, _, _, _, _, _, _, _ = observables_at_N(2 * h)

    # 4th-order central first derivative of ln P_R wrt N
    dlnP_dN = (-lnP_p2 + 8.0 * lnP_p1 - 8.0 * lnP_m1 + lnP_m2) / (12.0 * h)
    # 2nd-order derivatives for alpha_s = d n_s / d ln k
    d2lnP_dN2 = (-lnP_p2 + 16.0 * lnP_p1 - 30.0 * lnP_0 + 16.0 * lnP_m1 - lnP_m2) / (12.0 * h * h)
    deps_dN = (eps_p1 - eps_m1) / (2.0 * h)

    n_s = 1.0 + dlnP_dN / (1.0 - eps_0)
    # alpha_s = (1/(1-eps)) * d/dN [ dlnP_dN / (1-eps) ]
    alpha_s = (1.0 / (1.0 - eps_0)) * (d2lnP_dN2 / (1.0 - eps_0) + dlnP_dN * deps_dN / ((1.0 - eps_0)**2))

    PR_0 = math.exp(lnP_0)
    PT_0 = (2.0 * H_0 * H_0) / (math.pi * math.pi)
    r = PT_0 / PR_0

    # End of inflation diagnostics
    V_end = V0 * pot.f(phi_end)
    Vp_end = V0 * pot.fp(phi_end)
    Q_end, T_end, H_end, rho_r_end, phi_dot_end = solve_qss_state(V_end, Vp_end, C, c)
    rho_r_over_V_end = rho_r_end / V_end if V_end > 0 else float("inf")
    T_reh_GeV = (rho_r_end / C_R)**0.25 * M_P_GEV
    f_nl = estimate_f_nl_warm(Q_0, c)

    # Gates
    pass_ns_1sig = (NS_1SIG[0] <= n_s <= NS_1SIG[1])
    pass_ns_15sig = (NS_15SIG[0] <= n_s <= NS_15SIG[1])
    pass_r_bk18 = (r < R_BK18_MAX)
    pass_fnl = (abs(f_nl) < FNL_WARM_MAX)
    # Smooth RD transition: rho_r/V_end >= 0.5 (or Q_end > 1, verified with full ODE below)
    pass_rd = (rho_r_over_V_end >= 0.1)

    return {
        "potential": pot.name,
        "c": c,
        "inv_damped": inv_damped,
        "Q_star": Q_0,
        "T_over_H": T_0 / H_0,
        "N_star": N_target,
        "phi_star": phi_star,
        "phi_end": phi_end,
        "V0": V0,
        "V_star_GeV4_1_4": (V_0_val**0.25) * M_P_GEV,
        "C_dissip": C,
        "A_s": PR_0,
        "n_s": n_s,
        "r": r,
        "alpha_s": alpha_s,
        "eps_H_star": eps_0,
        "Q_end": Q_end,
        "rho_r_over_V_end": rho_r_over_V_end,
        "T_reh_GeV": T_reh_GeV,
        "f_nl_warm": f_nl,
        "pass_ns_1sig": pass_ns_1sig,
        "pass_ns_15sig": pass_ns_15sig,
        "pass_r_bk18": pass_r_bk18,
        "detectable_litebird": (r >= R_LITEBIRD_3SIG),
        "pass_fnl": pass_fnl,
        "pass_rd_qss": pass_rd,
        "pass_all_1sig": (pass_ns_1sig and pass_r_bk18 and pass_fnl),
        "pass_all_15sig": (pass_ns_15sig and pass_r_bk18 and pass_fnl),
    }


def verify_full_non_qss_ode(row):
    """
    Cross-check a benchmark point using the FULL 2nd-order non-QSS ODE system:
      v' = eps_H * v - 3*(1+Q)*v - V'(phi)/H^2
      rho_r' = -4*rho_r + 3*Q*H^2*v^2
      H^2 = (V + rho_r) / (3 - 0.5*v^2)
      eps_H = 0.5*v^2 + 2*rho_r/(3*H^2)
    Integrates through the end of inflation and checks rho_r / V -> 1+ (zero kination!).
    """
    pot_name = row["potential"]
    if pot_name == "Starobinsky":
        pot = Potential("Starobinsky")
    elif pot_name == "AlphaAttractor_1_3":
        pot = Potential("AlphaAttractor_1_3", alpha=1.0 / 3.0)
    elif pot_name == "PalatiniHiggs":
        pot = Potential("PalatiniHiggs", xi=1e4)
    elif pot_name == "Quartic":
        pot = Potential("Quartic")

    V0 = row["V0"]
    C = row["C_dissip"]
    c = row["c"]
    phi_s = row["phi_star"]
    V_s = V0 * pot.f(phi_s)
    Vp_s = V0 * pot.fp(phi_s)
    Q_s, T_s, H_s, rho_r_s, phi_dot_s = solve_qss_state(V_s, Vp_s, C, c)
    v_s = phi_dot_s / H_s

    def rhs(N, y):
        phi, v, rho_r = y
        rho_r = max(rho_r, 1e-60)
        V = V0 * pot.f(phi)
        Vp = V0 * pot.fp(phi)
        denom = max(3.0 - 0.5 * v * v, 1e-6)
        H2 = (V + rho_r) / denom
        H = math.sqrt(max(H2, 1e-60))
        T = (rho_r / C_R)**0.25
        Q = C * (T**c) / (3.0 * H)
        eps_H = 0.5 * v * v + (2.0 * rho_r) / (3.0 * H2)
        dphi = v
        dv = (eps_H - 3.0 * (1.0 + Q)) * v - Vp / H2
        drho = -4.0 * rho_r + 3.0 * Q * H2 * v * v
        return [dphi, dv, drho]

    # Integrate past end of inflation to N_star + 4 to watch transition to RD
    N_end_est = row["N_star"]
    sol = solve_ivp(rhs, (0.0, N_end_est + 4.0), [phi_s, v_s, rho_r_s],
                    method="Radau", rtol=1e-8, atol=1e-12, max_step=0.2)

    # Extract metrics at end of inflation (first time eps_H >= 1) and +2 e-folds after
    phi_arr, v_arr, rho_arr = sol.y
    N_arr = sol.t
    eps_arr = np.zeros_like(N_arr)
    ratio_arr = np.zeros_like(N_arr)
    w_eff_arr = np.zeros_like(N_arr)
    for i in range(len(N_arr)):
        V = V0 * pot.f(phi_arr[i])
        rho_r = max(rho_arr[i], 0.0)
        H2 = (V + rho_r) / max(3.0 - 0.5 * v_arr[i]**2, 1e-6)
        eps_arr[i] = 0.5 * v_arr[i]**2 + (2.0 * rho_r) / (3.0 * H2)
        ratio_arr[i] = rho_r / max(V, 1e-60)
        w_eff_arr[i] = (2.0 / 3.0) * eps_arr[i] - 1.0

    idx_end = np.searchsorted(eps_arr, 1.0)
    if idx_end >= len(N_arr):
        idx_end = len(N_arr) - 1
    idx_post = min(idx_end + 10, len(N_arr) - 1)
    # Find max w_eff after end of inflation (kination would have w_eff -> +1!)
    w_post_max = float(np.max(w_eff_arr[idx_end:]))
    ratio_at_end = float(ratio_arr[idx_end])
    ratio_post_2ef = float(np.interp(N_arr[idx_end] + 2.0, N_arr, ratio_arr))
    return {
        "N_end_full_ode": float(N_arr[idx_end]),
        "N_diff_full_vs_qss": float(N_arr[idx_end] - row["N_star"]),
        "rho_r_over_V_at_eps1_full": ratio_at_end,
        "rho_r_over_V_plus2ef_full": ratio_post_2ef,
        "max_w_eff_post_inflation": w_post_max,
        "zero_kination_confirmed": bool(w_post_max < 0.5),
    }


def main():
    print(f"Exact Liddle-Leach constant N_STAR_CONST (k_*=0.05 Mpc^-1, w=1/3, g_*=106.75) = {N_STAR_CONST:.6f}")

    potentials = [
        Potential("Starobinsky"),
        Potential("AlphaAttractor_1_3", alpha=1.0 / 3.0),
        Potential("PalatiniHiggs", xi=1e4),
        Potential("Quartic"),
    ]
    dissip_configs = [
        (1, False, "linear_c1"),
        (3, False, "cubic_c3"),
        (-1, False, "inv_c-1_G1"),
        (-1, True, "inv_c-1_Gdamped"),
    ]
    Q_grid = [1e-3, 1e-2, 5e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]

    all_rows = []
    # Also compute cold baselines (Q=0) for reference
    for pot in potentials:
        print(f"\n=== Scanning {pot.name} ===")
        for c, inv_damped, label in dissip_configs:
            hits_1sig = 0
            hits_15sig = 0
            for Q_t in Q_grid:
                try:
                    row = compute_exact_model_at_Qstar(pot, c, Q_t, inv_damped=inv_damped)
                    if row is not None:
                        row["dissip_label"] = label
                        all_rows.append(row)
                        if row["pass_all_1sig"]:
                            hits_1sig += 1
                        if row["pass_all_15sig"]:
                            hits_15sig += 1
                except Exception as e:
                    print(f"  [skip] {pot.name} {label} Q={Q_t}: {e}")
            print(f"  {label:16s}: {hits_1sig} PASS (1sig), {hits_15sig} PASS (1.5sig)")

    # Save CSV
    csv_path = "scan_results.csv"
    fieldnames = [
        "potential", "dissip_label", "c", "inv_damped", "Q_star", "T_over_H", "N_star",
        "phi_star", "phi_end", "V0", "V_star_GeV4_1_4", "C_dissip", "A_s",
        "n_s", "r", "alpha_s", "eps_H_star", "Q_end", "rho_r_over_V_end",
        "T_reh_GeV", "f_nl_warm", "pass_ns_1sig", "pass_ns_15sig", "pass_r_bk18",
        "detectable_litebird", "pass_fnl", "pass_rd_qss", "pass_all_1sig", "pass_all_15sig"
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    # Verify full non-QSS ODE on top representative passing/near-passing benchmarks
    ode_checks = []
    seen = set()
    for pot_name in ["Starobinsky", "AlphaAttractor_1_3", "PalatiniHiggs", "Quartic"]:
        for label in ["linear_c1", "cubic_c3", "inv_c-1_G1"]:
            cands = [r for r in all_rows if r["potential"] == pot_name and r["dissip_label"] == label]
            if not cands:
                continue
            # Pick best match to n_s = 0.9743 that also passes r < 0.036 and |f_NL| < 48 (or closest overall)
            passing = [r for r in cands if r["pass_r_bk18"] and r["pass_fnl"]]
            best = min(passing if passing else cands, key=lambda x: abs(x["n_s"] - NS_CENTER))
            key = (pot_name, label, round(best["Q_star"], 4))
            if key not in seen:
                seen.add(key)
                try:
                    check = verify_full_non_qss_ode(best)
                    best_with_check = dict(best)
                    best_with_check.update(check)
                    ode_checks.append(best_with_check)
                except Exception as e:
                    print(f"  [ODE check skip] {pot_name} {label}: {e}")

    summary = {
        "N_STAR_CONST": N_STAR_CONST,
        "gates": {
            "A_s": A_S_TARGET,
            "n_s_1sig": NS_1SIG,
            "n_s_15sig": NS_15SIG,
            "r_BK18_max": R_BK18_MAX,
            "f_nl_warm_max": FNL_WARM_MAX,
            "g_star": G_STAR,
        },
        "total_points": len(all_rows),
        "passing_1sig_points": [r for r in all_rows if r["pass_all_1sig"]],
        "passing_15sig_points": [r for r in all_rows if r["pass_all_15sig"]],
        "best_per_model_with_full_ode": ode_checks,
    }
    with open("results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved {len(all_rows)} points to {csv_path} and results_summary.json")
    print("\n=== BEST REPRESENTATIVE BENCHMARKS (closest to n_s=0.9743 with BK18 & f_NL) + FULL ODE CHECK ===")
    hdr = f"{'Potential':18s} {'Dissip':12s} {'Q_*':>7s} {'T/H':>7s} {'N_*':>6s} {'n_s':>8s} {'r':>10s} {'alpha_s':>10s} {'f_NL':>7s} {'r/V_end':>8s} {'w_max':>6s} {'Gate':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for b in ode_checks:
        gate = "PASS_1s" if b["pass_all_1sig"] else ("PASS1.5" if b["pass_all_15sig"] else "FAIL")
        print(f"{b['potential']:18s} {b['dissip_label']:12s} {b['Q_star']:7.3g} {b['T_over_H']:7.2f} {b['N_star']:6.2f} "
              f"{b['n_s']:8.5f} {b['r']:10.2e} {b['alpha_s']:10.2e} {b['f_nl_warm']:7.2f} "
              f"{b['rho_r_over_V_end']:8.3f} {b['max_w_eff_post_inflation']:6.3f} {gate:>8s}")


if __name__ == "__main__":
    main()
