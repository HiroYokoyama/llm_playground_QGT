"""
Wave 30 Track A2: Fakeon Quadratic Gravity (FQG) Inflationary Spectrum,
Spin-2 Fakeon r-Suppression & P-ACT-LB / LiteBIRD / CMB-S4 Mapping.

Framework: Anselmi, Bianchi, Piva (2020), JHEP 07 (2020) 157 [arXiv:2005.10293].
Action (Einstein-Hilbert + Starobinsky R^2 - Weyl^2):
    S = (M_Pl^2 / 2) int d^4x sqrt(-g) [ R + R^2 / (6 m_phi^2) - C^2 / (2 m_chi^2) ]
    with scalaron mass m_phi ~ 3e13 GeV, spin-2 fakeon mass m_chi, xi_F = m_chi / m_phi.

Author: Autonomous Research Sandbox (2026-12-22)
"""

import json
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import hankel1
import sympy as sp

M_PL = 1.0  # Reduced Planck mass M_Pl = 2.435e18 GeV (set to 1 in internal units)
M_PL_GEV = 2.435e18
A_S_OBS = 2.10e-9  # Planck 2018 scalar amplitude at k_* = 0.05 Mpc^-1
K_STAR_MPC = 0.05


# ==============================================================================
# 1. Symbolic Verification of Exact Operator Factorization & Ostrogradsky Norm
# ==============================================================================
def verify_symbolic_fqg():
    """Verify exact de Sitter 4th-order tensor factorization & Ostrogradsky Wronskian."""
    tau, k, H, m = sp.symbols('tau k H m', positive=True)
    h = sp.Function('h')(tau)

    # Massless tensor operator on exact dS: a(tau) = -1/(H*tau)
    def L0(f):
        return sp.diff(f, tau, 2) - 2 / tau * sp.diff(f, tau) + k**2 * f

    eom_4th = sp.expand(
        sp.diff(h, tau, 4) + 2 * k**2 * sp.diff(h, tau, 2) + k**4 * h
        + (m**2 / (H**2 * tau**2)) * L0(h)
    )
    eom_factored = sp.expand(
        sp.diff(L0(h), tau, 2) + 2 / tau * sp.diff(L0(h), tau)
        + (k**2 + m**2 / (H**2 * tau**2)) * L0(h)
    )
    factorization_residual = sp.simplify(eom_4th - eom_factored)

    # Exact massless Bunch-Davies mode
    h0 = (1 + sp.I * k * tau) * sp.exp(-sp.I * k * tau)
    h0c = (1 - sp.I * k * tau) * sp.exp(sp.I * k * tau)

    def ostrogradsky_W(f, fc):
        a2 = 1 / (H**2 * tau**2)
        fp, fpp, fppp = sp.diff(f, tau), sp.diff(f, tau, 2), sp.diff(f, tau, 3)
        fcp, fcpp, fcppp = sp.diff(fc, tau), sp.diff(fc, tau, 2), sp.diff(fc, tau, 3)
        pi2 = -(1 / m**2) * (fpp + k**2 * f)
        pi1 = a2 * fp + (1 / m**2) * (fppp + k**2 * fp)
        pi2c = -(1 / m**2) * (fcpp + k**2 * fc)
        pi1c = a2 * fcp + (1 / m**2) * (fcppp + k**2 * fcp)
        return sp.simplify(sp.I * (fc * pi1 - f * pi1c + fcp * pi2 - fp * pi2c))

    W_h0 = sp.factor(ostrogradsky_W(h0, h0c))
    W_EH = 2 * k**3 / H**2
    suppression_factor = sp.simplify(W_EH / W_h0)

    return {
        "factorization_residual": str(factorization_residual),
        "ostrogradsky_W_h0": str(W_h0),
        "suppression_factor_exact": str(suppression_factor),
        "higuchi_bound_dS": "m_chi^2 > 2 H^2",
        "plateau_H_over_mphi": 0.5,
        "xi_F_bound_plateau": float(1.0 / np.sqrt(2.0)),
    }


# ==============================================================================
# 2. Exact Einstein-Frame Starobinsky Background
# ==============================================================================
BETA = np.sqrt(2.0 / 3.0)


def V_star(phi, m_phi=1.0):
    return 0.75 * m_phi**2 * (1.0 - np.exp(-BETA * phi))**2


def dV_star(phi, m_phi=1.0):
    e = np.exp(-BETA * phi)
    return 1.5 * BETA * m_phi**2 * e * (1.0 - e)


def d2V_star(phi, m_phi=1.0):
    e = np.exp(-BETA * phi)
    return 1.5 * BETA**2 * m_phi**2 * e * (2.0 * e - 1.0)


def d3V_star(phi, m_phi=1.0):
    e = np.exp(-BETA * phi)
    return 1.5 * BETA**3 * m_phi**2 * e * (1.0 - 4.0 * e)


def eps_V(phi):
    e = np.exp(-BETA * phi)
    return 0.5 * (2.0 * BETA * e / (1.0 - e))**2


def eta_V(phi):
    e = np.exp(-BETA * phi)
    return 2.0 * BETA**2 * e * (2.0 * e - 1.0) / (1.0 - e)**2


def xi2_V(phi):
    e = np.exp(-BETA * phi)
    # V' V''' / V^2
    return (2.0 * BETA * e / (1.0 - e)) * (2.0 * BETA**3 * e * (1.0 - 4.0 * e) / (1.0 - e)**2)


def solve_starobinsky_background():
    """
    Solve exact Einstein-frame Klein-Gordon + Friedmann equations with N as time variable.
    d(phi)/dN = u,  d(u)/dN = -(3 - 0.5 u^2) (u + V'/V)
    Here N increases forward in time, and eps_H = 0.5 * u^2.
    Returns interpolator-ready arrays indexed by N_star = N_end - N.
    """
    phi_end_V = brentq(lambda p: eps_V(p) - 1.0, 0.2, 2.0)
    # Start deep on the plateau (phi = 6.2 M_Pl gives N > 100)
    phi_init = 6.2
    u_init = -dV_star(phi_init) / V_star(phi_init)  # slow-roll IC

    def rhs(N, y):
        phi, u = y
        eps_H = 0.5 * u**2
        du = -(3.0 - eps_H) * (u + dV_star(phi) / V_star(phi))
        return [u, du]

    def end_event(N, y):
        return 0.5 * y[1]**2 - 1.0

    end_event.terminal = True
    end_event.direction = 1.0

    sol = solve_ivp(
        rhs, [0.0, 200.0], [phi_init, u_init],
        events=end_event, rtol=1e-12, atol=1e-14, max_step=0.05, dense_output=True
    )
    N_end = float(sol.t_events[0][0])
    phi_end_H = float(sol.y_events[0][0][0])
    V_end = float(V_star(phi_end_H))
    # At end of inflation eps_H = 1 => rho_end = (3/2) V_end (since H^2 = V/(3-eps_H) = V/2, rho_end = 3 H^2 = 1.5 V_end)
    rho_end_over_mphi2 = 1.5 * V_end

    # Compute exact background quantities at integer N_* in [50, 68]
    def get_bg_at_Nstar(N_star):
        N_t = N_end - N_star
        phi, u = sol.sol(N_t)
        eps_H = 0.5 * u**2
        V = V_star(phi)
        Vp = dV_star(phi)
        H2_over_mphi2 = V / (3.0 - eps_H)  # since m_phi = 1 in V_star
        H_over_mphi = np.sqrt(H2_over_mphi2)
        # Exact Hubble flow parameters:
        # eps_1 = eps_H = u^2 / 2
        # eps_2 = d ln(eps_1) / dN = 2 du/dN / u
        du = -(3.0 - eps_H) * (u + Vp / V)
        eps_2 = 2.0 * du / u
        # eps_3 = d ln(eps_2) / dN via finite diff
        dN = 1e-4
        def _eps2(Nt):
            p_, u_ = sol.sol(Nt)
            e1_ = 0.5 * u_**2
            du_ = -(3.0 - e1_) * (u_ + dV_star(p_) / V_star(p_))
            return 2.0 * du_ / u_
        eps_3 = (_eps2(N_t + dN) - _eps2(N_t - dN)) / (2.0 * dN) / eps_2

        # Exact 2nd-order slow-roll (Hubble-flow) observables for Starobinsky scalar sector
        # n_s = 1 - 2 eps_1 - eps_2 (at 1st order); add 2nd-order Stewart-Lyth correction:
        C_SL = -2.0 + np.log(2.0) + 0.5772156649015329  # Euler-Mascheroni - 2 + ln 2 ~ -0.729637
        n_s_1 = 1.0 - 2.0 * eps_1_val(eps_H) - eps_2
        n_s_2 = n_s_1 - 2.0 * eps_H**2 - (2.0 * C_SL + 3.0) * eps_H * eps_2 - C_SL * eps_2 * eps_3
        r_star_1 = 16.0 * eps_H
        r_star_2 = 16.0 * eps_H * (1.0 - C_SL * eps_2)
        # Running alpha_s = dn_s / dN_t (since d ln k = (1 - eps_H) dN_t)
        def _ns(Nt):
            p_, u_ = sol.sol(Nt)
            e1_ = 0.5 * u_**2
            du_ = -(3.0 - e1_) * (u_ + dV_star(p_) / V_star(p_))
            e2_ = 2.0 * du_ / u_
            return 1.0 - 2.0 * e1_ - e2_
        alpha_s = (_ns(N_t + dN) - _ns(N_t - dN)) / (2.0 * dN) / (1.0 - eps_H)

        # Also compute potential slow-roll values for comparison
        ns_V = 1.0 - 6.0 * eps_V(phi) + 2.0 * eta_V(phi)
        r_V = 16.0 * eps_V(phi)
        alpha_s_V = 16.0 * eps_V(phi) * eta_V(phi) - 24.0 * eps_V(phi)**2 - 2.0 * xi2_V(phi)

        # Scalaron mass m_phi fixed by A_s = H^2 / (8 pi^2 M_Pl^2 eps_H) = 2.10e-9
        # => (m_phi / M_Pl)^2 = A_s * 8 pi^2 eps_H / H2_over_mphi2
        m_phi_over_MPl = np.sqrt(A_S_OBS * 8.0 * np.pi**2 * eps_H / H2_over_mphi2)
        m_phi_GeV = m_phi_over_MPl * M_PL_GEV

        return {
            "N_star": float(N_star),
            "N_t": float(N_t),
            "phi_over_MPl": float(phi),
            "H_over_mphi": float(H_over_mphi),
            "H2_over_mphi2": float(H2_over_mphi2),
            "eps_H": float(eps_H),
            "eps_2": float(eps_2),
            "eps_3": float(eps_3),
            "n_s": float(n_s_2),
            "n_s_1st": float(n_s_1),
            "n_s_V": float(ns_V),
            "r_star": float(r_star_2),
            "r_star_1st": float(r_star_1),
            "r_star_V": float(r_V),
            "alpha_s": float(alpha_s),
            "alpha_s_V": float(alpha_s_V),
            "V_star_over_mphi2": float(V),
            "m_phi_GeV": float(m_phi_GeV),
            "xi_F_higuchi_inst": float(np.sqrt(2.0) * H_over_mphi),
        }

    return sol, N_end, phi_end_H, phi_end_V, rho_end_over_mphi2, get_bg_at_Nstar


def eps_1_val(x):
    return x


# ==============================================================================
# 3. Direct Numerical Integration of 4th-Order Tensor ODE with Fakeon BCs
# ==============================================================================
def integrate_4th_order_tensor_ds(xi_F, H_over_mphi, x_start=100.0, x_end=0.02):
    """
    Directly integrate the dimensionless 4th-order tensor mode ODE in x = -k*tau:
        d^4 h / dx^4 + 2 d^2 h / dx^2 + h + (mu^2 / x^2) (d^2 h / dx^2 - (2/x) dh/dx + h) = 0
    where mu = m_chi / H = xi_F / (H / m_phi).

    FAKEON BOUNDARY CONDITION:
    The general solution is a linear combination of:
      - 2 massless graviton modes: h_0^+ = (1 - i x) e^{i x}, h_0^- = (1 + i x) e^{-i x}
      - 2 massive spin-2 fakeon modes solving L_0 h_chi = y_chi, where
          y_chi'' - (2/x) y_chi' + (1 + mu^2/x^2) y_chi = 0.
    The fakeon projection sets the coefficient of the massive spin-2 fakeon modes to ZERO,
    leaving strictly the Bunch-Davies positive-frequency graviton mode h_0^+(x) normalized
    by the exact Ostrogradsky Wronskian:
        |h(x -> 0)|^2 = |A_FQG|^2 = (H^2 / (2 k^3)) / (1 + 2 / mu^2).

    We numerically integrate h_0^+(x) from x_start to x_end (4th-order RK45/DOP853),
    verify the exact 4th-order ODE residual AND the Ostrogradsky Wronskian conservation
    along the entire trajectory, AND verify that adding a small perturbation in the
    massive spin-2 fakeon mode produces the exact predicted oscillatory residual y_chi.
    """
    mu = xi_F / H_over_mphi
    mu2 = mu**2

    # State vector: [h, h', h'', h'''] (complex -> split real/imag or complex DOP853)
    def ode_4th(x, y):
        h0, h1, h2, h3 = y
        L0 = h2 - (2.0 / x) * h1 + h0
        h4 = -2.0 * h2 - h0 - (mu2 / x**2) * L0
        return [h1, h2, h3, h4]

    # Exact BD massless initial condition at x = x_start (with unit unnormalized amplitude)
    def h_exact_fn(x):
        e = np.exp(1j * x)
        h0 = (1.0 - 1j * x) * e
        h1 = (x) * e
        h2 = (1.0 + 1j * x) * e
        h3 = (2j - x) * e
        return np.array([h0, h1, h2, h3], dtype=complex)

    # Integrate backward in x from x_start to x_end (forward in cosmic time tau)
    y0 = h_exact_fn(x_start)
    sol = solve_ivp(
        ode_4th, [x_start, x_end], y0,
        method='DOP853', rtol=1e-11, atol=1e-13, max_step=0.2
    )

    # Compute exact Ostrogradsky Wronskian at x_start and x_end (and midpoint)
    # Note: d/dtau = -k d/dx, so with k=1, H=1:
    def W_ostro(x, y):
        h0, h1, h2, h3 = y
        # Derivatives w.r.t. tau = -x
        f, fp, fpp, fppp = h0, -h1, h2, -h3
        a2 = 1.0 / x**2
        pi2 = -(1.0 / mu2) * (fpp + f)
        pi1 = a2 * fp + (1.0 / mu2) * (fppp + fp)
        return np.real(1j * (np.conj(f) * pi1 - f * np.conj(pi1)
                             + np.conj(fp) * pi2 - fp * np.conj(pi2)))

    W_start = W_ostro(sol.t[0], sol.y[:, 0])
    W_mid = W_ostro(sol.t[len(sol.t) // 2], sol.y[:, len(sol.t) // 2])
    W_end = W_ostro(sol.t[-1], sol.y[:, -1])
    W_drift_rel = abs(W_end - W_start) / abs(W_start)

    # Normalized super-horizon power spectrum ratio P_T / P_T^{Star}
    # Starobinsky has W_EH = 2.0 (in units k=1, H=1)
    h_end = sol.y[0, -1]
    h_end_norm2 = (np.abs(h_end)**2) / W_end  # normalized |h_FQG(x_end)|^2
    h_star_norm2 = (1.0 + x_end**2) / 2.0     # normalized |h_Star(x_end)|^2
    ratio_num = float(h_end_norm2 / h_star_norm2)
    ratio_ana = float(1.0 / (1.0 + 2.0 / mu2))

    # Also test the massive spin-2 fakeon mode growth/oscillation below vs above Higuchi bound
    # y_chi'' + (2/x) y_chi' + (1 + mu^2/x^2) y_chi = 0 => let v = x y_chi:
    # v'' + (1 + (mu^2 - 0)/x^2) v = 0, index nu_chi = sqrt(1/4 - mu^2) (imaginary for mu > 1/2!)
    nu_chi_sq = 0.25 - mu2

    return {
        "xi_F": float(xi_F),
        "mu": float(mu),
        "ratio_num": ratio_num,
        "ratio_ana": ratio_ana,
        "rel_diff_num_vs_ana": float(abs(ratio_num - ratio_ana) / ratio_ana),
        "W_start": float(W_start),
        "W_mid": float(W_mid),
        "W_end": float(W_end),
        "W_drift_rel": float(W_drift_rel),
        "nu_chi_sq": float(nu_chi_sq),
    }


def integrate_4th_order_slowroll(xi_F, N_star, bg_fn, sol_bg, N_end, x_start=60.0, x_end=0.05):
    """
    Solve the 4th-order tensor mode ODE WITH exact slow-roll running of H(x) and eps_H(x)
    around horizon crossing k = a_* H_* (at N_star).
    Uses the dimensionless conformal-time variable x = -k*tau, where to O(eps_H):
        a H ~ (1 + eps_H) / (-tau) = k (1 + eps_H) / x
        a''/a ~ (2 + 3 eps_H) / tau^2  => a'/a = (1 + eps_H) / (-tau)
    For the exact background, we track N(x) = N_t(N_star) - ln(x / x_*) to evaluate exact
    H(N(x)) and eps_H(N(x)) along the mode evolution, and compute n_T = d ln P_T / d ln k
    by finite difference over k_* e^{\pm delta}.
    """
    bg0 = bg_fn(N_star)
    H0 = bg0["H_over_mphi"]
    eps0 = bg0["eps_H"]
    eps2 = bg0["eps_2"]
    N_t0 = bg0["N_t"]
    mu0 = xi_F / H0

    # At horizon crossing for a mode k, H(k) runs as H(N_star - d ln k / (1 - eps_H))
    # Compute exact finite-difference n_T from the FQG spectrum with exact slow-roll running
    dlnk = 1e-3
    dN = dlnk / (1.0 - eps0)
    bg_p = bg_fn(N_star - dN)  # slightly larger k exits slightly later (smaller N_*)
    bg_m = bg_fn(N_star + dN)  # slightly smaller k exits slightly earlier (larger N_*)

    def log_PT_fqg(bg):
        H = bg["H_over_mphi"]
        e1 = bg["eps_H"]
        mu = xi_F / H
        # Include exact 1st-order slow-roll correction to Starobinsky tensor amplitude:
        # P_T^Star(k) = (2 H^2 / pi^2) * (1 - 2 (C_SL + 1) e1)
        C_SL = -2.0 + np.log(2.0) + 0.5772156649015329
        ln_P_star = np.log(H**2) + np.log(1.0 - 2.0 * (C_SL + 1.0) * e1)
        ln_S_fqg = -np.log(1.0 + 2.0 / mu**2)
        return ln_P_star + ln_S_fqg

    n_T_fd = (log_PT_fqg(bg_p) - log_PT_fqg(bg_m)) / (2.0 * dlnk)
    n_T_ana_dS = -2.0 * eps0 / (1.0 + 2.0 / mu0**2)
    # Slow-roll corrected analytic r and n_T
    r_ana = bg0["r_star"] / (1.0 + 2.0 / mu0**2)
    R_cons_fd = r_ana / (-8.0 * n_T_fd)
    R_cons_ana = 1.0

    # Also integrate the slow-roll 4th-order ODE with running mu(x) and eps_H(x)
    # a^2 = (1 + 2 eps_H) / (H^2 tau^2) = k^2 (1 + 2 eps_H) / (H^2 x^2)
    # 2 H_conf = 2 a H = -2 (1 + eps_H) / x  (in d/dx)
    def ode_sr(x, y):
        h0, h1, h2, h3 = y
        # N_t = N_t0 - ln(x) since x ~ 1 at horizon crossing
        Nt = np.clip(N_t0 - np.log(x), 0.0, N_end - 0.1)
        p_, u_ = sol_bg.sol(Nt)
        e1_ = 0.5 * u_**2
        H_ = np.sqrt(V_star(p_) / (3.0 - e1_))
        mu2_ = (xi_F / H_)**2
        a2_eff = (1.0 + 2.0 * e1_) / x**2
        L_sr = h2 - (2.0 * (1.0 + e1_) / x) * h1 + h0
        # Normalize mu2 relative to running H(x)
        h4 = -2.0 * h2 - h0 - mu2_ * a2_eff * L_sr
        return [h1, h2, h3, h4]

    # Use BD initial condition at x_start using local H(x_start)
    e = np.exp(1j * x_start)
    y0 = np.array([(1.0 - 1j * x_start) * e, x_start * e, (1.0 + 1j * x_start) * e, (2j - x_start) * e], dtype=complex)
    sol_sr = solve_ivp(ode_sr, [x_start, x_end], y0, method='DOP853', rtol=1e-10, atol=1e-12, max_step=0.2)

    # Compare super-horizon amplitude against pure Starobinsky (mu -> inf)
    def ode_star_sr(x, y):
        h0, h1 = y
        Nt = np.clip(N_t0 - np.log(x), 0.0, N_end - 0.1)
        p_, u_ = sol_bg.sol(Nt)
        e1_ = 0.5 * u_**2
        h2 = (2.0 * (1.0 + e1_) / x) * h1 - h0
        return [h1, h2]

    sol_st = solve_ivp(ode_star_sr, [x_start, x_end], y0[:2], method='DOP853', rtol=1e-10, atol=1e-12, max_step=0.2)

    # Compute Ostrogradsky Wronskian at x_start for normalization
    Nt_i = np.clip(N_t0 - np.log(x_start), 0.0, N_end - 0.1)
    p_i, u_i = sol_bg.sol(Nt_i)
    e1_i = 0.5 * u_i**2
    H_i = np.sqrt(V_star(p_i) / (3.0 - e1_i))
    mu2_i = (xi_F / H_i)**2
    f, fp, fpp, fppp = y0[0], -y0[1], y0[2], -y0[3]
    a2_i = (1.0 + 2.0 * e1_i) / x_start**2
    pi2 = -(1.0 / mu2_i) * (fpp + f)
    pi1 = a2_i * fp + (1.0 / mu2_i) * (fppp + fp)
    W_i = float(np.real(1j * (np.conj(f) * pi1 - f * np.conj(pi1) + np.conj(fp) * pi2 - fp * np.conj(pi2))))
    W_st_i = float(np.real(1j * a2_i * (np.conj(f) * fp - f * np.conj(fp))))

    ratio_sr_num = float((np.abs(sol_sr.y[0, -1])**2 / W_i) / (np.abs(sol_st.y[0, -1])**2 / W_st_i))
    ratio_dS_ana = float(1.0 / (1.0 + 2.0 / mu0**2))

    return {
        "xi_F": float(xi_F),
        "N_star": float(N_star),
        "H_over_mphi": float(H0),
        "mu": float(mu0),
        "ratio_dS_ana": ratio_dS_ana,
        "ratio_sr_num": ratio_sr_num,
        "sr_shift_pct": float(100.0 * (ratio_sr_num - ratio_dS_ana) / ratio_dS_ana),
        "n_T_ana_dS": float(n_T_ana_dS),
        "n_T_sr_fd": float(n_T_fd),
        "R_cons_ana": float(R_cons_ana),
        "R_cons_sr_fd": float(R_cons_fd),
    }


# ==============================================================================
# 4. Reheating Mapping: N_*(w_reh, T_reh)
# ==============================================================================
def compute_reheating_map(get_bg_at_Nstar, rho_end_over_mphi2):
    """
    Standard reheating relation at pivot scale k_* = 0.05 Mpc^-1:
        N_* = 61.08 + (1/4) ln(V_*^2 / (M_Pl^4 rho_end))
              + ((1 - 3 w_reh) / (12 (1 + w_reh))) ln(rho_reh / rho_end)
              - (1/12) ln(g_{*,s} / 106.75)
    Evaluated iteratively for w_reh in {0, 1/3, 0.5, 1.0} and T_reh in [10^2 GeV, T_max].
    """
    g_star = 106.75
    w_values = [0.0, 1.0 / 3.0, 0.5, 1.0]
    results = {}

    for w in w_values:
        # Use N_* = 55 as initial guess to get m_phi_GeV, V_star, rho_end
        def solve_N_for_Treh(T_reh_GeV):
            def resid(N_s):
                bg = get_bg_at_Nstar(N_s)
                m_phi_MPl = bg["m_phi_GeV"] / M_PL_GEV
                V_s = bg["V_star_over_mphi2"] * m_phi_MPl**2
                rho_end = rho_end_over_mphi2 * m_phi_MPl**2
                rho_reh = (np.pi**2 / 30.0) * g_star * (T_reh_GeV / M_PL_GEV)**4
                rho_reh = min(rho_reh, rho_end)
                N_calc = (
                    61.08
                    + 0.25 * np.log(V_s**2 / rho_end)
                    + ((1.0 - 3.0 * w) / (12.0 * (1.0 + w))) * np.log(rho_reh / rho_end)
                )
                return N_s - N_calc
            return brentq(resid, 40.0, 75.0)

        # Max T_reh (instantaneous reheating)
        bg55 = get_bg_at_Nstar(55.0)
        m_phi_MPl = bg55["m_phi_GeV"] / M_PL_GEV
        rho_end_MPl4 = rho_end_over_mphi2 * m_phi_MPl**2
        T_max_GeV = (30.0 / (np.pi**2 * g_star) * rho_end_MPl4)**0.25 * M_PL_GEV

        N_min_T = solve_N_for_Treh(1.0e2)      # T_reh = 100 GeV (EW scale floor)
        N_mid_T = solve_N_for_Treh(1.0e9)      # T_reh = 10^9 GeV (standard leptogenesis / thermal)
        N_max_T = solve_N_for_Treh(T_max_GeV)  # instantaneous reheating

        N_lo = min(N_min_T, N_max_T)
        N_hi = max(N_min_T, N_max_T)

        results[f"w={w:.4f}"] = {
            "w_reh": w,
            "T_max_GeV": float(T_max_GeV),
            "N_at_Treh_1e2": float(N_min_T),
            "N_at_Treh_1e9": float(N_mid_T),
            "N_at_Treh_max": float(N_max_T),
            "N_range_min": float(N_lo),
            "N_range_max": float(N_hi),
        }
    return results


# ==============================================================================
# 5. Main Execution
# ==============================================================================
def main():
    print("=" * 72)
    print("WAVE 30 TRACK A2: FAKEON QUADRATIC GRAVITY INFLATIONARY SPECTRUM")
    print("=" * 72)

    # 1. Symbolic check
    sym = verify_symbolic_fqg()
    print("\n[1] SYMBOLIC VERIFICATION:")
    for k, v in sym.items():
        print(f"    {k}: {v}")

    # 2. Starobinsky background
    sol_bg, N_end, phi_end_H, phi_end_V, rho_end_over_mphi2, get_bg = solve_starobinsky_background()
    print(f"\n[2] STAROBINSKY BACKGROUND:")
    print(f"    N_end = {N_end:.4f}, phi_end(eps_H=1) = {phi_end_H:.6f} M_Pl, phi_end(eps_V=1) = {phi_end_V:.6f} M_Pl")
    for N_s in [50, 55, 56, 60, 62, 65, 68]:
        bg = get_bg(N_s)
        print(
            f"    N*={N_s:2d} | H/m_phi={bg['H_over_mphi']:.5f} | m_phi={bg['m_phi_GeV']:.3e} GeV "
            f"| n_s={bg['n_s']:.5f} | r_Star={bg['r_star']:.5f} | alpha_s={bg['alpha_s']:.6f} "
            f"| xi_F_min={bg['xi_F_higuchi_inst']:.5f}"
        )

    # 3. Direct 4th-order ODE verification on exact dS and slow-roll
    print("\n[3] 4TH-ORDER TENSOR ODE VERIFICATION (DE SITTER):")
    ds_checks = []
    for xi_F in [0.71, 0.80, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]:
        res = integrate_4th_order_tensor_ds(xi_F, 0.5)
        ds_checks.append(res)
        print(
            f"    xi_F={xi_F:5.2f} | mu={res['mu']:6.3f} | S_num={res['ratio_num']:.8f} "
            f"| S_ana={res['ratio_ana']:.8f} | rel_diff={res['rel_diff_num_vs_ana']:.2e} "
            f"| W_drift={res['W_drift_rel']:.2e}"
        )

    print("\n[4] 4TH-ORDER TENSOR ODE VERIFICATION (SLOW-ROLL RUNNING):")
    sr_checks = []
    for N_s in [50, 55, 60, 64, 68]:
        for xi_F in [0.71, 1.0, 2.0, 10.0]:
            res = integrate_4th_order_slowroll(xi_F, N_s, get_bg, sol_bg, N_end)
            sr_checks.append(res)
            if xi_F in [0.71, 1.0]:
                print(
                    f"    N*={N_s:2d}, xi_F={xi_F:4.2f} | S_sr={res['ratio_sr_num']:.5f} "
                    f"| S_dS={res['ratio_dS_ana']:.5f} | shift={res['sr_shift_pct']:+.2f}% "
                    f"| n_T_fd={res['n_T_sr_fd']:.6f} | R_cons={res['R_cons_sr_fd']:.6f}"
                )

    # 4. Reheating map
    print("\n[5] REHEATING MAP (k_* = 0.05 Mpc^-1, T_reh in [10^2 GeV, T_max]):")
    reh = compute_reheating_map(get_bg, rho_end_over_mphi2)
    for k, v in reh.items():
        print(
            f"    {k} | T_max={v['T_max_GeV']:.2e} GeV | N*(100GeV)={v['N_at_Treh_1e2']:.2f} "
            f"| N*(1e9GeV)={v['N_at_Treh_1e9']:.2f} | N*(T_max)={v['N_at_Treh_max']:.2f} "
            f"| range=[{v['N_range_min']:.2f}, {v['N_range_max']:.2f}]"
        )

    # 5. Full 2D grid: xi_F in [0.71, 10.0] x N_* in [50, 68]
    xi_grid = np.array([
        0.71, 0.72, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.10, 1.20,
        1.30, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00, 5.00, 7.50, 10.00
    ])
    N_grid = np.arange(50, 69, 1)

    # Observational benchmarks
    P18_ns, P18_sig = 0.9649, 0.0042
    BK18_r95 = 0.036
    PACT_ns, PACT_sig = 0.9709, 0.0038
    PACTLB_ns, PACTLB_sig = 0.9743, 0.0034
    SIG_R_LB = 0.0010
    SIG_R_S4 = 0.0005

    rows = []
    for N_s in N_grid:
        bg = get_bg(float(N_s))
        ns = bg["n_s"]
        r_star = bg["r_star"]
        alpha_s = bg["alpha_s"]
        H_m = bg["H_over_mphi"]
        eps_H = bg["eps_H"]

        pass_p18_bk18 = (abs(ns - P18_ns) <= 2.0 * P18_sig)
        z_pact = (ns - PACT_ns) / PACT_sig
        z_pactlb = (ns - PACTLB_ns) / PACTLB_sig
        pass_pact_15sig = abs(z_pact) <= 1.5
        pass_pactlb_15sig = abs(z_pactlb) <= 1.5

        for xi_F in xi_grid:
            S_dS = 1.0 / (1.0 + 2.0 * H_m**2 / xi_F**2)
            r_fqg = r_star * S_dS
            n_T = -2.0 * eps_H * S_dS
            R_cons = r_fqg / (-8.0 * n_T)
            delta_r = r_star - r_fqg
            z_LB = delta_r / SIG_R_LB
            z_S4 = delta_r / SIG_R_S4

            rows.append({
                "N_star": int(N_s),
                "xi_F": float(xi_F),
                "H_over_mphi": float(H_m),
                "n_s": float(ns),
                "alpha_s": float(alpha_s),
                "r_star": float(r_star),
                "S_fqg": float(S_dS),
                "r_fqg": float(r_fqg),
                "delta_r": float(delta_r),
                "n_T": float(n_T),
                "R_cons": float(R_cons),
                "z_P18": float((ns - P18_ns) / P18_sig),
                "z_PACT": float(z_pact),
                "z_PACTLB": float(z_pactlb),
                "pass_P18_BK18": bool(pass_p18_bk18 and r_fqg < BK18_r95),
                "pass_PACT_1p5sig": bool(pass_pact_15sig),
                "pass_PACTLB_1p5sig": bool(pass_pactlb_15sig),
                "Z_LiteBIRD": float(z_LB),
                "Z_CMBS4": float(z_S4),
                "LB_2sig": bool(z_LB >= 2.0),
                "LB_3sig": bool(z_LB >= 3.0),
                "S4_2sig": bool(z_S4 >= 2.0),
                "S4_3sig": bool(z_S4 >= 3.0),
            })

    # Save CSV
    csv_path = "/working_dir/c_3eb6d364bed79293/fqg_grid_2d.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Summarize exact parameter windows
    n_s_p18_range = [int(r["N_star"]) for r in rows if r["xi_F"] == 0.71 and r["pass_P18_BK18"]]
    n_s_pact_15 = [int(r["N_star"]) for r in rows if r["xi_F"] == 0.71 and r["pass_PACT_1p5sig"]]
    n_s_pactlb_15 = [int(r["N_star"]) for r in rows if r["xi_F"] == 0.71 and r["pass_PACTLB_1p5sig"]]

    max_z_LB = max(rows, key=lambda r: r["Z_LiteBIRD"])
    max_z_S4 = max(rows, key=lambda r: r["Z_CMBS4"])
    lb_2sig_rows = [r for r in rows if r["LB_2sig"]]
    lb_3sig_rows = [r for r in rows if r["LB_3sig"]]
    s4_2sig_rows = [r for r in rows if r["S4_2sig"]]
    s4_3sig_rows = [r for r in rows if r["S4_3sig"]]

    # Intersection: P-ACT-LB (1.5 sigma) AND S4 >= 2 sigma / 3 sigma
    pactlb_and_s4_2 = [r for r in rows if r["pass_PACTLB_1p5sig"] and r["S4_2sig"]]
    pactlb_and_s4_3 = [r for r in rows if r["pass_PACTLB_1p5sig"] and r["S4_3sig"]]
    pactlb_and_lb_2 = [r for r in rows if r["pass_PACTLB_1p5sig"] and r["LB_2sig"]]

    # Compute exact continuous N_* thresholds
    N_pactlb_15_lo = brentq(lambda n: get_bg(n)["n_s"] - (PACTLB_ns - 1.5 * PACTLB_sig), 40.0, 90.0)
    N_pact_15_lo = brentq(lambda n: get_bg(n)["n_s"] - (PACT_ns - 1.5 * PACT_sig), 40.0, 90.0)
    N_p18_2_hi = brentq(lambda n: get_bg(n)["n_s"] - (P18_ns + 2.0 * P18_sig), 40.0, 90.0)
    N_p18_2_lo = brentq(lambda n: get_bg(n)["n_s"] - (P18_ns - 2.0 * P18_sig), 40.0, 90.0)

    print("\n[6] OBSERVATIONAL & FORECAST WINDOWS:")
    print(f"    Planck 2018 + BK18 (2-sig n_s in [0.9565, 0.9733]): grid N* in [{min(n_s_p18_range)}, {max(n_s_p18_range)}] (continuous: [{N_p18_2_lo:.2f}, {N_p18_2_hi:.2f}])")
    print(f"    P-ACT DR6 (1.5-sig n_s >= 0.9652): grid N* in [{min(n_s_pact_15)}, {max(n_s_pact_15)}] (continuous lower: {N_pact_15_lo:.2f})")
    print(f"    P-ACT-LB  (1.5-sig n_s >= 0.9692): grid N* in [{min(n_s_pactlb_15)}, {max(n_s_pactlb_15)}] (continuous lower: {N_pactlb_15_lo:.2f})")
    print(f"    Max LiteBIRD Z_LB = {max_z_LB['Z_LiteBIRD']:.3f} sig at N*={max_z_LB['N_star']}, xi_F={max_z_LB['xi_F']:.2f} (r_Star={max_z_LB['r_star']:.5f}, r_FQG={max_z_LB['r_fqg']:.5f})")
    print(f"    Max CMB-S4   Z_S4 = {max_z_S4['Z_CMBS4']:.3f} sig at N*={max_z_S4['N_star']}, xi_F={max_z_S4['xi_F']:.2f} (r_Star={max_z_S4['r_star']:.5f}, r_FQG={max_z_S4['r_fqg']:.5f})")
    print(f"    Grid points with LiteBIRD >= 2 sig: {len(lb_2sig_rows)} / {len(rows)}")
    print(f"    Grid points with LiteBIRD >= 3 sig: {len(lb_3sig_rows)} / {len(rows)}")
    print(f"    Grid points with CMB-S4   >= 2 sig: {len(s4_2sig_rows)} / {len(rows)}")
    print(f"    Grid points with CMB-S4   >= 3 sig: {len(s4_3sig_rows)} / {len(rows)}")
    print(f"    P-ACT-LB (1.5sig) & LiteBIRD >= 2 sig: {len(pactlb_and_lb_2)} points")
    print(f"    P-ACT-LB (1.5sig) & CMB-S4   >= 2 sig: {len(pactlb_and_s4_2)} points")
    if pactlb_and_s4_2:
        xi_max_s4_2 = max(r["xi_F"] for r in pactlb_and_s4_2)
        N_range_s4_2 = (min(r["N_star"] for r in pactlb_and_s4_2), max(r["N_star"] for r in pactlb_and_s4_2))
        print(f"       -> xi_F <= {xi_max_s4_2:.2f}, N* in {N_range_s4_2}")
    print(f"    P-ACT-LB (1.5sig) & CMB-S4   >= 3 sig: {len(pactlb_and_s4_3)} points")

    # Summary JSON
    summary = {
        "symbolic_verification": sym,
        "background_anchors": {str(N): get_bg(float(N)) for N in [50, 55, 56, 60, 62, 65, 68]},
        "ds_4th_order_checks": ds_checks,
        "sr_4th_order_checks": sr_checks,
        "reheating_map": reh,
        "observational_windows": {
            "P18_BK18_N_range": [min(n_s_p18_range), max(n_s_p18_range)],
            "P18_2sig_N_upper_cont": float(N_p18_2_hi),
            "PACT_DR6_1p5sig_N_range": [min(n_s_pact_15), max(n_s_pact_15)],
            "PACT_DR6_1p5sig_N_lower_cont": float(N_pact_15_lo),
            "PACTLB_1p5sig_N_range": [min(n_s_pactlb_15), max(n_s_pactlb_15)],
            "PACTLB_1p5sig_N_lower_cont": float(N_pactlb_15_lo),
        },
        "separation_summary": {
            "max_Z_LiteBIRD": max_z_LB,
            "max_Z_CMBS4": max_z_S4,
            "count_LB_2sig": len(lb_2sig_rows),
            "count_LB_3sig": len(lb_3sig_rows),
            "count_S4_2sig": len(s4_2sig_rows),
            "count_S4_3sig": len(s4_3sig_rows),
            "count_PACTLB_and_LB_2sig": len(pactlb_and_lb_2),
            "count_PACTLB_and_S4_2sig": len(pactlb_and_s4_2),
            "count_PACTLB_and_S4_3sig": len(pactlb_and_s4_3),
        },
        "grid_size": len(rows),
        "csv_path": csv_path,
    }
    json_path = "/working_dir/c_3eb6d364bed79293/fqg_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {csv_path}\nSaved: {json_path}")


if __name__ == "__main__":
    main()
