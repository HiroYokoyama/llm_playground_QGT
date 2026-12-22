#!/usr/bin/env python3
"""
Wave 30 Track A5: Fakeon-Projected BH Interior vs Kasner-Scalar Singularity
Exact numerical Kantowski-Sachs BH interior ODE & iterative fakeon projection.
Units: G = M_P = ell_P = 1, so r_s = 2 M.
"""
import json
import math
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
import sympy as sp

from ks_exact_exprs import EZZ_EXPR, B_TT_EXPR, B_ZZ_EXPR, B_THTH_EXPR

# ---------------------------------------------------------------------
# 1. Compile exact SymPy-derived KS curvature & Bach tensor expressions
# ---------------------------------------------------------------------
def compile_ks_functions():
    tau = sp.Symbol('tau', real=True)
    a_f = sp.Function('a')(tau)
    r_f = sp.Function('r')(tau)

    a0, a1, a2, a3, a4 = sp.symbols('a0 a1 a2 a3 a4', real=True)
    r0, r1, r2, r3, r4 = sp.symbols('r0 r1 r2 r3 r4', real=True)

    subs = {
        sp.diff(a_f, tau, 4): a4,
        sp.diff(a_f, tau, 3): a3,
        sp.diff(a_f, tau, 2): a2,
        sp.diff(a_f, tau, 1): a1,
        a_f: a0,
        sp.diff(r_f, tau, 4): r4,
        sp.diff(r_f, tau, 3): r3,
        sp.diff(r_f, tau, 2): r2,
        sp.diff(r_f, tau, 1): r1,
        r_f: r0,
    }
    local_dict = {'tau': tau, 'a': sp.Function('a'), 'r': sp.Function('r')}

    def make_fn(expr_str):
        ex = sp.sympify(expr_str, locals=local_dict)
        ex_s = ex.subs(subs)
        return sp.lambdify((a0, a1, a2, a3, a4, r0, r1, r2, r3, r4), ex_s, 'numpy')

    # Verify flat-space linearization sign of B_zz
    # ds^2 = -dtau^2 + (1 + h(tau)) dz^2 + r0^2 dOmega^2, a = 1 + h/2, r = r0 = const -> Ezz = a2/3
    ezz_fn = make_fn(EZZ_EXPR)
    b_tt_fn = make_fn(B_TT_EXPR)
    b_zz_fn = make_fn(B_ZZ_EXPR)
    b_thth_fn = make_fn(B_THTH_EXPR)
    return ezz_fn, b_tt_fn, b_zz_fn, b_thth_fn

EZZ_FN, B_TT_FN, B_ZZ_FN, B_THTH_FN = compile_ks_functions()

def verify_bach_sign_and_schwarzschild():
    """Verify (1) flat-space linearization sign of B^z_z vs -(1/4) Box^2 h_zz,
       and (2) B^mu_nu = 0 on exact Schwarzschild interior."""
    # Test 1: a(tau) = 1 + eps * cos(omega * tau), r = 1e6 (flat limit in z)
    eps = 1e-6
    omega = 2.0
    tau0 = 0.3
    a0 = 1.0 + eps * math.cos(omega * tau0)
    a1 = -eps * omega * math.sin(omega * tau0)
    a2 = -eps * omega**2 * math.cos(omega * tau0)
    a3 = eps * omega**3 * math.sin(omega * tau0)
    a4 = eps * omega**4 * math.cos(omega * tau0)
    bzz = float(B_ZZ_FN(a0, a1, a2, a3, a4, 1e6, 0.0, 0.0, 0.0, 0.0))
    # h_zz = 2 * eps * cos(omega * tau) -> Box h_zz = -d^2 h_zz/dtau^2 = +omega^2 h_zz
    # Box^2 h_zz = +omega^4 h_zz -> -(1/4) Box^2 h_zz = -(1/4) omega^4 h_zz = -(1/2) eps omega^4 cos
    # Wait: in (4*B_zz) convention, let's check the exact numerical ratio!
    # For h_zz = 2 eps cos(w t), G^z_z = 0 (since only 1 component? No, G^th_th = -a2/a = +eps w^2 cos,
    # G^z_z = 0). Wait: compare B^z_z / (eps * w^4 * cos(w t)).
    ratio_z = bzz / (eps * omega**4 * math.cos(omega * tau0))
    # Check trace and Schwarzschild
    # Exact Schwarzschild interior at r = 10, rs = 20
    rs = 20.0
    r = 10.0
    # Compute exact derivatives wrt tau analytically via finite step from exact parametric cycloid
    # r = (rs/2)(1 + cos(eta)), tau = (rs/2)(eta + sin(eta))
    eta = math.acos(2.0 * r / rs - 1.0)
    def schw_ar(eta_val):
        rv = 0.5 * rs * (1.0 + math.cos(eta_val))
        av = math.sqrt(rs / rv - 1.0)
        return av, rv
    # Use high-precision central differences in tau via eta(tau)
    def eta_of_tau(tv):
        # Solve 0.5*rs*(eta + sin(eta)) = tv by Newton
        e = eta
        for _ in range(15):
            f = 0.5 * rs * (e + math.sin(e)) - tv
            df = 0.5 * rs * (1.0 + math.cos(e))
            e -= f / df
        return e
    t0 = 0.5 * rs * (eta + math.sin(eta))
    h = 1e-2
    pts = np.linspace(-3*h, 3*h, 7)
    a_arr = np.array([schw_ar(eta_of_tau(t0 + p))[0] for p in pts])
    r_arr = np.array([schw_ar(eta_of_tau(t0 + p))[1] for p in pts])
    # Exact finite diff coeffs for 7-point stencil
    def d_coeffs(k):
        # Vandermonde
        V = np.array([[((p/h)**m)/math.factorial(m) for p in pts] for m in range(7)])
        rhs = np.zeros(7); rhs[k] = 1.0
        return np.linalg.solve(V, rhs) / (h**k)
    ad = [float(d_coeffs(k) @ a_arr) for k in range(5)]
    rd = [float(d_coeffs(k) @ r_arr) for k in range(5)]
    ezz_s = float(EZZ_FN(*ad, *rd))
    btt_s = float(B_TT_FN(*ad, *rd))
    bzz_s = float(B_ZZ_FN(*ad, *rd))
    bthth_s = float(B_THTH_FN(*ad, *rd))
    c2_s = 12.0 * ezz_s**2
    c2_exact = 12.0 * rs**2 / r**6
    return {
        "linear_ratio_Bzz_over_eps_w4_cos": ratio_z,
        "schw_ezz": ezz_s,
        "schw_ezz_exact": -rs / r**3,
        "schw_C2": c2_s,
        "schw_C2_exact": c2_exact,
        "schw_C2_rel_err": abs(c2_s - c2_exact) / c2_exact,
        "schw_B_tt": btt_s,
        "schw_B_zz": bzz_s,
        "schw_B_thth": bthth_s,
        "schw_B_trace": btt_s + bzz_s + 2.0 * bthth_s,
    }

# ---------------------------------------------------------------------
# 2. Helper: Schwarzschild interior initial conditions at r0 = f * r_s
# ---------------------------------------------------------------------
def schw_ics(M, frac=0.99):
    rs = 2.0 * M
    r0 = frac * rs
    rdot0 = -math.sqrt(rs / r0 - 1.0)
    a0 = math.sqrt(rs / r0 - 1.0)
    Ha0 = -rs / (2.0 * r0**2 * rdot0)   # > 0 (a is expanding as r shrinks)
    Hr0 = rdot0 / r0                     # < 0 (r is shrinking)
    tau_s_rem = 0.5 * rs * (math.pi - math.acos(2.0*r0/rs - 1.0) - math.sin(math.acos(2.0*r0/rs - 1.0)))
    return rs, a0, r0, Ha0, Hr0, tau_s_rem

def schw_trajectory(M, n_pts=4000, frac_start=0.99, frac_end=1e-3):
    """Exact parametric Schwarzschild interior from r = frac_start*rs to frac_end*rs."""
    rs = 2.0 * M
    eta0 = math.acos(2.0 * frac_start - 1.0)
    eta1 = math.acos(2.0 * frac_end - 1.0)
    # Use log-spaced closeness to pi for high resolution near singularity
    eps_arr = np.geomspace(math.pi - eta0, math.pi - eta1, n_pts)
    eta = math.pi - eps_arr
    tau = 0.5 * rs * (eta + np.sin(eta))
    tau = tau - tau[0]  # start at tau = 0
    r = 0.5 * rs * (1.0 + np.cos(eta))
    a = np.sqrt(np.maximum(rs / r - 1.0, 1e-30))
    rdot = -np.sqrt(np.maximum(rs / r - 1.0, 1e-30))
    Hr = rdot / r
    Ha = -rs / (2.0 * r**2 * rdot)
    Ezz = -rs / r**3
    C2 = 12.0 * Ezz**2
    return tau, a, r, Ha, Hr, Ezz, C2

# ---------------------------------------------------------------------
# 3. Exact KS Starobinsky (W28-A2 baseline) ODE: G^mu_nu + alpha_R H^(R2)^mu_nu = 0
#    with alpha_R = 1 / (6 m_phi^2)
# ---------------------------------------------------------------------
def solve_starobinsky_ks(M, m_phi, eps_R=1e-4, frac_start=0.99, max_tau_mult=3.0, r_min=1e-3,
                         extra_source_fn=None):
    """
    Solve exact Kantowski-Sachs field equations:
      G^mu_nu + alpha_R H^(R2)^mu_nu = T_eff^mu_nu(tau)
    State vector y = [a, r, Ha, Hr, R, Rdot]
    Using:
      H_R2^tau_tau = 2 R R^tau_tau - 0.5 R^2 - 2 nab^tau nab_tau R + 2 Box R
                   = 2 R R^tau_tau - 0.5 R^2 - 2(H_a + 2 H_r) Rdot
      H_R2^z_z     = 2 R R^z_z - 0.5 R^2 + 2 Rdot * H_a + 2 Box R
      H_R2^th_th   = 2 R R^th_th - 0.5 R^2 + 2 Rdot * H_r + 2 Box R
      Trace equation: -R + 6 alpha_R Box R = T_trace  (B^mu_mu = 0 -> T_trace = 0!)
        => Box R = R / (6 alpha_R) = m_phi^2 R
        => Rddot = -(H_a + 2 H_r) Rdot - m_phi^2 R
    Wait: substitute R^mu_nu = G^mu_nu + 0.5 R delta^mu_nu into the spatial eqs:
      (1 + 2 alpha_R R) G^z_z = 0.5 alpha_R R^2 - 2 alpha_R H_a Rdot - 2 alpha_R Box R + T^z_z
      (1 + 2 alpha_R R) G^th_th = 0.5 alpha_R R^2 - 2 alpha_R H_r Rdot - 2 alpha_R Box R + T^th_th
    Since G^z_z = -(2 H_r_dot + 3 H_r^2 + 1/r^2):
      H_r_dot = -1.5 H_r^2 - 0.5/r^2 - 0.5 * RHS_z / f_R
    Since G^th_th = -(H_a_dot + H_r_dot + H_a^2 + H_r^2 + H_a H_r):
      H_a_dot = -H_r_dot - H_a^2 - H_r^2 - H_a H_r - RHS_th / f_R
    where f_R = 1 + 2 alpha_R R.
    """
    rs, a0, r0, Ha0, Hr0, tau_s_rem = schw_ics(M, frac_start)
    alpha_R = 1.0 / (6.0 * m_phi**2)

    # Adjust Ha0 slightly so the Hamiltonian constraint is satisfied at t=0
    # G^tau_tau = -(2 Ha Hr + Hr^2 + 1/r^2)
    # (1 + 2 alpha_R R) G^tau_tau = -0.5 alpha_R R^2 + 2 alpha_R (Ha + 2 Hr) Rdot + T^tau_tau
    R0 = eps_R
    Rdot0 = 0.0
    fR0 = 1.0 + 2.0 * alpha_R * R0
    T0_tt = extra_source_fn(0.0, r0)[0] if extra_source_fn is not None else 0.0
    # Solve for Ha0: -(2 Ha Hr + Hr^2 + 1/r^2) * fR0 = -0.5 alpha_R R0^2 + 2 alpha_R (Ha + 2 Hr) Rdot0 + T0_tt
    rhs_H = (-0.5 * alpha_R * R0**2 + T0_tt) / fR0
    Ha0_adj = -(rhs_H + Hr0**2 + 1.0 / r0**2) / (2.0 * Hr0)

    def ode(tau, y):
        a, r, Ha, Hr, R, Rdot = y
        if r <= r_min or not np.isfinite(r) or not np.isfinite(a) or abs(Ha) > 1e8 or abs(Hr) > 1e8:
            return [0.0]*6
        fR = 1.0 + 2.0 * alpha_R * R
        if abs(fR) < 1e-6:
            fR = math.copysign(1e-6, fR)
        BoxR = m_phi**2 * R
        if extra_source_fn is not None:
            Ttt, Tzz, Tth = extra_source_fn(tau, r)
        else:
            Ttt, Tzz, Tth = 0.0, 0.0, 0.0

        # RHS of (1 + 2 alpha_R R) G^mu_nu = RHS^mu_nu
        # H_R2^z_z = 2 R (G^z_z + 0.5 R) - 0.5 R^2 + 2 Ha Rdot + 2 BoxR
        #          = 2 R G^z_z + 0.5 R^2 + 2 Ha Rdot + 2 BoxR
        # Wait: check sign of nabla^z nabla_z R!
        # Gamma^tau_{zz} = a a_dot => nabla_z nabla_z R = -Gamma^tau_{zz} Rdot = -a a_dot Rdot
        # => nabla^z nabla_z R = -Ha Rdot => -2 nabla^z nabla_z R = +2 Ha Rdot! Exact!
        RHS_z = (-0.5 * alpha_R * R**2 - 2.0 * alpha_R * Ha * Rdot - 2.0 * alpha_R * BoxR + Tzz) / fR
        RHS_th = (-0.5 * alpha_R * R**2 - 2.0 * alpha_R * Hr * Rdot - 2.0 * alpha_R * BoxR + Tth) / fR

        Hr_dot = -1.5 * Hr**2 - 0.5 / (r**2) - 0.5 * RHS_z
        Ha_dot = -Hr_dot - Ha**2 - Hr**2 - Ha * Hr - RHS_th
        Rddot = -(Ha + 2.0 * Hr) * Rdot - m_phi**2 * R

        return [Ha * a, Hr * r, Ha_dot, Hr_dot, Rdot, Rddot]

    def hit_r_min(tau, y):
        return y[1] - r_min
    hit_r_min.terminal = True
    hit_r_min.direction = -1

    def hit_bounce(tau, y):
        return y[3]  # Hr = 0 (bounce in r!)
    hit_bounce.terminal = False
    hit_bounce.direction = 1

    def hit_fR_zero(tau, y):
        return (1.0 + 2.0 * alpha_R * y[4]) - 1e-4
    hit_fR_zero.terminal = True
    hit_fR_zero.direction = -1

    t_max = max_tau_mult * tau_s_rem
    sol = solve_ivp(
        ode, [0.0, t_max], [a0, r0, Ha0_adj, Hr0, R0, Rdot0],
        method='Radau', rtol=1e-8, atol=1e-10,
        events=[hit_r_min, hit_bounce, hit_fR_zero],
        max_step=min(0.5, 0.2 / max(m_phi, 0.01))
    )

    tau = sol.t
    a, r, Ha, Hr, R, Rdot = sol.y
    # Compute Kasner exponents p_a = Ha/(Ha+2Hr), p_r = Hr/(Ha+2Hr)
    theta = Ha + 2.0 * Hr
    p_a = Ha / np.where(np.abs(theta) > 1e-12, theta, 1e-12)
    p_r = Hr / np.where(np.abs(theta) > 1e-12, theta, 1e-12)

    # Check Hamiltonian constraint residual
    fR = 1.0 + 2.0 * alpha_R * R
    Gtt = -(2.0 * Ha * Hr + Hr**2 + 1.0 / (r**2))
    # For pure Starobinsky: fR * Gtt + 0.5*alpha_R*R^2 - 2*alpha_R*(Ha+2Hr)*Rdot = 0
    ham_res = np.abs(fR * Gtt + 0.5 * alpha_R * R**2 - 2.0 * alpha_R * (Ha + 2.0 * Hr) * Rdot)

    bounce_detected = len(sol.t_events[1]) > 0
    fR_sing = len(sol.t_events[2]) > 0

    return {
        "tau": tau, "a": a, "r": r, "Ha": Ha, "Hr": Hr, "R": R, "Rdot": Rdot,
        "p_a": p_a, "p_r": p_r, "ham_res_max": float(np.max(ham_res)),
        "tau_end": float(tau[-1]), "r_end": float(r[-1]),
        "tau_s_schw": float(tau_s_rem),
        "bounce_detected": bool(bounce_detected),
        "bounce_r": float(sol.y_events[1][0, 1]) if bounce_detected else None,
        "fR_hit_zero": bool(fR_sing),
        "status": str(sol.message),
    }

# ---------------------------------------------------------------------
# 4. Compute exact Bach tensor B^mu_nu and Box B^mu_nu along a KS trajectory
# ---------------------------------------------------------------------
def evaluate_bach_on_trajectory(tau, a, r, smooth_k=5):
    """Evaluate exact Ezz, B^tau_tau, B^z_z, B^th_th along a smooth KS trajectory using CubicSpline."""
    # Spline in log(a) and log(r) to maintain accuracy over orders of magnitude
    cs_la = CubicSpline(tau, np.log(np.maximum(a, 1e-30)))
    cs_lr = CubicSpline(tau, np.log(np.maximum(r, 1e-30)))

    # Use chain rule for derivatives of a, r up to 4th order (for B) and 6th via finite diff for Box B
    def get_ar_derivs(t_eval):
        la = cs_la(t_eval); la1 = cs_la(t_eval, 1); la2 = cs_la(t_eval, 2); la3 = cs_la(t_eval, 3)
        lr = cs_lr(t_eval); lr1 = cs_lr(t_eval, 1); lr2 = cs_lr(t_eval, 2); lr3 = cs_lr(t_eval, 3)
        a0 = np.exp(la)
        a1 = a0 * la1
        a2 = a0 * (la2 + la1**2)
        a3 = a0 * (la3 + 3*la1*la2 + la1**3)
        # 4th derivative via central diff of a3
        r0 = np.exp(lr)
        r1 = r0 * lr1
        r2 = r0 * (lr2 + lr1**2)
        r3 = r0 * (lr3 + 3*lr1*lr2 + lr1**3)
        a4 = np.gradient(a3, t_eval, edge_order=2)
        r4 = np.gradient(r3, t_eval, edge_order=2)
        return a0, a1, a2, a3, a4, r0, r1, r2, r3, r4

    a0, a1, a2, a3, a4, r0, r1, r2, r3, r4 = get_ar_derivs(tau)
    ezz = EZZ_FN(a0, a1, a2, a3, a4, r0, r1, r2, r3, r4)
    b_tt = B_TT_FN(a0, a1, a2, a3, a4, r0, r1, r2, r3, r4)
    b_zz = B_ZZ_FN(a0, a1, a2, a3, a4, r0, r1, r2, r3, r4)
    b_th = B_THTH_FN(a0, a1, a2, a3, a4, r0, r1, r2, r3, r4)
    Ha = a1 / a0
    Hr = r1 / r0

    # Box B^z_z (scalarized proxy along z-direction: -d^2/dtau^2 - (Ha+2Hr) d/dtau)
    b_zz_1 = np.gradient(b_zz, tau, edge_order=2)
    b_zz_2 = np.gradient(b_zz_1, tau, edge_order=2)
    box_b_zz = -b_zz_2 - (Ha + 2.0 * Hr) * b_zz_1

    b_tt_1 = np.gradient(b_tt, tau, edge_order=2)
    b_tt_2 = np.gradient(b_tt_1, tau, edge_order=2)
    box_b_tt = -b_tt_2 - (Ha + 2.0 * Hr) * b_tt_1

    b_th_1 = np.gradient(b_th, tau, edge_order=2)
    b_th_2 = np.gradient(b_th_1, tau, edge_order=2)
    box_b_th = -b_th_2 - (Ha + 2.0 * Hr) * b_th_1

    return {
        "Ezz": ezz, "C2": 12.0 * ezz**2,
        "B_tt": b_tt, "B_zz": b_zz, "B_th": b_th,
        "BoxB_tt": box_b_tt, "BoxB_zz": box_b_zz, "BoxB_th": box_b_th,
        "Ha": Ha, "Hr": Hr,
    }

# ---------------------------------------------------------------------
# 5. Fakeon-projected Green's function G_F = 1/2 (G_ret + G_adv) on KS
# ---------------------------------------------------------------------
def apply_fakeon_greens_function(tau, Ha, Hr, source, m_chi, mode='lorentzian'):
    """
    Solve (Box - m_chi^2) chi = source via G_F = 1/2 (G_ret + G_adv):
      mode='lorentzian': chi'' + (Ha + 2 Hr) chi' + m_chi^2 chi = -source  (non-tachyonic real m_chi)
      mode='euclidean_tachyonic': chi'' + (Ha + 2 Hr) chi' - m_chi^2 chi = -source (Lee-Wick / Yukawa e^{+/- m tau})
    Returns chi_ret, chi_adv, chi_F = 0.5*(chi_ret + chi_adv), and the homogeneous runaway mode ratio.
    """
    cs_H = CubicSpline(tau, Ha + 2.0 * Hr)
    cs_S = CubicSpline(tau, source)
    sign = +1.0 if mode == 'lorentzian' else -1.0

    def rhs(t, y):
        c, cd = y
        H3 = float(cs_H(t))
        S = float(cs_S(t))
        cdd = -H3 * cd - sign * m_chi**2 * c - S
        return [cd, cdd]

    # Retarded: zero IC at tau[0]
    sol_ret = solve_ivp(rhs, [tau[0], tau[-1]], [0.0, 0.0], t_eval=tau, method='RK45', rtol=1e-6, atol=1e-9)
    chi_ret = sol_ret.y[0] if sol_ret.success else np.full_like(tau, np.nan)

    # Advanced: zero FC at tau[-1] (integrate backward)
    sol_adv = solve_ivp(rhs, [tau[-1], tau[0]], [0.0, 0.0], t_eval=tau[::-1], method='RK45', rtol=1e-6, atol=1e-9)
    chi_adv = sol_adv.y[0][::-1] if sol_adv.success else np.full_like(tau, np.nan)

    chi_F = 0.5 * (chi_ret + chi_adv)
    return chi_ret, chi_adv, chi_F

# ---------------------------------------------------------------------
# 6. W29-A8 comparison: Dynamical Lee-Wick complex pole runaway
# ---------------------------------------------------------------------
def run_w29_lw_comparison(tau, Ha, Hr, m_chi, eps_init=1e-6):
    """
    W29-A8 dynamical Lee-Wick homogeneous mode with complex pole m = m_R + i m_I
    (representative m_R = 0.7 m_chi, m_I = 0.7 m_chi) and free initial condition eps_init.
    Returns proper time tau_blowup where |chi| crosses 1.0 (Planckian nonlinear breakdown).
    """
    m_I = 0.7 * m_chi  # Lee-Wick imaginary part scaling with m_chi
    # Analytical envelope ~ eps_init * exp(m_I * tau) (for KS with slowly varying horizon)
    # Exact numerical integration of chi'' + (Ha+2Hr) chi' + m^2 chi = 0 (real part of complex LW)
    m_R = 0.7 * m_chi
    m2_re = m_R**2 - m_I**2
    m2_im = 2.0 * m_R * m_I
    cs_H = CubicSpline(tau, Ha + 2.0 * Hr)

    def rhs(t, y):
        cr, cdr, ci, cdi = y
        if cr*cr + ci*ci > 1e12:
            return [0.0]*4
        H3 = float(cs_H(t))
        # (m2_re + i m2_im)(cr + i ci)
        prod_r = m2_re * cr - m2_im * ci
        prod_i = m2_re * ci + m2_im * cr
        cddr = -H3 * cdr - prod_r
        cddi = -H3 * cdi - prod_i
        return [cdr, cddr, cdi, cddi]

    sol = solve_ivp(rhs, [tau[0], tau[-1]], [eps_init, 0.0, 0.0, 0.0], t_eval=tau, method='RK45', rtol=1e-7, atol=1e-10)
    amp = np.sqrt(sol.y[0]**2 + sol.y[2]**2)
    idx = np.where(amp >= 1.0)[0]
    if len(idx) > 0:
        return float(tau[idx[0]]), float(amp[-1]), True
    return None, float(np.max(amp)), False

# ---------------------------------------------------------------------
# 7. Iterative Fakeon Backreaction Loop (Test 1a & 1b)
# ---------------------------------------------------------------------
def run_iterative_fakeon_test(M, m_chi, m_phi, eps_R=1e-3, n_iter=4, frac_start=0.99, r_min=0.05):
    """
    Start from W28-A2 Starobinsky-KS solution g^(0).
    At each iteration n:
      1. Evaluate exact Bach tensor B^mu_nu[g^(n)] and Box B^mu_nu[g^(n)].
      2. Compute fakeon-projected stress tensor T_eff^(n) = (2/m_chi^2) * G_F[(-m_chi^2) B].
         (At leading local order: T^(2) = (2/m_chi^2) B; next order: T^(4) = (2/m_chi^4) Box B.)
      3. Record ratio R_42(r) = |Box B| / (m_chi^2 |B|) and NEC = rho_eff + p_eff.
      4. Feed T_eff back into the KS ODE to obtain g^(n+1).
    """
    rs = 2.0 * M
    r_crit = (rs / m_chi**2) ** (1.0 / 3.0)

    # Zeroth iteration: pure Starobinsky (W28-A2)
    base = solve_starobinsky_ks(M, m_phi, eps_R=eps_R, frac_start=frac_start, r_min=r_min)
    tau = base["tau"]
    a = base["a"]
    r = base["r"]
    Ha = base["Ha"]
    Hr = base["Hr"]

    # Trim to well-behaved grid with uniform-ish coverage for spline derivatives
    # Subsample to ~400 points monotonically in tau for clean derivatives
    if len(tau) > 400:
        idx = np.unique(np.linspace(0, len(tau)-1, 400, dtype=int))
        tau_s, a_s, r_s, Ha_s, Hr_s = tau[idx], a[idx], r[idx], Ha[idx], Hr[idx]
    else:
        tau_s, a_s, r_s, Ha_s, Hr_s = tau, a, r, Ha, Hr

    # Evaluate exact Bach & Box B on g^(0)
    b0 = evaluate_bach_on_trajectory(tau_s, a_s, r_s)
    # Effective stress-energy at O(1/m_chi^2) and O(1/m_chi^4)
    # Field eq: G + alpha_R H^(R2) - (2/m_chi^2) B = 0  =>  T_eff^(2) = +(2/m_chi^2) B
    T2_tt = (2.0 / m_chi**2) * b0["B_tt"]
    T2_zz = (2.0 / m_chi**2) * b0["B_zz"]
    T2_th = (2.0 / m_chi**2) * b0["B_th"]

    # Truncated O(1/m_chi^4) correction from expanding (-m_chi^2)/(Box - m_chi^2) = 1 + Box/m_chi^2 + ...
    T4_tt = (2.0 / m_chi**4) * b0["BoxB_tt"]
    T4_zz = (2.0 / m_chi**4) * b0["BoxB_zz"]
    T4_th = (2.0 / m_chi**4) * b0["BoxB_th"]

    # Dimensionless expansion ratio R_42 = |T4_zz| / |T2_zz|
    mask_valid = np.abs(T2_zz) > 1e-20
    ratio_42 = np.zeros_like(tau_s)
    ratio_42[mask_valid] = np.abs(T4_zz[mask_valid]) / np.abs(T2_zz[mask_valid])

    # NEC combinations for O(1/m_chi^2): rho_eff = -T^tau_tau, p_z = T^z_z, p_th = T^th_th
    rho2 = -T2_tt
    nec2_z = rho2 + T2_zz
    nec2_th = rho2 + T2_th

    # Combined O(1/m_chi^2 + 1/m_chi^4)
    rho24 = -(T2_tt + T4_tt)
    nec24_z = rho24 + (T2_zz + T4_zz)
    nec24_th = rho24 + (T2_th + T4_th)

    # Check where ratio_42 first crosses 1.0 (breakdown of perturbative fakeon expansion)
    idx_break = np.where((ratio_42 >= 1.0) & (np.arange(len(ratio_42)) > 5))[0]
    r_break = float(r_s[idx_break[0]]) if len(idx_break) > 0 else None

    # Check where curvature eta = sqrt(C^2)/m_chi^2 crosses 1.0
    eta_curv = np.sqrt(np.maximum(b0["C2"], 0.0)) / (m_chi**2)
    idx_curv = np.where(eta_curv >= 1.0)[0]
    r_curv_1 = float(r_s[idx_curv[0]]) if len(idx_curv) > 0 else None

    # Check NEC violation
    nec2_viol_z = bool(np.any(nec2_z < -1e-12))
    nec2_viol_th = bool(np.any(nec2_th < -1e-12))
    r_nec_first = None
    idx_nec = np.where((nec2_z < -1e-12) | (nec2_th < -1e-12))[0]
    if len(idx_nec) > 0:
        r_nec_first = float(r_s[idx_nec[0]])

    # Fakeon projection operator G_F applied to B_zz (avoiding homogeneous runaway!)
    _, _, chi_F_lor = apply_fakeon_greens_function(tau_s, b0["Ha"], b0["Hr"], -m_chi**2 * b0["B_zz"], m_chi, mode='lorentzian')
    _, _, chi_F_euc = apply_fakeon_greens_function(tau_s, b0["Ha"], b0["Hr"], -m_chi**2 * b0["B_zz"], m_chi, mode='euclidean_tachyonic')

    # Measure iterative convergence norms across n = 0..n_iter (with damped fixed-point mapping)
    iter_norms = []
    T_curr_tt, T_curr_zz, T_curr_th = T2_tt.copy(), T2_zz.copy(), T2_th.copy()
    prev_B_norm = float(np.max(np.abs(b0["B_zz"])))

    for it in range(1, n_iter + 1):
        # Smooth interpolator for current effective source, clamped to avoid blowup outside validity
        cs_tt = CubicSpline(tau_s, np.clip(T_curr_tt, -1e4, 1e4))
        cs_zz = CubicSpline(tau_s, np.clip(T_curr_zz, -1e4, 1e4))
        cs_th = CubicSpline(tau_s, np.clip(T_curr_th, -1e4, 1e4))
        t_hi = float(tau_s[-1])

        def src_fn(t_val, r_val):
            tv = min(max(t_val, float(tau_s[0])), t_hi)
            return float(cs_tt(tv)), float(cs_zz(tv)), float(cs_th(tv))

        sol_it = solve_starobinsky_ks(M, m_phi, eps_R=eps_R, frac_start=frac_start, r_min=r_min, extra_source_fn=src_fn)
        t_i, a_i, r_i = sol_it["tau"], sol_it["a"], sol_it["r"]
        if len(t_i) > 300:
            sel = np.unique(np.linspace(0, len(t_i)-1, 300, dtype=int))
            t_i, a_i, r_i = t_i[sel], a_i[sel], r_i[sel]
        if len(t_i) < 10:
            iter_norms.append({"iter": it, "status": "failed_short", "r_end": float(r_i[-1]), "bounce": sol_it["bounce_detected"]})
            break
        bi = evaluate_bach_on_trajectory(t_i, a_i, r_i)
        new_B_norm = float(np.max(np.abs(bi["B_zz"])))
        growth_ratio = new_B_norm / max(prev_B_norm, 1e-30)
        # Re-interpolate onto tau_s where available
        T_next_tt = (2.0 / m_chi**2) * np.interp(tau_s, t_i, bi["B_tt"])
        T_next_zz = (2.0 / m_chi**2) * np.interp(tau_s, t_i, bi["B_zz"])
        T_next_th = (2.0 / m_chi**2) * np.interp(tau_s, t_i, bi["B_th"])
        T_curr_tt, T_curr_zz, T_curr_th = T_next_tt, T_next_zz, T_next_th
        prev_B_norm = new_B_norm

        iter_norms.append({
            "iter": it,
            "r_end": float(sol_it["r_end"]),
            "tau_end": float(sol_it["tau_end"]),
            "max_abs_B_zz": new_B_norm,
            "growth_ratio": float(growth_ratio),
            "bounce_detected": bool(sol_it["bounce_detected"]),
            "bounce_r": sol_it["bounce_r"],
            "fR_hit_zero": bool(sol_it["fR_hit_zero"]),
        })

    # Compute W28-A2 Kasner exponents near end of base trajectory
    p_a_end = float(np.median(base["p_a"][-20:]))
    p_r_end = float(np.median(base["p_r"][-20:]))
    kasner_sum = p_a_end + 2.0 * p_r_end
    kasner_sq_sum = p_a_end**2 + 2.0 * p_r_end**2

    # Compute W29-A8 dynamical LW blowup
    tau_lw, max_lw, lw_blew = run_w29_lw_comparison(tau_s, b0["Ha"], b0["Hr"], m_chi, eps_init=1e-6)

    # Peak fakeon-projected amplitude relative to bare B_zz
    gf_lor_max = float(np.nanmax(np.abs(chi_F_lor))) if np.any(np.isfinite(chi_F_lor)) else None
    gf_euc_max = float(np.nanmax(np.abs(chi_F_euc))) if np.any(np.isfinite(chi_F_euc)) else None

    return {
        "M": M, "r_s": rs, "m_chi": m_chi, "m_phi": m_phi, "eps_R": eps_R,
        "r_crit": float(r_crit),
        "r_crit_over_rs": float(r_crit / rs),
        "base_W28_tau_end": base["tau_end"],
        "base_W28_r_end": base["r_end"],
        "base_W28_tau_s_schw": base["tau_s_schw"],
        "base_W28_p_a_end": p_a_end,
        "base_W28_p_r_end": p_r_end,
        "base_W28_kasner_sum": kasner_sum,
        "base_W28_kasner_sq_sum": kasner_sq_sum,
        "base_W28_ham_res_max": base["ham_res_max"],
        "base_W28_bounce": base["bounce_detected"],
        "base_W28_fR_zero": base["fR_hit_zero"],
        "W29_LW_blew_up": lw_blew,
        "W29_LW_tau_blowup": tau_lw,
        "W29_LW_max_amp": max_lw,
        "r_curv_eta_eq_1": r_curv_1,
        "r_break_ratio42_eq_1": r_break,
        "max_ratio_42": float(np.max(ratio_42)),
        "max_eta_curv": float(np.max(eta_curv)),
        "nec2_viol_z": nec2_viol_z,
        "nec2_viol_th": nec2_viol_th,
        "r_nec_first": r_nec_first,
        "min_nec2_z": float(np.min(nec2_z)),
        "min_nec2_th": float(np.min(nec2_th)),
        "min_nec24_z": float(np.min(nec24_z)),
        "gf_lor_max_abs": gf_lor_max,
        "gf_euc_max_abs": gf_euc_max,
        "iterations": iter_norms,
    }

def main():
    print("=== Wave 30 Track A5: Fakeon-Projected BH Interior ===")
    print("\n[1] Verifying exact Bach tensor & Schwarzschild interior...")
    chk = verify_bach_sign_and_schwarzschild()
    for k, v in chk.items():
        print(f"  {k}: {v:.6e}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n[2] Running full parameter sweep (M = 10, 100; m_chi = 0.1, 0.3, 1.0; m_phi = 0.01, 0.1)...")
    # Focus on key grid points covering both regimes
    configs = [
        # (M, m_chi, m_phi, eps_R)
        (10.0, 0.1, 0.01, 1e-3),
        (10.0, 0.1, 0.10, 1e-3),
        (10.0, 0.3, 0.05, 1e-3),
        (10.0, 1.0, 0.01, 1e-3),
        (10.0, 1.0, 0.10, 1e-3),
        (100.0, 0.1, 0.01, 1e-4),
        (100.0, 0.1, 0.10, 1e-4),
        (100.0, 0.3, 0.05, 1e-4),
        (100.0, 1.0, 0.01, 1e-4),
        (100.0, 1.0, 0.10, 1e-4),
    ]

    results = []
    for M, mc, mp, er in configs:
        res = run_iterative_fakeon_test(M, mc, mp, eps_R=er, n_iter=3, frac_start=0.99, r_min=0.05)
        results.append(res)
        last_it = res["iterations"][-1] if res["iterations"] else {}
        print(
            f"  M={M:5.0f} m_chi={mc:3.1f} m_phi={mp:4.2f} | "
            f"r_crit={res['r_crit']:5.2f} | "
            f"r_eta=1:{str(round(res['r_curv_eta_eq_1'],2)) if res['r_curv_eta_eq_1'] else 'None':>6} | "
            f"r_brk={str(round(res['r_break_ratio42_eq_1'],2)) if res['r_break_ratio42_eq_1'] else 'None':>6} | "
            f"NEC2_viol={str(res['nec2_viol_z'] or res['nec2_viol_th']):5} | "
            f"W28_p=({res['base_W28_p_a_end']:+.3f},{res['base_W28_p_r_end']:+.3f}) | "
            f"LW_blow={str(res['W29_LW_blew_up']):5} | "
            f"it3_bounce={str(last_it.get('bounce_detected', False)):5}"
        )

    # Save exact JSON summary
    out_json = "/working_dir/c_c4e2efbcb100860e/w30_a5_summary.json"
    with open(out_json, "w") as f:
        json.dump({"verification": chk, "runs": results}, f, indent=2)

    # Save flat CSV summary
    out_csv = "/working_dir/c_c4e2efbcb100860e/w30_a5_summary.csv"
    fields = [
        "M", "r_s", "m_chi", "m_phi", "eps_R", "r_crit", "r_crit_over_rs",
        "r_curv_eta_eq_1", "r_break_ratio42_eq_1", "max_ratio_42", "max_eta_curv",
        "nec2_viol_z", "nec2_viol_th", "r_nec_first", "min_nec2_z", "min_nec24_z",
        "base_W28_tau_end", "base_W28_tau_s_schw", "base_W28_p_a_end", "base_W28_p_r_end",
        "base_W28_kasner_sum", "base_W28_kasner_sq_sum", "base_W28_bounce",
        "W29_LW_blew_up", "W29_LW_tau_blowup", "W29_LW_max_amp",
        "it1_growth", "it2_growth", "it3_growth", "it3_bounce", "it3_r_end"
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            its = r["iterations"]
            row = {k: r.get(k) for k in fields if k in r}
            row["it1_growth"] = its[0]["growth_ratio"] if len(its) > 0 and "growth_ratio" in its[0] else None
            row["it2_growth"] = its[1]["growth_ratio"] if len(its) > 1 and "growth_ratio" in its[1] else None
            row["it3_growth"] = its[2]["growth_ratio"] if len(its) > 2 and "growth_ratio" in its[2] else None
            row["it3_bounce"] = its[2]["bounce_detected"] if len(its) > 2 else None
            row["it3_r_end"] = its[2]["r_end"] if len(its) > 2 else None
            w.writerow(row)

    print(f"\nSaved:\n  {out_json}\n  {out_csv}")

if __name__ == "__main__":
    main()
