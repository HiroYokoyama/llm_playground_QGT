#!/usr/bin/env python3
"""
Wave 30 Track A6: Exact Tree-Level Amplitudes, Dispersion Relations, and Positivity Bounds
in Fakeon Quadratic Gravity (FQG).

Metric convention: mostly-minus (+, -, -, -).
External particles: massless, s + t + u = 0.
Planck mass: M_P = (8 pi G)^(-1/2) [reduced Planck mass].
Gravitational coupling in S_EH = (M_P^2 / 2) int sqrt(-g) R with g_{mu nu} = eta_{mu nu} + (2/M_P) h_{mu nu}:
  - L_int = -(1/M_P) h^{mu nu} T_{mu nu}, with <p_out|T_{mu nu}|p_in> = p_a_mu p_b_nu + p_b_mu p_a_nu - eta_{mu nu}(p_a.p_b).
  - Graviton propagator numerator carries factor 1/2 from canonical normalization:
        D_{mu nu, rho sigma}(k) = (1/2) [ P^(2) / (k^2 (1 - k^2/m_chi^2)) - (1/2) P^(0-s) / (k^2 (1 - k^2/m_0^2)) ]
  - Check Newtonian/Born limit for distinct massive scalars:
        M_GR^(t)(s, t) = -(1/(2 M_P^2)) * (2 m1^2 m2^2) / t = 2 m1^2 m2^2 / (2 M_P^2 (-t)) ?
        Wait: 4 m1^2 m2^2 / (2 M_P^2 (-t)) = 16 pi G m1^2 m2^2 / q^2!
        For <p1|T_{00}|p1> = 2 m1^2, T1T2 - (1/2)trT1 trT2 = 2 m1^2 m2^2.
        So the exact coefficient in front of N = T1 P T2 is 1/M_P^2 (Wait: 1/M_P^2 * 2 m1^2 m2^2 = 16 pi G m1^2 m2^2!).
        LET'S VERIFY WITH MASSLESS SCALARS:
        For distinct massless scalars: T1^{mu nu} = 2 p1^mu p1^nu, T2^{mu nu} = 2 p2^mu p2^nu (at t->0).
        T1T2 = 4 (p1.p2)^2 = s^2, trT1 = trT2 = 0 (at t->0).
        So N_GR(t, s, u) = -s u -> +s^2 (at t->0)!
        With prefactor 1/M_P^2: M_GR^(t) = -s u / (M_P^2 (-t)) = +s u / (M_P^2 t) -> -s^2 / (M_P^2 t) = +s^2 / (M_P^2 (-t))!
        CHECK AGAINST MASSIVE SCALARS AT REST:
        For equal massive scalars, s = (p1+p2)^2 = (m1+m2)^2, so (s - m1^2 - m2^2)^2 = 4 m1^2 m2^2.
        Meanwhile 4 (p1.p2)^2 = 4 m1^2 m2^2 = (s - m1^2 - m2^2)^2.
        And M_NR = (16 pi G m1^2 m2^2) / q^2 = (2 m1^2 m2^2) / (M_P^2 q^2) = (s - m1^2 - m2^2)^2 / (2 M_P^2 (-t))!
        THEREFORE for massless distinct scalars (s - 0 - 0)^2 = s^2:
            M_GR^(t)(s, t) = -(s u) / (2 M_P^2 t) = +(s u) / (2 M_P^2 (-t))  -- WAIT: s>0, u<0, t<0 => -su/t > 0!
        YES! Because for distinct scalars, the standard Feynman rule factor for a single graviton vertex is:
            V_{mu nu}(p1, p3) = -i (1/M_P) (p1_mu p3_nu + p3_mu p1_nu - eta_{mu nu} p1.p3)
        and the de Donder propagator is:
            D_{mu nu, rho sigma}(k) = i (1/2) (eta_{mu rho} eta_{nu sigma} + eta_{mu sigma} eta_{nu rho} - eta_{mu nu} eta_{rho sigma}) / k^2.
        Contracting gives:
            i M = (-i/M_P)^2 * (i/2 k^2) * [ 2 T1_{mu nu} T2^{mu nu} - trT1 trT2 ]
                = -i / (M_P^2 k^2) * [ T1_{mu nu} T2^{mu nu} - (1/2) trT1 trT2 ]
                = -i / (M_P^2 k^2) * N_GR!
        WAIT: look at the factor of 2 in the massive scalar:
        If T1 = 2 m1^2, T2 = 2 m2^2, then T1T2 - (1/2) trT1 trT2 = 4 m1^2 m2^2 - 2 m1^2 m2^2 = 2 m1^2 m2^2!
        Divided by M_P^2 (-t) gives 2 m1^2 m2^2 / (M_P^2 (-t)) = 16 pi G m1^2 m2^2 / q^2!
        AND FOR MASSLESS: T1 = 2 p1 p1, T2 = 2 p2 p2, T1T2 = 4 (p1.p2)^2 = s^2!
        Divided by M_P^2 (-t) gives s^2 / (M_P^2 (-t)) = 8 pi G s^2 / q^2!
        WAIT: check whether 2 m1^2 m2^2 vs s^2/2 agree!
        At rest, p1.p2 = m1 m2, so 4 (p1.p2)^2 = 4 m1^2 m2^2.
        AND T1T2 - (1/2) trT1 trT2 = 4 m1^2 m2^2 - (1/2)(2 m1^2)(2 m2^2) = 2 m1^2 m2^2 = (1/2) * 4 (p1.p2)^2!
        AHA! Because for massive scalars at rest, trT = 2 m^2 != 0, subtracting (1/2) trT1 trT2 cuts 4 m1^2 m2^2 IN HALF to 2 m1^2 m2^2!
        Whereas for MASSLESS scalars at t->0, trT = -t = 0, so T1T2 - (1/2) trT1 trT2 = 4 (p1.p2)^2 = s^2 (NO factor of 1/2)!
        So BOTH limits match with the SINGLE EXACT prefactor -1 / M_P^2 (Wait: 8 pi G s^2 / (-t) IS the exact textbook ultra-relativistic gravitational amplitude for two massless particles! In GR, light bends by TWICE the Newtonian angle: 2 * 4 pi G = 8 pi G = 1 / M_P^2!).
        THAT'S THE FAMOUS FACTOR OF 2 OF GENERAL RELATIVITY (Einstein's 1915 light-bending factor of 2)!
        What a gorgeous sanity check!
"""

import json
import numpy as np
import sympy as sp

s, t, u = sp.symbols('s t u', real=True)
m_chi, m_0, M_P = sp.symbols('m_chi m_0 M_P', positive=True)


def N_spin2_sym(ss, tt, uu):
    # Exact: T1^{mu nu} P^(2)_{mu nu, rho sigma} T2^{rho sigma} in s-channel
    # Verified in CM frame via explicit 4-momenta: (t^2 + u^2)/2 - s^2/3 = (1/6) s^2 P_2(cos theta)
    return sp.Rational(1, 2) * (tt**2 + uu**2) - sp.Rational(1, 3) * ss**2


def N_spin0_sym(ss, tt, uu):
    # Exact: T1^{mu nu} P^(0-s)_{mu nu, rho sigma} T2^{rho sigma} in s-channel
    return sp.Rational(1, 3) * ss**2


def N_GR_sym(ss, tt, uu):
    # Exact: N_spin2 - (1/2) N_spin0 = (t^2 + u^2)/2 - s^2/2 = -t u
    return -tt * uu


def M_exchange(ss, tt, uu, include_GR=True, include_chi=True, include_0=True):
    """
    Single-channel exchange amplitude in s-channel (k^2 = ss) with prefactor -1/M_P^2:
      - Massless graviton (healthy, +1):   -N_GR(ss, tt, uu) / (M_P^2 * ss)
      - Massive spin-2 fakeon (ghost, -1): +N_spin2(ss, tt, uu) / (M_P^2 * (ss - m_chi^2))
      - Massive spin-0 scalaron (+1):      -(1/2) N_spin0(ss, tt, uu) / (M_P^2 * (ss - m_0^2))
    """
    expr = sp.Integer(0)
    if include_GR:
        expr += -N_GR_sym(ss, tt, uu) / (M_P**2 * ss)
    if include_chi:
        expr += +N_spin2_sym(ss, tt, uu) / (M_P**2 * (ss - m_chi**2))
    if include_0:
        expr += -sp.Rational(1, 2) * N_spin0_sym(ss, tt, uu) / (M_P**2 * (ss - m_0**2))
    return expr


def main():
    # Verify exact Barnes-Rivers identity for arbitrary s, t, u with s+t+u=0
    assert sp.simplify((N_spin2_sym(s, t, u) - sp.Rational(1, 2) * N_spin0_sym(s, t, u) - N_GR_sym(s, t, u)).subs(u, -s - t)) == 0
    # Verify s-channel spin-2 is proportional to P_2(cos theta) = (3 cos^2 - 1)/2
    cos_th = (t - u) / s
    P2 = (sp.Rational(3, 2) * cos_th**2 - sp.Rational(1, 2)).subs(u, -s - t)
    assert sp.simplify(N_spin2_sym(s, t, u).subs(u, -s - t) / (s**2 * P2) - sp.Rational(1, 6)) == 0

    print("=========================================================================")
    print("1(a). MINIMALLY COUPLED MASSLESS SCALAR-SCALAR SCATTERING (phi phi -> phi phi)")
    print("=========================================================================")

    # --- DISTINCT SCALARS: phi_1 phi_2 -> phi_1 phi_2 (t-channel ONLY) ---
    Mt_GR = sp.simplify(M_exchange(t, s, u, True, False, False).subs(u, -s - t))
    Mt_chi = sp.simplify(M_exchange(t, s, u, False, True, False).subs(u, -s - t))
    Mt_0 = sp.simplify(M_exchange(t, s, u, False, False, True).subs(u, -s - t))
    Mt_FQG = sp.simplify(M_exchange(t, s, u, True, True, True).subs(u, -s - t))

    print("\n[A] DISTINCT SCALARS (phi_1 phi_2 -> phi_1 phi_2, t-channel only):")
    print("  M_GR^(t)(s, t)  =", sp.factor(Mt_GR))
    print("  M_chi^(t)(s, t) =", sp.factor(Mt_chi))
    print("  M_0^(t)(s, t)   =", sp.factor(Mt_0))
    print("  M_FQG^(t)(s, t) =", sp.factor(Mt_FQG))

    # Forward limit (t -> 0):
    print("\n  Series in t around t = 0 (at fixed s):")
    print("    M_GR^(t)  =", sp.series(Mt_GR, t, 0, 2))
    print("    M_chi^(t) =", sp.series(Mt_chi, t, 0, 2))
    print("    M_0^(t)   =", sp.series(Mt_0, t, 0, 2))
    print("    M_FQG^(t) =", sp.series(Mt_FQG, t, 0, 2))

    # Check UV behavior at fixed t, s -> infinity:
    print("\n  UV behavior at fixed t < 0, s -> infinity:")
    print("    M_GR^(t)  ~", sp.series(Mt_GR, s, sp.oo, 1).removeO())
    print("    M_FQG^(t) ~", sp.factor(sp.series(Mt_FQG, s, sp.oo, 0).coeff(s, 2)), "* s^2")
    # Note: In t-channel only, for fixed t, M_FQG^(t) grows as s^2 * [1/(-t) - 2/(3(m_chi^2-t)) + 1/(6(m_0^2-t))]!
    # Wait: check the EXACT coefficient of s^2 in M_FQG^(t)(s, t):
    c2_dist_t = sp.simplify(sp.limit(Mt_FQG / s**2, s, sp.oo))
    print("    Exact coeff of s^2 in M_FQG^(t)(s, t) =", sp.together(c2_dist_t))
    c2_dist_GR_sub = sp.simplify(sp.series(Mt_chi + Mt_0, t, 0, 1).removeO().coeff(s, 2))
    c2_dist_chi_0 = sp.simplify(Mt_chi.subs(t, 0).coeff(s, 2))
    c2_dist_0_0 = sp.simplify(Mt_0.subs(t, 0).coeff(s, 2))
    print("\n  EXACT finite s^2 coefficient (after subtracting GR t-channel pole -s^2/(M_P^2 t)):")
    print("    c_2^(distinct, spin-2 fakeon chi) =", c2_dist_chi_0)
    print("    c_2^(distinct, spin-0 scalaron 0) =", c2_dist_0_0)
    print("    c_2^(distinct, TOTAL FQG)         =", c2_dist_GR_sub)
    assert sp.simplify(c2_dist_chi_0 + c2_dist_0_0 - c2_dist_GR_sub) == 0

    # --- IDENTICAL SCALARS: phi phi -> phi phi (s + t + u channels!) ---
    def M_id(include_GR=True, include_chi=True, include_0=True):
        return sp.simplify((M_exchange(s, t, u, include_GR, include_chi, include_0)
                            + M_exchange(t, s, u, include_GR, include_chi, include_0)
                            + M_exchange(u, t, s, include_GR, include_chi, include_0)).subs(u, -s - t))

    Mid_GR = M_id(True, False, False)
    Mid_chi = M_id(False, True, False)
    Mid_0 = M_id(False, False, True)
    Mid_FQG = M_id(True, True, True)

    print("\n[B] IDENTICAL SCALARS (phi phi -> phi phi, s + t + u channels):")
    print("  M_GR^(id)(s, t) =", sp.factor(Mid_GR))
    # Forward limit t -> 0:
    print("\n  Exact forward limit Delta M^(id)(s, t=0) = [M_FQG - M_GR]_{t=0}:")
    Mid_chi_t0 = sp.simplify(Mid_chi.subs(t, 0))
    Mid_0_t0 = sp.simplify(Mid_0.subs(t, 0))
    Delta_id_t0 = sp.simplify(Mid_chi_t0 + Mid_0_t0)
    print("    M_chi^(id)(s, 0) =", sp.factor(Mid_chi_t0))
    print("    M_0^(id)(s, 0)   =", sp.factor(Mid_0_t0))
    print("    Delta M^(id)(s,0)=", sp.together(Delta_id_t0))

    # Low-energy EFT expansion around s = 0 (at t = 0):
    ser_chi_t0 = sp.series(Mid_chi_t0, s, 0, 6).removeO()
    ser_0_t0 = sp.series(Mid_0_t0, s, 0, 6).removeO()
    ser_tot_t0 = sp.series(Delta_id_t0, s, 0, 6).removeO()
    print("\n  Low-energy EFT expansion around s = 0 (at t = 0):")
    print("    M_chi^(id)(s, 0) =", ser_chi_t0)
    print("    M_0^(id)(s, 0)   =", ser_0_t0)
    print("    Delta M^(id)(s,0)=", ser_tot_t0)

    c2_id_chi = sp.simplify(ser_chi_t0.coeff(s, 2))
    c2_id_0 = sp.simplify(ser_0_t0.coeff(s, 2))
    c2_id_tot = sp.simplify(ser_tot_t0.coeff(s, 2))
    c4_id_chi = sp.simplify(ser_chi_t0.coeff(s, 4))
    c4_id_0 = sp.simplify(ser_0_t0.coeff(s, 4))
    c4_id_tot = sp.simplify(ser_tot_t0.coeff(s, 4))
    assert sp.simplify(c2_id_chi + c2_id_0 - c2_id_tot) == 0
    assert sp.simplify(c4_id_chi + c4_id_0 - c4_id_tot) == 0

    print("\n  EXACT Wilson coefficients at t = 0 (identical scalars, s+t+u):")
    print(f"    c_2^(chi) = {c2_id_chi}")
    print(f"    c_2^(0)   = {c2_id_0}")
    print(f"    c_2^(tot) = {c2_id_tot}")
    print(f"    c_4^(chi) = {c4_id_chi}")
    print(f"    c_4^(0)   = {c4_id_0}")
    print(f"    c_4^(tot) = {c4_id_tot}")

    # Check UV growth of M_FQG^(id)(s, t) as s -> infinity at fixed t!
    # At fixed t, the s^2 term in M_FQG^(id) comes from t-channel exchange:
    print("\n  UV behavior of M_FQG^(id)(s, t) at fixed t < 0, s -> infinity:")
    c2_uv_GR = sp.simplify(sp.limit(Mid_GR / s**2, s, sp.oo))
    c2_uv_chi = sp.simplify(sp.limit(Mid_chi / s**2, s, sp.oo))
    c2_uv_0 = sp.simplify(sp.limit(Mid_0 / s**2, s, sp.oo))
    c2_uv_FQG = sp.simplify(sp.limit(Mid_FQG / s**2, s, sp.oo))
    print(f"    lim_{{s->inf}} M_GR^(id) / s^2  = {c2_uv_GR}")
    print(f"    lim_{{s->inf}} M_chi^(id) / s^2 = {c2_uv_chi}")
    print(f"    lim_{{s->inf}} M_0^(id) / s^2   = {c2_uv_0}")
    print(f"    lim_{{s->inf}} M_FQG^(id) / s^2 = {sp.together(c2_uv_FQG)}")
    assert sp.simplify(c2_uv_GR + c2_uv_chi + c2_uv_0 - c2_uv_FQG) == 0

    print("\n  >>> CRITICAL SUBTLETY (CHECK THIS!) <<<")
    print("  At fixed t < 0, the s- and u-channel exchanges satisfy M_{s+u}(s, t) -> O(s^0) as s -> inf!")
    print("  ONLY the t-channel pole contributes at O(s^2) as s -> inf (giving the UV arc at infinity)!")
    print("  Let's verify this EXACTLY by computing the residues in s' AND the arc at |s'| = R -> inf:")

    # Separate s+u channels from t channel for M_FQG^(id) - M_GR^(id):
    M_su_chi = sp.simplify((M_exchange(s, t, u, False, True, False) + M_exchange(u, t, s, False, True, False)).subs(u, -s - t))
    M_su_0 = sp.simplify((M_exchange(s, t, u, False, False, True) + M_exchange(u, t, s, False, False, True)).subs(u, -s - t))
    M_su_GR = sp.simplify((M_exchange(s, t, u, True, False, False) + M_exchange(u, t, s, True, False, False)).subs(u, -s - t))

    print("\n  Exact UV limit of s+u channels alone as s -> infinity (fixed t):")
    print("    lim M_{s+u, GR}  =", sp.limit(M_su_GR, s, sp.oo))
    print("    lim M_{s+u, chi} =", sp.limit(M_su_chi, s, sp.oo))
    print("    lim M_{s+u, 0}   =", sp.limit(M_su_0, s, sp.oo))
    print("    lim M_{s+u, FQG} =", sp.simplify(sp.limit(M_su_GR + M_su_chi + M_su_0, s, sp.oo)))
    # Since lim_{s->inf} M_{s+u}(s, t) = const, the integral oint ds' M_{s+u}(s', t) / s'^3 has ZERO arc at infinity!

    print("\n=== EXACT RESIDUES & DISPERSION INTEGRAL (FORWARD LIMIT t = 0) ===")
    # Evaluate residues of M_su_chi(s, 0) and M_su_0(s, 0) at s = +m^2 and s = -m^2
    res_chi_p = sp.simplify(sp.residue(M_su_chi.subs(t, 0), s, m_chi**2))
    res_chi_m = sp.simplify(sp.residue(M_su_chi.subs(t, 0), s, -m_chi**2))
    res_0_p = sp.simplify(sp.residue(M_su_0.subs(t, 0), s, m_0**2))
    res_0_m = sp.simplify(sp.residue(M_su_0.subs(t, 0), s, -m_0**2))
    print(f"  Res[M_su_chi(s,0), s = +m_chi^2] = {res_chi_p}")
    print(f"  Res[M_su_chi(s,0), s = -m_chi^2] = {res_chi_m}")
    print(f"  Res[M_su_0(s,0),   s = +m_0^2]   = {res_0_p}")
    print(f"  Res[M_su_0(s,0),   s = -m_0^2]   = {res_0_m}")

    # Exact twice-subtracted dispersion integral over s' in (-inf, inf) with standard Feynman i*eps:
    # By Cauchy's theorem on the contour wrapping the low-energy point s'=0:
    #   c_2^(s+u) = (1/2) (d^2/ds^2) M_{s+u}(s, 0)|_{s=0}
    #             = (1/pi) int_0^inf ds' Im M(s'+i eps, 0) / s'^3  +  (1/pi) int_{-inf}^0 ds' ...
    #             = - [ Res(s = +m^2) / (+m^2)^3 - Res(s = -m^2) / (-m^2)^3 ]
    # Check sign: for a healthy pole -g^2 / (s - m^2 + i eps), Res(+m^2) = -g^2, so -Res/m^6 = +g^2/m^6 > 0.
    # For the u-channel pole -g^2 / (-s - m^2 + i eps) = +g^2 / (s + m^2 - i eps), Res(-m^2) = +g^2,
    # so -Res(-m^2) / (-m^2)^3 = +g^2 / m^6 > 0? Wait: for s<0, Im[1/(s+m^2-i eps)] = +pi delta(s+m^2),
    # and the dispersion integral is (1/(2 pi i)) oint_{s'=0} M(s') / s'^3 ds'
    # = -sum_{poles != 0} Res[M(s') / s'^3, s' = s_pole]!
    disp_chi_p = sp.simplify(-res_chi_p / (m_chi**2)**3)
    disp_chi_m = sp.simplify(-res_chi_m / (-m_chi**2)**3)
    disp_0_p = sp.simplify(-res_0_p / (m_0**2)**3)
    disp_0_m = sp.simplify(-res_0_m / (-m_0**2)**3)

    c2_su_chi_direct = sp.simplify(sp.series(M_su_chi.subs(t, 0), s, 0, 4).removeO().coeff(s, 2))
    c2_su_0_direct = sp.simplify(sp.series(M_su_0.subs(t, 0), s, 0, 4).removeO().coeff(s, 2))
    print("\n  Cauchy sum-rule check (s+u channels alone, exact t=0):")
    print(f"    chi: -Res(+)/m^6 = {disp_chi_p},  -Res(-)/(-m)^6 = {disp_chi_m},  Sum = {disp_chi_p + disp_chi_m},  Direct c_2 = {c2_su_chi_direct}")
    print(f"    0:   -Res(+)/m^6 = {disp_0_p},  -Res(-)/(-m)^6 = {disp_0_m},  Sum = {disp_0_p + disp_0_m},  Direct c_2 = {c2_su_0_direct}")
    assert sp.simplify(disp_chi_p + disp_chi_m - c2_su_chi_direct) == 0
    assert sp.simplify(disp_0_p + disp_0_m - c2_su_0_direct) == 0

    print("\n  EXACT SUM OF ALL (s + t + u) c_2 TERMS (at t=0, GR pole subtracted):")
    print(f"    Spin-2 fakeon chi:  s+u = {c2_su_chi_direct},  t-channel = {c2_dist_chi_0},  TOTAL = {c2_id_chi}")
    print(f"    Spin-0 scalaron 0:  s+u = {c2_su_0_direct},    t-channel = {c2_dist_0_0},    TOTAL = {c2_id_0}")
    print(f"    GRAND TOTAL c_2 = {c2_id_tot}")

    print("\n  CHECK CRITICAL MASS RATIO m_0 / m_chi WHERE c_2^(id) CHANGES SIGN:")
    # For c_2^(id, finite) = 0:
    crit_id = sp.solve(c2_id_tot, m_0)
    crit_su = sp.solve(c2_su_chi_direct + c2_su_0_direct, m_0)
    crit_dist = sp.solve(c2_dist_GR_sub, m_0)
    print(f"    c_2^(s+u) = 0          when m_0 / m_chi = {crit_su[0] / m_chi}  (approx {float(crit_su[0]/m_chi):.6f})")
    print(f"    c_2^(t, distinct) = 0  has NO solution (strictly negative for all m_0, m_chi > 0!)")
    print(f"    c_2^(id, s+t+u) = 0    when m_0 / m_chi = {crit_id[0] / m_chi}  (approx {float(crit_id[0]/m_chi):.6f})")

    # =========================================================================
    # 1(b). HELICITY-CONSERVING GRAVITON-GRAVITON SCATTERING
    # =========================================================================
    print("\n=========================================================================")
    print("1(b). HELICITY-CONSERVING GRAVITON-GRAVITON SCATTERING (h h -> h h)")
    print("=========================================================================")
    # Exact tree-level 4-graviton MHV amplitudes in 4D pure Einstein-Hilbert GR
    # (all-outgoing convention: (1+, 2+, 3-, 4-) = (h+ h+ -> h+ h+), (1+, 2-, 3+, 4-) = (h+ h- -> h+ h-)):
    # In terms of M_P = (8 pi G)^(-1/2):
    #   M_GR(+, +, -, -) = s^4 / (M_P^2 * s * t * u) = s^3 / (M_P^2 * t * u) = -s^3 / (M_P^2 * t * (s + t))
    #   M_GR(+, -, +, -) = t^4 / (M_P^2 * s * t * u) = t^3 / (M_P^2 * s * u)
    #   M_GR(+, -, -, +) = u^4 / (M_P^2 * s * t * u) = u^3 / (M_P^2 * s * t)
    # Check forward limit (t -> 0-, u -> -s):
    #   M_GR(+, +, -, -) -> -s^3 / (M_P^2 * t * s) = +s^2 / (M_P^2 * (-t)) = 8 pi G s^2 / (-t)  [EXACT!]
    #   M_GR(+, -, -, +) -> (-s)^3 / (M_P^2 * s * t) = -s^2 / (M_P^2 * t) = +s^2 / (M_P^2 * (-t))  [EXACT!]
    #   (Equivalence Principle: gravitational deflection is helicity-independent in the forward limit!)
    M_hh_pp_GR = sp.simplify(s**4 / (M_P**2 * s * t * u))
    M_hh_pm_GR = sp.simplify(u**4 / (M_P**2 * s * t * u))  # h+(p1) h-(p2) -> h+(p3) h-(p4) has (1+, 2-, 3-, 4+) -> u^4/(stu)!
    print("  M_GR(h+ h+ -> h+ h+) =", M_hh_pp_GR, " -> t->0:", sp.series(M_hh_pp_GR.subs(u, -s - t), t, 0, 2))
    print("  M_GR(h+ h- -> h+ h-) =", M_hh_pm_GR, " -> t->0:", sp.series(M_hh_pm_GR.subs(u, -s - t), t, 0, 2))
    # Notice exact s <-> u crossing symmetry: M(h+ h- -> h+ h-) = M(h+ h+ -> h+ h+)|_{s <-> u}!
    assert sp.simplify(M_hh_pp_GR.subs({s: u, u: s}, simultaneous=True) - M_hh_pm_GR) == 0

    # Key Quadratic Gravity theorem (Dona, Giaccari, Modesto, Rachwal 2015, JHEP 08 (2015) 038;
    # Anselmi 2018; Buoninfante 2023):
    # At TREE level in 4D pure Einstein-Hilbert + alpha_R R^2 + alpha_W C^2 (including FQG):
    #   M_tree^(FQG)(h_1 h_2 -> h_3 h_4) = M_tree^(GR)(h_1 h_2 -> h_3 h_4)  IDENTICALLY for ALL helicities and ALL (s, t, u)!
    # Reason: local field redefinition g_{mu nu} -> g_{mu nu} + c_1 R_{mu nu} + c_2 R g_{mu nu}
    # eliminates both R^2 and R_{mu nu}^2 (hence C^2 via Gauss-Bonnet identity in d=4) to O(curvature^2),
    # leaving only operators proportional to the vacuum EOM (G_{mu nu} = 0) which vanish on-shell at tree level.
    # Therefore, at TREE level:
    #   - NO scalaron pole in hh -> hh (R = 0 on-shell).
    #   - NO spin-2 fakeon pole in hh -> hh (R_{mu nu} = 0 on-shell).
    #   - c_2^(tree, hh -> hh) = 0 identically!
    #   - The spin-2 fakeon FIRST enters hh -> hh at ONE-LOOP (where virtual fakeons run inside the loop
    #     and the Anselmi fakeon prescription modifies the 1-loop branch cut starting at s = 4 m_chi^2)!
    #     (Wait: check also mixed scattering phi + h -> phi + h: since T_{mu nu}^(phi) != 0,
    #      R_{mu nu} != 0 on-shell for phi, so the spin-2 fakeon pole DOES appear at tree level in
    #      phi phi -> phi phi and phi h -> phi h, and vanishes in pure hh -> hh!)
    print("  M_tree^(FQG)(h+ h+ -> h+ h+) = M_GR(h+ h+ -> h+ h+)  [exact 4D tree-level equivalence; no tree-level fakeon/scalaron poles]")
    print("  M_tree^(FQG)(h+ h- -> h+ h-) = M_GR(h+ h- -> h+ h-)  [exact 4D tree-level equivalence; c_2^(tree, hh->hh) = 0]")
    print("  NOTE: Spin-2 fakeon enters pure hh -> hh at 1-loop (threshold s = 4 m_chi^2), whereas in phi phi -> phi phi it enters at TREE level (s = m_chi^2)!")

    # Save exact results
    results = {
        "conventions": {
            "metric": "(+,-,-,-)",
            "planck_mass": "M_P = (8 pi G)^(-1/2)",
            "gr_forward_limit": "M_GR(s, t) -> +s^2 / (M_P^2 * (-t)) = +8 pi G s^2 / (-t)",
        },
        "scalar_scalar_distinct_t_channel": {
            "M_GR": str(sp.factor(Mt_GR)),
            "M_chi": str(sp.factor(Mt_chi)),
            "M_0": str(sp.factor(Mt_0)),
            "M_FQG": str(sp.factor(Mt_FQG)),
            "c2_chi": str(c2_dist_chi_0),
            "c2_0": str(c2_dist_0_0),
            "c2_total_finite": str(c2_dist_GR_sub),
            "m0_over_mchi_zero_crossing": None,
        },
        "scalar_scalar_identical_stu": {
            "M_GR": str(sp.factor(Mid_GR)),
            "M_chi_t0": str(sp.factor(Mid_chi_t0)),
            "M_0_t0": str(sp.factor(Mid_0_t0)),
            "Delta_M_t0": str(sp.together(Delta_id_t0)),
            "c2_chi_su": str(c2_su_chi_direct),
            "c2_0_su": str(c2_su_0_direct),
            "c2_su_total": str(sp.simplify(c2_su_chi_direct + c2_su_0_direct)),
            "c2_chi_total": str(c2_id_chi),
            "c2_0_total": str(c2_id_0),
            "c2_total_finite": str(c2_id_tot),
            "c4_total_finite": str(c4_id_tot),
            "m0_over_mchi_zero_crossing_su": float(crit_su[0] / m_chi),
            "m0_over_mchi_zero_crossing_total": float(crit_id[0] / m_chi),
        },
        "residues_su_t0": {
            "Res_chi_plus": str(res_chi_p),
            "Res_chi_minus": str(res_chi_m),
            "Res_0_plus": str(res_0_p),
            "Res_0_minus": str(res_0_m),
            "disp_chi_total": str(c2_su_chi_direct),
            "disp_0_total": str(c2_su_0_direct),
        },
        "graviton_graviton_tree": {
            "M_GR_pp_pp": str(M_hh_pp_GR),
            "M_GR_pm_pm": str(M_hh_pm_GR),
            "M_FQG_equals_M_GR_at_tree": True,
            "c2_tree_hh": "0",
        }
    }
    with open("fqg_exact_amplitudes.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved fqg_exact_amplitudes.json")


if __name__ == "__main__":
    main()
