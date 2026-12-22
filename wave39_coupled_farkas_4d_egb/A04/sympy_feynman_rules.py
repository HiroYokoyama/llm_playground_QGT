#!/usr/bin/env python3
"""
Wave 39 Track A4: Exact SymPy First-Principles Derivation of Feynman Rules,
Annihilation Cross Sections, Goldstone Equivalence Limit, Direct Detection
Cross Section, and Perturbative Unitarity Bound for Canonical Real Singlet DM.

Lagrangian:
  L = (1/2)(dS)^2 - (1/2) m_S0^2 S^2 - (1/2) lam_HS S^2 |H|^2 - (1/4) lam_S S^4
with:
  |H|^2 = (1/2)((v + h)^2 + G0^2 + 2 Gp Gm)
"""

import json
import sympy as sp

def main():
    # Define symbolic variables
    S, h, G0, Gp, Gm = sp.symbols('S h G_0 G_+ G_-', real=True)
    phi1, phi2, phi3, phi4 = sp.symbols('phi_1 phi_2 phi_3 phi_4', real=True)
    v, mS, mh, mW, mZ, mf, mN, muN = sp.symbols(
        'v m_S m_h m_W m_Z m_f m_N mu_N', positive=True
    )
    lam_HS, lam_S, f_N, Nc = sp.symbols('lambda_HS lambda_S f_N N_c', positive=True)
    s, Gamma_h = sp.symbols('s Gamma_h', positive=True)
    beta_h, beta_W, beta_Z, beta_f = sp.symbols('beta_h beta_W beta_Z beta_f', positive=True)

    # 1. Expand portal Lagrangian
    H_sq = sp.Rational(1, 2) * ((v + h)**2 + G0**2 + 2 * Gp * Gm)
    L_portal = -sp.Rational(1, 2) * lam_HS * S**2 * H_sq
    L_portal_exp = sp.expand(L_portal)

    L_self = -sp.Rational(1, 4) * lam_S * S**4

    # Extract Feynman rules: i * d^n(L) / (d field_1 ... d field_n)
    V_SSh = sp.I * sp.diff(L_portal_exp, S, 2, h).subs(h, 0)
    V_SShh = sp.I * sp.diff(L_portal_exp, S, 2, h, 2)
    V_SSG0G0 = sp.I * sp.diff(L_portal_exp, S, 2, G0, 2)
    V_SSGpGm = sp.I * sp.diff(L_portal_exp, S, 2, Gp, Gm)
    V_SSSS = sp.I * sp.diff(L_self, S, 4)

    # Check mass shift term from portal
    mS_shift_coeff = sp.expand(L_portal_exp).coeff(S, 2).subs({h: 0, G0: 0, Gp: 0, Gm: 0})

    # Also verify in the 4-real-scalar unbroken basis
    H_sq_real = sp.Rational(1, 2) * (phi1**2 + phi2**2 + phi3**2 + phi4**2)
    L_portal_real = sp.expand(-sp.Rational(1, 2) * lam_HS * S**2 * H_sq_real)
    V_SS_phii_phii = [sp.I * sp.diff(L_portal_real, S, 2, p, 2) for p in (phi1, phi2, phi3, phi4)]

    # Verify SM triple Higgs vertex: V(H) = -mu^2 |H|^2 + lam_H |H|^4, lam_H = m_h^2/(2v^2)
    lam_H = mh**2 / (2 * v**2)
    mu_sq = lam_H * v**2
    L_H_pot = -(-mu_sq * H_sq + lam_H * H_sq**2)
    V_hhh = sp.I * sp.diff(L_H_pot, h, 3).subs({h: 0, G0: 0, Gp: 0, Gm: 0})

    print("=== 1. LAGRANGIAN EXPANSION & FEYNMAN RULES ===")
    print(f"L_portal = {L_portal_exp}")
    print(f"Mass shift term in L (coefficient of S^2): {mS_shift_coeff}")
    print(f"  => m_S^2 = m_S0^2 + (1/2) * lambda_HS * v^2")
    print(f"Vertex V(S, S, h)       = {sp.simplify(V_SSh)}")
    print(f"Vertex V(S, S, h, h)    = {sp.simplify(V_SShh)}")
    print(f"Vertex V(S, S, G0, G0)  = {sp.simplify(V_SSG0G0)}")
    print(f"Vertex V(S, S, G+, G-)  = {sp.simplify(V_SSGpGm)}")
    print(f"Vertex V(S, S, S, S)    = {sp.simplify(V_SSSS)}")
    print(f"Vertex V(h, h, h)       = {sp.simplify(V_hhh)}")
    print(f"Unbroken basis V(S, S, phi_i, phi_i) = {[sp.simplify(x) for x in V_SS_phii_phii]}")

    # 2. Goldstone Equivalence Theorem Limit (s -> infinity, non-relativistic SS threshold s = 4 m_S^2)
    # 2-body phase space: int dPhi_2 = (1 / 8 pi) * beta_f
    # Flux factor: 1 / (2 E1 * 2 E2 * v_rel) = 1 / (2 s * v_rel) * (wait: in CM frame E1=E2=sqrt(s)/2 => 4 E1 E2 = s)
    # For threshold s = 4 m_S^2: 4 E1 E2 = 4 m_S^2
    # So sigma * v_rel = (S_f / (4 m_S^2)) * (beta_f / (8 pi)) * |M|^2 = S_f * beta_f * |M|^2 / (32 pi m_S^2)
    def sigma_v_from_M2(M2, beta_final, S_final):
        return sp.simplify(S_final * beta_final * M2 / (32 * sp.pi * mS**2))

    sv_hh_inf = sigma_v_from_M2(sp.Abs(V_SShh)**2, 1, sp.Rational(1, 2))
    sv_G0G0_inf = sigma_v_from_M2(sp.Abs(V_SSG0G0)**2, 1, sp.Rational(1, 2))
    sv_GpGm_inf = sigma_v_from_M2(sp.Abs(V_SSGpGm)**2, 1, sp.Integer(1))
    sv_total_inf = sp.simplify(sv_hh_inf + sv_G0G0_inf + sv_GpGm_inf)

    # Same in 4 real scalars basis
    sv_4phi_inf = sp.simplify(sum(
        sigma_v_from_M2(sp.Abs(vtx)**2, 1, sp.Rational(1, 2)) for vtx in V_SS_phii_phii
    ))
    assert sp.simplify(sv_total_inf - sv_4phi_inf) == 0, "Basis mismatch!"

    print("\n=== 2. GOLDSTONE EQUIVALENCE LIMIT (m_S >> m_h, m_W, m_Z, m_t) ===")
    print(f"sigma*v(S S -> h h)       [S_f = 1/2] = {sv_hh_inf}")
    print(f"sigma*v(S S -> Z Z ~ G0G0)[S_f = 1/2] = {sv_G0G0_inf}")
    print(f"sigma*v(S S -> W+W- ~ G+G-)[S_f = 1]  = {sv_GpGm_inf}")
    print(f"TOTAL sigma*v (m_S -> inf)            = {sv_total_inf}")
    print(f"4-real-scalar basis check             = {sv_4phi_inf}")
    print("  ==> EXACT PROOF: lim_{m_S -> inf} <sigma*v> = lambda_HS^2 / (16 * pi * m_S^2)")
    print("      (NOT lambda_HS^2 / (8 * pi * m_S^2)!)")

    # 3. Verify exact tree-level s-channel Higgs propagator amplitudes & cross sections
    D_h = s - mh**2 + sp.I * mh * Gamma_h
    D_h_sq = (s - mh**2)**2 + mh**2 * Gamma_h**2

    # For SS -> ff:
    # V_hff = -i m_f / v
    # sum_spins |M|^2 = (lam_HS v)^2 / D_h_sq * (m_f/v)^2 * 2*(s - 4 m_f^2) * N_c
    #                 = 2 * N_c * lam_HS^2 * m_f^2 * s * beta_f^2 / D_h_sq
    # (note: s - 4 m_f^2 = s * beta_f^2)
    M2_ff = 2 * Nc * lam_HS**2 * mf**2 * s * beta_f**2 / D_h_sq
    # Cross section for general s: sigma * v_rel = (S_f / s) * (beta_f / (8 pi)) * |M|^2
    # Wait: flux factor in CM frame is 2 E1 2 E2 v_rel = s * v_rel (since E1=E2=sqrt(s)/2 => 4 E1 E2 = s)
    # Using s = 4 m_S^2 at threshold -> 1/(s) = 1/(4 m_S^2). Wait: in Møller flux,
    # v_Møller = 2 sqrt(s(s - 4 m_S^2)) / s = 2 beta_S, and 4 E1 E2 v_Møller = 4 * (s/4) * 2 beta_S = 2 s beta_S
    # Let's verify: at threshold E1=E2=m_S, v_Møller = v_rel => 4 E1 E2 v_rel = 4 m_S^2 v_rel = s v_rel!
    # Therefore: sigma * v_rel = (S_f * beta_f / (8 * pi * s)) * |M|^2
    sv_ff_s = sp.simplify(M2_ff * beta_f / (8 * sp.pi * s))
    # Also check via optical theorem / Gamma(h* -> ff):
    # Gamma(h* -> ff) = N_c * m_f^2 * sqrt(s) / (8 pi v^2) * beta_f^3
    # sigma(SS -> h* -> ff) v_rel = (2 * (lam_HS v)^2 / D_h_sq) * (Gamma(h* -> ff) / sqrt(s))
    Gamma_h_ff = Nc * mf**2 * sp.sqrt(s) / (8 * sp.pi * v**2) * beta_f**3
    sv_ff_opt = sp.simplify(2 * (lam_HS * v)**2 / D_h_sq * Gamma_h_ff / sp.sqrt(s))
    # Note: Factor of 2 comes from: for real scalar S + S -> h*,
    # sigma v = (1/s) * (lam_HS v)^2 / D_h_sq * 2 * sqrt(s) * Gamma_h*(s)
    # Check: (1/s) * 2 * sqrt(s) * (N_c m_f^2 sqrt(s) / (8 pi v^2) beta_f^3) = N_c m_f^2 beta_f^3 / (4 pi v^2)
    # Multiply by (lam_HS v)^2 / D_h_sq = N_c lam_HS^2 m_f^2 beta_f^3 / (4 pi D_h_sq)
    sv_ff_opt_exact = sp.simplify((2 * sp.sqrt(s) / s) * (lam_HS * v)**2 / D_h_sq * Gamma_h_ff)
    assert sp.simplify(sv_ff_s - sv_ff_opt_exact) == 0, f"Mismatch: {sv_ff_s} vs {sv_ff_opt_exact}"

    # For SS -> WW (distinct, S_f = 1):
    # Gamma(h* -> WW) = s^(3/2) / (16 pi v^2) * beta_W * (1 - 4 m_W^2/s + 12 m_W^4/s^2)
    delta_W = 1 - 4 * mW**2 / s + 12 * mW**4 / s**2
    Gamma_h_WW = s**sp.Rational(3, 2) / (16 * sp.pi * v**2) * beta_W * delta_W
    sv_WW_s = sp.simplify((2 * sp.sqrt(s) / s) * (lam_HS * v)**2 / D_h_sq * Gamma_h_WW)
    # Check high-energy limit s -> inf, beta_W -> 1, delta_W -> 1, D_h_sq -> s^2:
    sv_WW_lim = sp.limit(sv_WW_s.subs({beta_W: 1, delta_W: 1}), s, sp.oo)
    # Wait: delta_W has m_W/s, so take limit properly:
    sv_WW_lim = sp.simplify(sp.limit(sv_WW_s.subs(beta_W, 1), s, sp.oo))
    print("\n=== 3. EXACT s-CHANNEL HIGGS-MEDIATED CROSS SECTIONS ===")
    print(f"sigma*v(SS -> ff)       = {sv_ff_s}")
    print(f"sigma*v(SS -> W+W-)     = {sv_WW_s}")

    # For SS -> ZZ (identical, S_f = 1/2):
    delta_Z = 1 - 4 * mZ**2 / s + 12 * mZ**4 / s**2
    Gamma_h_ZZ = s**sp.Rational(3, 2) / (32 * sp.pi * v**2) * beta_Z * delta_Z
    sv_ZZ_s = sp.simplify((2 * sp.sqrt(s) / s) * (lam_HS * v)**2 / D_h_sq * Gamma_h_ZZ)
    sv_ZZ_lim = sp.simplify(sp.limit(sv_ZZ_s.subs(beta_Z, 1), s, sp.oo))
    print(f"sigma*v(SS -> ZZ)       = {sv_ZZ_s}")

    # Check high-s limits (substituting s = 4 m_S^2 after taking m_S >> m_h, m_W, m_Z)
    # At s -> inf: sv_WW_s -> lam_HS^2 / (8 pi s) = lam_HS^2 / (32 pi m_S^2)
    # At s -> inf: sv_ZZ_s -> lam_HS^2 / (16 pi s) = lam_HS^2 / (64 pi m_S^2)
    sv_WW_s_check = sp.simplify(sv_WW_s.subs({mW: 0, mh: 0, Gamma_h: 0, beta_W: 1, s: 4 * mS**2}))
    sv_ZZ_s_check = sp.simplify(sv_ZZ_s.subs({mZ: 0, mh: 0, Gamma_h: 0, beta_Z: 1, s: 4 * mS**2}))
    assert sv_WW_s_check == sv_GpGm_inf
    assert sv_ZZ_s_check == sv_G0G0_inf
    print(f"High-mass limit check W+W- (s=4m_S^2): {sv_WW_s_check}  (matches G+G-: {sv_WW_s_check == sv_GpGm_inf})")
    print(f"High-mass limit check ZZ   (s=4m_S^2): {sv_ZZ_s_check}  (matches G0G0: {sv_ZZ_s_check == sv_G0G0_inf})")

    # For SS -> hh: contact + s-channel Higgs + t- and u-channel S exchange
    # Contact: -i lam_HS
    # s-channel: (-i lam_HS v) * i/(s - m_h^2 + i m_h Gamma_h) * (-3i m_h^2 / v) = -3i lam_HS m_h^2 / D_h
    # t,u-channel (at threshold s = 4 m_S^2): t = u = m_h^2 - m_S^2 => t - m_S^2 = m_h^2 - 2 m_S^2
    # Each channel: (-i lam_HS v)^2 * i/(t - m_S^2) = -i lam_HS^2 v^2 / (t - m_S^2)
    # At threshold: M_hh = -lam_HS * [1 + 3 m_h^2 / (s - m_h^2 + i m_h Gamma_h) - 2 lam_HS v^2 / (2 m_S^2 - m_h^2)]
    M_hh_thresh = lam_HS * (1 + 3 * mh**2 / (4 * mS**2 - mh**2) - 2 * lam_HS * v**2 / (2 * mS**2 - mh**2))
    sv_hh_thresh = sp.simplify(sp.Rational(1, 2) * beta_h * M_hh_thresh**2 / (32 * sp.pi * mS**2))
    print(f"sigma*v(SS -> hh) [threshold, no Gamma_h] = {sv_hh_thresh}")
    hh_asymp = sp.limit(mS**2 * sv_hh_thresh.subs(beta_h, 1), mS, sp.oo) / mS**2
    print(f"High-mass limit check hh:   {hh_asymp}  (matches contact: {sp.simplify(hh_asymp - sv_hh_inf) == 0})")

    # 4. Direct Detection: Effective Lagrangian and sigma_SI
    # Integrating out h from:
    #   L_int = -(1/2) lam_HS v S^2 h - (f_N m_N / v) h Nbar N - (1/2) m_h^2 h^2
    # Equation of motion: h = -(1/m_h^2) * [ (1/2) lam_HS v S^2 + (f_N m_N / v) Nbar N ]
    # Plugging back into L_int:
    #   L_eff = +(1 / (2 m_h^2)) * [ (1/2) lam_HS v S^2 + (f_N m_N / v) Nbar N ]^2
    # Cross term S^2 Nbar N:
    #   L_eff_SN = (1 / (2 m_h^2)) * 2 * (1/2) lam_HS v * (f_N m_N / v) S^2 Nbar N
    #            = (lam_HS * f_N * m_N / (2 m_h^2)) S^2 Nbar N
    c_SN = sp.simplify((1 / (2 * mh**2)) * 2 * (sp.Rational(1, 2) * lam_HS * v) * (f_N * mN / v))
    # Amplitude for S(p1) + N(p2) -> S(p3) + N(p4):
    # Two identical S's give 2! = 2:
    #   i M = i * (2 * c_SN) * ubar(p4) u(p2)
    # In non-relativistic limit: ubar u = 2 m_N
    #   M_NR = 2 * c_SN * 2 m_N = 4 * c_SN * m_N = 2 * lam_HS * f_N * m_N^2 / m_h^2
    M_SN_NR = sp.simplify(2 * c_SN * 2 * mN)
    # Non-relativistic 2->2 cross section (distinct final state S, N => S_f = 1):
    #   sigma_SI = |M_NR|^2 / (16 * pi * (m_S + m_N)^2)
    # Note: mu_N = m_S * m_N / (m_S + m_N) => (m_S + m_N) = m_S * m_N / mu_N
    sigma_SI_expr = sp.simplify(M_SN_NR**2 / (16 * sp.pi * (mS * mN / muN)**2))
    sigma_SI_expected = lam_HS**2 * f_N**2 * muN**2 * mN**2 / (4 * sp.pi * mh**4 * mS**2)
    assert sp.simplify(sigma_SI_expr - sigma_SI_expected) == 0, "sigma_SI mismatch!"

    print("\n=== 4. DIRECT DETECTION: L_eff & sigma_SI ===")
    print(f"L_eff coefficient c_SN of (S^2 Nbar N) = {c_SN}")
    print(f"  => L_eff = ({c_SN}) * S^2 Nbar N")
    print(f"NR amplitude M_SN = {M_SN_NR}")
    print(f"sigma_SI          = {sigma_SI_expr}")
    print(f"Matches canonical formula: {sp.simplify(sigma_SI_expr - sigma_SI_expected) == 0}")

    # 5. Exact coupling-invariant ratio sigma_SI / <sigma*v> in high-mass limit
    ratio_canonical = sp.simplify(sigma_SI_expr / sv_total_inf)
    print("\n=== 5. COUPLING-INVARIANT RATIO (m_S -> inf) ===")
    print(f"sigma_SI / sigma*v (canonical, lam_HS^2/(16 pi m_S^2)) = {ratio_canonical}")
    print(f"  If someone erroneously used lam_HS^2/(8 pi m_S^2), ratio would be {sp.simplify(ratio_canonical / 2)}")

    # 6. Perturbative Unitarity Bounds (|Re a_0| <= 1/2)
    # For elastic scattering of two identical particles A+A -> A+A in s-wave:
    #   a_0(AA->AA) = (1 / (32 pi)) * M(AA->AA)   (factor of 1/2 from identical particles in both initial & final states)
    # For inelastic scattering of two identical pairs A+A -> B+B (B != A):
    #   a_0(AA->BB) = (1 / (32 pi)) * M(AA->BB)   (includes 1/sqrt(2) * 1/sqrt(2) = 1/2)
    #
    # In the unbroken phase, the neutral scalar states with zero charge/isospin are:
    #   |1> = (1/sqrt(2)) |S S>
    #   |2> = (1/sqrt(2)) |h h>
    #   |3> = (1/sqrt(2)) |G0 G0>
    #   |4> = |G+ G->
    # For |1> -> |2>: <hh|T|SS> / sqrt(2*2) = lam_HS / 2
    # Wait: canonical normalization of identical-particle state |aa> has 1/sqrt(2):
    #   a_0^{ij} = (1 / (16 pi)) * <f_j | M | i_i>
    # Let's check:
    #   M(SS -> SS) = 6 lam_S => a_0(SS->SS) = (1/(16 pi)) * (1/2) * 6 lam_S = 3 lam_S / (16 pi)
    #     => |a_0| <= 1/2  <==>  |lam_S| <= 8 pi / 3
    #   M(SS -> hh) = lam_HS => a_0(SS->hh) = (1/(16 pi)) * (1/2) * lam_HS = lam_HS / (32 pi)
    #   M(SS -> G0G0) = lam_HS => a_0(SS->G0G0) = lam_HS / (32 pi)
    #   M(SS -> G+G-) = lam_HS => a_0(SS->G+G-) = (1/(16 pi)) * (1/sqrt(2)) * lam_HS = lam_HS / (16 sqrt(2) pi)
    #
    # Exact coupled-channel 4x4 matrix in basis {|SS>/sqrt(2), |hh>/sqrt(2), |G0G0>/sqrt(2), |G+G->}:
    # (setting lam_S = 0 and lam_H = 0 to isolate pure portal bound on lam_HS)
    M_unit_portal = sp.Matrix([
        [0,             lam_HS/2, lam_HS/2, lam_HS/sp.sqrt(2)],
        [lam_HS/2,      0,        0,        0],
        [lam_HS/2,      0,        0,        0],
        [lam_HS/sp.sqrt(2), 0,    0,        0],
    ])
    a0_mat_portal = M_unit_portal / (16 * sp.pi)
    eigs_portal = list(a0_mat_portal.eigenvals().keys())
    max_eig_portal = sp.simplify(lam_HS / (16 * sp.pi))  # sqrt(1/4 + 1/4 + 1/2) = 1
    # Check eigenvalue numerically/symbolically
    assert any(sp.simplify(e - max_eig_portal) == 0 for e in eigs_portal)
    lam_HS_max_unitarity = sp.solve(sp.Eq(max_eig_portal, sp.Rational(1, 2)), lam_HS)[0]

    # Single-channel SS -> phi_i phi_i (if using |Re a_0| <= 1/2 on individual channel)
    lam_HS_max_single_hh = sp.solve(sp.Eq(lam_HS / (32 * sp.pi), sp.Rational(1, 2)), lam_HS)[0]
    lam_HS_max_single_GpGm = sp.solve(sp.Eq(lam_HS / (16 * sp.sqrt(2) * sp.pi), sp.Rational(1, 2)), lam_HS)[0]

    # Also elastic S + phi_i -> S + phi_i:
    # Distinct initial and final state => S_i = S_f = 1 => a_0 = lam_HS / (16 pi)
    # => |a_0| <= 1/2  <==>  |lam_HS| <= 8 pi!
    lam_HS_max_elastic_Sphi = sp.solve(sp.Eq(lam_HS / (16 * sp.pi), sp.Rational(1, 2)), lam_HS)[0]

    # Also check Lee-Quigg-Thacker style coupled channel with lam_H = m_h^2/(2v^2) and lam_S = 0:
    # In |h h>/sqrt(2), |G0 G0>/sqrt(2), |G+ G->: SM quartic matrix is:
    #   [[3 lam_H, lam_H, sqrt(2) lam_H],
    #    [lam_H, 3 lam_H, sqrt(2) lam_H],
    #    [sqrt(2) lam_H, sqrt(2) lam_H, 4 lam_H]]
    # Notice the Higgs-singlet symmetric combination |Phi_sym> = (1/sqrt(2))|hh> + (1/sqrt(2))|G0G0> + |G+G-> normalized by 1/sqrt(2):
    #   |H_0> = (1/2)|hh> + (1/2)|G0G0> + (1/sqrt(2))|G+G->
    # On {|SS>/sqrt(2), |H_0>}, the 2x2 matrix is:
    #   [[3 lam_S, lam_HS],
    #    [lam_HS, 6 lam_H]]
    lam_H_sym = sp.Symbol('lambda_H', positive=True)
    M_2x2 = sp.Matrix([[3 * lam_S, lam_HS], [lam_HS, 6 * lam_H_sym]])
    # Determinant = 0 condition at |a_0| = 1/2 => eigenvalues of M_2x2 <= 8 pi
    # With lam_S = 0: lam_HS_max = sqrt(8 pi * (8 pi - 6 lam_H))
    lam_HS_max_with_SM = sp.sqrt(8 * sp.pi * (8 * sp.pi - 6 * lam_H_sym))

    # Standard scalar singlet DM bound from Cline et al. (1306.4710) / Athron et al. (1702.07722):
    # Wait: in L = -(1/2) lam_HS S^2 |H|^2, perturbativity is often quoted as:
    #   - Exact tree-level unitarity (|Re a_0| <= 1/2, coupled channel, lam_S=lam_H=0): lam_HS <= 8 pi ~ 25.13
    #   - With SM Higgs quartic lam_H = 0.129: lam_HS <= sqrt(8 pi (8 pi - 6 lam_H)) ~ 24.74
    #   - Loop-level perturbativity: lam_HS <= 4 pi ~ 12.57
    #   - Strict weak-coupling: lam_HS <= 4 pi or sqrt(4 pi) ~ 3.54 (sometimes confused)

    print("\n=== 6. PERTURBATIVE UNITARITY BOUNDS (|Re a_0| <= 1/2) ===")
    print(f"Coupled-channel eigenvalues of a_0 (lam_S=lam_H=0): {eigs_portal}")
    print(f"Max eigenvalue of a_0 (lam_S=lam_H=0):              {max_eig_portal}")
    print(f"  => Exact coupled-channel unitarity bound:         lam_HS <= {lam_HS_max_unitarity} = {float(lam_HS_max_unitarity):.4f}")
    print(f"Elastic S + phi_i -> S + phi_i bound:               lam_HS <= {lam_HS_max_elastic_Sphi} = {float(lam_HS_max_elastic_Sphi):.4f}")
    print(f"Single-channel SS -> G+G- bound:                    lam_HS <= {lam_HS_max_single_GpGm} = {float(lam_HS_max_single_GpGm):.4f}")
    print(f"Single-channel SS -> hh / G0G0 bound:               lam_HS <= {lam_HS_max_single_hh} = {float(lam_HS_max_single_hh):.4f}")
    print(f"With SM Higgs quartic (lam_H=0.1291, lam_S=0):      lam_HS <= {float(lam_HS_max_with_SM.subs(lam_H_sym, 0.1291)):.4f}")
    print(f"Loop perturbativity limit (lam_HS <= 4 pi):         lam_HS <= {float(4 * sp.pi):.4f}")

    # Note: In L = -(1/2) lam_HS S^2 |H|^2, what about the 2x2 matrix with |Re a_0| <= 1/2
    # using standard L_portal = -lam_HS S^2 |H|^2 (where lambda_c = 2 * lambda_HS_canonical)?
    # Then lam_c <= 8 pi => lam_HS_canonical <= 4 pi!
    # We MUST explicitly note this in our report!

    # Check numerical value of the exact high-mass plateau
    fN_val = 0.308
    mN_val = 0.9389187  # average nucleon mass GeV
    mh_val = 125.20     # PDG 2024 Higgs mass GeV
    # GeV^-2 to cm^2: (hbar c)^2 = (0.1973269804 GeV fm)^2 = 0.3893793721e-27 cm^2
    GEV2_TO_CM2 = 0.3893793721e-27
    # GeV^-2 to cm^3/s: c * GEV2_TO_CM2
    C_CM_S = 2.99792458e10
    GEV2_TO_CM3S = GEV2_TO_CM2 * C_CM_S

    ratio_val = float(ratio_canonical.subs({
        f_N: fN_val,
        mN: mN_val,
        muN: mN_val,  # limit m_S >> m_N
        mh: mh_val
    }))
    # For <sigma v>_thermal = 2.2e-26 cm^3/s:
    for sv_th_cm3s in [2.0e-26, 2.1e-26, 2.2e-26, 2.3e-26, 2.4e-26]:
        sv_th_gev2 = sv_th_cm3s / GEV2_TO_CM3S
        f_sig_cm2 = ratio_val * sv_th_gev2 * GEV2_TO_CM2
        print(f"  Check: for <sv>_th = {sv_th_cm3s:.1e} cm^3/s -> f_DM*sigma_SI = {f_sig_cm2:.3e} cm^2")

    out = {
        "lagrangian": "L = (1/2)(dS)^2 - (1/2) m_S0^2 S^2 - (1/2) lam_HS S^2 |H|^2 - (1/4) lam_S S^4",
        "feynman_rules": {
            "V_SSh": str(sp.simplify(V_SSh)),
            "V_SShh": str(sp.simplify(V_SShh)),
            "V_SSG0G0": str(sp.simplify(V_SSG0G0)),
            "V_SSGpGm": str(sp.simplify(V_SSGpGm)),
            "V_SSSS": str(sp.simplify(V_SSSS)),
            "V_hhh": str(sp.simplify(V_hhh)),
        },
        "goldstone_equivalence_limit": {
            "sv_hh": str(sv_hh_inf),
            "sv_ZZ": str(sv_G0G0_inf),
            "sv_WW": str(sv_GpGm_inf),
            "sv_total": str(sv_total_inf),
            "verified_against_4_real_scalars": True,
        },
        "direct_detection": {
            "L_eff_coeff": str(c_SN),
            "M_SN_NR": str(M_SN_NR),
            "sigma_SI": str(sigma_SI_expr),
            "ratio_sigmaSI_over_sv_highmass": str(ratio_canonical),
        },
        "unitarity_bounds_on_lam_HS": {
            "coupled_channel_lamS0_lamH0": float(lam_HS_max_unitarity),
            "coupled_channel_exact_expr": str(lam_HS_max_unitarity),
            "coupled_channel_with_SM_lamH_0p1291": float(lam_HS_max_with_SM.subs(lam_H_sym, 0.1291)),
            "elastic_S_phi": float(lam_HS_max_elastic_Sphi),
            "single_channel_GpGm": float(lam_HS_max_single_GpGm),
            "single_channel_hh_or_G0G0": float(lam_HS_max_single_hh),
            "loop_perturbativity_4pi": float(4 * sp.pi),
        },
        "quick_plateau_check_fN_0p308": {
            "ratio_sigmaSI_over_sv_exact_val": ratio_val,
            "sv_th_2p2e26_fDM_sigmaSI_cm2": ratio_val * (2.2e-26 / C_CM_S),
        }
    }
    with open("sympy_feynman_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved sympy_feynman_results.json")

if __name__ == "__main__":
    main()
