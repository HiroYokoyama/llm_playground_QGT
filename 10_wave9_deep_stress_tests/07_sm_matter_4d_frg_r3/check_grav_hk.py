import sympy as sp

# ==============================================================================
# EXACT S^4 SEELEY-DEWITT COEFFICIENTS FOR GRAVITY (YORK DECOMPOSITION)
# ==============================================================================
# For Delta = -nabla^2 on S^4:
#   Scalar (s=0, d=1):  b0=1, b2=1/6,  b4=29/2160
#   Vector (s=1, d=4):  b0=4, b2=2/3,  b4=43/1080
#   Transverse vector (1T, d=3):
#     On S^4, a 4-vector decomposes as V_m = V^T_m + nabla_m phi.
#     (-nabla^2) nabla_m phi = nabla_m (-nabla^2 - R/4) phi.
#     Therefore: Tr_{1T}[W(-nabla^2)] = Tr_1[W(-nabla^2)] - Tr_0[W(-nabla^2 - R/4)] + zero modes.
#     At the level of heat kernel coefficients (ignoring finite zero modes):
#       b_2k(1T) = b_2k(1) - b_2k(0, E=-1/4)
#
#   Symmetric traceless 2-tensor (STT, d=9):
#     On S^4, h_mn^STT = h_mn^TT + nabla_m xi^T_n + nabla_n xi^T_m + (nabla_m nabla_n - 1/4 g_mn nabla^2) sigma.
#     Using exact commutation on S^4:
#       (-nabla^2)(nabla_(m xi^T_n)) = nabla_(m (-nabla^2 - 5R/12) xi^T_n)
#       (-nabla^2)(D_mn sigma)       = D_mn (-nabla^2 - 2R/3) sigma
#     Therefore:
#       b_2k(2T) = b_2k(STT) - b_2k(1T, E=-5/12) - b_2k(0, E=-2/3)

def sd_s4(tr1, E_coeff, tr_Omega2_coeff):
    b0 = sp.Rational(tr1)
    b2 = sp.simplify(tr1 * sp.Rational(1, 6) - tr1 * E_coeff)
    b4 = sp.simplify(
        tr1 * sp.Rational(1, 180) * (sp.Rational(1, 6) - sp.Rational(1, 4))
        + tr1 * sp.Rational(1, 2) * (sp.Rational(1, 6) - E_coeff)**2
        + sp.Rational(1, 12) * tr_Omega2_coeff
    )
    return (b0, b2, b4)

# Base bundles for -nabla^2 (E=0)
s0 = sd_s4(1, 0, 0)
v1 = sd_s4(4, 0, sp.Rational(-1, 6))
t2 = sd_s4(9, 0, -1)

# Shifted bundles
s0_m14 = sd_s4(1, sp.Rational(-1, 4), 0)       # for longitudinal vector: -nabla^2 - R/4
s0_m23 = sd_s4(1, sp.Rational(-2, 3), 0)       # for scalar in STT: -nabla^2 - 2R/3
v1_m512 = sd_s4(4, sp.Rational(-5, 12), sp.Rational(-1, 6))
s0_m23_chk = sd_s4(1, sp.Rational(-5, 12) - sp.Rational(1, 4), 0) # = -2/3!

# Transverse vector (1T): -nabla^2
v1T = tuple(sp.simplify(v1[i] - s0_m14[i]) for i in range(3))

# Transverse vector (1T): -nabla^2 - 5R/12
v1T_m512 = tuple(sp.simplify(v1_m512[i] - s0_m23_chk[i]) for i in range(3))

# Transverse-traceless 2-tensor (2T): -nabla^2
t2T = tuple(sp.simplify(t2[i] - v1T_m512[i] - s0_m23[i]) for i in range(3))

# Check against Codello-Percacci-Rahmede (2009) Table in Appendix A (for -nabla^2 on S^4):
#   c0(0)=1, c2(0)=1/6,  c4(0)=29/2160
#   c0(1T)=3, c2(1T)=1/4, c4(1T)=-7/1440 (wait: check our v1T!)
#   c0(2T)=5, c2(2T)=-5/6? Let's print!
print("Scalar (0):          ", s0)
print("Vector (1):          ", v1)
print("Transverse vec (1T): ", v1T)
print("TT tensor (2T):      ", t2T)

# Check CPR 2009 famous Einstein-Hilbert B1, B2 coefficients (Type-I, alpha=1, beta=1):
#   In EH: g_0 = lam/(8 pi g), g_1 = -1/(16 pi g)
#   Ghost: -2 * (Tr_1[-nabla^2 - R/4] - 0) -> on S^4, FP operator is -nabla^2 - R/4!
gh = sd_s4(4, sp.Rational(1, 4), sp.Rational(-1, 6)) # wait: FP operator is -nabla^2 - R/4 -> E = -1/4!
gh_fp = sd_s4(4, sp.Rational(-1, 4), sp.Rational(-1, 6))
print("Ghost (E=-1/4):      ", gh_fp)

# Check EH pure-gravity B1(lam) at lam=0!
#   Bosonic trace (alpha=1, beta=1): 10 components (9 STT + 1 trace) with denom 1 - 2*lam + q_i*r
#     where in harmonic gauge alpha=1, beta=1:
#       STT-2 (9 components) has E_grav = 2/3 (from Lichnerowicz -nabla^2 + 2R/3)
#       Trace (1 component)  has E_grav = 0   (from -nabla^2)
#     Ghost (4 components, -2 * 1/2 = -1 factor): -nabla^2 - R/4
#   Let's check c0 and c1 of pure gravity EH (eta_N = 0) at lam=0:
c0_eh = sp.Rational(1, 2) * (t2[0] + s0[0]) - gh_fp[0]
#   In Type-I with E_TT = 2/3, 1/(1 + 2/3 r) = 1 - 2/3 r gives shift -(1/2)*b0*(2/3)
c1_eh_grav = (t2[1] - sp.Rational(1, 2) * t2[0] * sp.Rational(2, 3)) + s0[1]
#   Wait: in Reuter (1998) harmonic gauge, the STT-2 operator is Delta_L = -nabla^2 + 2R/3,
#   and subtracting 2*lam gives -nabla^2 + 2R/3 - 2*lam.
#   Wait: the vector part of STT-2 has E=2/3? No, in Reuter 1998:
#     h_mn^2 (9 comps): R/3 - 2*lam? No: on S^4, Delta_L(h^T) = -nabla^2 + 2R/3;
#     the exact b2 of (10-comp h_mn) with Lichnerowicz operator in d=4 is:
#     b2(h_mn) = b2(10, -nabla^2) - 10*(2/3)? No, trace part has E=0!
#     Reuter 1998 Eq. (4.30): Phi_1^1(0) = 1, Phi_2^1(0) = pi^2/6 ...
#     In Litim cutoff: B1(lam) = (1/(3*pi)) * [ 5/(1-2*lam) - 9/(1-2*lam)^2 - 7 ]!
#     At lam = 0: B1(0) = (1/(3*pi)) * (5 - 9 - 7) = -11/(3*pi) = -1.167!
#   Let's check the EXACT Reuter/CPR coefficients!
print("\nEH check at lam=0 (Litim, harmonic gauge alpha=beta=1):")
print("  c0 (total vacuum energy dofs): ", c0_eh, " (expected: 1/2*(10) - 4 = +1)")
# Wait: 10/2 - 4 = 5 - 4 = +1! Exact match to 2 physical graviton dofs (2 * 1/2 = 1)!
