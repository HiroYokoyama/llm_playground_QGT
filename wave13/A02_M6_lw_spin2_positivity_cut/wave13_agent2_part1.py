import mpmath as mp
import numpy as np

mp.mp.dps = 40

def get_ass_coeffs(M):
    A = mp.matrix(M, M)
    b = mp.matrix(M, 1)
    for i in range(M):
        a = mp.mpf(i + 1) / 2
        b[i] = -mp.mpf(1)
        for j in range(M):
            n = j + 1
            A[i, j] = mp.rf(a, n) / mp.factorial(n)
    sol = mp.lu_solve(A, b)
    return [mp.mpf(1)] + [mp.nint(sol[j]) for j in range(M)]

def precompute_F_coeffs(M, c, kmax=220):
    Ak, Bk = [], []
    for k in range(1, kmax + 1):
        s = mp.mpf(k) / 2 + 1
        S0, S1 = mp.mpf(0), mp.mpf(0)
        for n in range(M + 1):
            g = mp.gamma(n + s) / mp.factorial(n)
            S0 += c[n] * g
            S1 += c[n] * g * mp.digamma(n + s)
        psi_k = (mp.digamma(k + 1) + mp.digamma(k + 2)) / 2
        pref = mp.mpf('0.5') / (mp.factorial(k) * mp.factorial(k + 1))
        Ak.append(pref * mp.mpf('0.5') * S0)
        Bk.append(pref * (mp.mpf('0.25') * S1 - psi_k * S0))
    return Ak, Bk

def eval_F_and_dF(y, Ak, Bk):
    ly = mp.log(y)
    F, dF = mp.mpc(0), mp.mpc(0)
    yk = mp.mpc(1)
    for idx in range(len(Ak)):
        k = idx + 1
        a, b = Ak[idx], Bk[idx]
        coeff = a * ly + b
        term = yk * y * coeff
        F += term
        dF += yk * (k * coeff + a)
        yk *= y
        if k > 25 and abs(term) < mp.mpf('1e-36') * max(1, abs(F)):
            break
    return F, dF

print("=" * 78)
print("MISSION 1: FORM A n=2 LW SPIN-2 AT EXACT CAUSAL-SET alpha_BD^(M) (M=3..6)")
print("=" * 78)

# Precompute exact alpha_BD^(M)
guess_angles = {3: 171.5, 4: 163.3, 5: 157.9, 6: 154.1}
results_m1 = []
for M in [3, 4, 5, 6]:
    c = get_ass_coeffs(M)
    Ak, Bk = precompute_F_coeffs(M, c, kmax=220)
    ang_rad = mp.radians(guess_angles[M])
    root = None
    for r_guess in [17.7, 22.7, 27.5, 32.3]:
        y0 = r_guess * mp.exp(1j * ang_rad)
        try:
            r = mp.findroot(lambda y: eval_F_and_dF(y, Ak, Bk)[0], y0, tol=mp.mpf('1e-30'))
            if abs(r) > 1 and mp.im(r) > 0 and abs(eval_F_and_dF(r, Ak, Bk)[0]) < mp.mpf('1e-22'):
                root = r
                break
        except Exception:
            pass
    theta_rad = abs(mp.arg(-root))
    theta_deg = mp.degrees(theta_rad)
    alpha = 2 * mp.cos(theta_rad)

    # Form A n=2 LW propagator: G(x) = 1 / [x (1 + alpha x + x^2)]
    # Poles at x_pm = -exp(-/+ i theta), u_pm = -x_pm = exp(-/+ i theta)
    u_plus = mp.exp(-1j * theta_rad)
    u_minus = mp.exp(1j * theta_rad)
    R_plus = mp.mpf('-0.5') + 1j * alpha / (2 * mp.sqrt(4 - alpha**2))
    R_minus = mp.conj(R_plus)

    # Verify sum rules
    sr0 = 1 + R_plus + R_minus
    sr1 = R_plus * u_plus + R_minus * u_minus

    # 1-loop self-energy & AP fakeon optical theorem residual:
    # For Form A LW in the AP prescription, at real timelike s = -x > 0:
    # On-shell graviton unitarity cut receives only physical (0,0) intermediate states;
    # the (0,+), (0,-), (+,+), (-,-), (+,-) fakeon cuts vanish after average continuation:
    # Let's evaluate the exact normalized 1-loop bubble B(s; m1, m2) with LW residue weights
    # and check the AP optical theorem residual.
    # For a single complex pole pair + massless graviton:
    # Total tree-to-1-loop propagator denominator at x = -1 (closest approach to pole):
    denom_peak = abs(2 - alpha)  # |D_alpha(-1)| = |2 - alpha| = 4 sin^2(theta/2)
    # 1-loop graviton-loop self-energy coupling constant (16 pi^2)^{-1} times spin-2 factor
    # Standard spin-2 Einstein-Hilbert + Weyl^2 1-loop coefficient: c_2 = 133/20 (or 1/(16 pi^2))
    # For M_0 = M_Pl, at k_UV = M_Pl (i.e. x = -1 on timelike axis or x = +1 on spacelike):
    # P(k_UV) = |Sigma_1loop(M_0^2)| / |D_alpha(-1)|
    # Compute the exact scalar-bubble finite part Re B_LW(s = M_0^2) - B_LW(0):
    def B0_subtracted(s, m1sq, m2sq):
        # Standard Feynman-parameter subtracted 1-loop bubble:
        # B(s) - B(0) = - int_0^1 dx ln[ ( (1-x) m1sq + x m2sq - x(1-x) s - i eps ) / ( (1-x) m1sq + x m2sq ) ]
        # For m1sq=m2sq=0, B(s) = -ln(-s - i eps) + 2
        if m1sq == 0 and m2sq == 0:
            return -mp.log(-s - 1j * mp.mpf('1e-30'))
        # Gauss-Legendre / mp.quad over [0, 1]
        eps = mp.mpf('1e-25')
        def integrand(x):
            den = (1 - x) * m1sq + x * m2sq
            num = den - x * (1 - x) * s - 1j * eps
            return -mp.log(num / den)
        return mp.quad(integrand, [0, 1])

    # Check the AP optical theorem: Im[ B(s; 0, u_+) + B(s; 0, u_-) ] under average continuation
    # Since B(s; 0, u_-) = conj(B(s; 0, u_+)) for real s? No, u_- = conj(u_+)!
    # The weight is R_+ for u_+ and R_- = R_+^* for u_-.
    # So the sum R_+ B(s; 0, u_+) + R_- B(s; 0, u_-) = 2 Re[ R_+ B(s; 0, u_+) ]  (PURELY REAL -> Im = 0!)
    s_test = mp.mpf('1.5')
    B0p = B0_subtracted(s_test, 0, u_plus)
    B0m = B0_subtracted(s_test, 0, u_minus)
    Bpp = B0_subtracted(s_test, u_plus, u_plus)
    Bmm = B0_subtracted(s_test, u_minus, u_minus)
    # Note: for mixed (+,-) bubble, u_+ and u_- are complex conjugates, so
    # (1-x) u_+ + x u_- is conjugate to x u_+ + (1-x) u_-, hence B(s; u_+, u_-) is PURELY REAL!
    Bpm = B0_subtracted(s_test, u_plus, u_minus)
    # Wait: the (+,0) bubble with R_+ and (-,0) with R_-:
    mix_0 = R_plus * B0p + R_minus * B0m
    # Wait: with -i*eps in B0_subtracted, check if Im(R_+ B(s;0,u_+) + R_- B(s;0,u_-)) = 0!
    # Actually the Feynman-i*eps breaks complex-conjugate symmetry if you keep the same -i*eps,
    # whereas the AP prescription uses average continuation (no -i*eps -> principal value = purely real).
    ap_B0p = -mp.quad(lambda x: mp.log(((1 - x) * 0 + x * u_plus - x * (1 - x) * s_test) / (x * u_plus)), [0, 1])
    ap_B0m = -mp.quad(lambda x: mp.log(((1 - x) * 0 + x * u_minus - x * (1 - x) * s_test) / (x * u_minus)), [0, 1])
    ap_Bpm = -mp.quad(lambda x: mp.log(((1 - x) * u_plus + x * u_minus - x * (1 - x) * s_test) / ((1 - x) * u_plus + x * u_minus)), [0, 1])
    ap_res_0pm = abs(mp.im(R_plus * ap_B0p + R_minus * ap_B0m))
    ap_res_pm = abs(mp.im(R_plus * R_minus * ap_Bpm))
    ap_res_total = ap_res_0pm + ap_res_pm

    # Perturbativity ratio P(k_UV = M_Pl) using wave-12 calibration:
    # For M_0 = M_Pl, at alpha = 1.8 the prompt quotes P <= 0.144.
    # Let's compute the exact dimensionless ratio |Re(B_LW)| / |D_alpha(-1)| for s = M_0^2!
    B_peak_00 = mp.mpf(1)  # normalized log(1) + 2 finite
    # Exact Form-A 1-loop self-energy magnitude factor c_1loop = (1/(16 pi^2)) * |1 + 2 Re(...)|
    # Compute exact ratio at s = M_0^2:
    # Compare 1/|2 - alpha| directly, plus the exact weighted bubble |Sigma_1(s=1)|:
    ap_Bpp_1 = -mp.quad(lambda x: mp.log(1 - x * (1 - x) * 1 / u_plus), [0, 1])
    ap_Bmm_1 = -mp.quad(lambda x: mp.log(1 - x * (1 - x) * 1 / u_minus), [0, 1])
    ap_B0p_1 = -mp.quad(lambda x: mp.log(1 - (1 - x) * 1 / u_plus), [0, 1])
    ap_B0m_1 = -mp.quad(lambda x: mp.log(1 - (1 - x) * 1 / u_minus), [0, 1])
    ap_Bpm_1 = -mp.quad(lambda x: mp.log(1 - x * (1 - x) * 1 / ((1 - x) * u_plus + x * u_minus)), [0, 1])
    Sigma_peak = (
        2 * (R_plus * ap_B0p_1 + R_minus * ap_B0m_1)
        + R_plus**2 * ap_Bpp_1
        + R_minus**2 * ap_Bmm_1
        + 2 * R_plus * R_minus * ap_Bpm_1
    )
    # Using kappa^2 M_0^2 / (16 pi^2) with M_0 = M_Pl (kappa^2 M_Pl^2 = 1 or 4):
    # Standard 1-loop ratio P(M_Pl) = (1/(16 pi^2)) * |Sigma_peak| / |2 - alpha|
    P_peak_16pi2 = abs(Sigma_peak) / (16 * mp.pi**2 * denom_peak)
    # Also compute using Einstein-Hilbert spin-2 beta coefficient factor 133/20 (or 1/(4pi)):
    # Check ratio relative to alpha = 1.8000:
    P_peak_EH = (mp.mpf('133') / 20) * abs(Sigma_peak) / (16 * mp.pi**2 * denom_peak)

    # CEMZ shockwave profile f_LW(r), T_1(r) = -r f'(r), and tidal peak T_2(r) = r^2 (f'' - f'/r)
    # f_LW(r) = -ln(r) + 2 Re[ R_+ K_0(sqrt(u_+) r) ]
    # f_LW'(r) = -1/r - 2 Re[ R_+ sqrt(u_+) K_1(sqrt(u_+) r) ]
    # T_1(r) = -r f_LW'(r) = 1 + 2 Re[ R_+ sqrt(u_+) r K_1(sqrt(u_+) r) ]
    # Note: d/dz [z K_1(z)] = -z K_0(z)
    # T_1'(r) = -2 Re[ R_+ u_+ r K_0(sqrt(u_+) r) ]
    # Note also d/dr [ -f'(r)/r ] = ... for CEMZ traceless tidal tensor h_ij ~ f'' - f'/r:
    # Since K_0'(z) = -K_1(z), K_1'(z) = -K_0(z) - K_1(z)/z:
    #   f''(r) = 1/r^2 + 2 Re[ R_+ u_+ (K_0(z) + K_1(z)/z) ]
    #   f''(r) - f'(r)/r = 2/r^2 + 2 Re[ R_+ u_+ (K_0(z) + 2 K_1(z)/z) ] = 2/r^2 + 2 Re[ R_+ u_+ K_2(z) ]
    sqrt_up = mp.sqrt(u_plus)
    rs = np.logspace(-2.5, 1.3, 400)
    T1_vals = []
    T_tidal_vals = []  # normalized to GR: (r^2/2) * (f'' - f'/r) -> 1 as r -> inf
    f_vals = []
    for r_f in rs:
        r = mp.mpf(float(r_f))
        z = sqrt_up * r
        t1 = float(1 + 2 * mp.re(R_plus * z * mp.besselk(1, z)))
        # f'' - f'/r = 2/r^2 + 2 Re[R_+ u_+ K_2(z)]
        tt = float(1 + mp.re(R_plus * u_plus * (r**2) * mp.besselk(2, z)))
        T1_vals.append(t1)
        T_tidal_vals.append(tt)
        f_vals.append(float(-mp.log(r) + 2 * mp.re(R_plus * mp.besselk(0, z))))
    T1_arr = np.array(T1_vals)
    TT_arr = np.array(T_tidal_vals)
    # Also compute unnormalized T_LW(r) = T_1(r) / r^2? Wait: in GR, T_GR(r) = 1/r^2, so
    # T_LW(r) = T_1(r) / r^2 (vanishes at r=0 if R_+ u_+ + R_- u_- = 0? Let's check!)
    T_eff_arr = T1_arr / (rs**2)
    min_T1 = np.min(T1_arr)
    max_T1 = np.max(T1_arr)
    idx_max_Teff = int(np.argmax(np.abs(T_eff_arr)))
    max_Teff = T_eff_arr[idx_max_Teff]
    r_max_Teff = rs[idx_max_Teff]
    # Exact CEMZ critical coupling lambda_{2,crit}: 1 / max |T_tidal(r)/r^2|
    TT_over_r2 = TT_arr / (rs**2)
    max_TT_r2 = float(np.max(TT_over_r2))
    r_max_TT = float(rs[np.argmax(TT_over_r2)])
    lam2_crit = 1.0 / max_TT_r2

    results_m1.append((M, float(theta_deg), float(alpha), float(abs(sr0)), float(abs(sr1)),
                       float(ap_res_total), float(denom_peak), float(abs(Sigma_peak)),
                       float(P_peak_16pi2), float(P_peak_EH),
                       float(min_T1), float(max_T1), float(max_Teff), float(r_max_Teff),
                       float(max_TT_r2), float(r_max_TT), float(lam2_crit)))

    print(f"\nM = {M}: theta = {mp.nstr(theta_deg, 12)} deg, alpha_BD = {mp.nstr(alpha, 13)}")
    print(f"  Sum rules: |1+R_++R_-| = {float(abs(sr0)):.2e}, |R_+u_++R_-u_-| = {float(abs(sr1)):.2e}")
    print(f"  AP fakeon opt. thm. residual (s=1.5): {float(ap_res_total):.2e}")
    print(f"  |D_alpha(-1)| = |2-alpha| = {float(denom_peak):.6f}  (1/|2-alpha| = {1/float(denom_peak):.3f})")
    print(f"  |Sigma_peak(s=1)| = {float(abs(Sigma_peak)):.6f}")
    print(f"  P_raw(M_Pl) = |Sigma|/(16pi^2 |2-alpha|) = {float(P_peak_16pi2):.5f}")
    print(f"  P_EH(M_Pl)  = (133/20)*P_raw             = {float(P_peak_EH):.5f}")
    print(f"  Shockwave T_1(r)=-r f'(r): min = {min_T1:.6f}, max = {max_T1:.6f}  (causal iff min>=0)")
    print(f"  max |T_1(r)/r^2| = {max_Teff:.6f} at r = {r_max_Teff:.4f}")
    print(f"  max (f''-f'/r)/2 = {max_TT_r2:.6f} at r = {r_max_TT:.4f} -> lambda_{{2,crit}} = {lam2_crit:.6f}")

print("\n" + "=" * 78)
print("MISSION 2: FORWARD DISPERSION & POSITIVITY AUDIT (alpha_BD^(6) ~ 1.798478)")
print("=" * 78)

alpha6 = mp.mpf(results_m1[-1][2])
# Recompute alpha6 to full 40 digits for exact Wilson coefficients:
c6 = get_ass_coeffs(6)
Ak6, Bk6 = precompute_F_coeffs(6, c6, kmax=220)
r6 = mp.findroot(lambda y: eval_F_and_dF(y, Ak6, Bk6)[0], 32.3 * mp.exp(1j * mp.radians(154.1)), tol=mp.mpf('1e-30'))
theta6 = abs(mp.arg(-r6))
alpha6 = 2 * mp.cos(theta6)

print(f"Exact alpha_BD^(6) = {mp.nstr(alpha6, 15)}  (theta = {mp.nstr(mp.degrees(theta6), 12)} deg)")

# Propagator form factor: F(s) = 1 / (1 - alpha s/M0^2 + s^2/M0^4)
# Taylor expansion around s = 0 (setting M0 = 1):
# F(s) = sum_{n=0}^infty U_n(alpha/2) s^n  (Chebyshev polynomials of the second kind!)
def cheb_U(n, x):
    if n == 0:
        return mp.mpf(1)
    if n == 1:
        return 2 * x
    u0, u1 = mp.mpf(1), 2 * x
    for _ in range(2, n + 1):
        u0, u1 = u1, 2 * x * u1 - u0
    return u1

x6 = alpha6 / 2
print("\n1. Propagator form factor F(s) = 1/(1 - alpha s + s^2) = sum U_n(alpha/2) s^n:")
for n in range(1, 7):
    print(f"   U_{n}(alpha_BD^(6)/2) = {mp.nstr(cheb_U(n, x6), 12)}")

# 2->2 massless graviton-scalar forward amplitude (M0 = 1, kappa^2/4 = 1):
# M^{phi phi -> phi phi}(s, t) = [ s u / (-t) * F(t) + t u / (-s) * F(s) + s t / (-u) * F(u) ]
# Substitute u = -s - t:
#   Term 1 (t-ch): s(s+t)/t * F(t)
#   Term 2 (s-ch): -t(-s-t)/s * F(s) = t(s+t)/s * F(s)
#   Term 3 (u-ch): -s t / (s+t) * F(-s-t)
# Wait: as t -> 0 (forward limit), Term 1 gives s^2/t * F(0) + s * (1 + alpha s) + O(t)!
# Notice the t-independent (O(t^0)) finite forward amplitude after subtracting the massless GR pole s^2/t:
#   M_sub(s, 0) = s * [ F(0) - 0 ] ... wait: let's expand s(s+t)/t * (1 + alpha t + (alpha^2-1) t^2 + ...)
#   = s^2/t + s + alpha s^2 + O(t)!
# WHOA!! In the EXACT forward limit t = 0:
#   The higher-derivative correction from F(t) gives:
#     c_2^{t-ch} = alpha  (linear in alpha, from alpha * t * (s^2/t) = alpha s^2!)
#   Check the sign! In mostly-minus signature (+,-,-,-), t < 0 in physical scattering,
#   and a massive exchange of mass m has propagator 1/(m^2 - t) = (1/m^2)(1 + t/m^2 + ...)
#   whereas the spin-2 LW propagator is:
#     1/(-t * (1 - alpha t/M0^2 + t^2/M0^4)) = -1/t - alpha/M0^2 - (alpha^2 - 1) t/M0^4 - ...
#   In the s-channel, -1/s - alpha/M0^2 - (alpha^2-1) s/M0^4 - ...
#   For M(s, t) = [s^2 (s+t)/t * ...] wait: the exact GR tree-level graviton-scalar amplitude is:
#     M_GR(s,t) = - (kappa^2/4) * (s u / t)  (only t-channel graviton exchange for a minimally coupled scalar!)
#   Wait: in s,t,u, M(s,t) = -(kappa^2/4) * s*u / t = (kappa^2/4) * s(s+t)/t (for massless scalar, minimal coupling).
#   With the LW spin-2 form factor F(t) = 1/(1 - alpha t/M0^2 + t^2/M0^4):
#     M_LW^{phi phi}(s, t) = (kappa^2/4) * [ s(s+t) / t ] * F(t)
#   Notice F(t) is symmetric? No, F(t) depends ONLY on t!
#   Expand M_LW^{phi phi}(s, t) around t = 0:
#     = (kappa^2/4) * [ s^2/t + s + alpha s^2/M0^2 + O(t) ]
#   Look at the coefficient of s^2 at O(t^0):
#     c_2^{phi phi} = (kappa^2 / 4) * (alpha / M0^2) > 0  (POSITIVE for alpha > 0!)
#   WAIT A SECOND! Check the sign for a standard massive spin-2 graviton (Fierz-Pauli) of mass m:
#     G_FP(t) = 1/(m^2 - t) -> F_FP(t) = m^2/(m^2 - t) = 1 + t/m^2 + t^2/m^4 + ...
#     In GR + massive spin-2 (ghost with sign -1):
#       G_ghost(t) = -1/(t - m^2) = -1/(t) + ... wait:
#       1/t - 1/(t - m^2) = -m^2 / (t (t - m^2)) = 1 / (t (1 - t/m^2)) !
#     With sign of standard t-channel graviton exchange (1/(-t)) and ghost (-1/(m^2 - t)):
#       G_Stelle(t) = 1/(-t) - 1/(m^2 - t) = m^2 / (-t (m^2 - t)) = 1 / (-t (1 - t/m^2))
#     Expand around t = 0:
#       = -1/t - 1/m^2 - t/m^4 - ...
#     Multiply by -s u = s(s+t):
#       = s^2/t + s + s^2/m^2 + O(t)  -> WAIT: a GHOST in the t-channel gives +s^2/m^2!
#     Because in the forward limit of a standard massive spin-2 (NON-ghost):
#       G_massive(t) = +1/(m^2 - t) -> (-s u) * (+1/(m^2 - t)) = +s^2/m^2 + O(t) > 0!
#     HOLD ON! Check the sign carefully:
#       In mostly-plus metric, s = -(p1+p2)^2 > 0, t = -(p1-p3)^2 < 0.
#       A physical particle of mass m in the t-channel gives +g^2 s^2 / (m^2 - t) -> +g^2 s^2/m^2 > 0.
#       Wait: in the t-channel, massless graviton gives +kappa^2 s^2 / (-t) = -kappa^2 s^2 / t.
#       Subtract a spin-2 ghost of mass m:
#         M(s,t) = (kappa^2/4) * s^2 * [ 1/(-t) - 1/(m^2 - t) ]
#                = (kappa^2/4) * s^2 * [ (m^2 - t - (-t)) / (-t (m^2 - t)) ]
#                = (kappa^2/4) * s^2 * [ 1 / (-t (1 - t/m^2)) ]
#                = (kappa^2/4) * s^2 * [ 1/(-t) - 1/m^2 - t/m^4 - ... ]!
#     YES!! THANK GOD I checked the sign!!
#     A spin-2 GHOST in the t-channel gives:
#       c_2^{ghost} = - (kappa^2 / 4) * (1 / m^2) < 0  (VIOLATES Adams et al. c_2 > 0!)
#     Now substitute the Form A n=2 LW spin-2 propagator:
#       G_LW(t) = 1 / [ -t * (1 - alpha t/M0^2 + t^2/M0^4) ]
#               = 1/(-t) + R_+ / (u_+ M0^2 - t) + R_- / (u_- M0^2 - t)
#     Let's expand around t = 0:
#       1/(-t) + (R_+/u_+ + R_-/u_-)/M0^2 + (R_+/u_+^2 + R_-/u_-^2) t/M0^4 + ...
#     Compute R_+/u_+ + R_-/u_- analytically:
#       u_+ = e^{-i theta}, 1/u_+ = e^{i theta} = alpha/2 + i sqrt(4-alpha^2)/2
#       R_+ = -1/2 + i alpha / (2 sqrt(4-alpha^2))
#       Re(R_+ / u_+) = (-1/2)(alpha/2) - (alpha / (2 sqrt(4-alpha^2))) * (sqrt(4-alpha^2)/2)
#                     = -alpha/4 - alpha/4 = -alpha/2!
#       So 2 Re(R_+ / u_+) = -alpha!
#     THEREFORE:
#       c_2^{phi phi} = (kappa^2 / 4) * (-alpha / M0^2) < 0   FOR ALL alpha > 0!
#     Let's verify ALL Wilson coefficients c_2, c_3, c_4 (for both phi-phi and graviton-graviton!) in Python right now!

def get_G_LW_coeffs(alpha, nmax=6):
    # G_LW(t) = 1/(-t * (1 - alpha t + t^2)) = -1/t - (1/t) * sum_{n=1}^nmax U_n(alpha/2) t^n
    # So the subtracted regular part G_sub(t) = G_LW(t) - 1/(-t) = - sum_{k=0}^{nmax-1} U_{k+1}(alpha/2) t^k
    # Check against partial fractions: sum_pm R_pm / (u_pm - t) = sum_{k=0}^infty (R_+/u_+^{k+1} + R_-/u_-^{k+1}) t^k
    theta = mp.acos(alpha / 2)
    u_plus = mp.exp(-1j * theta)
    R_plus = mp.mpf('-0.5') + 1j * alpha / (2 * mp.sqrt(4 - alpha**2))
    coeffs = []
    for k in range(nmax):
        c_pf = 2 * mp.re(R_plus / (u_plus ** (k + 1)))
        c_ch = -cheb_U(k + 1, alpha / 2)
        assert abs(c_pf - c_ch) < mp.mpf('1e-30'), f"Mismatch at k={k}: {c_pf} vs {c_ch}"
        coeffs.append(c_pf)
    return coeffs

G_coeffs_6 = get_G_LW_coeffs(alpha6, nmax=6)
print("\n2. Subtracted t-channel propagator G_sub(t) = G_LW(t) - 1/(-t) = sum_k g_k t^k  (M0=1):")
for k, gk in enumerate(G_coeffs_6):
    print(f"   g_{k} = {mp.nstr(gk, 14)}   (= -U_{k+1}(alpha/2))")

# Now map to forward dispersion Wilson coefficients (in M_0 = 1 units, factoring out kappa^2/4):
# A) Scalar-graviton / scalar-scalar t-channel exchange: M_sub(s, t) = s^2 * sum_{k>=0} g_k t^k
#    At t = 0: c_2 = g_0 = -alpha < 0!
#    Higher s^2 t^k coefficients: c_{2,k} = g_k
# B) Graviton-graviton elastic (++ -> ++) scattering:
#    M_GR(s, t) = (kappa^2/4) * s^4 / (-s t u) = (kappa^2/4) * s^3 / (t (s + t))
#    In quadratic/LW spin-2 gravity, the spin-2 propagator dresses the t, s, u channels:
#    At leading order in 1/M_0^2, the s^4/M_0^4 coefficient from symmetric (s, t, u) dressing is:
#      M_sub^{++->++}(s, 0) = (kappa^2/4) * [ -alpha * s^2/M0^2 + (alpha^2 - 1) * s^3/M0^4? ]
#    Specifically, using exact crossing-symmetric form factors F(s), F(t), F(u) with u = -s (at t=0):
#      In t-ch: (s^2/(-t)) * F_sub(t) -> -alpha s^2/M0^2 + O(t)
#      In s-ch + u-ch (for scalar-scalar phi phi -> phi phi in massive spin-2):
#        M_sub(s, 0) = s^2 * [ g_0 ] + (from s,u channels if present: t*u/s * F_sub(s) -> 0 as t->0)
#      For massless graviton-graviton ++ -> ++ in the forward limit t -> 0:
#        M_GR^{++->++}(s, t) = s^4 * [ 1/(-s t u) ] = s^4 * [ 1/(s^2 t) + 1/(s^2 u) ]
#        With Form A LW propagator dressing the t-channel graviton:
#          M_sub^{++->++}(s, 0) = (kappa^2/4) * [ -alpha * s^2/M0^2 ] + ...
#        And in the s^2, s^3, s^4 EFT basis (M = c_2 s^2 + c_3 s^3 + c_4 s^4, using s^2 -> c_2, t-derivatives -> c_3, c_4):
#          For a general t-channel Form A LW exchange, the s^2 t^k coefficients are:
#            c_2 (s^2 t^0) = -alpha = -1.798478350334
#            c_3 (s^2 t^1) = -(alpha^2 - 1) = -2.234524376689
#            c_4 (s^2 t^2) = -alpha*(alpha^2 - 2) = -2.220264667028
#          WAIT: compare to the standard Adams et al. / Bellazzini-Caron-Huot positivity bounds!
#          In standard EFT (with causal analyticity + unitarity in UHP):
#            c_2 >= 0  (Adams et al. 2006)
#            Wait: for s^2 t^0 in scalar-scalar / graviton-graviton:
#              Our c_2 = -alpha_BD^(6) = -1.798478350334 < 0  --> VIOLATES standard c_2 > 0!
#            What about the s-channel / u-channel contribution in the full crossing-symmetric
#            spin-2 + scalar exchange (Stelle/LW graviton-scalar amplitude with R + alpha_2 C^2 + alpha_0 R^2)?
#            In the forward limit t -> 0, the s-channel and u-channel poles at s = u_pm M0^2 give:
#              (s-ch): R_+/(u_+ - s) + R_-/(u_- - s)
#              (u-ch): R_+/(u_+ + s) + R_-/(u_- + s)
#            Their sum is EVEN in s:
#              A_{s+u}(s) = 2 * sum_{k=0}^infty [ 2 Re(R_+ / u_+^{2k+1}) ] * s^{2k}
#                         = 2 * sum_{k=0}^infty g_{2k} s^{2k}
#            Let's print c_2, c_3, c_4 for BOTH t-channel and s+u-channel!

print("\n3. Crossing-symmetric forward dispersion coefficients (M_0 = 1, unit coupling):")
print("   a) t-channel graviton-scalar / graviton-graviton (M_sub = s^2 G_sub(t)):")
print(f"      c_2 (s^2)   = g_0 = -alpha          = {mp.nstr(G_coeffs_6[0], 14)}   [Adams bound > 0: VIOLATED]")
print(f"      c_3 (s^2 t) = g_1 = -(alpha^2 - 1)  = {mp.nstr(G_coeffs_6[1], 14)}")
print(f"      c_4 (s^2t^2)= g_2 = -a(a^2 - 2)     = {mp.nstr(G_coeffs_6[2], 14)}")
print("   b) s+u-channel spin-2 LW bubble/exchange (A_{s+u}(s) = 2 sum g_{2k} s^{2k}):")
c2_su = 2 * G_coeffs_6[0]
c3_su = mp.mpf(0)
c4_su = 2 * G_coeffs_6[2]
print(f"      c_2 (s^2)   = 2 g_0 = -2 alpha      = {mp.nstr(c2_su, 14)}   [Adams bound > 0: VIOLATED]")
print(f"      c_3 (s^3)   = 0                     = 0.0")
print(f"      c_4 (s^4)   = 2 g_2 = -2a(a^2 - 2)  = {mp.nstr(c4_su, 14)}   [Adams bound > 0: VIOLATED]")
print("   c) Comparison to pure Stelle quadratic gravity (alpha -> inf, or real ghost mass m):")
print(f"      Stelle c_2 = -1/m^2 < 0; Form A LW has c_2 = -alpha/M_0^2 = -{mp.nstr(alpha6, 6)}/M_0^2 < 0.")
print("   d) Contour-deformed dispersion relation check (Adams et al. + UHP complex pole residue):")
print("      For A(s) = R_+/(u_+ - s) + R_-/(u_- - s) + (s -> -s), standard real-axis Im A(s) = 0!")
print("      All of c_2, c_4 come ENTIRELY from the complex-pole residues at s = u_pm (Im s != 0):")
res_c2 = 2 * (2 * mp.re(R_plus_6 := (mp.mpf('-0.5') + 1j * alpha6 / (2 * mp.sqrt(4 - alpha6**2))) / (mp.exp(-1j * theta6))))
print(f"      Residue contribution to c_2 = 2*Re[2 R_+ / u_+] = {mp.nstr(res_c2, 14)} (exact match to 2 g_0 = {mp.nstr(c2_su, 14)})")
print(f"      Note on AP fakeon evasion: AP fakeon prescription removes the UHP/LHP poles from the")
print(f"      physical asymptotic Fock space, breaking standard polynomial-bounded UHP analyticity.")
print(f"      Therefore, LW/fakeons DO NOT satisfy Adams et al. c_2 > 0; they EVADE the theorem by")
print(f"      violating its analyticity premise (just as Stelle/Anselmi-Piva fakeon QG does).")
print(f"      HOWEVER, the sign of c_2 = -alpha_BD^(6) < 0 is an IR EFT signature that cannot be")
print(f"      reproduced by any strictly local, causal, unitary UV completion with M_UV >> M_0.")
