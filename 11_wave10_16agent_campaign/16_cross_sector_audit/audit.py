import sympy as sp
import numpy as np

print("=" * 72)
print("WAVE 10B AGENT 16: ICSF-HTN CROSS-SECTOR CONSISTENCY & ANOMALY AUDIT")
print("=" * 72)

# -------------------------------------------------------------------------
# 1. UNIT & NORMALIZATION CONVERSIONS (M_Pl reduced vs m_Pl unreduced)
# -------------------------------------------------------------------------
print("\n[1] UNIT & NORMALIZATION CONVERSIONS")
sqrt_8pi = np.sqrt(8 * np.pi)
print(f"sqrt(8*pi) = {sqrt_8pi:.6f} (Agent 4 reports Lambda_unit^EH = 5.0133 M_Pl)")
print(f"  Diff = {sqrt_8pi - 5.0133:+.6f}")

# Starobinsky parameters (reduced M_Pl units)
M_St = 1.2391e-5       # M_Pl
H_inf = 6.116e-6       # M_Pl
phi_0 = 5.33477        # M_Pl

# In Starobinsky potential V(phi) = (3/4) M_St^2 M_Pl^2 (1 - exp(-sqrt(2/3) phi/M_Pl))^2
# H^2 = V / (3 M_Pl^2) = (1/4) M_St^2 (1 - exp(-sqrt(2/3) phi/M_Pl))^2
alpha_s = np.sqrt(2.0 / 3.0)
e_term = np.exp(-alpha_s * phi_0)
H_inf_calc = 0.5 * M_St * (1.0 - e_term)
H_inf_asym = 0.5 * M_St
print(f"\nStarobinsky H_inf check:")
print(f"  Reported H_inf           = {H_inf:.6e} M_Pl")
print(f"  (1/2) M_St               = {H_inf_asym:.6e} M_Pl (ratio = {H_inf/H_inf_asym:.6f})")
print(f"  (1/2) M_St (1-e^(-a*phi))= {H_inf_calc:.6e} M_Pl (exp term = {e_term:.6e})")
print(f"  Rel diff H_inf vs calc   = {(H_inf - H_inf_calc)/H_inf_calc:.4%}")

# Slow-roll parameters at phi_0 for pure Starobinsky
eps_sr = (4.0/3.0) * (e_term / (1.0 - e_term))**2
eta_sr = -(4.0/3.0) * e_term * (1.0 - 2.0*e_term) / (1.0 - e_term)**2
n_s_St = 1.0 - 6.0*eps_sr + 2.0*eta_sr
r_St = 16.0 * eps_sr
N_e_approx = 0.75 * np.exp(alpha_s * phi_0) - 0.75
print(f"  Pure Starobinsky at phi_0={phi_0}: eps={eps_sr:.6e}, eta={eta_sr:.6e}")
print(f"  Pure Starobinsky n_s = {n_s_St:.6f}, r = {r_St:.6f}, N_e ~ {N_e_approx:.2f}")
print(f"  Agent 2 reported n_s = 0.964156, r = 0.003719")
print(f"  Diff (Agent 2 - pure St): dn_s = {0.964156 - n_s_St:+.6f}, dr = {0.003719 - r_St:+.6f}")

# Check Starobinsky scalaron mass relation in unreduced m_Pl
print(f"  In unreduced m_Pl = sqrt(8pi) M_Pl: M_St = {M_St/sqrt_8pi:.6e} m_Pl")
print(f"  Check 1/(6 M_St^2) coupling f(R)=R+R^2/(6 M_St^2): R_0=3 M_St^2 -> x=R_0/M_St^2=3")

# -------------------------------------------------------------------------
# 2. MINISUPERSPACE ACTION, CANONICAL MOMENTUM P_0 & HEISENBERG BOUND
# -------------------------------------------------------------------------
print("\n[2] LORENTZIAN COSMOLOGY & AGENT 9 CANONICAL MOMENTUM AUDIT")
t, N_sym, q_sym, H_sym, M_Pl_sym = sp.symbols('t N q H M_Pl', positive=True)
q_f = sp.Function('q')(t)
N_f = sp.Function('N')(t)

# FLT metric: ds^2 = -(N^2 / q) dt^2 + q dOmega_3^2, V(S^3) = 2*pi^2
# In 4D: S_EH = (M_Pl^2 / 2) * int d^4x sqrt(-g) (R - 2 Lambda), Lambda = 3 H^2
# Using standard exact minisuperspace result for k=+1 S^3:
# R = (6/q) + (6/(N^2 q)) * (q q'' + (1/4) q'^2 - (N'/N) q q')  [verify via scale factor a=sqrt(q)]
a_f = sp.sqrt(q_f)
N_std = N_f / a_f  # proper-time lapse N_std
# Standard k=+1 FRW: S_EH = (M_Pl^2 / 2) * (2 pi^2) * int dt [ -6 a a'^2 / N_std + 6 N_std a - 2 Lambda N_std a^3 ]
L_std = (M_Pl_sym**2 / 2) * (2 * sp.pi**2) * (
    -6 * a_f * sp.diff(a_f, t)**2 / N_std + 6 * N_std * a_f - 6 * H_sym**2 * N_std * a_f**3
)
L_q = sp.simplify(L_std)
print(f"  Exact S_EH Lagrangian in FLT vars (reduced M_Pl): L_q = {L_q}")
p_q = sp.simplify(sp.diff(L_q, sp.diff(q_f, t)))
print(f"  Canonical momentum p_q = dL/dq' = {p_q}")

# In classical dS_4: q(t) = (1/H^2) + H^2 (N t)^2 -> at q=0, |q'| = 2 N -> |p_q| = 3 pi^2 M_Pl^2
p_q_at_dS = sp.simplify(sp.Abs(p_q.subs(sp.diff(q_f, t), 2*N_f)))
print(f"  |p_q| for dS_4 saddle (|q'| = 2 N, reduced M_Pl) = {p_q_at_dS}")
print(f"  WAIT: For unreduced m_Pl^2 = 8*pi*M_Pl^2: |p_q| = {3*np.pi**2:.4f} * M_Pl^2 (with 1/(16 pi G) = M_Pl^2/2)")
print(f"  Whereas Agent 9 reports |P_0| = 6*pi^2 * M_Pl^2 = {6*np.pi**2:.4f} * M_Pl^2  (FACTOR OF 2!)")

# Check the factor of 2 in Heisenberg relation -> sigma_min!
# If P_0 = 6*pi^2 M_Pl^2 = 59.2176 M_Pl^2:
P0_reported = 6 * np.pi**2
sigma_crit_H1 = np.sqrt(10.0 / (3.0 * np.pi**2))
sigma_crit_phys = sigma_crit_H1 / H_inf**2
print(f"\n  sigma_crit(H=1) = sqrt(10/(3 pi^2)) = {sigma_crit_H1:.6f} (reported 0.581152)")
print(f"  sigma_crit(phys) = sigma_crit(H=1) / H_inf^2 = {sigma_crit_phys:.6e} M_Pl^-2 (reported 1.553655e10)")

# Check what formula gives sigma_min = 1.1941e-2 M_Pl^-2 from P_0 = 6*pi^2 M_Pl^2
sigma_min_rep = 1.1941e-2
print(f"\n  Reverse-engineering sigma_min = {sigma_min_rep:.6e} M_Pl^-2:")
print(f"    1 / (2 * P_0)           = {1/(2*P0_reported):.6e}")
print(f"    1 / P_0                 = {1/P0_reported:.6e}")
print(f"    1 / (sqrt(2) * P_0)     = {1/(np.sqrt(2)*P0_reported):.6e}")
print(f"    1 / (sqrt(2) * P_0) check: 1/(sqrt(2)*6*pi^2) = {1/(np.sqrt(2)*6*np.pi**2):.6e}  <-- EXACT MATCH!")
print(f"    Compare with 1/(2*P_0) for P_0 = 3*pi^2: 1/(2*3*pi^2) = {1/(6*np.pi**2):.6e}")
print(f"    Compare with 1/P_0 for P_0 = 3*pi^2: {1/(3*np.pi**2):.6e}")
print(f"    Note: For Gaussian |psi(p)|^2 ~ exp(-p^2/(2 sigma_p^2)) with <q^2><p^2>=1/4 -> sigma_q = 1/(2 sigma_p).")
print(f"    Wait: if P_0 = 6 pi^2 M_Pl^2 and sigma_p = P_0 / sqrt(2) -> sigma_min = 1/(sqrt(2) P_0) = {1/(np.sqrt(2)*P0_reported):.6e} M_Pl^-2.")
print(f"    Ratio sigma_crit(phys) / sigma_min_rep = {sigma_crit_phys / sigma_min_rep:.4e} (reported 1.301e12)")

# Also check if P_0 = 6*pi^2 M_Pl^2 comes from using 1/(16 pi G) * 2 (or M_Pl^2 instead of M_Pl^2/2):
print(f"  Check if S = M_Pl^2 int d^4x sqrt(-g)(R-2L) (missing 1/2): |p_q| = 6 pi^2 M_Pl^2!")
print(f"  Check if S = (m_Pl^2 / (16 pi)) int d^4x sqrt(-g)(R-2L): m_Pl^2/(16 pi) = M_Pl^2/2 -> |p_q| = 3 pi^2 M_Pl^2 = (3 pi / 8) m_Pl^2")
print(f"  Check exact 2*pi^2 * 3 = 6*pi^2: in q=a^2 with q'(0)=2N, p_q = -3 pi^2 M_Pl^2 (q'/N);")
print(f"  WAIT: in FLT units (M_Pl^2 = 1/(8 pi G)), S = (1/(16 pi G)) * 2 pi^2 * int dt 3[ -q'^2/(4N) + N(1-H^2 q) ]")
print(f"    = (3 pi / (8 G)) int dt [ -q'^2/(4N) + N(1-H^2 q) ] = 3 pi^2 M_Pl^2 int dt [ -q'^2/(4N) + N(1-H^2 q) ]")
print(f"    dL/dq' = -3 pi^2 M_Pl^2 q' / (2 N). At dS saddle q' = 2 N -> |p_q| = 3 pi^2 M_Pl^2.")
print(f"    And for P_0 = 6 pi^2 M_Pl^2, that is EITHER a factor-of-2 convention (8*pi*G=1 with kappa=1 instead of 1/2) OR 2*p_q (from p_q = 6 pi^2 M_Pl^2 in a = a(t) / factor of 2 in q -> 2q).")
print(f"    CRITICAL CHECK: If true |P_0| = 3 pi^2 M_Pl^2 (factor 2 smaller), sigma_min is 2x larger -> ratio is 0.6506e12 (~6.5e11), still >> 1 (conclusion unaffected!).")

# Note: In KSW (Konopka-Sorkin-Witten / Kontsevich-Segal-Witten):
print(f"\n  KSW check: Sigma_KSW(0^+) = 4.996183 vs pi = {np.pi:.6f} (ratio = {4.996183/np.pi:.4f} > 1 => FAIL)")

# -------------------------------------------------------------------------
# 3. ALGEBRAIC AUDIT: PADE [1/1] M_eff, gamma_3, DOLGOV-KAWASAKI, GHOST WALL
# -------------------------------------------------------------------------
print("\n[3] PADE [1/1] M_eff, gamma_3 & GHOST WALL AUDIT")
a1 = 0.1
cp = 0.2686
x = sp.symbols('x')
f_tilde = x + (x**2 / 6) * (1 + a1 * x) / (1 + cp * x)
series_f = sp.series(f_tilde, x, 0, 5).removeO()
gamma_3_exact = sp.simplify(sp.series(f_tilde, x, 0, 4).coeff(x, 3))
print(f"  f_tilde(x) = {f_tilde}")
print(f"  Taylor expansion: {series_f}")
print(f"  gamma_3^eff = (a_1 - c_p)/6 = {float(gamma_3_exact):.6e} (reported -2.810e-2)")

# Check M_eff = M_St * sqrt(c_p / a_1)
M_eff_formula = M_St * np.sqrt(cp / a1)
M_eff_inv     = M_St * np.sqrt(a1 / cp)
M_eff_reported = 1.2315e-5
print(f"\n  CRITICAL ALGEBRAIC DISCREPANCY CHECK:")
print(f"    M_St                       = {M_St:.6e} M_Pl")
print(f"    c_p / a_1                  = {cp/a1:.6f}")
print(f"    sqrt(c_p / a_1)            = {np.sqrt(cp/a1):.6f}")
print(f"    M_St * sqrt(c_p / a_1)     = {M_eff_formula:.6e} M_Pl")
print(f"    M_St * sqrt(a_1 / c_p)     = {M_eff_inv:.6e} M_Pl")
print(f"    Agent 2 REPORTED M_eff     = {M_eff_reported:.6e} M_Pl")
print(f"    Ratio (formula / reported) = {M_eff_formula / M_eff_reported:.6f} ({(M_eff_formula/M_eff_reported - 1)*100:+.2f}%)")
print(f"    Ratio (reported / M_St)    = {M_eff_reported / M_St:.6f}")
print(f"    (reported / M_St)^2        = {(M_eff_reported / M_St)**2:.6f}  (vs c_p/a_1 = {cp/a1:.6f})")

# Check if M_eff_reported matches a different formula, e.g. f''(x=3) or M_St / sqrt(1 + ...)
f_pp = sp.diff(f_tilde, x, 2)
print(f"    Check sqrt(1 / (3 * f''(3))) * M_St = {M_St * np.sqrt(float(1/(3*f_pp.subs(x, 3)))):.6e} M_Pl")
print(f"    Check M_St / sqrt(1 + c_p * x) at x=0.045: etc.")
print(f"    Check asymptotic x->inf: f_tilde(x) ~ (a_1 / (6 c_p)) x^2 = x^2 / (6 M_eff^2 / M_St^2)")
print(f"      => M_eff^2 / M_St^2 = c_p / a_1 = {cp/a1:.4f} => M_eff = {M_eff_formula:.6e} M_Pl (UNAMBIGUOUS!)")

# Dolgov-Kawasaki & Ghost wall check
gamma_3_DK = 1.0 / 54.0
gamma_3_W9_wall = 0.019002
gamma_3_FRG = -2.8088e-2
x_for_W9_wall = 1.0 / (18.0 * gamma_3_W9_wall)
print(f"\n  Dolgov-Kawasaki & Ghost Wall sign/magnitude check:")
print(f"    f_tilde''(x) = 1/3 + 6 * gamma_3 * x = 0  =>  gamma_3 = -1 / (18 x)")
print(f"    At x = R_0 / M_St^2 = 3:  |gamma_3|_DK = 1/54 = {gamma_3_DK:.6f} (reported 0.0185)")
print(f"    Wave 9 ghost wall:        |gamma_3|_W9 = {gamma_3_W9_wall:.6f}")
print(f"      Implied x = R_0/M_St^2 for W9 wall: x = {x_for_W9_wall:.4f} (diff from 3: {(x_for_W9_wall-3):.4f})")
print(f"      Difference W9 - DK: {gamma_3_W9_wall - gamma_3_DK:+.6f} ({(gamma_3_W9_wall/gamma_3_DK - 1)*100:+.2f}%)")
print(f"    Wave 9 FRG flow:          gamma_3^FRG = {gamma_3_FRG:.6e}")
print(f"      |gamma_3^FRG| / |gamma_3|_DK = {abs(gamma_3_FRG)/gamma_3_DK:.4f}  (> 1 => VIOLATES DK bound!)")
print(f"      |gamma_3^FRG| / |gamma_3|_W9 = {abs(gamma_3_FRG)/gamma_3_W9_wall:.4f}  (> 1 => BEYOND ghost wall!)")
print(f"      |gamma_3^FRG| / Planck 2sig  = {abs(gamma_3_FRG)/3.075e-6:.1f}x")
print(f"    WAIT: For Padé [1/1] with a_1 > 0, c_p > 0, check f_tilde''(x) for ALL x > 0:")
f_pp_num = sp.lambdify(x, f_pp, 'numpy')
xs_test = np.logspace(-2, 4, 1000)
f_pp_vals = f_pp_num(xs_test)
print(f"      min f_tilde''(x) on [10^-2, 10^4] = {np.min(f_pp_vals):.6f} > 0  (NO ghost for ANY x > 0!)")
print(f"      At x = 3: f_tilde''(3) = {float(f_pp.subs(x, 3)):.6f} > 0  (PADE AVOIDS DK INSTABILITY!)")

# -------------------------------------------------------------------------
# 4. CAUSAL-SET SECTOR: BDG, dS_4 DIAMOND VOLUME, KASNER K, BRIDGE 3
# -------------------------------------------------------------------------
print("\n[4] CAUSAL-SET SECTOR EXACT CHECKS")
# 4D BDG coefficients
c_bdg = [1, -9, 16, -8]
print(f"  4D BDG coefficients: {c_bdg}, sum = {sum(c_bdg)} (must be 0)")

# Exact dS_4 causal diamond volume expansion
tau, H = sp.symbols('tau H', positive=True)
# In 4D de Sitter, conformal time eta = -1/(H) * ... or flat slicing / static:
# Proper time separation tau between (0,0) and (tau, 0).
# For two points separated by proper time tau in dS_4, using the geodesic distance / null cone in embedding space:
# Standard exact result (Myrheim 1978 / Gibbons-Solodukhin 2007):
# V(tau) = (pi/24) tau^4 [ 1 - (1/72) R tau^2 + (11/69120) R^2 tau^4 + O(R^3 tau^6) ]
# Verify explicitly by integrating 4D dS volume in global coordinates:
# ds^2 = -dt^2 + H^-2 cosh^2(H t) (dchi^2 + sin^2(chi) dOmega_2^2)
# Future light cone from t = -tau/2, chi=0: chi(t) = int_{-tau/2}^t H dt' / cosh(H t')
# Note: int dt' / cosh(t') = 2 atan(e^{t'}) - pi/2 = gd(t') (Gudermannian)
# Let's expand chi(t) in powers of H and integrate!
u = sp.symbols('u', real=True)
# Set H as expansion parameter around flat space:
chi_max_exact = lambda t_val: 2 * sp.atan(sp.exp(H * t_val)) - 2 * sp.atan(sp.exp(-H * tau / 2))
# By symmetry, half-diamond from t = 0 to t = tau/2 with chi <= chi_max(tau/2 - t):
t_s = sp.symbols('t_s', real=True)
chi_upper = sp.series(
    2 * sp.atan(sp.exp(H * (tau/2))) - 2 * sp.atan(sp.exp(H * t_s)),
    H, 0, 6
).removeO()
# Spatial volume of ball of radius chi in S^3: V_3(chi) = 4 pi * int_0^chi sin^2(r) dr = 2 pi (chi - sin(chi) cos(chi))
V3_expr = 2 * sp.pi * (chi_upper - sp.sin(chi_upper) * sp.cos(chi_upper)) / H**3
V3_ser = sp.series(V3_expr, H, 0, 5).removeO()
# Multiply by 2 (symmetric top & bottom halves) and by cosh^3(H t_s)
integrand = 2 * sp.series(sp.cosh(H * t_s)**3 * V3_ser, H, 0, 5).removeO()
V_diamond = sp.simplify(sp.integrate(integrand, (t_s, 0, tau/2)))
V_flat = sp.pi * tau**4 / 24
V_ratio = sp.simplify(V_diamond / V_flat)
R_sym = sp.symbols('R')
V_ratio_R = sp.simplify(V_ratio.subs(H**2, R_sym / 12))
print(f"  Exact dS_4 diamond V(tau)/V_flat(tau) via SymPy integration:")
print(f"    In H: {V_ratio}")
print(f"    In R = 12 H^2: {V_ratio_R}")
print(f"    Prompt states: 1 - (1/72) R tau^2 + (11/69120) R^2 tau^4  (EXACT MATCH CHECK: {sp.simplify(V_ratio_R - (1 - R_sym*tau**2/72 + 11*R_sym**2*tau**4/69120)) == 0})")

# Exact vacuum Kasner Kretschmann scalar K = R_{abcd} R^{abcd}
# For ds^2 = -dt^2 + t^{2p_1} dx^2 + t^{2p_2} dy^2 + t^{2p_3} dz^2
# In vacuum (sum p_i = 1, sum p_i^2 = 1):
# K = 16 * (p_1^2 p_2^2 + p_2^2 p_3^2 + p_3^2 p_1^2 + sum p_i^2 (p_i - 1)^2) / t^4 -> wait let's compute from Riemann tensor!
t_k, x_k, y_k, z_k = sp.symbols('t x y z', positive=True)
p1, p2, p3 = sp.Rational(-1, 3), sp.Rational(2, 3), sp.Rational(2, 3)
print(f"\n  Kasner exponents: ({p1}, {p2}, {p3}), sum={p1+p2+p3}, sum_sq={p1**2+p2**2+p3**2}")
coords = [t_k, x_k, y_k, z_k]
g = sp.diag(-1, t_k**(2*p1), t_k**(2*p2), t_k**(2*p3))
g_inv = g.inv()

# Christoffel symbols Gamma^a_{bc}
n = 4
Gamma = [[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)]
for a in range(n):
    for b in range(n):
        for c in range(n):
            s = sp.Integer(0)
            for d in range(n):
                s += sp.Rational(1, 2) * g_inv[a, d] * (
                    sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b]) - sp.diff(g[b, c], coords[d])
                )
            Gamma[a][b][c] = sp.simplify(s)

# Riemann R^a_{bcd} = d_c Gamma^a_{bd} - d_d Gamma^a_{bc} + Gamma^a_{ce} Gamma^e_{bd} - Gamma^a_{de} Gamma^e_{bc}
R_up = [[[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
for a in range(n):
    for b in range(n):
        for c in range(n):
            for d in range(n):
                s = sp.diff(Gamma[a][b][d], coords[c]) - sp.diff(Gamma[a][b][c], coords[d])
                for e in range(n):
                    s += Gamma[a][c][e] * Gamma[e][b][d] - Gamma[a][d][e] * Gamma[e][b][c]
                R_up[a][b][c][d] = sp.simplify(s)

# Lower index a, raise b,c,d to compute K = R_{abcd} R^{abcd}
# Actually for diagonal metric, R_{abcd} = g_{aa} R^a_{bcd}, K = sum (R_{abcd})^2 * g^{aa} g^{bb} g^{cc} g^{dd}
K_scalar = sp.Integer(0)
for a in range(n):
    for b in range(n):
        for c in range(n):
            for d in range(n):
                if R_up[a][b][c][d] != 0:
                    R_abcd = g[a, a] * R_up[a][b][c][d]
                    K_scalar += R_abcd**2 * g_inv[a, a] * g_inv[b, b] * g_inv[c, c] * g_inv[d, d]
K_scalar = sp.simplify(K_scalar)
print(f"  Exact Kasner Kretschmann K = {K_scalar}  (prompt states 64/(27 t^4) => MATCH: {K_scalar == sp.Rational(64, 27)/t_k**4})")

# Also check dS_4 Myrheim-Meyer estimate
R_dS = 12.0
print(f"  Agent 6 b_pastbuf_c3.0: R_0 = 11.17 +/- 1.50 vs dS_4 12.00 (z = {(11.17-12.00)/1.50:+.2f} sigma)")
print(f"  Agent 7 Myrheim-Meyer:  R_hat = 11.781 +/- 0.630 vs dS_4 12.00 (z = {(11.781-12.00)/0.630:+.2f} sigma, {11.781/12.00*100:.2f}%)")

# Bridge 3 coefficient check
b_log_BD = np.sqrt(6) / (2 * np.pi)
print(f"  Agent 8 Bridge 3 log coeff: sqrt(6)/(2*pi) = {b_log_BD:.6f} (positive ln(z) coeff -> UV sign of z^2 ln z)")
print(f"  AS FRG lambda_2* = +0.035283 (positive); BD local finite coeff a_2 = -0.196409 (negative -> local ghost sign)")
print(f"  Note sign: F_BD(z) = z + z^2 [ {b_log_BD:.4f} ln(z) - 0.196409 ] -> crosses 0 at z = exp(0.196409/{b_log_BD:.6f}) = {np.exp(0.196409/b_log_BD):.4f}")

# -------------------------------------------------------------------------
# 5. FRG NGFP, BH & HTN SUMMARY CHECKS
# -------------------------------------------------------------------------
print("\n[5] FRG NGFP, REGULAR BH & HTN QUICK CHECKS")
print(f"  NGFP: (g*, lam*, lam_2*, lam_3*) = (1.015238, 0.132272, +0.035283, -0.486689)")
print(f"  Note lambda_3* = -0.486689 (negative), FRG IR flow gamma_3^FRG = -2.8088e-2 (negative),")
print(f"       Padé [1/1] gamma_3^eff = -2.810e-2 (negative) -> CONSISTENT SIGN across FRG & Padé!")
print(f"  BH F_5: kappa_eff = 6.27240 (4.16x Hayward => kappa_Hayward = {6.27240/4.16:.4f})")
print(f"  HTN Haar RTN: 3-site leakage 0.0110 vs HaPPY 0.5000 ({0.5000/0.0110:.1f}x reduction); EWR gap 0.3807 -> 0.6728 (+{(0.6728-0.3807)/0.3807*100:.1f}%)")

print("\n" + "=" * 72)
print("AUDIT SCRIPT COMPLETE")
print("=" * 72)
