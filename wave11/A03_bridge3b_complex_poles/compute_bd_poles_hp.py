import mpmath as mp

mp.mp.dps = 50

# Exact 4D Benincasa-Dowker dispersion:
# g(z) = l_eps^2 F_BD(z) = (4/sqrt(6)) * [1 - (4*pi/sqrt(z)) * int_0^inf tau^2 K_1(sqrt(z)*tau) P(u) exp(-u) dtau]
# where u = (pi/24)*tau^4, P(u) = 1 - 9u + 8u^2 - (4/3)u^3.

PI = mp.pi
PREFAC = mp.mpf(4) / mp.sqrt(6)
FOUR_PI = mp.mpf(4) * PI
TWO_PI = mp.mpf(2) * PI
PI_24 = PI / mp.mpf(24)
FOUR_THIRDS = mp.mpf(4) / mp.mpf(3)

def P_mp(u):
    return mp.mpf(1) - mp.mpf(9)*u + mp.mpf(8)*u**2 - FOUR_THIRDS*u**3

def g_mp(z, tmax=6):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    def integrand(tau):
        u = PI_24 * tau**4
        return (tau**2) * mp.besselk(1, w * tau) * P_mp(u) * mp.exp(-u)
    # Split interval [0, tmax] smoothly at 1.0, 2.5, 4.0 for fast accurate tanh-sinh quadrature
    pts = [mp.mpf(0), mp.mpf(1), mp.mpf(2.5), mp.mpf(4), mp.mpf(tmax)]
    val = mp.quad(integrand, pts)
    I = (FOUR_PI / w) * val
    return PREFAC * (mp.mpf(1) - I)

def gprime_mp(z, tmax=6):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    def integrand(tau):
        u = PI_24 * tau**4
        return (tau**4) * mp.besselk(2, w * tau) * P_mp(u) * mp.exp(-u)
    pts = [mp.mpf(0), mp.mpf(1), mp.mpf(2.5), mp.mpf(4), mp.mpf(tmax)]
    val = mp.quad(integrand, pts)
    return PREFAC * (TWO_PI / z) * val

# 1. Verify g_mp and gprime_mp against finite difference at z0 = -25.4 + 3.7j
z0 = mp.mpc('-25.4', '3.7')
g0 = g_mp(z0)
gp0 = gprime_mp(z0)
eps = mp.mpf('1e-18')
gp_fd = (g_mp(z0 + eps) - g_mp(z0 - eps)) / (2 * eps)
print("=== Derivative sanity check ===")
print(f"g'(z0) analytic = {mp.nstr(gp0, 20)}")
print(f"g'(z0) fin diff = {mp.nstr(gp_fd, 20)}")
print(f"|diff|          = {mp.nstr(abs(gp0 - gp_fd), 5)}")

# 2. Newton's method with exact analytic derivative
print("\n=== Newton iteration for zeta_4 ===")
z = mp.mpc('-25.3', '3.8')
for k in range(12):
    fv = g_mp(z)
    fpv = gprime_mp(z)
    step = fv / fpv
    z_new = z - step
    print(f"iter {k:2d}: z = ({mp.nstr(z.real, 18)}, {mp.nstr(z.imag, 18)}), |g(z)| = {mp.nstr(abs(fv), 6)}")
    z = z_new
    if abs(step) < mp.mpf('1e-35'):
        break

zeta4 = z
print(f"\nConverged zeta_4 (tmax=6, dps=50):")
print(f"  Re(zeta_4) = {mp.nstr(zeta4.real, 30)}")
print(f"  Im(zeta_4) = {mp.nstr(zeta4.imag, 30)}")
print(f"  |g(zeta_4)| = {mp.nstr(abs(g_mp(zeta4)), 8)}")

# 3. Cross-check with tmax=8 and Muller's method
print("\n=== Cross-check with tmax=8 ===")
g_t8 = g_mp(zeta4, tmax=8)
print(f"  |g(zeta_4; tmax=8)| = {mp.nstr(abs(g_t8), 8)}")

print("\n=== Cross-check with Muller's method (mp.findroot) ===")
z_muller = mp.findroot(g_mp, (mp.mpc('-25.0','3.5'), mp.mpc('-25.5','3.9'), mp.mpc('-25.2','4.1')), solver='muller', tol=mp.mpf('1e-30'))
print(f"  |z_muller - zeta_4| = {mp.nstr(abs(z_muller - zeta4), 8)}")

# 4. Compute exact derivative and residue at zeta_4
gp_zeta4 = gprime_mp(zeta4)
res_z = mp.mpf(1) / gp_zeta4          # Res(1/g(z), zeta_4)
res_s = -res_z                        # Res(1/g(-s), s_4) where s_4 = -zeta_4

print("\n=== Derivative and Residue ===")
print(f"  g'(zeta_4)          = {mp.nstr(gp_zeta4.real, 20)} + {mp.nstr(gp_zeta4.imag, 20)}j")
print(f"  |g'(zeta_4)|        = {mp.nstr(abs(gp_zeta4), 20)}")
print(f"  Res(1/g, zeta_4)    = {mp.nstr(res_z.real, 20)} + {mp.nstr(res_z.imag, 20)}j")
print(f"  |Res(1/g, zeta_4)|  = {mp.nstr(abs(res_z), 20)}")
print(f"  arg(Res(1/g,zeta4)) = {mp.nstr(mp.arg(res_z), 15)} rad = {mp.nstr(mp.degrees(mp.arg(res_z)), 15)} deg")
print(f"  Res(1/g(-s), s_4)   = {mp.nstr(res_s.real, 20)} + {mp.nstr(res_s.imag, 20)}j")
print(f"  arg(Res(1/g(-s),s4))= {mp.nstr(mp.arg(res_s), 15)} rad = {mp.nstr(mp.degrees(mp.arg(res_s)), 15)} deg")

# 5. Polar coordinates & Mass/Width ratio
mod_z = abs(zeta4)
arg_z = mp.arg(zeta4)
sqrt_neg_z = mp.sqrt(-zeta4)  # Lorentzian complex mass M_eff = M - i*Gamma/2 (or +i depending on sign)
# Since -zeta4 has Re > 0, Im < 0, sqrt(-zeta4) has Re > 0, Im < 0.
# Standard Breit-Wigner / Lee-Wick mass: k_0 = M - i Gamma/2 => Gamma/M = 2 |Im(sqrt(-zeta4))| / Re(sqrt(-zeta4))
M_eff = sqrt_neg_z.real
Gamma_half = abs(sqrt_neg_z.imag)
gamma_over_M = 2 * Gamma_half / M_eff

print("\n=== Pole Geometry & Effective Mass/Width ===")
print(f"  |zeta_4|            = {mp.nstr(mod_z, 20)}")
print(f"  sqrt(|zeta_4|)      = {mp.nstr(mp.sqrt(mod_z), 20)}  (M_LW * l_eps)")
print(f"  arg(zeta_4)         = {mp.nstr(arg_z, 20)} rad = {mp.nstr(mp.degrees(arg_z), 20)} deg")
print(f"  s_4 = -zeta_4       = {mp.nstr((-zeta4).real, 20)} + {mp.nstr((-zeta4).imag, 20)}j")
print(f"  arg(-zeta_4)        = {mp.nstr(mp.arg(-zeta4), 20)} rad = {mp.nstr(mp.degrees(mp.arg(-zeta4)), 20)} deg")
print(f"  sqrt(-zeta_4)       = {mp.nstr(sqrt_neg_z.real, 20)} + {mp.nstr(sqrt_neg_z.imag, 20)}j")
print(f"  M * l_eps           = {mp.nstr(M_eff, 20)}")
print(f"  Gamma * l_eps       = {mp.nstr(2*Gamma_half, 20)}")
print(f"  Gamma / M           = {mp.nstr(gamma_over_M, 20)}")

# 6. Argument-principle winding number on rectangle around zeta_4
# C: [-27, -23] x [2, 6] (counterclockwise)
print("\n=== Argument-principle winding number ===")
def winding_number(xmin, xmax, ymin, ymax, npts_per_side=24):
    # Integrate g'/g dz / (2*pi*i) using Gauss-Legendre or composite trapezoidal rule
    # Use mp.quad along each of the 4 edges!
    def f(z):
        return gprime_mp(z) / g_mp(z)
    i1 = mp.quad(lambda t: f(mp.mpc(t, ymin)), [xmin, xmax])
    i2 = mp.quad(lambda t: 1j * f(mp.mpc(xmax, t)), [ymin, ymax])
    i3 = mp.quad(lambda t: f(mp.mpc(t, ymax)), [xmax, xmin])
    i4 = mp.quad(lambda t: 1j * f(mp.mpc(xmin, t)), [ymax, ymin])
    return (i1 + i2 + i3 + i4) / (2j * PI)

W = winding_number(mp.mpf(-27), mp.mpf(-23), mp.mpf(2), mp.mpf(6))
print(f"  W([-27, -23] x [2, 6]) = {mp.nstr(W.real, 15)} + {mp.nstr(W.imag, 15)}j")

# 7. Also verify residue via Cauchy integral formula around small circle centered at zeta_4
r = mp.mpf('0.5')
def res_integrand(theta):
    zc = zeta4 + r * mp.exp(1j * theta)
    return (1 / g_mp(zc)) * (1j * r * mp.exp(1j * theta))
res_cauchy = mp.quad(res_integrand, [0, TWO_PI]) / (2j * PI)
print(f"  Res via Cauchy circle  = {mp.nstr(res_cauchy.real, 15)} + {mp.nstr(res_cauchy.imag, 15)}j")
print(f"  |Res_Cauchy - Res_1/g'|= {mp.nstr(abs(res_cauchy - res_z), 6)}")

# 8. Map onto Form A n=2 Lee-Wick pole equation w^2 - alpha*w + 1 = 0
print("\n=== Mapping onto Form A n=2 Lee-Wick: w^2 - alpha*w + 1 = 0 ===")
# Scale-invariant mapping: set w_pm = (-zeta_4) / |zeta_4| so |w_pm| = 1
w_minus = (-zeta4) / mod_z
w_plus = mp.conj(w_minus)
alpha_BD = 2 * w_plus.real
theta_LW = mp.arg(w_plus)
print(f"  Scale-invariant LW normalization (k_LW * l_eps = sqrt(|zeta_4|) = {mp.nstr(mp.sqrt(mod_z), 10)}):")
print(f"    w_+     = {mp.nstr(w_plus.real, 20)} + {mp.nstr(w_plus.imag, 20)}j")
print(f"    alpha_BD = 2*Re(w_+) = 2*cos(arg(-zeta_4)) = {mp.nstr(alpha_BD, 20)}")
print(f"    2 - alpha_BD         = {mp.nstr(2 - alpha_BD, 15)}")
print(f"    0 < alpha_BD < 2?    {bool(0 < alpha_BD < 2)}")
print(f"    theta_LW = arg(w_+)  = {mp.nstr(theta_LW, 15)} rad = {mp.nstr(mp.degrees(theta_LW), 15)} deg")

# Check matching scale ratio k_LW / k_match
print("\n  Comparison to Bridge 3 matching scale k_match * l_eps in [1.286, 1.70]:")
for km in [mp.mpf('1.286'), mp.mpf('1.64'), mp.mpf('1.70')]:
    w_scaled = (-zeta4) / (km**2)
    alpha_direct = w_scaled + 1/w_scaled   # If w satisfies w^2 - alpha w + 1 = 0, alpha = w + 1/w
    print(f"    k_match*l_eps = {mp.nstr(km, 5)}: |w| = {mp.nstr(abs(w_scaled), 8)}, k_LW/k_match = {mp.nstr(mp.sqrt(mod_z)/km, 8)}, |zeta_4|/k_match^2 = {mp.nstr(mod_z/km**2, 8)}")
    print(f"      Re(w + 1/w) = {mp.nstr(alpha_direct.real, 8)}, Im(w + 1/w) = {mp.nstr(alpha_direct.imag, 8)}")

# 9. Compare residue sign/phase with Form A n=2 Lee-Wick graviton propagator
# D_LW(w) = 1 / [w * (w^2 - alpha*w + 1)] (Euclidean-shifted w = k_E^2 / M^2 => D(z) = 1/[z(1 + alpha z/M^2 + z^2/M^4)])
# vs scalar LW pair 1 / (w^2 - alpha*w + 1)
print("\n=== Residue Sign / Phase Comparison with Form A n=2 LW ===")
# Case A: f_LW(s) = s * (1 - alpha*(s/M^2) + (s/M^2)^2) = (M^2) * w * (w^2 - alpha*w + 1)
# At w = w_minus = -zeta_4 / |zeta_4|:
# Res_{w=w_minus} [1 / (w * (w^2 - alpha*w + 1))] = 1 / [w_minus * (w_minus - w_plus)]
res_LW_grav_wminus = 1 / (w_minus * (w_minus - w_plus))
res_LW_grav_wplus  = 1 / (w_plus  * (w_plus  - w_minus))
# Case B: In Euclidean z = -M^2 w, D_LW(z) = 1 / [(-z) * (1 + alpha*z/M^2 + z^2/M^4)] -> multiply by -1 so D(z) ~ 1/z as z->0:
# g_LW(z) = z * (1 + alpha*z/M^2 + z^2/M^4)
# At z_4 = -M^2 w_minus:
# g_LW'(z_4) = w_minus * (w_minus - w_plus)   [note the factor of -M^2 cancels in d/dz(z * ...)!!]
# Let's check: d/dz [z (1 + alpha z/M^2 + z^2/M^4)] = z (alpha/M^2 + 2z/M^4) = (-w)(alpha - 2w) = w(2w - alpha) = w(w - w^*)
res_LW_z_at_z4 = 1 / (w_minus * (w_minus - w_plus))
res_LW_s_at_s4 = -res_LW_z_at_z4
print(f"  For g_LW(z) = z*(1 + alpha*(z/M^2) + (z/M^2)^2) [with g_LW(z) ~ +z as z->0]:")
print(f"    Res(1/g_LW, z_4)    = {mp.nstr(res_LW_z_at_z4.real, 12)} + {mp.nstr(res_LW_z_at_z4.imag, 12)}j")
print(f"    |Res(1/g_LW, z_4)|  = {mp.nstr(abs(res_LW_z_at_z4), 12)}")
print(f"    arg(Res(1/g_LW,z4)) = {mp.nstr(mp.arg(res_LW_z_at_z4), 12)} rad = {mp.nstr(mp.degrees(mp.arg(res_LW_z_at_z4)), 12)} deg")
print(f"  Compare to BD:")
print(f"    Res(1/g_BD, zeta_4) = {mp.nstr(res_z.real, 12)} + {mp.nstr(res_z.imag, 12)}j")
print(f"    |Res(1/g_BD,zeta4)| = {mp.nstr(abs(res_z), 12)}")
print(f"    arg(Res(1/g_BD,z4)) = {mp.nstr(mp.arg(res_z), 12)} rad = {mp.nstr(mp.degrees(mp.arg(res_z)), 12)} deg")
print(f"    Phase diff (BD - LW)= {mp.nstr(mp.degrees(mp.arg(res_z) - mp.arg(res_LW_z_at_z4)), 8)} deg")
print(f"    Re(Res_BD) sign = {'+' if res_z.real > 0 else '-'}, Re(Res_LW) sign = {'+' if res_LW_z_at_z4.real > 0 else '-'}")
print(f"    Im(Res_BD) sign = {'+' if res_z.imag > 0 else '-'}, Im(Res_LW) sign = {'+' if res_LW_z_at_z4.imag > 0 else '-'}")
print(f"    Modulus ratio |Res_BD|/|Res_LW| = {mp.nstr(abs(res_z)/abs(res_LW_z_at_z4), 10)}")
