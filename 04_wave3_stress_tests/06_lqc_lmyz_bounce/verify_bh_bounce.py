import sympy as sp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

print("=" * 80)
print("PART 1: HAYWARD REGULAR BLACK HOLE - EXACT SYMPY & HORIZON CRITICALITY")
print("=" * 80)

r, M, l = sp.symbols('r M ell', positive=True, real=True)
# Metric: ds^2 = -F(r) dt^2 + F(r)^-1 dr^2 + r^2 (dtheta^2 + sin^2(theta) dphi^2)
# For any static spherically symmetric metric with -g_tt = g_rr^-1 = F(r):
# Independent orthonormal Riemann components:
# R_{trtr} = -F''(r)/2
# R_{t\theta t\theta} = R_{t\phi t\phi} = -F'(r)/(2r)
# R_{r\theta r\theta} = R_{r\phi r\phi} = -F'(r)/(2r)
# R_{\theta\phi\theta\phi} = (1 - F(r))/r^2
# Thus K = 4*(R_{trtr}^2 + 2*R_{t\theta t\theta}^2 + 2*R_{r\theta r\theta}^2 + R_{\theta\phi\theta\phi}^2)
#        = (F''(r))^2 + 4*(F'(r)/r)^2 + 4*((1 - F(r))/r^2)^2

F_hayward = 1 - 2*M*r**2 / (r**3 + 2*l**2*M)
Fp = sp.diff(F_hayward, r)
Fpp = sp.diff(Fp, r)

K_hayward = sp.simplify(Fpp**2 + 4*(Fp/r)**2 + 4*((1 - F_hayward)/r**2)**2)
K_hayward_fact = sp.factor(K_hayward)

print("\nHayward metric function:")
print("F(r) =", F_hayward)
print("\nFirst derivative F'(r):")
print("F'(r) =", sp.factor(Fp))
print("\nSecond derivative F''(r):")
print("F''(r) =", sp.factor(Fpp))
print("\nExact closed-form Kretschmann scalar K(r) (factored):")
print("K(r) =", K_hayward_fact)

# Verify limit r -> 0
K_lim_0 = sp.limit(K_hayward, r, 0)
print("\nlim_{r->0} K(r) =", K_lim_0)
assert sp.simplify(K_lim_0 - 24/l**4) == 0, "Limit r->0 failed!"

# Check series expansion around r = 0
K_series_0 = sp.series(K_hayward, r, 0, 7).removeO()
print("Series around r=0:", K_series_0)

# Verify limit r -> inf (Schwarzschild 48 M^2 / r^6)
K_asympt = sp.limit(K_hayward * r**6, r, sp.oo)
print("lim_{r->oo} r^6 K(r) =", K_asympt)

# Dimensionless form: set x = r/l, m = M/l
x, m = sp.symbols('x m', positive=True, real=True)
K_dimless = sp.factor(K_hayward.subs({r: x*l, M: m*l}) * l**4)
print("\nDimensionless ell^4 * K(x, m) with x=r/ell, m=M/ell:")
print("ell^4 * K =", K_dimless)

# Prove critical mass ratio for extremal horizon: F(r) = 0 and F'(r) = 0
# Let's solve F_hayward = 0 and Fp = 0
sol_crit = sp.solve([sp.simplify(F_hayward), sp.simplify(Fp)], [r, M], dict=True)
print("\nCritical (extremal horizon) solutions for [F(r)=0, F'(r)=0]:")
for s in sol_crit:
    rc = sp.simplify(s[r])
    Mc = sp.simplify(s[M])
    print(f"  r_crit = {rc} = {float(rc/l):.10f} * ell")
    print(f"  M_crit = {Mc} = {float(Mc/l):.10f} * ell")
    print(f"  Verify 3*sqrt(3)/4 = {float(3*sp.sqrt(3)/4):.10f}")
    # Also compute surface gravity kappa = F'(r_c)/2 = 0 and K(r_c)
    Kc = sp.simplify(K_hayward.subs(s))
    print(f"  K(r_crit) = {Kc} = {float(Kc*l**4):.10f} / ell^4")

# Numerical check for global maximum of ell^4 * K(r) for M/ell in {1.3, 10, 100, 1e4}
K_num_func = sp.lambdify((x, m), K_dimless, 'numpy')

print("\nOff-center maximum audit for ell^4 * K(r) vs 24.0:")
print(f"{'M/ell':>10s} | {'K(0)*ell^4':>12s} | {'max K*ell^4':>14s} | {'x_max = r/ell':>14s} | {'Exceeds 24?':>12s} | {'r_h-/ell':>10s} | {'r_h+/ell':>10s} | {'K(r_h-)*l^4':>12s} | {'K(r_h+)*l^4':>12s}")
print("-" * 125)

for m_val in [1.3, 10.0, 100.0, 1e4]:
    # Dense log+lin grid covering x in [1e-4, 3*m_val]
    grid1 = np.logspace(-4, np.log10(max(10.0, m_val**(1/3)*10)), 20000)
    grid2 = np.linspace(0.0, 10.0 * (2*m_val)**(1/3), 20000)
    xg = np.unique(np.concatenate([grid1, grid2]))
    kg = K_num_func(xg, m_val)
    idx_max = np.argmax(kg)
    # Refine around idx_max
    lo = xg[max(0, idx_max-5)]
    hi = xg[min(len(xg)-1, idx_max+5)]
    res = minimize_scalar(lambda t: -K_num_func(t, m_val), bounds=(lo, hi), method='bounded', options={'xatol': 1e-12})
    x_best = res.x
    k_best = -res.fun
    if k_best < 24.0 + 1e-9:
        k_best_disp = 24.0
        x_best_disp = 0.0
        exceeds = "NO"
    else:
        k_best_disp = k_best
        x_best_disp = x_best
        exceeds = "YES"

    # Also find horizons: r^3 - 2*M*r^2 + 2*l^2*M = 0 => x^3 - 2*m*x^2 + 2*m = 0
    roots = np.roots([1.0, -2.0*m_val, 0.0, 2.0*m_val])
    pos_roots = np.sort(roots[np.isreal(roots)].real)
    pos_roots = pos_roots[pos_roots > 0]
    rh_in, rh_out = pos_roots[0], pos_roots[1]
    k_in = float(K_num_func(rh_in, m_val))
    k_out = float(K_num_func(rh_out, m_val))

    print(f"{m_val:10.1f} | {24.0:12.6f} | {k_best_disp:14.8f} | {x_best_disp:14.8f} | {exceeds:>12s} | {rh_in:10.6f} | {rh_out:10.4f} | {k_in:12.6f} | {k_out:12.3e}")

# Verify algebraically whether K(x, m) <= 24 for all x, m by checking x = 0 peak and second derivative
print("\nLocal behavior near x=0: K(x,m)*l^4 =", K_series_0.subs({r: x*l, M: m*l}) * l**4)
print("Note the x^3 coefficient is -84/m < 0 for all m > 0, so x=0 is ALWAYS a local maximum.")
# Check for any local maximum at x > 0 for m = 1.3, 10, 100, 1e4
print("\nChecking all positive local extrema of ell^4 * K(x, m):")
for m_val in [1.3, 10.0, 100.0, 1e4]:
    # Substitute u = x^3 / (2*m), so r^3 / (2*l^2*M) = u
    # Wait: K(r)*l^4 depends on x and m via u = x^3 / (2*m) and...
    # Let's check directly on fine grid in log(u)
    ug = np.logspace(-6, 6, 50000)
    xg = (2.0 * m_val * ug)**(1.0/3.0)
    kg = K_num_func(xg, m_val)
    dk = np.diff(kg)
    # Local maxima where dk goes + -> -
    max_idxs = np.where((dk[:-1] > 0) & (dk[1:] < 0))[0] + 1
    if len(max_idxs) == 0:
        print(f"  m = {m_val}: NO off-center local maximum (strictly decreasing on (0, inf)).")
    else:
        for i in max_idxs:
            print(f"  m = {m_val}: local max at x = {xg[i]:.6f} (u = {ug[i]:.6f}), K*l^4 = {kg[i]:.8f}")

# Double check using symbolic derivative dK/du with u = r^3 / (2*l^2*M)
# Since K is a rational function of (r^3 / (2 l^2 M))!
u = sp.symbols('u', positive=True, real=True)
K_in_u = sp.simplify(K_hayward.subs({r: (2*l**2*M*u)**(sp.Rational(1, 3))}) * l**4)
print("\nExact K(u)*ell^4 in terms of u = r^3 / (2 l^2 M):")
print("ell^4 * K(u) =", sp.factor(K_in_u))
dK_du = sp.factor(sp.diff(K_in_u, u))
print("d(ell^4 * K)/du =", dK_du)
# Wait: does K depend ONLY on u? Let's check!
print("Is K_in_u completely independent of M and ell?", not K_in_u.has(M, l))

# Factor numerator of dK_du to prove global monotonicity!
num_dK, den_dK = sp.fraction(dK_du)
print("Numerator of dK/du:", sp.expand(num_dK))
num_roots = [complex(rt) for rt in sp.nroots(num_dK)]
print("Roots of numerator of dK/du:", [f"{rt.real:.6f}+{rt.imag:.6f}j" for rt in num_roots])
pos_real_roots = [rt.real for rt in num_roots if abs(rt.imag) < 1e-10 and rt.real > 0]
print("Positive real roots of dK/du:", pos_real_roots)

print("\n" + "=" * 80)
print("PART 2: LQC / QUANTUM OPPENHEIMER-SNYDER DUST COLLAPSE & JUNCTION AUDIT")
print("=" * 80)

# Planck units G = hbar = c = 1
G = 1.0
rho_c = 0.41  # in Planck units
M_test = 10.0  # arbitrary stellar/BH mass in Planck units (we'll test multiple M too)

# Exact analytical LQC dust collapse solution!
# For p = 0, rho(a) = rho_0 (a_0/a)^3 = rho_c (a_min/a)^3
# Friedmann equation: (a_dot/a)^2 = (8*pi*G/3) * rho * (1 - rho/rho_c)
# Let y = (a/a_min)^3 = rho_c / rho >= 1.
# Then dy/dt = 3 y (a_dot/a), so (dy/dt)^2 = 9 y^2 * (8*pi*G/3) * (rho_c/y) * (1 - 1/y) = 24*pi*G*rho_c * (y - 1)
# Solution: y(t) = 1 + 6*pi*G*rho_c * (t - t_b)^2
# => a(t) = a_min * (1 + 6*pi*G*rho_c * (t - t_b)^2)^(1/3)
# Let's verify symbolically first!
t_sym, tb_sym, amin_sym, rhoc_sym, G_sym = sp.symbols('t t_b a_min rho_c G', positive=True, real=True)
a_exact = amin_sym * (1 + 6*sp.pi*G_sym*rhoc_sym*(t_sym - tb_sym)**2)**(sp.Rational(1, 3))
H_exact = sp.simplify(sp.diff(a_exact, t_sym) / a_exact)
rho_exact = rhoc_sym * (amin_sym / a_exact)**3
res_fried = sp.simplify(H_exact**2 - (8*sp.pi*G_sym/3)*rho_exact*(1 - rho_exact/rhoc_sym))
print("\nSymbolic verification of exact LQC dust solution a(t) = a_min*(1 + 6*pi*G*rho_c*(t-t_b)^2)^(1/3):")
print("Friedmann residual H^2 - (8piG/3)*rho*(1 - rho/rho_c) =", res_fried)
assert res_fried == 0

# Exact interior FLRW (k=0) Ricci scalar R and Kretschmann scalar K_int
# For flat FLRW ds^2 = -dt^2 + a(t)^2 (dx^2 + dy^2 + dz^2):
# R = 6*(a_ddot/a + H^2) = 6*(H_dot + 2*H^2)
# K = 12*((a_ddot/a)^2 + H^4) = 12*((H_dot + H^2)^2 + H^4)
Hdot_exact = sp.simplify(sp.diff(H_exact, t_sym))
R_int_exact = sp.simplify(6*(Hdot_exact + 2*H_exact**2))
K_int_exact = sp.simplify(12*((Hdot_exact + H_exact**2)**2 + H_exact**4))

# Express R_int and K_int in terms of rho and rho_c!
# We know a_ddot/a = Hdot + H^2 = -4*pi*G/3 * rho * (1 - 4*rho/rho_c)
# Let's check!
rho_s = sp.symbols('rho', positive=True, real=True)
H2_rho = (8*sp.pi*G_sym/3)*rho_s*(1 - rho_s/rhoc_sym)
# dH/dt = d(H^2)/dt / (2H), with drho/dt = -3*H*rho
Hdot_rho = sp.simplify(-3*rho_s*sp.diff(H2_rho, rho_s)/2)
addot_a_rho = sp.simplify(Hdot_rho + H2_rho)
R_int_rho = sp.simplify(6*(addot_a_rho + H2_rho))
K_int_rho = sp.simplify(12*(addot_a_rho**2 + H2_rho**2))

print("\nExact LQC interior dust formulas (in terms of rho and rho_c):")
print("  H^2       =", sp.factor(H2_rho))
print("  H_dot     =", sp.factor(Hdot_rho))
print("  a_ddot/a  =", sp.factor(addot_a_rho))
print("  R_int     =", sp.factor(R_int_rho))
print("  K_int     =", sp.factor(K_int_rho))

print("\nValues at the bounce (rho = rho_c = 0.41):")
R_bounce_sym = sp.simplify(R_int_rho.subs(rho_s, rhoc_sym))
K_bounce_sym = sp.simplify(K_int_rho.subs(rho_s, rhoc_sym))
print(f"  R_int(rho_c) = {R_bounce_sym} = {float(R_bounce_sym.subs({G_sym: 1, rhoc_sym: rho_c})):.6f} l_Pl^-2")
print(f"  K_int(rho_c) = {K_bounce_sym} = {float(K_bounce_sym.subs({G_sym: 1, rhoc_sym: rho_c})):.6f} l_Pl^-4")
print(f"  a_ddot/a(rho_c) = {float(addot_a_rho.subs({rho_s: rhoc_sym, G_sym: 1, rhoc_sym: rho_c})):.6f} l_Pl^-2")

# Numerical integration of the second-order LQC Raychaudhuri equation from a(0) = a_0 through bounce and back out!
# Second-order ODE is smooth through the bounce (where H=0 changes sign from - to +):
# da/dt = v
# dv/dt = -(4*pi*G/3) * rho(a) * (1 - 4*rho(a)/rho_c) * a
a0 = 10.0
rho0 = 1e-4  # << rho_c
a_min_exact = a0 * (rho0 / rho_c)**(1.0/3.0)
H0 = -np.sqrt((8*np.pi*G/3) * rho0 * (1.0 - rho0/rho_c))  # collapsing
t_b_exact = np.sqrt(((a0/a_min_exact)**3 - 1.0) / (6*np.pi*G*rho_c))

def lqc_ode(t, y):
    a, v = y
    rho = rho0 * (a0 / a)**3
    dv_dt = -(4*np.pi*G/3) * rho * (1.0 - 4.0*rho/rho_c) * a
    return [v, dv_dt]

t_span = (0.0, 2.0 * t_b_exact)
t_eval = np.linspace(0.0, 2.0 * t_b_exact, 2001)
sol = solve_ivp(lqc_ode, t_span, [a0, H0*a0], t_eval=t_eval, method='DOP853', rtol=1e-12, atol=1e-14)

a_num = sol.y[0]
v_num = sol.y[1]
H_num = v_num / a_num
rho_num = rho0 * (a0 / a_num)**3
Hdot_num = -4*np.pi*G*rho_num*(1.0 - 2.0*rho_num/rho_c)
R_num = 6.0 * (Hdot_num + 2.0*H_num**2)
K_num = 12.0 * ((Hdot_num + H_num**2)**2 + H_num**4)

# Exact comparison
a_ex = a_min_exact * (1.0 + 6*np.pi*G*rho_c*(sol.t - t_b_exact)**2)**(1.0/3.0)
max_rel_err = np.max(np.abs(a_num - a_ex) / a_ex)

idx_b = np.argmin(a_num)
print(f"\nNumerical DOP853 integration (a0={a0}, rho0={rho0}, rho_c={rho_c}):")
print(f"  Bounce time t_b      = {sol.t[idx_b]:.6f} (exact: {t_b_exact:.6f})")
print(f"  Bounce a_min         = {a_num[idx_b]:.8f} (exact: {a_min_exact:.8f})")
print(f"  Final a(2*t_b)       = {a_num[-1]:.8f} (initial a0: {a0:.8f})")
print(f"  Max rel err vs exact = {max_rel_err:.3e}")
print(f"  Peak rho/rho_c       = {rho_num[idx_b]/rho_c:.10f}")
print(f"  Peak R_int(t_b)      = {R_num[idx_b]:.6f} (exact: {float(R_bounce_sym.subs({G_sym: 1, rhoc_sym: rho_c})):.6f})")
print(f"  Peak K_int(t_b)      = {K_num[idx_b]:.6f} (exact: {float(K_bounce_sym.subs({G_sym: 1, rhoc_sym: rho_c})):.6f})")

# Sample table across bounce
print("\nSample evolution across the LQC bounce (t - t_b in Planck times):")
print(f"{'t - t_b':>10s} | {'a(t)':>10s} | {'rho/rho_c':>10s} | {'H':>10s} | {'R_int':>12s} | {'K_int':>12s}")
print("-" * 78)
for dt_target in [-10.0, -2.0, -0.5, -0.1, 0.0, 0.1, 0.5, 2.0, 10.0]:
    idx = np.argmin(np.abs((sol.t - t_b_exact) - dt_target))
    print(f"{sol.t[idx]-t_b_exact:10.3f} | {a_num[idx]:10.6f} | {rho_num[idx]/rho_c:10.6f} | {H_num[idx]:10.6f} | {R_num[idx]:12.6f} | {K_num[idx]:12.6f}")

# Check peak of K_int vs rho/rho_c (is the max AT rho = rho_c?)
r_ratio = np.linspace(0.0, 1.0, 100001)
K_of_r_fn = sp.lambdify(sp.symbols('z'), K_int_rho.subs({G_sym: 1, rhoc_sym: rho_c, rho_s: sp.symbols('z')*rho_c}), 'numpy')
K_vals = K_of_r_fn(r_ratio)
idx_kmax = np.argmax(K_vals)
print(f"\nGlobal max of K_int for rho in [0, rho_c]: rho/rho_c = {r_ratio[idx_kmax]:.6f}, K_int = {K_vals[idx_kmax]:.6f}")

# ==============================================================================
# PART 2B: ISRAEL JUNCTION MATCHING TO LMYZ 2023 EXTERIOR
# ==============================================================================
print("\n" + "-" * 80)
print("EXTERIOR JUNCTION AUDIT: LMYZ (2023) F_ext(r) = 1 - 2M/r + alpha*M^2/r^4")
print("-" * 80)

alpha_sym = sp.symbols('alpha', positive=True, real=True)
F_ext = 1 - 2*M/r + alpha_sym * M**2 / r**4
Fp_ext = sp.diff(F_ext, r)
Fpp_ext = sp.diff(Fp_ext, r)
K_ext_sym = sp.factor(Fpp_ext**2 + 4*(Fp_ext/r)**2 + 4*((1 - F_ext)/r**2)**2)
print("\nExact exterior Kretschmann scalar K_ext(r) for F_ext = 1 - 2M/r + alpha*M^2/r^4:")
print("K_ext(r) =", K_ext_sym)

# Exact Israel junction condition for marginally bound dust (k=0):
# r_b(t) = a(t)*chi_b
# Mass conservation: M = (4*pi/3) * rho * r_b^3 => rho = 3M / (4*pi*r_b^3)
# Substitute into LQC Friedmann:
# (dr_b/dt)^2 = r_b^2 * (8*pi*G/3) * rho * (1 - rho/rho_c)
#             = 2GM/r_b * (1 - 3M/(4*pi*rho_c*r_b^3))
#             = 2GM/r_b - (3 G M^2)/(2*pi*rho_c*r_b^4)
# Comparing with 1 - F_ext(r_b) = (dr_b/dt)^2 (exact induced metric & extrinsic curvature matching):
# F_ext(r) = 1 - 2GM/r + alpha * G^2 * M^2 / r^4
# where alpha = 3 / (2*pi*G*rho_c) = 16*sqrt(3)*pi*gamma^3*l_Pl^2 (in LQC with rho_c = sqrt(3)/(32*pi^2*gamma^3))
alpha_lqc = 3.0 / (2.0 * np.pi * G * rho_c)
print(f"\nFrom exact LQC junction matching (G=1, rho_c={rho_c}):")
print(f"  alpha = 3 / (2*pi*rho_c) = {alpha_lqc:.6f} l_Pl^2")
# Note standard LMYZ 2023 value: alpha = 16*sqrt(3)*pi*gamma^3 with gamma=0.2375
gamma_BI = 0.2375
alpha_lmyz = 16 * np.sqrt(3) * np.pi * gamma_BI**3
rho_c_BI = np.sqrt(3) / (32 * np.pi**2 * gamma_BI**3)
print(f"  (Cross-check Barbero-Immirzi gamma=0.2375: rho_c = {rho_c_BI:.6f}, alpha_LMYZ = {alpha_lmyz:.6f})")

# Bounce radius r_min where dr_b/dt = 0 => F_ext(r_min) = 1:
# 2*M/r_min = alpha * M^2 / r_min^4 => r_min = (alpha * M / 2)^(1/3) = (3*M/(4*pi*rho_c))^(1/3)
K_ext_fn = sp.lambdify((r, M, alpha_sym), K_ext_sym, 'numpy')

print("\nExterior vs Interior Kretschmann at bounce radius r_min = (alpha*M/2)^(1/3):")
K_int_bounce_val = float(K_bounce_sym.subs({G_sym: 1, rhoc_sym: rho_c}))
print(f"{'M (M_Pl)':>12s} | {'r_min (l_Pl)':>14s} | {'K_ext(r_min)':>14s} | {'K_int(rho_c)':>14s} | {'K_ext/K_int':>12s} | {'F_ext_min':>12s} | {'Has horizon?':>12s}")
print("-" * 104)
for Mv in [1.0, 1.5, 5.0, 10.0, 100.0, 1e4]:
    r_min = (alpha_lqc * Mv / 2.0)**(1.0/3.0)
    k_ext_b = float(K_ext_fn(r_min, Mv, alpha_lqc))
    # Minimum of F_ext(r): F'(r) = 2M/r^2 - 4*alpha*M^2/r^5 = 0 => r_0 = (2*alpha*M)^(1/3) = 2^(2/3)*r_min
    r_0 = (2.0 * alpha_lqc * Mv)**(1.0/3.0)
    F_min = 1.0 - 2.0*Mv/r_0 + alpha_lqc*Mv**2/r_0**4
    has_h = "YES" if F_min <= 0 else "NO"
    print(f"{Mv:12.1f} | {r_min:14.6f} | {k_ext_b:14.6f} | {K_int_bounce_val:14.6f} | {k_ext_b/K_int_bounce_val:12.6f} | {F_min:12.6f} | {has_h:>12s}")

# Minimum mass M_min for horizon in LMYZ 2023: F_min = 0
# F_min = 1 - (3/2) * (2M / r_0) = 1 - (3/2) * (4 M^2 / alpha)^(1/3) = 0
# => (4 M^2 / alpha)^(1/3) = 2/3 => 4 M^2 / alpha = 8/27 => M_min = sqrt(2*alpha/27) = (4/3)*sqrt(alpha/6)
M_min_lmyz = np.sqrt(2.0 * alpha_lqc / 27.0)
print(f"\nLMYZ minimum BH mass for horizon (alpha={alpha_lqc:.6f}): M_min = {M_min_lmyz:.6f} M_Pl")

# Compute K_ext(r_min) algebraically!
K_ext_at_rmin = sp.simplify(K_ext_sym.subs(r, (alpha_sym * M / 2)**(sp.Rational(1, 3))))
print("\nExact K_ext(r_min) at bounce radius r_min = (alpha*M/2)^(1/3):")
print("  K_ext(r_min) =", K_ext_at_rmin)
print("  Wait: in terms of rho_c (alpha = 3/(2*pi*rho_c)):")
print("  K_ext(r_min) =", sp.simplify(K_ext_at_rmin.subs(alpha_sym, 3/(2*sp.pi*rhoc_sym))))
print("  Compare to K_int(rho_c) =", K_bounce_sym)

# Sensitivity to asymmetric / perturbed junction conditions!
# Suppose a perturbation mismatches the bounce radius: r_b -> r_min * (1 - delta),
# or mismatches alpha: alpha_ext = alpha_LQC * (1 + eps),
# or produces a thin shell with surface energy density sigma and pressure P (Israel junction condition):
# For a timelike hypersurface with normal jump [K^theta_theta] = (sqrt(F_ext + r_dot^2) - sqrt(F_int + r_dot^2)) / r_b
# Here for interior flat FLRW, sqrt(F_int + r_dot^2) = 1.
# For exterior static metric, beta_ext = sqrt(F_ext(r_b) + r_dot^2).
# Surface energy density sigma = -(1/(4*pi*r_b)) * (beta_ext - 1)
print("\nAsymmetric / Perturbed Junction Sensitivity (M = 10.0 M_Pl):")
Mv = 10.0
r_min = (alpha_lqc * Mv / 2.0)**(1.0/3.0)
print(f"{'Perturbation':>28s} | {'r_b':>10s} | {'K_ext(r_b)':>14s} | {'K_ext/K_int':>12s} | {'beta_ext':>10s} | {'sigma (shell)':>14s}")
print("-" * 102)
for label, rb, alp in [
    ("Exact matched (eps=0, d=0)", r_min, alpha_lqc),
    ("alpha_ext = 0.5*alpha_LQC", r_min, 0.5*alpha_lqc),
    ("alpha_ext = 0.0 (Schwarz.)", r_min, 0.0),
    ("r_b = 0.5 * r_min", 0.5*r_min, alpha_lqc),
    ("r_b = 0.2 * r_min", 0.2*r_min, alpha_lqc),
    ("r_b = 0.1 * r_min", 0.1*r_min, alpha_lqc),
    ("r_b = 0.01 * r_min", 0.01*r_min, alpha_lqc),
]:
    ke = float(K_ext_fn(rb, Mv, alp))
    Fe = 1.0 - 2.0*Mv/rb + alp*Mv**2/rb**4
    beta_e = np.sqrt(Fe) if Fe >= 0 else np.nan
    sigma = -(1.0 / (4.0*np.pi*rb)) * (beta_e - 1.0) if np.isfinite(beta_e) else np.nan
    b_str = f"{beta_e:10.6f}" if np.isfinite(beta_e) else "  IMAG(F<0)"
    s_str = f"{sigma:14.6f}" if np.isfinite(sigma) else "     UNDEFINED"
    print(f"{label:>28s} | {rb:10.6f} | {ke:14.4e} | {ke/K_int_bounce_val:12.4e} | {b_str} | {s_str}")

# Notice also the extrinsic curvature jump for alpha_ext != alpha_LQC (even with r_dot = 0):
# When alpha_ext < alpha_LQC, F_ext(r_min) < 1 -> beta_ext < 1 -> POSITIVE surface energy density sigma > 0!
# When F_ext(r_b) < 0 (shell falls inside horizon / bounce radius too small), static exterior matching BREAKS DOWN (beta_ext imaginary).
# Check peak of K_ext(r) for alpha = alpha_lqc:
print("\nWAIT: Does K_ext(r) diverge as r -> 0 (LMYZ exterior has a central curvature singularity behind r_min)?")
print("  As r -> 0, K_ext(r) ~ 468 * alpha^2 * M^4 / r^12 -> +INFINITY!")
print("  Let's verify leading term of K_ext(r) as r->0:")
K_ext_series_0 = sp.series(K_ext_sym, r, 0, -5)
print("  K_ext(r) leading terms:", K_ext_series_0)
print("  Therefore, LMYZ exterior is ONLY regular because the collapsing dust shell bounces at r_min > 0;")
print("  ANY perturbation/shock that drives a fluid shell to r < r_min encounters a steep r^-12 curvature wall!")
