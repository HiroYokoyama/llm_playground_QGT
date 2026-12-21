import numpy as np
from scipy.integrate import solve_ivp

# ==============================================================================
# PART 2: Linear Tensor Perturbation Quadratic Action at all 4 Saddles
# ==============================================================================
# Closed FRW de Sitter (Lambda = 3, H = 1, q1 = 10)
# Background metric: ds^2 = -(N^2/q) dt^2 + q dOmega_3^2
# At the saddle with q(0) = 0, q(1) = q1:
#   q_s(t) = (Lambda * N_s^2 / 3) * t^2 + (q1 - Lambda * N_s^2 / 3) * t
# For Lambda = 3, q1 = 10:
#   q_s(t) = N_s^2 * t^2 + (10 - N_s^2) * t
#
# Tensor perturbation quadratic action (single mode, unit S^3 norm):
#   S_pert^(2) = (1/2) * int_0^1 dt [ (q^2 / N) * (dh/dt)^2 - N * l*(l+2) * h^2 ]
#
# On-shell value via integration by parts:
#   S_pert^(2) = (1/2) * [ (q^2 / N) * h * (dh/dt) ]_0^1
# Since h(0) = 0 (regular mode ~ t^l), and h(1) = h_1 (set h_1 = 1):
#   S_pert^(2) = (1/2) * (q_1^2 / N_s) * (h'(1) / h(1))
#
# ODE: d/dt( (q^2 / N_s) * h' ) + N_s * l*(l+2) * h = 0
# Let's define u(t) = (q(t)^2 / N_s) * h'(t) so:
#   h' = N_s * u / q^2
#   u' = -N_s * l*(l+2) * h
# Or even better, avoid stiffness near t=0 by factoring out t^l:
# Let h(t) = t^l * f(t), where f(0) = 1.
# Near t=0, q(t) = c1 * t + c2 * t^2, where c1 = q1 - N_s^2, c2 = N_s^2.
# Note that for l >= 2, as t -> 0:
#   d/dt(c1^2 t^2 * l t^{l-1}) = l(l+1) c1^2 t^l  --> WAIT!
# Let's check the indicial equation for q(t) ~ c1 * t!
# d/dt( (c1^2 t^2 / N_s) * h' ) + N_s * l(l+2) * h = 0
# Try h(t) = t^r:
#   c1^2/N_s * r*(r+1) * t^r + N_s * l(l+2) * t^r = 0
#   => r*(r+1) + (N_s / c1)^2 * l(l+2) = 0
# At the exact no-boundary saddles N_s = +/- 3 +/- i:
#   c1 = 10 - N_s^2 = 10 - (9 - 1 +/- 6i) = 2 -/+ 6i = 2*(1 -/+ 3i)
#   Notice N_s = +/- (3 +/- i) = +/- i * (1 -/+ 3i)!
#   Wait: let's check (N_s / c1)^2 directly in Python!

def check_indicial(Ns, q1=10.0, L=3.0):
    c1 = q1 - (L/3.0) * Ns**2
    ratio = (Ns / c1)**2
    return c1, ratio

print("=" * 75)
print("PART 2: LINEAR TENSOR PERTURBATIONS (L=3, q1=10, h(1)=1)")
print("=" * 75)

saddles_all = [
    ("N1 = -3 - i (p0=-3i)", -3.0 - 1.0j),
    ("N2 = +3 - i (p0=-3i)", +3.0 - 1.0j),
    ("N3 = +3 + i (p0=+3i)", +3.0 + 1.0j),
    ("N4 = -3 + i (p0=+3i)", -3.0 + 1.0j),
]

for name, Ns in saddles_all:
    c1, ratio = check_indicial(Ns)
    print(f"{name}: c1 = {c1}, (Ns/c1)^2 = {ratio:.6f}")

# WAIT! (Ns/c1)^2 = -1/4!
# Let's check r(r+1) - (1/4) l(l+2) = 0 => r^2 + r - l^2/4 - l/2 = (r - l/2)(r + l/2 + 1) = 0!
# YES! Because q = a^2 ~ t, h ~ a^l ~ t^(l/2)!
# That explains why! In terms of t = (a/a_0)^2, h(t) ~ t^(l/2) !

# Let's integrate the exact ODE using variable s = sqrt(t) in [0, 1] (so t = s^2, dt = 2s ds)
# Then q(s) = s^2 * (c1 + c2 * s^2), and a(s) = s * sqrt(c1 + c2 * s^2) !
# In terms of s: h(s) ~ s^l near s=0, completely smooth!
# Let's verify the exact ODE in s:
#   h'(t) = (1/(2s)) dh/ds
#   d/dt( (q^2/N) h'(t) ) = (1/(2s)) d/ds( (q^2/(2 N s)) dh/ds ) = -N l(l+2) h
# So:
#   d/ds( (q^2/(2 N s)) dh/ds ) + 2 N s l(l+2) h = 0
# Even cleaner: let h(s) = s^l * w(s), w(0) = 1, w'(0) = 0.
# Or use the exact analytical solution for closed FRW de Sitter tensor modes!
# On de Sitter, conformal/scale-factor equation:
#   q(t) = c1*t + c2*t^2. Note t=0 is the south pole of S^4.
# Let's define proper (complex) time tau via dtau = (N_s / sqrt(q)) dt, tau(0) = 0.
# Then a(tau) = sin(tau) (with H=1)!
# Let's check: a^2(tau) = sin^2(tau) = q(t).
# At t=1, sin^2(tau_1) = 10 => cos(tau_1) = +/- i*3!
# Let's check N_s = int_0^{tau_1} a(tau) dtau = 1 - cos(tau_1)!
# If cos(tau_1) = -3i => tau_1 = pi/2 + i*arccosh(3)? Wait:
#   sin(pi/2 + i*x) = cosh(x). If cosh^2(x) = 10, sinh(x) = 3, cos(pi/2 + i*x) = -i*sinh(x) = -3i.
#   Wait: then N_s = 1 - cos(tau_1) = 1 + 3i! Here N_s is imaginary * Euclidean + real?
# In Lorentzian signature: N_s = +3 - i = -i * (1 + 3i)!
# So N_s * t = -i * (1 - cos(tau))!
# That means the EXACT closed-form solution for the regular tensor mode on S^4 / dS_4 is:
#   h_l(tau) = C * (1 - cos(tau))^(l/2) * (1 + cos(tau))^(-l/2 - 2)? Wait, let's check with a tiny ODE solver in s!

def solve_tensor_action(Ns, l, q1=10.0, L=3.0, n_pts=4000):
    # Integrate in complex z = cos(tau) where q(t) = 1 - z^2!
    # Check: at t=0, q=0 => z = 1 (south pole).
    # At t=1, q=q1=10 => z^2 = -9 => z_1 = +3i or -3i.
    # Which sign of z_1 corresponds to N_s?
    # We know N_s * t = int_0^tau (-i a dtau') = -i * (1 - z)  OR  +i * (1 - z)
    # Wait: S_D has N_s = +3 - i => i*N_s = 1 + 3i => z_1 = -3i!
    # Let's check: q(t) = 1 - (1 - i*N_s*t)^2 = 2*i*N_s*t + N_s^2*t^2.
    # At t=1: q(1) = 2*i*N_s + N_s^2.
    # For N_s = +3 - i: 2i(3-i) + (3-i)^2 = (2+6i) + (8-6i) = 10! EXACT MATCH!
    # For N_s = -3 - i: 2i(-3-i) + (-3-i)^2 = (2-6i) + (8+6i) = 10! EXACT MATCH!
    # For N_s = +3 + i: -2i(3+i) + (3+i)^2 = (2-6i) + (8+6i) = 10! EXACT MATCH!
    # For N_s = -3 + i: -2i(-3+i) + (-3+i)^2 = (2+6i) + (8-6i) = 10! EXACT MATCH!
    #
    # So q(t) = 1 - z(t)^2 where:
    #   z(t) = 1 - i*N_s*t  for Im(N_s) < 0  (N1=-3-i, N2=+3-i)
    #   z(t) = 1 + i*N_s*t  for Im(N_s) > 0  (N3=+3+i, N4=-3+i)
    #
    # Check c1 = q'(0):
    #   z(t) = 1 + sigma * i * N_s * t  where sigma = -1 if Im(N_s)<0 else +1
    #   q'(0) = -2 * sigma * i * N_s
    #   So dz/dt = sigma * i * N_s.
    #
    # Transform the ODE from t to z!
    #   dh/dt = (sigma * i * N_s) * dh/dz
    #   S_pert^(2) = (1/2) * int_0^1 dt [ (q^2 / N_s) (dh/dt)^2 - N_s l(l+2) h^2 ]
    #              = (1/2) * int_1^{z_1} (dz / (sigma*i*N_s)) [ (q^2 / N_s) (sigma*i*N_s)^2 (dh/dz)^2 - N_s l(l+2) h^2 ]
    #              = (sigma * i / 2) * int_1^{z_1} dz [ (1-z^2)^2 (dh/dz)^2 + l(l+2) h^2 ]
    #
    # WHOA! CHECK THAT SIGN!
    # In the bracket: (sigma*i)^2 = -1, so:
    #   [ -q^2 (dh/dz)^2 - l(l+2) h^2 ] / (sigma*i) = +sigma*i * [ (1-z^2)^2 (dh/dz)^2 + l(l+2) h^2 ]
    # Therefore:
    #   i * S_pert^(2) = -(sigma / 2) * int_1^{z_1} dz [ (1-z^2)^2 (dh/dz)^2 + l(l+2) h^2 ]
    #
    # Check sigma = -1 (N1=-3-i, N2=+3-i, p0=-3i):
    #   For pure Euclidean path from z=1 down to z=0 (tau_E from 0 to pi/2, z = cos(tau_E)):
    #   dz = -sin(tau_E) dtau_E < 0, and sigma = -1 => -(sigma/2)*dz = +1/2 * (-sin dtau_E) = -1/2 sin dtau_E < 0!
    #   So i * S_pert^(2) = -(1/2) * int_0^{pi/2} dtau_E [ a^3 h'^2 + a l(l+2) h^2 ] < 0! GAUSSIAN SUPPRESSED!
    #
    # And integrate by parts:
    #   i * S_pert^(2) = -(sigma / 2) * [ (1 - z^2)^2 * h(z) * (dh/dz) ]_{z=1}^{z=z_1}
    #   = -(sigma / 2) * (1 - z_1^2)^2 * (dh/dz / h)|_{z=z_1}
    #   (for normalized h(z_1) = 1).
    #
    # And the ODE in z is simply:
    #   d/dz [ (1 - z^2)^2 dh/dz ] - l(l+2) h = 0
    # Let's solve this exact ODE along the straight-line path z(t) = 1 + sigma*i*N_s*t using w(t) = t^(-l/2) h(t)!
    sigma = -1.0 if Ns.imag < 0 else +1.0
    z1 = 1.0 + sigma * 1j * Ns
    # Parameterize u = (1 - z) / 2 so u(0) = 0 (south pole), u(1) = (1 - z1)/2.
    # Then 1 - z^2 = 4 u (1 - u), dz = -2 du.
    # ODE: d/du [ 16 u^2 (1-u)^2 dh/du ] - 4 l(l+2) h = 0
    #   => d/du [ u^2 (1-u)^2 dh/du ] - (l(l+2)/4) h = 0
    # Let a = l/2. Then l(l+2)/4 = a(a+1).
    # Wait: that's the exact Legendre/associated Legendre equation with exact polynomial*power solution?!
    # Let's verify using h(u) = (u/(1-u))^a * F(u) -> solve numerically from small t0 with exact Frobenius series!
    # In fact, near u=0: h(u) = u^a * sum_{n>=0} c_n u^n.
    # Substitute into (1-u)^2 u^2 h'' + 2u(1-u)(1-2u) h' - a(a+1) h = 0:
    # Coefficient of u^(a+n):
    #   c_n [ (a+n)(a+n-1) + 2(a+n) - a(a+1) ] + c_{n-1} [ -2(a+n-1)(a+n-2) - 6(a+n-1) ] + c_{n-2} [ (a+n-2)(a+n-3) + 4(a+n-2) ] = 0
    # Simplify coefficient of c_n: n*(n + 2a + 1).
    a = l / 2.0
    def exact_frobenius_coeffs(a, n_terms=12):
        # Solve (u^2(1-u)^2 h')' - a(a+1) h = 0
        # i.e. u^2(1-u)^2 h'' + (2u - 6u^2 + 4u^3) h' - a(a+1) h = 0
        # (u^2 - 2u^3 + u^4) h'' + (2u - 6u^2 + 4u^3) h' - a(a+1) h = 0
        c = [1.0 + 0j]
        for n in range(1, n_terms):
            rhs = 0j
            if n >= 1:
                k = a + n - 1
                rhs -= (-2*k*(k-1) - 6*k) * c[n-1]
            if n >= 2:
                k = a + n - 2
                rhs -= (k*(k-1) + 4*k) * c[n-2]
            denom = n * (n + 2*a + 1)
            c.append(rhs / denom)
        return c

    # Better yet: exact rational function / closed form!
    # Check if the FLT exact formula holds: h_l(z) = (1-z)^(l/2) * (1+z)^(-l/2 - 2) * ...? No,
    # Wait: for closed dS_4 tensor modes (FLT 2017 PRL 119, 171301 Eq. 8):
    #   h_l(tau) ~ (cos(tau) + 1/l ...)? No, in terms of u = (1-z)/2:
    #   h(u) = (u/(1-u))^(l/2) * (l + 1 - 2u*(l+1) ... )? Let's test via ODE + Frobenius!
    u_end = (1.0 - z1) / 2.0
    c_frob = exact_frobenius_coeffs(a, n_terms=15)
    t0 = 1e-3
    def eval_series(t_val):
        u_val = t_val * u_end
        val = sum(c_frob[n] * u_val**n for n in range(len(c_frob)))
        dval_du = sum(n * c_frob[n] * u_val**(n-1) for n in range(1, len(c_frob)))
        # log derivative of h(u) = u^a * val(u):
        # h'/h = a/u + dval_du/val
        return 1.0 + 0j, (a / u_val + dval_du / val)

    # Use Riccati variable y(t) = (u(1-u))^2 * (dh/du) / h!
    # Check: y'(u) = (u^2(1-u)^2 h'' + ...)/h - y^2 / (u(1-u))^2 = a(a+1) - y^2 / (u(1-u))^2 !
    # And even better: at the end t=1 (u = u_end),
    #   i * S_pert^(2) = -(sigma / 2) * (1 - z1^2)^2 * (dh/dz / h)|_{z1}
    # Since (1-z^2)^2 = 16 u^2 (1-u)^2 and dh/dz = -(1/2) dh/du:
    #   i * S_pert^(2) = -(sigma / 2) * 16 * (-1/2) * y(u_end) = +4 * sigma * y(u_end) !
    # WAIT: Let's double check that sign carefully!
    # y(u) = u^2 (1-u)^2 (dh/du) / h.
    # For small u > 0 (Euclidean south pole, z close to 1, u close to 0):
    #   h(u) ~ u^a => dh/du / h ~ a/u => y(u) ~ a * u > 0.
    #   With sigma = -1: i * S_pert^(2) = +4 * (-1) * (a*u) = -4*a*u < 0! GAUSSIAN SUPPRESSED!
    #   With sigma = +1: i * S_pert^(2) = +4 * (+1) * (a*u) = +4*a*u > 0! INVERSE GAUSSIAN!
    #
    # Now integrate Riccati ODE for y(t) along straight line u(t) = t * u_end from t0 to 1!
    _, hlog0 = eval_series(t0)
    u0 = t0 * u_end
    y0 = (u0 * (1.0 - u0))**2 * hlog0

    def riccati_rhs(t, y_vec):
        y = y_vec[0] + 1j * y_vec[1]
        u = t * u_end
        p_u = (u * (1.0 - u))**2
        dy_du = a * (a + 1.0) - (y * y) / p_u
        dy_dt = u_end * dy_du
        return [dy_dt.real, dy_dt.imag]

    sol = solve_ivp(riccati_rhs, [t0, 1.0], [y0.real, y0.imag], method='DOP853', rtol=1e-10, atol=1e-12)
    y_end = sol.y[0, -1] + 1j * sol.y[1, -1]
    iS_pert = 4.0 * sigma * y_end
    return iS_pert, sigma

print("\n--- Tensor perturbation action i*S_pert^(2) for h_l(1) = 1 (FLT exact ODE) ---")
print(f"{'l':>4} | {'N1=-3-i (p0=-3i)':>24} | {'N2=+3-i (p0=-3i)':>24} | {'N3=+3+i (p0=+3i)':>24} | {'N4=-3+i (p0=+3i)':>24}")
print("-" * 112)
for l in [2, 5, 10, 20, 50]:
    vals = []
    for _, Ns in saddles_all:
        iS, _ = solve_tensor_action(Ns, l)
        vals.append(f"{iS.real:+10.4f}{iS.imag:+10.4f}j")
    print(f"{l:>4} | {vals[0]:>24} | {vals[1]:>24} | {vals[2]:>24} | {vals[3]:>24}")

# Also compare with the famous FLT asymptotic formula for large l:
#   Re(i * S_pert^(2)) = -/+ (1/2) * l * (l+2) * ...? Wait: at q1=10 (a1 = sqrt(10)), H=1:
#   For the Bunch-Davies/HH mode at late times a1 >> 1:
#   h(tau) ~ (1 - i k eta) e^{i k eta}, Re(i S^(2)) = - (1/2) * (k^3 / H^2) / (1 + k^2/(a^2 H^2))
#   With k = sqrt(l(l+2)) ~ l+1, a1^2 = 10, H=1:
#   Wait: let's check our formula numerically against - (1/2) * a1^2 * k^2 / ...!
print("\nSanity check: Re(i*S_pert^(2)) / (l+1)^2 at N2 = +3 - i vs asymptotic formula:")
for l in [2, 5, 10, 20, 50, 100]:
    iS, _ = solve_tensor_action(3.0 - 1.0j, l)
    k = np.sqrt(l*(l+2))
    # Exact Bunch-Davies / HH mode on dS_4 at large k: h_k' / h_k = -i k / a - ... ->
    # In Euclidean/dS: Re(i*S_pert^(2)) ~ -(1/2) * a1^2 * k = -5 * k!
    print(f"  l={l:3d}: Re(iS) = {iS.real:+10.4f}, Re(iS)/k = {iS.real/k:+.6f} (a1^2/2 = 5.0 -> ratio = {iS.real/(-0.5*10*k):.6f}), Im(iS) = {iS.imag:+10.4f}")
