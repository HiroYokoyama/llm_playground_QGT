import numpy as np
import sympy as sp
from scipy import optimize

print("=== 1. SYMBOLIC VERIFICATION OF ACTION, SADDLES, AND BOUNDARY TERMS ===")
t, N, q0, q1, p0, alpha, sigma, qbar0, pbar0, lam = sp.symbols(
    't N q0 q1 p0 alpha sigma qbar0 pbar0 lambda', real=False
)
# Action in units 8*pi*G = hbar = 1, V_3 = 2*pi^2
# S_D = 2*pi^2 * int_0^1 [ -3*qdot^2/(4*N) + N*(3 - lam*q) ] dt
q_D = q0 + (q1 - q0 - lam/3 * N**2) * t + (lam/3) * N**2 * t**2
qdot_D = sp.diff(q_D, t)
L_D = 2 * sp.pi**2 * (-3 * qdot_D**2 / (4 * N) + N * (3 - lam * q_D))
S_D = sp.simplify(sp.integrate(L_D, (t, 0, 1)))
print("S_D(q1, q0, N) / (2*pi^2) =", sp.simplify(S_D / (2*sp.pi**2)))

# Check Euler-Lagrange equation
q_func = sp.Function('q')(t)
L_func = 2 * sp.pi**2 * (-3 * sp.diff(q_func, t)**2 / (4 * N) + N * (3 - lam * q_func))
EL = sp.simplify(sp.diff(sp.diff(L_func, sp.diff(q_func, t)), t) - sp.diff(L_func, q_func))
print("EL eqn (should be 0 for q_D):", sp.simplify(EL.subs(q_func, q_D).doit()))

# Check canonical momentum at t=0
p_of_0 = sp.simplify(-3 * qdot_D.subs(t, 0) / (2 * N))
print("p(0) = -3*qdot(0)/(2*N) =", p_of_0)
print("dS_D/dq0 / (2*pi^2) =", sp.simplify(sp.diff(S_D, q0) / (2*sp.pi**2)))
print("dS_D/dq0 + 2*pi^2*p(0) =", sp.simplify(sp.diff(S_D, q0) + 2*sp.pi**2*p_of_0))

# Now test Neumann action S_N = S_D + 2*pi^2*p0*q0 evaluated at stationary point in q0
S_N_expr = S_D + 2 * sp.pi**2 * p0 * q0
q0_stat = sp.solve(sp.diff(S_N_expr, q0), q0)[0]
print("Stationary q0 for S_N:", sp.simplify(q0_stat))
print("For lam=3, q1=10, p0=-3i:", sp.simplify(q0_stat.subs({lam: 3, q1: 10, p0: -3*sp.I})))
print("For lam=3, q1=10, p0=+3i:", sp.simplify(q0_stat.subs({lam: 3, q1: 10, p0: 3*sp.I})))

S_N_onshell = sp.simplify(S_N_expr.subs(q0, q0_stat))
print("S_N(q1, p0, N) / (2*pi^2) =", sp.simplify(S_N_onshell / (2*sp.pi**2)))

# Check saddle points dS_N/dN = 0 for lam=3, q1=10, p0=-3i and +3i
for label, p0_val in [("HH (p0=-3i)", -3*sp.I), ("Anti-HH (p0=+3i)", 3*sp.I)]:
    dS_dN = sp.simplify(sp.diff(S_N_onshell.subs({lam: 3, q1: 10, p0: p0_val}), N) / (2*sp.pi**2))
    sols = sp.solve(dS_dN, N)
    print(f"Saddles for {label}: dS_N/dN=0 =>", [sp.simplify(s) for s in sols])
    for s in sols:
        q0_s = sp.simplify(q0_stat.subs({lam: 3, q1: 10, p0: p0_val, N: s}))
        iS_s = sp.N(sp.I * S_N_onshell.subs({lam: 3, q1: 10, p0: p0_val, N: s}))
        print(f"   N={s}, q(0)={q0_s}, i*S_N = {iS_s}")

print("\n=== 2. TEST 2 SYMBOLIC: EXPONENTIAL & GAUSSIAN INITIAL STATE ===")
# Psi_0(q0) = exp(alpha * q0)
# Total exponent in int dq0 exp(alpha*q0 + i*S_D)
tot_exp = alpha * q0 + sp.I * S_D
tot_exp_N = sp.I * S_N_expr
diff_exp = sp.simplify((tot_exp - tot_exp_N).subs(alpha, 2 * sp.pi**2 * sp.I * p0))
print("Exponent difference (alpha*q0 + i*S_D) - i*S_N with alpha = 2*pi^2*i*p0:", diff_exp)
# Solve for p0 in terms of alpha:
p0_from_alpha = sp.solve(alpha - 2*sp.pi**2*sp.I*p0, p0)[0]
print("p0 in terms of alpha:", p0_from_alpha)
print("When p0 = -3i, alpha =", sp.simplify(2*sp.pi**2*sp.I*(-3*sp.I)))

# General Gaussian initial state: Psi_0(q0) = exp(-q0^2/(2*sigma^2) + alpha*q0)
# (and also shifted: -(q0 - qbar0)^2/(2*sigma^2) + i*pbar0*q0)
# Complete the square in q0 for: I(N) = int dq0 exp(-q0^2/(2*sigma^2) + alpha*q0 + i*S_D(q1, q0, N))
# Note: S_D is quadratic in q0!
A_q0 = sp.simplify(sp.diff(tot_exp - q0**2/(2*sigma**2), q0, 2) / 2)
print("Quadratic coeff in q0 of exponent:", A_q0)
# Because Re(i * (-3*q0^2/(4*N))) = Re(-3i*q0^2/(4*N)) depends on Im(N):
# Wait: -1/N = -(N_R - i N_I)/|N|^2, so -3i/(4N) = -3i(N_R - i N_I)/(4|N|^2) = (-3 N_I - 3i N_R)/(4|N|^2).
# When N_I < 0 (lower half-plane, e.g. N=3-i), -3 N_I > 0 so Dirichlet action alone diverges in q0?!
# Let's check the exact coefficient!
S_D_q0_coeff = sp.simplify(sp.diff(S_D, q0, 2) / 2)
print("q0^2 coeff of S_D:", S_D_q0_coeff)
print("q0^2 coeff of i*S_D:", sp.I * S_D_q0_coeff)
print("For N = 3 - i, q0^2 coeff of i*S_D =", complex((sp.I * S_D_q0_coeff).subs(N, 3 - sp.I)))
print("For N = 3 + i, q0^2 coeff of i*S_D =", complex((sp.I * S_D_q0_coeff).subs(N, 3 + sp.I)))
print("Convergence threshold on sigma for Re(coeff of q0^2) < 0 at N = 3-i:")
print("  -1/(2*sigma^2) + Re(-3*pi^2*i/(2*N)) < 0 => 1/(2*sigma^2) > 3*pi^2*(-Im(N))/(2*|N|^2)")
sigma_crit_N2 = float(1 / np.sqrt(2 * (3 * np.pi**2 * 1.0 / (2 * 10.0))))
print(f"  sigma_crit at N=3-i: {sigma_crit_N2:.6f} (note: for sigma > sigma_crit, Gaussian integral in q0 diverges along real axis unless rotated!)")

# Formal saddle-point integral (exact Gaussian integral / analytic continuation):
# Effective exponent Gamma_eff(N) = (exponent evaluated at stationary q0) - (1/2)*log(-A_eff)
eff_exp = sp.I * S_D - q0**2/(2*sigma**2) + alpha*q0
q0_star = sp.simplify(sp.solve(sp.diff(eff_exp, q0), q0)[0])
print("Stationary q0*(N, sigma) =", sp.simplify(q0_star.subs({lam: 3, q1: 10, alpha: 6*sp.pi**2})))
Gamma_eff = sp.simplify(eff_exp.subs(q0, q0_star))
# Verify limit sigma -> oo
print("Gamma_eff(sigma->oo) == i*S_N? Diff =", sp.simplify(sp.limit(Gamma_eff.subs({lam: 3, q1: 10, alpha: 6*sp.pi**2}), sigma, sp.oo) - sp.I * S_N_onshell.subs({lam: 3, q1: 10, p0: -3*sp.I})))

print("\n=== 3. TEST 2 NUMERICAL: WAVEPACKET SADDLES N_s(sigma) ===")
# Using alpha = 6*pi^2 (corresponding to p0 = -3i as sigma -> oo)
# Evaluate dGamma_eff/dN = 0 numerically for sigma in [0.5, 1.0, 2.0, 5.0, oo]
lam_val = 3.0
q1_val = 10.0
alpha_val = 6.0 * np.pi**2

def gamma_eff_num(N_c, sigma_val):
    # S_D = 2*pi^2 * ( -3*(q1-q0)^2/(4*N) + 3*N - lam*N*(q0+q1)/2 + lam^2*N^3/36 )
    # Wait: let's compute from sympy exact expressions
    if np.isinf(sigma_val):
        # p0 = -3i
        q0_c = q1_val - 2j * N_c - N_c**2
        S_D_c = 2 * np.pi**2 * (-3*(q1_val - q0_c)**2 / (4*N_c) + 3*N_c - lam_val*N_c*(q0_c + q1_val)/2 + lam_val**2 * N_c**3 / 36)
        return 1j * S_D_c + alpha_val * q0_c, q0_c
    # eff_exp = a*q0^2 + b*q0 + c
    a = -1.0 / (2.0 * sigma_val**2) - 3j * np.pi**2 / (2.0 * N_c)
    b = alpha_val + 3j * np.pi**2 * q1_val / N_c - 1j * np.pi**2 * lam_val * N_c
    c = 2j * np.pi**2 * (-3 * q1_val**2 / (4 * N_c) + 3 * N_c - lam_val * N_c * q1_val / 2 + lam_val**2 * N_c**3 / 36)
    q0_c = -b / (2.0 * a)
    return c - b**2 / (4.0 * a), q0_c

def dgamma_dN_num(N_c, sigma_val, eps=1e-7):
    g1, _ = gamma_eff_num(N_c + eps, sigma_val)
    g2, _ = gamma_eff_num(N_c - eps, sigma_val)
    return (g1 - g2) / (2 * eps)

def pert_kinetic_coeff(N_c, q0_c, l=10):
    # Check tensor perturbation action sign!
    # For a single tensor mode h_l with frequency/momentum k^2 = l(l+2) (or l^2-1):
    # S_pert^(2) = (1/2) int_0^1 dt [ (q^2 / (4N)) hdot^2 - (N/4) l(l+2) h^2 ] (or proportional)
    # In the adiabatic/WKB limit along q(t), the saddle-point tensor action for final amplitude h_1 with regularity at t=0:
    # For HH (q(0)=0, N=3-i): the regular mode behaves as h(t) ~ (q(t))^(l/2) near q=0 (since dOmega_3^2 ~ r^2).
    # More precisely, the on-shell perturbation exponent is Re(i S_pert^(2)).
    # For our exact FLT calculation: for a mode h_l satisfying hdot/h = -N * p_h, in the WKB regime:
    # Actually let's compute the EXACT numerical ODE solution for h_l(t) on the saddle q(t; N_c)!
    from scipy.integrate import solve_ivp
    # Equation of motion for tensor mode h_l(t):
    # d/dt ( q(t)^2 / N * hdot ) + N * (l(l+2) + ...) * h = 0
    # Note: for closed FRW tensor harmonics on S^3, the eigenvalue of Laplacian is -(l^2 - 1) for l >= 3, or -l(l+2) for l >= 2.
    # For massless scalar / tensor mode in FLT 2017 (arXiv:1703.02076):
    # S_pert = (1/2) int_0^1 dt [ (q^2 / N) phi_dot^2 - N * l(l+2) * phi^2 ]  (using V_3 normalized)
    # Check sign: in Lorentzian signature, S = int dt [ + q^2/(2N) phi_dot^2 - N l(l+2)/2 phi^2 ].
    # Check with ds^2 = -N^2/q dt^2 + q dOmega_3^2:
    # sqrt(-g) = N q, g^{tt} = -q/N^2, g^{ij} = q^{-1} gamma^{ij}.
    # -1/2 sqrt(-g) g^{mu nu} d_mu phi d_nu phi = -1/2 N q [ (-q/N^2) phi_dot^2 + q^{-1} (grad phi)^2 ]
    # = + (q^2 / (2N)) phi_dot^2 - (N/2) (grad phi)^2.
    # For a spherical harmonic with -Delta phi = k^2 phi, k^2 = l(l+2):
    # S_pert = 1/2 int_0^1 dt [ (q^2/N) phi_dot^2 - N l(l+2) phi^2 ].
    k2 = l * (l + 2)
    def q_of_t(tt):
        return q0_c + (q1_val - q0_c - N_c**2) * tt + N_c**2 * tt**2
    def qdot_of_t(tt):
        return (q1_val - q0_c - N_c**2) + 2 * N_c**2 * tt

    # Regularity at t=0: if q0_c == 0, phi(t) ~ t^(l/2). If q0_c != 0, solve with Neumann p_phi(0)=0 or Dirichlet phi(0)=0?
    # Note: for wavepacket, q(0) is nonzero, and the standard no-boundary / minimal-action choice is:
    # integrate from t=eps to 1 using the mode that is regular/decaying, or compare exact FLT formula for HH (N=3-i) vs anti-HH (N=3+i).
    # For exact dS solution q(t) = 0 + 2iN t + N^2 t^2 (where N = +-3 - i or +-3 + i):
    # The exact mode regular at q=0 satisfies: i S_pert^(2) = (i/2) (q_1^2 / N_c) phi_1 * phi_dot(1)
    # Using Riccati equation for Y(t) = (q(t)^2 / N_c) * (phi_dot / phi):
    # dY/dt = -N_c * k2 - (N_c / q^2) * Y^2
    # Near q(t) = c1 * t (when q0=0):
    # Y(t) ~ A * t, then A = -N_c*k2 - N_c*A^2/c1^2 => (N_c/c1^2) A^2 + A + N_c*k2 = 0.
    # For q(t) = 2iN t + N^2 t^2: c1 = 2iN => c1^2 = -4N^2.
    # So -1/(4N) A^2 + A + N k2 = 0 => A^2 - 4N A - 4N^2 k2 = 0 => A = 2N (1 +- sqrt(1 + k2)) = 2N(1 +- (l+1))!
    # The regular mode phi ~ t^{l/2} has phi_dot/phi = l/(2t), so Y(t) = (c1^2 t^2 / N) * (l/(2t)) = (c1^2 l)/(2N) * t = -2 N l t!
    # Wait: check A = 2N(1 - (l+1)) = -2Nl! YES!
    # Let's integrate the Riccati equation (or solve linear ODE from t0=1e-5 with phi(t0)=t0^(l/2) or Neumann)
    if abs(q0_c) < 1e-6:
        t0 = 1e-5
        phi0 = 1.0
        # phi ~ q^(l/2) => phi_dot/phi = (l/2) * qdot/q
        dphi0 = (l / 2.0) * (qdot_of_t(t0) / q_of_t(t0)) * phi0
    else:
        # For nonzero q(0), use the exact regular initial condition corresponding to the Euclidean/no-boundary cap:
        # Specifically, for a general complex q(0) near 0, compare: (a) Dirichlet phi(0)=0, (b) Neumann phi_dot(0)=0
        t0 = 0.0
        phi0 = 1.0
        dphi0 = 0.0

    def rhs(tt, y):
        # y = [phi, P] where P = (q^2/N) * phi_dot
        qq = q_of_t(tt)
        return [N_c * y[1] / (qq**2), -N_c * k2 * y[0]]

    P0 = (q_of_t(t0)**2 / N_c) * dphi0
    sol = solve_ivp(rhs, (t0, 1.0), [phi0, P0], rtol=1e-9, atol=1e-11, max_step=0.01)
    phi1 = sol.y[0, -1]
    P1 = sol.y[1, -1]
    # On-shell: S_pert^(2) = (1/2) * P(1) * phi(1) - (1/2) * P(0) * phi(0)
    # Per unit phi(1)^2: i * S_pert^(2) / phi(1)^2 = (i/2) * (P1 / phi1)
    return 0.5j * (P1 / phi1)

for label, N_c in [("HH N2=3-i", 3.0 - 1.0j), ("Anti-HH N3=3+i", 3.0 + 1.0j)]:
    q0_c = 10.0 - 2j * N_c - N_c**2 if "HH N2" in label else 10.0 + 2j * N_c - N_c**2
    coeff = pert_kinetic_coeff(N_c, q0_c, l=10)
    print(f"Tensor pert check ({label}, q0={q0_c:.4f}, l=10): i*S_pert^(2)/phi1^2 = {coeff:.6f}  (Re < 0 means Gaussian suppressed!)")

print("\nWavepacket saddles N_s(sigma) for alpha = 6*pi^2:")
print(f"{'sigma':>8} | {'N_s':>22} | {'q(0)':>22} | {'p(0)':>22} | {'Re(i S_pert^(2))':>18} | {'Re(Gamma_eff)':>14}")
print("-" * 120)
for sig in [0.5, 1.0, 2.0, 5.0, 20.0, np.inf]:
    def res(x):
        Nc = x[0] + 1j * x[1]
        d = dgamma_dN_num(Nc, sig)
        return [d.real, d.imag]
    sol = optimize.root(res, [3.0, -1.0], tol=1e-12)
    Ns = sol.x[0] + 1j * sol.x[1]
    G, q0s = gamma_eff_num(Ns, sig)
    qdot0 = (q1_val - q0s - Ns**2)
    p0s = -3.0 * qdot0 / (2.0 * Ns)
    # Check tensor perturbation exponent (with phi_dot(0)=0 if q0!=0)
    pc = pert_kinetic_coeff(Ns, q0s, l=10)
    print(f"{sig:8.2f} | {Ns.real:+10.6f}{Ns.imag:+10.6f}i | {q0s.real:+10.6f}{q0s.imag:+10.6f}i | {p0s.real:+10.6f}{p0s.imag:+10.6f}i | {pc.real:+18.6f} | {G.real:+14.6f}")
