import numpy as np
import sympy as sp

# ==============================================================================
# PART 3: Real Neumann (p0 in R) and Real Robin (q(0) + beta*p(0) = 0, beta in R)
# ==============================================================================
N, L, q1, p0, beta = sp.symbols('N Lambda q_1 p_0 beta')

# 1. Real Neumann (p0 in R)
# Saddles: N_s = (p0 +/- sqrt(3*L*q1 - 9)) / L
# At L=3, q1=10: N_s = p0/3 +/- 3  (PURELY REAL!)
# And q(0) = (p0^2 + 9) / (3*L) = (p0^2 + 9) / 9 >= 1 > 0 !
print("=" * 75)
print("PART 3A: REAL NEUMANN (p0 in R, L=3, q1=10)")
print("=" * 75)
print("General saddle: N_s = p0/3 +/- 3")
print("Initial size at saddle: q(0) = (p0^2 + 9) / 9")
print("Minimum possible q(0) over all real p0 is q(0) = 1 (at p0 = 0), NEVER 0!")
for p0_r in [-3, -1, 0, 1, 3]:
    q0_r = (p0_r**2 + 9) / 9.0
    n_minus = p0_r/3.0 - 3.0
    n_plus = p0_r/3.0 + 3.0
    # On-shell action is purely REAL on both real saddles!
    # Therefore h = Re(i*S_N) = 0 identically!
    print(f"  p0 = {p0_r:+d}: N_s = ({n_minus:+.4f}, {n_plus:+.4f}), q(0) = {q0_r:.4f} (Lorentzian bounce, NO no-boundary closure!), h(N_s) = 0")

# 2. Real Robin: q(0) + beta * p(0) = 0, beta in R
# Recall exact on-shell action from SymPy:
# S_R(N) / (2*pi^2) = (L^2 N^4 + 6 L^2 N^3 beta - 18 L N^2 q1 - 54 L N beta q1 + 108 N^2 + 162 N beta - 27 q1^2) / (18 (2N + 3 beta))
S_R_expr = (L**2*N**4 + 6*L**2*N**3*beta - 18*L*N**2*q1 - 54*L*N*beta*q1 + 108*N**2 + 162*N*beta - 27*q1**2) / (18*(2*N + 3*beta))
S_R_num = S_R_expr.subs({L: 3, q1: 10})
dSR = sp.together(sp.diff(S_R_num, N))
numer_dSR = sp.expand(sp.numer(dSR))
print("\n" + "=" * 75)
print("PART 3B: REAL ROBIN (q(0) + beta*p(0) = 0, beta in R, L=3, q1=10)")
print("=" * 75)
print("d(S_R/(2pi^2))/dN numerator =", numer_dSR)
print("Pole of S_R(N) at: N_pole = -3*beta/2")

# Test beta = 0, +/- 0.1, +/- 1, +/- 10
q0_R = (beta * (-L*N**2 + 3*q1) / (2*N + 3*beta)).subs({L: 3, q1: 10})
p0_R = ((L*N**2 - 3*q1) / (2*N + 3*beta)).subs({L: 3, q1: 10})

for b_val in [0.0, 0.1, -0.1, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 10.0, -10.0]:
    if b_val == 0.0:
        print(f"\n  beta = {b_val:+.1f} (Dirichlet limit): saddles are N_s = +/- 3 +/- i (p(0) = +/- 3i, q(0) = 0)")
        continue
    poly = sp.Poly(numer_dSR.subs(beta, b_val), N)
    coeffs = [float(c) for c in poly.all_coeffs()]
    roots = np.roots(coeffs)
    # Sort by Re(N), Im(N)
    roots = sorted(roots, key=lambda z: (round(z.real, 3), round(z.imag, 3)))
    print(f"\n  beta = {b_val:+.1f} (pole at N = {-1.5*b_val:+.2f}):")
    for r in roots:
        S_val = complex(S_R_num.subs({beta: b_val, N: r}).evalf())
        h_val = 2*np.pi**2 * (1j * S_val).real
        q0_val = complex(q0_R.subs({beta: b_val, N: r}).evalf())
        p0_val = complex(p0_R.subs({beta: b_val, N: r}).evalf())
        print(f"    N_s = {r.real:+8.4f}{r.imag:+8.4f}j | h = {h_val:+10.4f} | q(0) = {q0_val.real:+6.3f}{q0_val.imag:+6.3f}j | p(0) = {p0_val.real:+6.3f}{p0_val.imag:+6.3f}j")

# Check mathematically when q(0) = 0 is possible under Robin boundary condition q(0) + beta*p(0) = 0!
# If q(0) = 0 and beta != 0, then p(0) = 0!
# Since p(0)^2 + 9 = 3*L*q(0) = 0 requires p(0) = +/- 3i, NO finite real beta can give q(0) = 0 at a saddle!
# Proof:
#   From EOM + Hamiltonian constraint: p(0)^2 + 9 = 3*L*q(0)  (Wait: let's check!)
#   In general, at ANY saddle of the Robin action, does the Hamiltonian constraint hold at t=0?
#   Yes! Because dS_R/dN = 0 enforces H(t) = 0 everywhere, including t=0!
#   H(0) = -(p(0)^2 / 3) + (L*q(0) - 3) = 0  =>  p(0)^2 + 9 = 3*L*q(0)!
print("\n" + "=" * 75)
print("EXACT ALGEBRAIC THEOREM FOR REAL ROBIN (L=3):")
print("  Hamiltonian constraint at t=0: p(0)^2 + 9 = 9 * q(0)")
print("  Combined with real Robin q(0) = -beta * p(0):")
print("    p(0)^2 + 9*beta*p(0) + 9 = 0")
print("    => p(0) = (-9*beta +/- sqrt(81*beta^2 - 36)) / 2")
print("  For |beta| < 2/3: p(0) is COMPLEX with |p(0)|^2 = 9 (so complex saddles exist!)")
print("  For |beta| >= 2/3: p(0) is PURELY REAL (so ALL saddles are real Lorentzian bounces!)")
print("  Check critical beta_c = 2/3 = 0.6667! Look at beta=+/-0.5 vs beta=+/-1.0 above!")
