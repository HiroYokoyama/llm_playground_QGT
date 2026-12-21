import sympy as sp
import numpy as np

# Symbols
t, N, L, q1, p0, beta = sp.symbols('t N Lambda q_1 p_0 beta')
# General quadratic solution q(t) = a*t^2 + b*t + c
a, b, c = sp.symbols('a b c')
q = a*t**2 + b*t + c
qd = sp.diff(q, t)

# Lagrangian inside 2*pi^2 * int_0^1 dt [...]
lag = -3*qd**2 / (4*N) + N*(3 - L*q)

# EOM: d/dt (dL/dqdot) - dL/dq = 0
q_sym, qd_sym = sp.symbols('q_sym qd_sym')
L_expr = -3*qd_sym**2 / (4*N) + N*(3 - L*q_sym)
dL_dqd = sp.diff(L_expr, qd_sym).subs(qd_sym, qd)
dL_dq = sp.diff(L_expr, q_sym).subs(q_sym, q)
eom = sp.simplify(sp.diff(dL_dqd, t) - dL_dq)
a_sol = sp.solve(eom, a)[0]
print("EOM:", eom, "=> a =", a_sol)

# Substitute a_sol
q = q.subs(a, a_sol)
qd = sp.diff(q, t)

# Canonical momentum p(t) = dL/dqdot
p = sp.simplify(-3*qd / (2*N))
print("q(t) =", q)
print("p(t) =", p)

# --- 1. Dirichlet Action (reference) ---
sol_D = sp.solve([q.subs(t, 0) - 0, q.subs(t, 1) - q1], (b, c))
q_D = sp.simplify(q.subs(sol_D))
lag_D = lag.subs(a, a_sol).subs(sol_D)
S_D = sp.simplify(2 * sp.pi**2 * sp.integrate(lag_D, (t, 0, 1)))
print("\n--- Dirichlet (q0=0, q1) ---")
print("q_D(t) =", q_D)
print("S_D(N) / (2*pi^2) =", sp.simplify(S_D / (2*sp.pi**2)))
print("S_D(N) expanded / (2*pi^2) =", sp.expand(S_D / (2*sp.pi**2)))

# Check Dirichlet saddles for L=3, q1=10
S_D_num = sp.simplify(S_D / (2*sp.pi**2)).subs({L: 3, q1: 10})
dSD = sp.diff(S_D_num, N)
N_saddles_D = sp.solve(sp.numer(sp.together(dSD)), N)
print("Dirichlet saddles (L=3, q1=10):")
for ns in N_saddles_D:
    val = complex(ns.evalf())
    h_val = complex((sp.I * S_D.subs({L: 3, q1: 10, N: ns})).evalf()).real
    p0_at_ns = complex(p.subs(sol_D).subs({t: 0, L: 3, q1: 10, N: ns}).evalf())
    print(f"  N_s = {ns} ({val}), h = {h_val:.6f}, p(0) = {p0_at_ns}")

# --- 2. Neumann Action (p(0)=p0, q(1)=q1) ---
sol_N = sp.solve([p.subs(t, 0) - p0, q.subs(t, 1) - q1], (b, c))
q_N = sp.simplify(q.subs(sol_N))
p_N = sp.simplify(p.subs(sol_N))
lag_N = lag.subs(a, a_sol).subs(sol_N)
S_N_bulk = sp.integrate(lag_N, (t, 0, 1))
S_N = sp.simplify(2 * sp.pi**2 * (S_N_bulk + p0 * q_N.subs(t, 0)))

print("\n--- Neumann (p(0)=p0, q(1)=q1) ---")
print("q_N(t) =", q_N)
print("q_N(0) =", sp.simplify(q_N.subs(t, 0)))
print("p_N(0) =", sp.simplify(p_N.subs(t, 0)))
print("S_N(N) / (2*pi^2) =", sp.expand(S_N / (2*sp.pi**2)))
print("S_N(N) collected / (2*pi^2) =", sp.collect(sp.expand(S_N / (2*sp.pi**2)), N))

# Check saddles of Neumann action
dSN = sp.diff(S_N / (2*sp.pi**2), N)
print("d(S_N/(2pi^2))/dN =", sp.simplify(dSN))
N_saddles_N = sp.solve(dSN, N)
print("General Neumann saddles N_s =", N_saddles_N)
for i, ns in enumerate(N_saddles_N):
    q0_s = sp.simplify(q_N.subs(t, 0).subs(N, ns))
    print(f"  At N_s[{i}] = {ns}: q(0) = {q0_s}")

# Check specifically for p0 = -3i and p0 = +3i with L=3, q1=10
for p0_val in [-3*sp.I, 3*sp.I]:
    print(f"\n=== Neumann numerical saddles: L=3, q1=10, p0={p0_val} ===")
    dSN_num = dSN.subs({L: 3, q1: 10, p0: p0_val})
    saddles = sp.solve(dSN_num, N)
    for ns in saddles:
        q0_val = complex(q_N.subs(t, 0).subs({L: 3, q1: 10, p0: p0_val, N: ns}).evalf())
        S_val = complex(S_N.subs({L: 3, q1: 10, p0: p0_val, N: ns}).evalf())
        h_val = (1j * S_val).real
        print(f"  N_s = {ns} ({complex(ns.evalf()):.6f}), q(0) = {q0_val:.6f}, S/(2pi^2) = {S_val/(2*np.pi**2):.6f}, h = {h_val:.6f}")

# --- 3. Robin Action: q(0) + beta * p(0) = 0, q(1) = q1 ---
# Boundary term for fixing q(0) + beta * p(0) = 0:
# Variation of S_D gives -2*pi^2 * p(0) * delta q(0).
# If q(0) = -beta * p(0), then -p(0) delta q(0) = +beta * p(0) delta p(0) = delta (beta/2 * p(0)^2).
# Wait: adding boundary term +2*pi^2 * (p(0)*q(0) + (beta/2)*p(0)^2) gives variation:
# delta(S_D + 2*pi^2*(p(0)q(0) + beta/2 p(0)^2)) = 2*pi^2 [ -p(0)dq(0) + p(0)dq(0) + q(0)dp(0) + beta p(0)dp(0) ]
# = 2*pi^2 (q(0) + beta p(0)) dp(0).
# Vanishes when q(0) + beta p(0) = 0!
sol_R = sp.solve([q.subs(t, 0) + beta * p.subs(t, 0), q.subs(t, 1) - q1], (b, c))
q_R = sp.simplify(q.subs(sol_R))
p_R = sp.simplify(p.subs(sol_R))
lag_R = lag.subs(a, a_sol).subs(sol_R)
S_R_bulk = sp.integrate(lag_R, (t, 0, 1))
S_R = sp.simplify(2 * sp.pi**2 * (S_R_bulk + p_R.subs(t, 0)*q_R.subs(t, 0) + sp.Rational(1,2)*beta*p_R.subs(t, 0)**2))
print("\n--- Robin (q(0) + beta*p(0) = 0, q(1)=q1) ---")
print("q_R(0) =", sp.simplify(q_R.subs(t, 0)))
print("p_R(0) =", sp.simplify(p_R.subs(t, 0)))
print("S_R(N) / (2*pi^2) =", sp.simplify(S_R / (2*sp.pi**2)))
