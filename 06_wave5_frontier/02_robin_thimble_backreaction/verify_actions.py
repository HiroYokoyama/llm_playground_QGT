import sympy as sp

t, N, Lam, q1, beta, p0, q0, v = sp.symbols('t N Lam q1 beta p0 q0 v')

# EOM: d^2q/dt^2 = (2/3) * Lam * N^2
q = sp.Rational(1, 3) * Lam * N**2 * t**2 + v * t + q0
qdot = sp.diff(q, t)
p = -sp.Rational(3, 2) * qdot / N  # canonical momentum conjugate to q (divided by 2*pi^2)

# Bulk action / (2*pi^2)
L = -sp.Rational(3, 4) * qdot**2 / N + N * (3 - Lam * q)
S_bulk = sp.simplify(sp.integrate(L, (t, 0, 1)))

# 1. Verify Robin: q(0) + beta * p(0) = 0, q(1) = q1
# Boundary term for variation: delta S_bulk = [p delta q]_0^1 = -p(0) delta q(0) at t=0
# So add S_bdy = - q(0)^2 / (2*beta), then delta(S_bulk + S_bdy) = -(p(0) + q(0)/beta) delta q(0) = 0
sol_R = sp.solve([q.subs(t, 1) - q1, q.subs(t, 0) + beta * p.subs(t, 0)], [v, q0])
S_R_calc = sp.factor(S_bulk.subs(sol_R) - q.subs(sol_R).subs(t, 0)**2 / (2 * beta))

# Given formula
S_R_given = (Lam**2 * N**4 + 6*Lam**2*beta*N**3 - 18*Lam*q1*N**2 - 54*Lam*beta*q1*N
             + 108*N**2 + 162*beta*N - 27*q1**2) / (18 * (2*N + 3*beta))

print("S_R_calc - S_R_given =", sp.simplify(S_R_calc - S_R_given))
print("q(0) for Robin =", sp.simplify(q.subs(sol_R).subs(t, 0)))
print("p(0) for Robin =", sp.simplify(p.subs(sol_R).subs(t, 0)))
print("q(t) for Robin =", sp.simplify(q.subs(sol_R)))

# 2. Verify Neumann: p(0) = p0, q(1) = q1
# delta S_bulk = -p(0) delta q(0). Add S_bdy = + p0 * q(0) -> delta(S_bulk + S_bdy) = (p0 - p(0)) delta q(0) = 0
sol_N = sp.solve([q.subs(t, 1) - q1, p.subs(t, 0) - p0], [v, q0])
S_N_calc = sp.expand(sp.simplify(S_bulk.subs(sol_N) + p0 * q.subs(sol_N).subs(t, 0)))
print("\nS_N(N; p0) / (2*pi^2) =", S_N_calc)
print("At p0 = -3i, Lam = 3, q1 = 10:")
S_N_num = sp.expand(S_N_calc.subs({p0: -3*sp.I, Lam: 3, q1: 10}))
print("S_N(N) / (2*pi^2) =", S_N_num)
print("q(0) for Neumann =", sp.simplify(q.subs(sol_N).subs(t, 0)))
print("q(t) for Neumann =", sp.simplify(q.subs(sol_N)))
print("q(t) at p0 = -3i, Lam = 3, q1 = 10:", sp.simplify(q.subs(sol_N).subs({p0: -3*sp.I, Lam: 3, q1: 10})))

# Saddles of S_N at p0 = -3i, Lam = 3, q1 = 10
dS_N = sp.diff(S_N_num, N)
print("dS_N/dN =", sp.factor(dS_N))
saddles_N = sp.solve(dS_N, N)
print("Neumann saddles:", [sp.simplify(s) for s in saddles_N])
for s in saddles_N:
    val = S_N_num.subs(N, s)
    h = sp.re(sp.I * val)
    print(f"  N = {s}  (approx {complex(s):.6f}), S_N/(2pi^2) = {sp.simplify(val)}, h/(2pi^2) = {float(h):.6f}")
