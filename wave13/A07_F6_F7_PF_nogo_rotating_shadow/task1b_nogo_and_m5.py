import sympy as sp
import numpy as np

r, M, l = sp.symbols('r M l', positive=True)

# 1. Verify exact quadruple-root F_6^QR with b_4 = 4.5 (pole-free, has 3rd horizon at large M due to IVT no-go)
a_syms = sp.symbols('a0:4')
b_syms = sp.symbols('b0:4')
n = 6
A0 = r**n + sum(a_syms[k]*r**k for k in range(4))
B0 = sum(b_syms[k]*r**k for k in range(4))
solA = sp.solve([sp.diff(A0, r, j).subs(r, l) for j in range(4)], a_syms)
solB = sp.solve([sp.diff(B0 - r**(n-1), r, j).subs(r, l) for j in range(4)], b_syms)
A6q = sp.expand(A0.subs(solA))
B6q = sp.expand(B0.subs(solB) + sp.Rational(9, 2) * l * (r - l)**4)
D6q = sp.expand(A6q + 2*M*B6q)
N6q = sp.expand(D6q - 2*M*r**5)
Q6q, rem = sp.div(N6q, (r - l)**4, r)
assert rem == 0
print("=== F_6^QR (b4 = 9/2, pole-free for all M >= M_crit=15l, IVT forces 3rd horizon) ===")
print("B6q(r) =", sp.collect(B6q, r))
print("Q6q(r) =", sp.collect(sp.expand(Q6q), r))
print("Q6q(0) =", sp.simplify(Q6q.subs(r, 0)))
print("Q6q(l) =", sp.simplify(Q6q.subs(r, l)))
# Find where 3rd horizon emerges
# At M = 100 l, roots of N6q in (0, l)
N_100 = sp.Poly(N6q.subs({M: 100, l: 1}), r)
rts_100 = [rt.real for rt in np.roots([float(c) for c in N_100.all_coeffs()]) if abs(rt.imag) < 1e-8 and 0 < rt.real < 0.999]
print("3rd horizon(s) at M=100 l:", [round(x, 6) for x in sorted(rts_100)])

# 2. Check minimal quintuple-root (m=5) pole-free metric! (n=7, deg(B)=4)
print("\n=== F_7^5R (minimal n=7, QUINTUPLE root m=5, odd m -> NO IVT no-go!) ===")
n = 7
m = 5
a_syms = sp.symbols('a0:5')
b_syms = sp.symbols('b0:5')
A7 = r**n + sum(a_syms[k]*r**k for k in range(5))
B7 = sum(b_syms[k]*r**k for k in range(5))
solA7 = sp.solve([sp.diff(A7, r, j).subs(r, l) for j in range(5)], a_syms)
solB7 = sp.solve([sp.diff(B7 - r**(n-1), r, j).subs(r, l) for j in range(5)], b_syms)
A7s = sp.expand(A7.subs(solA7))
B7s = sp.expand(B7.subs(solB7))
D7s = sp.expand(A7s + 2*M*B7s)
N7s = sp.expand(D7s - 2*M*r**6)
Q7s, rem = sp.div(N7s, (r - l)**5, r)
assert rem == 0
Mcrit7 = float(sp.solve(Q7s.subs(l, 1).subs(r, 1), M)[0])
print("A7s(r) =", sp.factor(A7s))
print("B7s(r) =", sp.factor(B7s))
print("M_crit =", sp.solve(Q7s.subs(r, l), M)[0], f"= {Mcrit7:.6f} l")
# Check min B7s and min D7s
bc = [float(c) for c in sp.Poly(B7s.subs(l, 1), r).all_coeffs()]
cb = [0.0] + [float(rt.real) for rt in np.roots(np.polyder(bc)) if abs(rt.imag) < 1e-10 and rt.real >= 0]
min_B = min((float(np.polyval(bc, x)), x) for x in cb)
dc = [float(c) for c in sp.Poly(D7s.subs({M: Mcrit7, l: 1}), r).all_coeffs()]
cd = [0.0] + [float(rt.real) for rt in np.roots(np.polyder(dc)) if abs(rt.imag) < 1e-10 and rt.real >= 0]
min_D = min((float(np.polyval(dc, x)), x) for x in cd)
print(f"Global min B7s/l^6 = {min_B[0]:.6f} at r/l = {min_B[1]:.6f}")
print(f"Global min D7s/l^7 (at M_crit) = {min_D[0]:.6f} at r/l = {min_D[1]:.6f}")
print(f"D7s(0)/l^7 (at M_crit) = {dc[-1]:.6f}")
# Check N7s on [0, l) and (l, inf) at M_crit, 2*M_crit, 10*M_crit
for lbl, Mt in [("M_crit", Mcrit7), ("2*M_crit", 2*Mcrit7), ("10*M_crit", 10*Mcrit7)]:
    nc = [float(c) for c in sp.Poly(N7s.subs({M: Mt, l: 1}), r).all_coeffs()]
    xs_in = np.linspace(0, 0.999, 1000)
    xs_out = np.linspace(1.001, max(5.0, 3*Mt), 2000)
    sc_out = int(np.sum(np.diff(np.sign(np.polyval(nc, xs_out))) != 0))
    print(f"  [{lbl}={Mt:.2f}l] min N on [0,l): {np.min(np.polyval(nc, xs_in)):.6f}, sign changes on (l,inf): {sc_out}")
# Exterior deviation
D_minus = sp.expand(D7s - r**7)
deg_rem = sp.Poly(D_minus, r).degree()
lead = sp.Poly(D_minus, r).LC()
print(f"Leading exterior term in D-r^7: ({lead}) * r^{deg_rem}")
print(f"Leading delta f: {sp.simplify(2*M * lead * r**deg_rem / r**8)}")
