import sympy as sp
import numpy as np

r, M, l = sp.symbols('r M l', positive=True)

print("=== 1. Verify Wave 11 F_5^PF baseline ===")
D5 = r**5 + (12*M*l**2 - 10*l**3)*r**2 + (15*l**4 - 16*M*l**3)*r + (6*M*l**4 - 6*l**5)
N5 = sp.simplify(D5 - 2*M*r**4)
print("D5 =", D5)
print("N5 factored =", sp.factor(N5))
A5 = sp.simplify(D5.subs(M, 0))
B5 = sp.simplify(sp.diff(D5, M) / 2)
print("A5(r) factored =", sp.factor(A5))
print("B5(r) =", sp.expand(B5), "factored =", sp.factor(B5))
print("Check B5(r) - r^4 factored =", sp.factor(B5 - r**4))
print("Min of B5(r)/l^4 for r>=0:")
dB5 = sp.diff(B5, r)
roots_dB5 = sp.solve(dB5, r)
for rt in roots_dB5:
    print("  r =", rt, "B5 =", sp.simplify(B5.subs(r, rt)))
print("Min of A5(r) for r>=0:")
dA5 = sp.diff(A5, r)
for rt in sp.solve(dA5, r):
    if rt.is_real:
        print("  r =", rt, "A5 =", sp.simplify(A5.subs(r, rt)))
# Check M_crit where N5 has a 4th root at r=l
Q5 = sp.simplify(N5 / (r - l)**3)
print("Q5(r) =", sp.expand(Q5))
Mcrit5 = sp.solve(Q5.subs(r, l), M)[0]
print("M_crit (n=5) =", Mcrit5)
# Check minimum of D5 at M = Mcrit5
D5_crit = sp.expand(D5.subs({M: Mcrit5, l: 1}))
dD5_crit = sp.diff(D5_crit, r)
rts = [complex(rt) for rt in np.roots(sp.Poly(dD5_crit, r).all_coeffs())]
real_pos = [rt.real for rt in rts if abs(rt.imag) < 1e-10 and rt.real >= 0]
vals = [(rv, float(D5_crit.subs(r, rv))) for rv in real_pos]
print("Critical points of D5(M_crit, l=1):", vals)
# Exterior expansion
f5 = 1 - 2*M*r**4 / D5
print("Exterior expansion of f5(r) - (1 - 2M/r) at r=inf:")
print(sp.series(f5 - (1 - 2*M/r), r, sp.oo, 8))

print("\n=== 2. Check F_n^PF with c_{n-1}=c_{n-2}=c_{n-3}=0 (eliminating O(M/r^4)) ===")
for n in [6, 7, 8]:
    print(f"\n--- n = {n}, requiring deg(B_n) <= {n-4} (leading delta f at O(1/r^{5}) or higher) ---")
    # B_n(r) = sum_{k=0}^{n-4} b_k r^k
    bs = sp.symbols(f'b0:{n-3}')
    Bn = sum(bs[k] * r**k for k in range(n-3))
    # Triple root at r=l: B_n(l)=l^{n-1}, B_n'(l)=(n-1)l^{n-2}, B_n''(l)=(n-1)(n-2)l^{n-3}
    eqs = [
        Bn.subs(r, l) - l**(n-1),
        sp.diff(Bn, r).subs(r, l) - (n-1)*l**(n-2),
        sp.diff(Bn, r, 2).subs(r, l) - (n-1)*(n-2)*l**(n-3),
    ]
    sol = sp.solve(eqs, bs)
    Bn_sol = sp.expand(Bn.subs(sol))
    print("B_n(r) =", Bn_sol)
    # Check if B_n(r) >= 0 for r >= 0
    if n == 6:
        b2 = sp.Poly(Bn_sol, r).coeff_monomial(r**2)
        b1 = sp.Poly(Bn_sol, r).coeff_monomial(r)
        b0 = sp.Poly(Bn_sol, r).coeff_monomial(1)
        disc = sp.simplify(b1**2 - 4*b2*b0)
        print("b2 =", b2, "b1 =", b1, "b0 =", b0, "disc =", disc)
        print("B6(0) =", sp.simplify(Bn_sol.subs(r, 0)))
        # Evaluate at r = 0, 0.5, 1, 2
        for x in [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
            print(f"  B6({x}*l)/l^5 = {float(Bn_sol.subs({r: x, l: 1})):.6f}")
        print("Conclusion n=6: B6(0) > 0? ", float(Bn_sol.subs({r: 0, l: 1})) > 0)
        # Check discriminant / min of B6(r)
        rts_b = [float(rt.real) for rt in np.roots(sp.Poly(Bn_sol.subs(l,1), r).all_coeffs()) if abs(rt.imag)<1e-10]
        print("Real roots of B6(r):", rts_b)
        dB6 = sp.diff(Bn_sol.subs(l,1), r)
        rv = float(sp.solve(dB6, r)[0])
        print(f"Global min of B6(r) at r={rv:.6f} l: {float(Bn_sol.subs({r: rv, l: 1})):.6f} l^5")
    else:
        # Express in terms of free parameter b_{n-4}
        free_p = bs[-1]
        B_sub = sp.expand(Bn_sol.subs(l, 1))
        print("B_n(r, l=1) =", B_sub)
        print(f"B_n(0, l=1) =", sp.simplify(B_sub.subs(r, 0)))
        # For B_n(r) >= 0 on [0, inf), need leading coeff >= 0 and B_n(0) >= 0
        c0 = sp.simplify(B_sub.subs(r, 0))
        lead = sp.Poly(B_sub, r).LC()
        print("Leading coeff:", lead, "Constant term:", c0)
        # Solve where c0 >= 0 and lead >= 0
        if n == 7:
            # Scan b3
            for b3_val in np.linspace(-10, 40, 26):
                poly_coeffs = [float(c) for c in sp.Poly(B_sub.subs(free_p, b3_val), r).all_coeffs()]
                # check min on [0, 5]
                xs = np.linspace(0, 5, 5001)
                vals = np.polyval(poly_coeffs, xs)
                if np.min(vals) >= -1e-9:
                    print(f"  VALID b3 = {b3_val:.2f}: min = {np.min(vals):.6f}, B7(0) = {poly_coeffs[-1]:.4f}")
        elif n == 8:
            # Just check one condition on B8(r)
            print("b4 free, b3 free (2 free params)")

print("\n=== 3. Check general NO-GO for B_n(r) >= 0 with deg(B_n) <= n-4 (n=6) and A_n(r) ===")
# Actually check for n=6: what are the possibilities for A_6(r) with c_5 = c_4 = c_3 = 0?
# A_6(r) = r^6 + a2 r^2 + a1 r + a0 -> triple root at l!
a0, a1, a2 = sp.symbols('a0 a1 a2')
A6 = r**6 + a2*r**2 + a1*r + a0
eqA6 = [A6.subs(r, l), sp.diff(A6, r).subs(r, l), sp.diff(A6, r, 2).subs(r, l)]
solA6 = sp.solve(eqA6, [a0, a1, a2])
A6_sol = sp.expand(A6.subs(solA6))
print("A6(r) =", A6_sol)
print("A6(0)/l^6 =", float(A6_sol.subs({r: 0, l: 1})))
print("WAIT: A6(0) =", sp.simplify(A6_sol.subs(r, 0)), "NEGATIVE?!")
