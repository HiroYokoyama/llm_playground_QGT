import sympy as sp
import numpy as np

r, M, l, a4, b4 = sp.symbols('r M l a4 b4', positive=True)

def find_pf_quad_root(n, b4_val, a4_val=0.0):
    """
    Construct D_n(r) = A_n(r) + 2 M B_n(r) with quadruple root at r = l:
      A_n(r) = r^n + a_3 r^3 + a_2 r^2 + a_1 r + a_0 + a_4*(r-l)^4
      B_n(r) = T_3(r; r^{n-1}) + b_4*(r-l)^4
    Note: for n=6, deg(B)=4 <= n-2=4, so ADM mass M is unshifted!
    Wait: for n=6, the r^4 term in B is b_4 r^4, giving leading delta f ~ 2*M*(2*M*b_4)*r^4/r^7 = 4*M^2*b_4/r^3 -> O(l/M)!
    For n=7, deg(B)=4 <= n-3=4 -> leading delta f ~ 4*M^2*b_4/r^4 -> O((l/M)^2)!
    """
    # Minimal A and B with deg 3
    a_syms = sp.symbols('a0:4')
    b_syms = sp.symbols('b0:4')
    A0 = r**n + sum(a_syms[k]*r**k for k in range(4))
    B0 = sum(b_syms[k]*r**k for k in range(4))
    solA = sp.solve([sp.diff(A0, r, j).subs(r, l) for j in range(4)], a_syms)
    solB = sp.solve([sp.diff(B0 - r**(n-1), r, j).subs(r, l) for j in range(4)], b_syms)
    A = sp.expand(A0.subs(solA) + a4_val * (r - l)**4)
    B = sp.expand(B0.subs(solB) + b4_val * l**(n-5) * (r - l)**4)
    D = sp.expand(A + 2*M*B)
    N = sp.expand(D - 2*M*r**(n-1))
    Q, rem = sp.div(N, (r - l)**4, r)
    assert sp.simplify(rem) == 0
    Mcrit = float(sp.solve(Q.subs(l, 1).subs(r, 1), M)[0])

    # Check B(r) min on r >= 0
    B_l1 = sp.Poly(B.subs(l, 1), r)
    bc = [float(c) for c in B_l1.all_coeffs()]
    dbc = np.polyder(bc)
    cb = [0.0] + [float(rt.real) for rt in np.roots(dbc) if abs(rt.imag) < 1e-10 and rt.real >= 0]
    min_B = min(float(np.polyval(bc, x)) for x in cb)

    # Check D(r) min on r >= 0 at M_crit
    D_l1 = sp.Poly(D.subs({M: Mcrit, l: 1}), r)
    dc = [float(c) for c in D_l1.all_coeffs()]
    ddc = np.polyder(dc)
    cd = [0.0] + [float(rt.real) for rt in np.roots(ddc) if abs(rt.imag) < 1e-10 and rt.real >= 0]
    min_D = min(float(np.polyval(dc, x)) for x in cd)

    # Check N(r) > 0 on [0, l) at M_crit and 10*M_crit
    N_l1_crit = sp.Poly(N.subs({M: Mcrit, l: 1}), r)
    xs_in = np.linspace(0, 0.999, 1000)
    min_N_in_crit = float(np.min(np.polyval([float(c) for c in N_l1_crit.all_coeffs()], xs_in)))
    N_l1_10 = sp.Poly(N.subs({M: 10*Mcrit, l: 1}), r)
    min_N_in_10 = float(np.min(np.polyval([float(c) for c in N_l1_10.all_coeffs()], xs_in)))

    # Check sign changes of N(r) on (l, inf) at M_crit (want 0) and 10*M_crit (want 1)
    xs_out = np.linspace(1.001, max(5.0, 30*Mcrit), 5000)
    sc_crit = int(np.sum(np.diff(np.sign(np.polyval([float(c) for c in N_l1_crit.all_coeffs()], xs_out))) != 0))
    sc_10 = int(np.sum(np.diff(np.sign(np.polyval([float(c) for c in N_l1_10.all_coeffs()], xs_out))) != 0))

    # Check Q(r) at r=0 for M_crit
    Q_0 = float(Q.subs({r: 0, l: 1, M: Mcrit}))
    return {
        'n': n, 'b4': b4_val, 'Mcrit': Mcrit,
        'min_B': min_B, 'B0': bc[-1],
        'min_D': min_D, 'D0': dc[-1],
        'min_N_in_crit': min_N_in_crit, 'min_N_in_10': min_N_in_10,
        'sc_crit': sc_crit, 'sc_10': sc_10, 'Q0': Q_0,
        'B_expr': B, 'D_expr': D, 'A_expr': A
    }

print("=== Scanning F_6^QR (n=6, m=4) with b_4*(r-l)^4 ===")
for b4v in [4.0, 4.5, 5.0, 6.0, 8.0, 10.0]:
    res = find_pf_quad_root(6, b4v)
    print(f"b4={b4v:4.1f}: Mcrit={res['Mcrit']:.4f}, B0={res['B0']:6.2f}, minB={res['min_B']:7.4f}, "
          f"minD={res['min_D']:7.4f}, minN_in(Mc)={res['min_N_in_crit']:7.4f}, "
          f"minN_in(10Mc)={res['min_N_in_10']:7.4f}, sc(Mc)={res['sc_crit']}, sc(10Mc)={res['sc_10']}")

print("\n=== Scanning F_7^QR (n=7, m=4) with b_4*(r-l)^4 ===")
for b4v in [10.0, 11.0, 12.0, 14.0, 16.0, 20.0]:
    res = find_pf_quad_root(7, b4v)
    print(f"b4={b4v:4.1f}: Mcrit={res['Mcrit']:.4f}, B0={res['B0']:6.2f}, minB={res['min_B']:7.4f}, "
          f"minD={res['min_D']:7.4f}, minN_in(Mc)={res['min_N_in_crit']:7.4f}, "
          f"minN_in(10Mc)={res['min_N_in_10']:7.4f}, sc(Mc)={res['sc_crit']}, sc(10Mc)={res['sc_10']}")
