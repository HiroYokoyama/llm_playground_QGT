import sympy as sp
import numpy as np
from scipy.optimize import minimize_scalar

r, M, l = sp.symbols('r M l', positive=True)

def analyze_metric(n, m_root, name, extra_b_deg=None):
    """
    Construct D_n(r) = A_n(r) + 2 M B_n(r) where:
      A_n(r) = r^n + sum_{k=0}^{m_root-1} a_k r^k   (monic, minimal low-deg terms)
      B_n(r) = sum_{k=0}^{dB} b_k r^k               (dB = m_root - 1 for unique solution)
    such that (r - l)^{m_root} divides both A_n(r) and B_n(r) - r^{n-1}.
    """
    print(f"\n{'='*70}")
    print(f"{name}: n={n}, inner-horizon multiplicity m={m_root}")
    print(f"{'='*70}")
    dA = m_root - 1
    dB = (m_root - 1) if extra_b_deg is None else extra_b_deg
    a_syms = sp.symbols(f'a0:{dA+1}')
    b_syms = sp.symbols(f'b0:{dB+1}')
    A = r**n + sum(a_syms[k]*r**k for k in range(dA+1))
    B = sum(b_syms[k]*r**k for k in range(dB+1))

    eqA = [sp.diff(A, r, j).subs(r, l) for j in range(m_root)]
    eqB = [sp.diff(B - r**(n-1), r, j).subs(r, l) for j in range(m_root)]
    solA = sp.solve(eqA, a_syms)
    solB = sp.solve(eqB, b_syms)
    A_sol = sp.expand(A.subs(solA))
    B_sol = sp.expand(B.subs(solB))
    D = sp.expand(A_sol + 2*M*B_sol)
    N = sp.expand(D - 2*M*r**(n-1))
    Q, rem = sp.div(N, (r - l)**m_root, r)
    assert sp.simplify(rem) == 0, f"Non-zero remainder: {rem}"
    Q = sp.expand(Q)

    print("A(r) =", sp.factor(A_sol))
    print("B(r) =", sp.factor(B_sol))
    print("D(r) =", sp.collect(D, [r, M]))
    print("Q(r) = N(r)/(r-l)^m =", sp.collect(Q, r))

    # M_crit: where Q(l) = 0
    Mcrit = sp.solve(Q.subs(r, l), M)[0]
    Mcrit_val = float(Mcrit.subs(l, 1))
    print(f"M_crit = {Mcrit} = {Mcrit_val:.6f} l")

    # Check Q at M = Mcrit
    Q_l1 = sp.expand(Q.subs(l, 1))
    QM = sp.simplify(sp.diff(Q_l1, M))
    QA = sp.simplify(Q_l1.subs(M, 0))
    Q_crit = sp.expand(Q_l1.subs(M, Mcrit_val))
    q_rts = np.roots([float(c) for c in sp.Poly(Q_crit, r).all_coeffs()])
    pos_rts = sorted([float(rt.real) for rt in q_rts if abs(rt.imag) < 1e-8 and rt.real > 0])
    print(f"Positive real roots of Q(r) at M_crit: {[round(x, 6) for x in pos_rts]}")

    # Check B(r) >= 0 globally on r >= 0
    B_l1 = sp.Poly(B_sol.subs(l, 1), r)
    b_coeffs = [float(c) for c in B_l1.all_coeffs()]
    dB_coeffs = np.polyder(b_coeffs)
    crit_B = [0.0] + [float(rt.real) for rt in np.roots(dB_coeffs) if abs(rt.imag) < 1e-10 and rt.real >= 0]
    min_B = min((float(np.polyval(b_coeffs, x)), x) for x in crit_B)
    print(f"Global min of B(r)/l^{n-1} for r>=0: {min_B[0]:.6f} at r/l = {min_B[1]:.6f}")

    # Check D(r) > 0 globally at M = M_crit (and large M -> governed by B(r))
    D_crit = sp.Poly(D.subs({M: Mcrit, l: 1}), r)
    d_coeffs = [float(c) for c in D_crit.all_coeffs()]
    dD_coeffs = np.polyder(d_coeffs)
    crit_D = [0.0] + [float(rt.real) for rt in np.roots(dD_coeffs) if abs(rt.imag) < 1e-10 and rt.real >= 0]
    min_D = min((float(np.polyval(d_coeffs, x)), x) for x in crit_D)
    print(f"Global min of D(r)/l^{n} at M_crit: {min_D[0]:.6f} at r/l = {min_D[1]:.6f}")
    print(f"D(0)/l^{n} at M_crit: {d_coeffs[-1]:.6f}")
    print(f"Pole-free globally for ALL M >= M_crit? {min_B[0] > 0 and min_D[0] > 0}")

    # Check exterior deviation leading order
    D_minus_rn = sp.expand(D - r**n)
    deg_rem = sp.Poly(D_minus_rn, r).degree()
    lead_term = sp.Poly(D_minus_rn, r).LC() * r**deg_rem
    delta_f_lead = sp.simplify(2*M * lead_term / r**(n+1))
    # For lead_term ~ c * M * l^{n-deg_rem} * r^{deg_rem}, at r ~ M:
    # delta f ~ M^2 * l^{n-deg_rem} / M^{n+1} = (l/M)^{n-deg_rem - 1} ... wait:
    # 2*M * (M * l^{n - deg_rem} * r^{deg_rem}) / r^{n+1} = 2 * M^2 * l^{n-deg_rem} / r^{n+1-deg_rem}
    # At r ~ M: (l/M)^{n - deg_rem} * (M/M) -> power of l/M is (n + 1 - deg_rem - 2) = n - deg_rem - 1!
    p_lM = n - deg_rem - 1
    print(f"Leading exterior deviation delta f = f - (1 - 2M/r) ~ {delta_f_lead}")
    print(f"At r ~ M, leading M^2 term scales as O((l/M)^{p_lM})")

    # Core behavior
    print(f"Core behavior: f(r) = 1 - (2M/D(0)) r^{n-1} + ... -> K(0) = {'0' if n-1 >= 3 else 'finite'}")

    # Exact Ma-Zhao factor W(r_+) = (r_+^{n-1} - B(r_+)) / (2 M r_+^{n-2})? Wait check derivative!
    # f(r, M) = 1 - 2 M r^{n-1} / (A + 2 M B)
    # df/dM = -2 r^{n-1} A / (A + 2 M B)^2 = -2 r^{n-1} A / D^2
    # At horizon D = 2 M r^{n-1} and A = D - 2 M B = 2 M (r^{n-1} - B):
    # -(r/2) (df/dM)|_{r_+} = (r/2) * 2 r^{n-1} * 2 M (r^{n-1} - B) / (2 M r^{n-1})^2 = (r^{n-1} - B) / (2 M r^{n-2})
    # Note: W(r_+) dM = T_H dS_BH!
    f_expr = 1 - 2*M*r**(n-1) / D
    W_rh = sp.simplify((-r/2 * sp.diff(f_expr, M)).subs(D, 2*M*r**(n-1)))
    # Replace A = 2*M*(r^{n-1} - B)
    W_rh = sp.simplify((r**(n-1) - B_sol) / (2*M*r**(n-2)))
    W_via_r = sp.simplify(1 - B_sol / r**(n-1))
    print(f"Exact Ma-Zhao: T_H dS_BH = W(r_+) dM with W(r_+) = {sp.factor(W_via_r)} * (r_+ / (2 M))")
    print(f"  Check: for r_+ > l, W(r_+) > 0 iff r_+^{n-1} - B(r_+) > 0; factor = {sp.factor(r**(n-1) - B_sol)}")

    # Check exact N(r) > 0 on [0, l) (zero 3rd horizon for all M >= M_crit)
    # Since N(r) = A(r) + 2 M (B(r) - r^{n-1}) and B(r) - r^{n-1} has factor (r-l)^m,
    # check sign of N(r, M) on [0, l) at M = M_crit and M = 10*M_crit
    for Mtest_label, Mtest in [("M_crit", Mcrit_val), ("2*M_crit", 2*Mcrit_val), ("10*M_crit", 10*Mcrit_val)]:
        N_t = sp.Poly(N.subs({M: Mtest, l: 1}), r)
        xs_in = np.linspace(0, 0.999, 1000)
        vals_in = np.polyval([float(c) for c in N_t.all_coeffs()], xs_in)
        xs_out = np.linspace(1.001, max(5.0, 3*Mtest), 2000)
        vals_out = np.polyval([float(c) for c in N_t.all_coeffs()], xs_out)
        # Count sign changes on (l, inf)
        sc_out = int(np.sum(np.diff(np.sign(vals_out)) != 0))
        print(f"  [{Mtest_label}={Mtest:.2f}l] min N(r) on [0,l): {np.min(vals_in):.6f}, sign changes on (l, inf): {sc_out}")
    return A_sol, B_sol, D, Mcrit

# Task 1(a): F_5^PF, F_6^PF, F_7^PF (triple root m=3)
analyze_metric(5, 3, "F_5^PF (Wave 11 baseline)")
analyze_metric(6, 3, "F_6^PF (O((l/M)^3) exterior)")
analyze_metric(7, 3, "F_7^PF (O((l/M)^4) exterior)")

# Task 1(b): Quadruple-root pole-free metrics (m=4)
analyze_metric(5, 4, "F_5^QR (minimal n=5 quad-root)")
analyze_metric(6, 4, "F_6^QR (n=6 quad-root)")
analyze_metric(7, 4, "F_7^QR (n=7 quad-root)")
