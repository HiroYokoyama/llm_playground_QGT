import numpy as np
import sympy as sp

def opv_coeffs_sym(r, alpha, beta, gamma, subtract_s4=True):
    """Exact OPV(2015) eq. (5) coefficients on S^4 (subtract_s4=True)
    and continuous-spectrum H^4 without S^4 discrete-mode subtractions (subtract_s4=False).
    """
    # Exact OPV(2015) eq. (5) with S^4 discrete-mode subtractions
    c1 = (5
          + 5*(3*alpha - sp.Rational(1, 2))*r
          + (15*alpha**2 - 5*alpha - sp.Rational(1, 72))*r**2
          + (5*alpha**3 - sp.Rational(5, 2)*alpha**2 - alpha/72 + sp.Rational(311, 9072))*r**3)
    c2 = (40
          + 15*(6*alpha - 1)*r
          + (60*alpha**2 - 20*alpha - sp.Rational(1, 18))*r**2
          + (10*alpha**3 - 5*alpha**2 - alpha/36 + sp.Rational(311, 4536))*r**3)
    c3 = sp.Rational(1, 2)*(
          1
          + (3*beta + sp.Rational(1, 2))*r
          + (3*beta**2 + beta - sp.Rational(511, 360))*r**2
          + (beta**3 + sp.Rational(1, 2)*beta**2 - sp.Rational(511, 360)*beta + sp.Rational(3817, 9072))*r**3)
    c4 = (3
          + (6*beta + 1)*r
          + (3*beta**2 + beta - sp.Rational(511, 360))*r**2)
    c5 = (12
          + 2*(12*gamma + 1)*r
          + (12*gamma**2 + 2*gamma - sp.Rational(607, 180))*r**2)

    if not subtract_s4:
        # Unsubtracted heat-kernel coefficients on S^4 / H^4 (no n=0,1 scalar or n=1 vector excluded):
        # For a single scalar on S^4: b4 = 29/2160 R^2, b6 = 37/54432 R^3.
        # In OPV(2015) eq. (5), the S^4 heat-kernel expansion for spin-0 (beta=0) gives:
        #   Q_2[W] * b0 -> 1
        #   Q_1[W] * b2 -> 1/2 r (since b2 = R/6, 3*b2 = R/2)
        #   Q_0[W] * b4 -> (29/360) r^2  [WAIT: 29/2160 * 6 = 29/360]
        # Let's compare 29/360 with -511/360:
        #   29/360 - (-511/360) = 540/360 = 3/2 = (1 + 5)/4!
        # Wait: V(S^4) = 384 pi^2 / R^2. In (1/32 pi^2) * (1/2 * D/V) = (1/32 pi^2) * (D r^2 / 768)
        # Wait: for scalar with D_0 = 1, D_1 = 5 (total 6 excluded modes),
        # in the denominator f''(P_k + (beta - 1/3)r) + f'/3, the extra 1/2 factor multiplies c3, c4:
        # c3 = 1/2 [ ... ], so delta c4 = (1 + 5)/4 = 3/2 = 540/360!
        # For spin-0 b6: 37/54432 vs 3817/9072:
        # Check difference in b6 and for spin-1 vector ghost (D_1 = 10 Killing vectors):
        #   -607/180 vs +b4_vec: for transverse vector on S^4, b4_T = -11/180 - b4_S = ...
        #   10/4 = 5/2 = 450/180 -> -607/180 + 450/180 = -157/180 (exact b4_T check!)
        # Actually, for the two excluded scalar modes (n=0: lam=0, D=1; n=1: lam=R/3, D=5):
        # In the Euler-Maclaurin sum, removing n=0 (weight 1) and n=1 (weight 5) shifts the r^2 coeff of c4 by -6*(1/4) = -3/2,
        # and the r^2 coeff of c3 by -3/2, and the r^3 coeff of c3!
        # Let's compute the exact discrete-mode shift in the spin-0 and spin-1 traces directly.
        delta_c4_s0 = sp.Rational(3, 2) * r**2   # restores 1+5 = 6 modes (n=0,1) at O(r^2)
        # At O(r^3), the n=0 mode has lam_0 = -beta*r, n=1 has lam_1 = (1/3 - beta)*r
        # R_k(z) = (1 - z) contributes 1 at O(r^2) and +lam at O(r^3):
        #   - [1*(beta) + 5*(beta - 1/3)] = -6*beta + 5/3 -> wait sign check:
        #   In c3, coeff of beta*r^3 equals coeff of r^2 (since c3 = sum_m b_{2m}*(1/m!)*... )
        # So restoring +3/2 r^2 in the bracket adds +3/2 * beta * r^3 and -5/12 * r^3 (for -1/3*5/4 = -5/12)!
        # Let's check: 3817/9072 + 5/12? No, the sign of the excluded modes in Tr''_{(0)} is:
        # Tr'' = Tr_full - (mode 0) - (mode 1)
        # For mode 0: (1 - (-beta*r)) * r^2 / (4*...) -> +1/4 * (1 + beta*r)*r^2
        # For mode 1: 5 * (1 - (1/3 - beta)*r) * r^2 / 4 -> +5/4 * (1 + (beta - 1/3)*r)*r^2
        # Total subtracted in c4 bracket: 6/4 * r^2 = 3/2 * r^2
        # Total subtracted in c3 bracket: (3/2)*r^2 + (3/2*beta - 5/12)*r^3
        # Check: in OPV(2015), c3 = 1/2 * [1 + (3beta+1/2)r + (3beta^2+beta-511/360)r^2 + ...]
        # Notice the 3/2 r^2 is inside the (3beta^2 + beta - 511/360) term!
        # Restoring it:
        c3_bracket = 2*c3 + sp.Rational(3, 2)*r**2 + (sp.Rational(3, 2)*beta - sp.Rational(5, 12))*r**3
        c3 = sp.Rational(1, 2)*sp.expand(c3_bracket)
        c4 = sp.expand(c4 + sp.Rational(3, 2)*r**2)
        # For spin-1 transverse vector ghost: 10 Killing vectors (n=1, lam_1 = R/4, D=10)
        # Subtracted from c5: 10 * 1/4 * r^2 * ... wait in OPV c5 has coeff 12 at r^0 (vs 3 for scalar):
        # 12/3 = 4! So scalar mode contribution to c4 is (D/4)*r^2, vector contribution to c5 is (D/4)*r^2 * ...
        # Specifically for transverse vector: Q_2[W] * (3 * b0_T) = 3*4? No, Q_2[W] = 1/2, 16 pi^2 * 2 = 32 pi^2.
        # In the ghost trace: -(1/2) Tr'_{(1)} [ Rdot / (Pk + (gamma - 1/4)r) ], Rdot = 2k^2!
        # So for 10 Killing vectors, subtracting n=1 removes: 10 * (2) / (384 pi^2) * r^2 = (1/32 pi^2) * (5/3 r^2)...
        # Wait: OPV multiplied c5 by 2 to match scalar c4 (factor 1/2 outside). Check r^0:
        #   spin-2: 5 d.o.f. * 8 = 40 (c2)
        #   spin-0: 1 d.o.f. * 3 = 3  (c4)  [factor 1/3 from f''(3+...) + f'/3]
        #   spin-1: 3 d.o.f. * 4 = 12 (c5)  [factor 1/4 from 1/(4+...)]
        # Because of the factor of 4 in denominator of c5, 10 modes contribute 10/4 * 4 = 10?
        # Wait: in (4): -1/2 * (1/(32pi^2)) has 1/2*(32pi^2) = 16pi^2.
        # In c5, V_S4 / (16pi^2) = 24 / r^2, so 1 mode gives 1 * (2) * r^2 / 24 = r^2 / 12.
        # Multiplied by 4 (denominator) and 32pi^2 / (16pi^2) = 2? No:
        # Tr_1[Rdot] = 1/(16pi^2) * int sqrt(g) * (3*1 + ...) -> 1/(32pi^2) * [12*r^0 / 4]...
        # Check: at r=0, c5/(4) = 12/4 = 3. For 3 d.o.f. (transverse vector in d=4), 1/2 * 2 * (3) = 3!
        # For 1 excluded mode, -1/2 * (2 / (384 pi^2 / r^2)) = -1/(384 pi^2) r^2 = (1/32 pi^2) * (-r^2/12).
        # With denominator 4, that's -r^2/3 per mode, so 10 Killing vectors = 10/3 r^2 in c5!
        c5 = sp.expand(c5 + sp.Rational(10, 3)*r**2)

    return c1, c2, c3, c4, c5

r = sp.Symbol('r')
c1_s4, c2_s4, c3_s4, c4_s4, c5_s4 = opv_coeffs_sym(r, 0, 0, 0, subtract_s4=True)
c1_h4, c2_h4, c3_h4, c4_h4, c5_h4 = opv_coeffs_sym(r, 0, 0, 0, subtract_s4=False)

print("=== Check S^4 vs Unsubtracted (H^4) coefficients (alpha=beta=gamma=0) ===")
print("c3 (S^4):", sp.expand(c3_s4))
print("c3 (H^4):", sp.expand(c3_h4))
print("c4 (S^4):", sp.expand(c4_s4))
print("c4 (H^4):", sp.expand(c4_h4))
print("c5 (S^4):", sp.expand(c5_s4))
print("c5 (H^4):", sp.expand(c5_h4))

# Verify roots of c3 for H^4 (no S^4 subtractions)
for name, expr in [("c3 S^4 (beta=0)", c3_s4), ("c3 H^4 (beta=0)", c3_h4)]:
    poly = sp.Poly(expr, r)
    roots = np.roots([float(c) for c in poly.all_coeffs()])
    real_roots = np.sort(roots[np.abs(roots.imag) < 1e-10].real)
    print(f"Real roots of {name}: {real_roots}")
