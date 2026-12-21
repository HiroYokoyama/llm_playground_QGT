import numpy as np
from scipy.optimize import minimize_scalar, brentq

def D5_PF(r, M, ell=1.0):
    c2 = 12*M*ell**2 - 10*ell**3
    c1 = 15*ell**4 - 16*M*ell**3
    c0 = 6*M*ell**4 - 6*ell**5
    return r**5 + c2*r**2 + c1*r + c0

def F5_PF(r, M, ell=1.0):
    return 1.0 - 2.0*M*r**4 / D5_PF(r, M, ell)

def F5_PF_num(r, M, ell=1.0):
    # Numerator N(r) = D5_PF(r) - 2*M*r^4
    return D5_PF(r, M, ell) - 2.0*M*r**4

print("=== Algebraic Check of F5_PF(r) ===")
for M in [1.25, 1.251, 1.5, 2.0, 2.5, 5.0]:
    # Check roots of numerator: factor out (r-1)^3
    # Let's check N(1), N'(1), N''(1), N'''(1)
    h = 1e-4
    c2 = 12*M - 10
    c1 = 15 - 16*M
    c0 = 6*M - 6
    # Polynomial coefficients [r^5, r^4, r^3, r^2, r^1, r^0]
    poly_N = np.array([1.0, -2*M, 0.0, c2, c1, c0])
    # Divide by (r-1)^3
    q, rem = np.polydiv(poly_N, np.array([1.0, -3.0, 3.0, -1.0]))
    roots_q = np.roots(q)
    # Min of D5_PF on r >= 0
    poly_D = np.array([1.0, 0.0, 0.0, c2, c1, c0])
    dpoly_D = np.polyder(poly_D)
    cp = np.roots(dpoly_D)
    real_cp = [x.real for x in cp if abs(x.imag) < 1e-10 and x.real >= 0]
    vals = [D5_PF(0.0, M)] + [D5_PF(x, M) for x in real_cp]
    min_D = min(vals)
    # Also check polynomial at M=1.25
    print(f"M/ell={M:5.3f} | rem={np.max(np.abs(rem)):.2e} | Q roots={np.round(roots_q, 6)} | min D5_PF={min_D:.6f}")

print("\n=== Check F5_PF numerator factorization ===")
# Symbolically: N(r) = (r-1)^3 * (r^2 + (3-2M)r + (6-6M))
for M in [1.25, 1.5, 2.5, 5.0]:
    q_exact = np.array([1.0, 3-2*M, 6-6*M])
    prod = np.polymul(np.array([1.0, -3.0, 3.0, -1.0]), q_exact)
    # Wait: constant term of (r-1)^3*(r^2+(3-2M)r+(6-6M)) is -1*(6-6M) = 6M-6. Matches!
    # r^1 term: 3*(6-6M) + (-1)*(3-2M) = 18-18M-3+2M = 15-16M. Matches!
    # r^2 term: -3*(6-6M) + 3*(3-2M) - 1 = -18+18M+9-6M-1 = 12M-10. Matches!
    # r^3 term: 1*(6-6M) - 3*(3-2M) + 3 = 6-6M-9+6M+3 = 0. Matches!
    # r^4 term: 1*(3-2M) - 3 = -2M. Matches!
    # r^5 term: 1. Matches!
    poly_N = np.array([1.0, -2*M, 0.0, 12*M-10, 15-16*M, 6*M-6])
    err = np.max(np.abs(prod - poly_N))
    r_plus = ((2*M - 3) + np.sqrt((2*M - 3)**2 - 4*(6 - 6*M)))/2 if (2*M-3)**2 - 4*(6-6*M) >= 0 else np.nan
    r_neg = ((2*M - 3) - np.sqrt((2*M - 3)**2 - 4*(6 - 6*M)))/2 if (2*M-3)**2 - 4*(6-6*M) >= 0 else np.nan
    print(f"M/ell={M:5.3f}: exact factorization err={err:.2e}, r_+={r_plus:.6f}, r_other={r_neg:.6f}")

print("\n=== Asymptotic expansion of F5_PF(r) at large r ===")
# F5_PF(r) = 1 - 2M/r * 1 / (1 + (12M ell^2 - 10 ell^3)/r^3 + (15 ell^4 - 16M ell^3)/r^4 + ...)
#          = 1 - 2M/r + 2M(12M ell^2 - 10 ell^3)/r^4 + 2M(15 ell^4 - 16M ell^3)/r^5 + O(1/r^6)
# At r = alpha * M:
# delta f / f_S ~ 2M * 12M ell^2 / (alpha M)^4 = 24 / alpha^4 * (ell/M)^2  (LEADING IN ell/M IS (ell/M)^2, NOT (ell/M)^3!)
for M in [10.0, 50.0, 100.0]:
    r = 3.0 * M
    f_S = 1.0 - 2.0*M/r
    f_PF = F5_PF(r, M, 1.0)
    df = f_PF - f_S
    leading_term = 2.0*M*(12.0*M - 10.0)/r**4
    print(f"M/ell={M:5.1f} at r=3M: df={df:.6e}, leading={leading_term:.6e}, ratio={df/leading_term:.6f}, df*(M/ell)^2={df*M**2:.6f}")

print("\n=== Check Hayward and standard double-root F5 ===")
# Hayward metric: F_H(r) = 1 - 2M r^2 / (r^3 + 2M ell^2)
# Note: for Hayward, inner horizon is near r_- ~ ell (for large M/ell, r_-^2 ~ ell^2, specifically r^3 - 2M r^2 + 2M ell^2 = 0)
# Double-root F5 (minimal with f(ell)=f'(ell)=0, zero 1/r^2 and 1/r^3 distortion):
# N(r) = (r-1)^2 (r^3 + (2-2M)r^2 + (3-4M)r + c0_q)
# Wait: with zero O(1/r^2, 1/r^3) distortion, D(r) = r^5 + c2 r^2 + c1 r + c0.
# N(r) = D(r) - 2M r^4 = r^5 - 2M r^4 + c2 r^2 + c1 r + c0
# For double root at r=1: N(1)=0, N'(1)=0. That leaves 1 free parameter (e.g., c0 = 2M ell^4 for Hayward-like, or c2=0 for 1/r^5 distortion).
# Let's check c0 = 2M ell^4 (minimal 2-term denominator? No, if c2=0: N(r) = r^5 - 2M r^4 + c1 r + c0):
# N(1) = 1 - 2M + c1 + c0 = 0
# N'(1) = 5 - 8M + c1 = 0 => c1 = 8M - 5, c0 = 4 - 6M.
# Or if c1=0: N'(1) = 5 - 8M + 2 c2 = 0 => c2 = 4M - 2.5, c0 = 1.5 - 2M.
# Note for c2=0: c1 = 8M-5, c0 = 4-6M => for large M, c0 < 0! So D(0) < 0 (has a pole!).
# For double-root F5 with c0 = 2M (positive): c1 = 5 - 8M - 2 c2, N(1) = 1 - 2M + c2 + (5 - 8M - 2 c2) + 2M = 6 - 8M - c2 = 0 => c2 = 6 - 8M (negative, pole!).
# Wait: what about double-root F5 with N(r) = r^5 - 2Mr^4 + c2 r^2 + c1 r + c0 and positive D(r)?
# Let's test if standard F_5(r) = 1 - 2M r^4 / (r^5 + c_2 r^2 + c_1 r + c_0) has a simple 1-parameter family:
# If we set c_1 = 0? No, if c_2 = 4M - 2.5, c_0 = 1.5 - 2M, c_0 < 0 for M > 0.75.
# If we set the simplest double-root regular BH with r^5 numerator:
#   f(r) = 1 - 2M r^4 / (r^5 + 2M ell^4)  (Hayward-type n=5? Has non-zero f'(r_-) != 0)
#   f(r) = 1 - 2M r^4 / (r^5 + 2(3M - 2)r^2 + ...) -> wait: with 3 free coeffs (c2, c1, c0),
#   triple root fixes all 3 uniquely!
#   For double root with c0 = 0? Wait: N(r) = r^5 - 2Mr^4 + c2 r^2 + c1 r + c0.
#   If we require double root at r=1 (f(1)=f'(1)=0) and ALSO f'(r=1)=0, then c1 = 8M - 5 - 2c2, c0 = 4 - 6M + c2.
#   To keep D(0) = c0 >= 0, we need c2 >= 6M - 4.
#   Notice for triple root F5_PF: c2 = 12M - 10, so c0 = 6M - 6 > 0!
#   For double root with c2 = 6M - 4: c0 = 0 (Minkowski core still! wait K(0) finite), c1 = 8M - 5 - 12M + 8 = 3 - 4M.
#   For double root with c2 = 8M - 6: c0 = 2M - 2, c1 = 7 - 8M.
#   Let's check c2 = 6M - 4, c1 = 3 - 4M, c0 = 0: D(r) = r*(r^4 + (6M-4)r + (3-4M)).
#   Wait: is there a double-root F_5 with D(r) = (r^5 + 2M ell^4) modified? No, let's check what D_5^DR(r) gives positive D_5 for all r>=0 and double root at r=ell!
for name, c2_fn, c1_fn, c0_fn in [
    ("DR_c2_8M-6", lambda M: 8*M-6, lambda M: 7-8*M, lambda M: 2*M-2),
    ("DR_c2_10M-8", lambda M: 10*M-8, lambda M: 11-12*M, lambda M: 4*M-4),
    ("DR_c2_12M-10 (PF)", lambda M: 12*M-10, lambda M: 15-16*M, lambda M: 6*M-6),
]:
    M = 2.5
    c2, c1, c0 = c2_fn(M), c1_fn(M), c0_fn(M)
    poly_D = np.array([1.0, 0.0, 0.0, c2, c1, c0])
    dpoly_D = np.polyder(poly_D)
    cp = np.roots(dpoly_D)
    real_cp = [x.real for x in cp if abs(x.imag) < 1e-10 and x.real >= 0]
    min_D = min([np.polyval(poly_D, 0.0)] + [np.polyval(poly_D, x) for x in real_cp])
    poly_N = np.array([1.0, -2*M, 0.0, c2, c1, c0])
    f1 = np.polyval(poly_N, 1.0)
    df1 = np.polyval(np.polyder(poly_N), 1.0)
    d2f1 = np.polyval(np.polyder(poly_N, 2), 1.0)
    print(f"{name:20s}: f(1)={f1:.2e}, N'(1)={df1:.2e}, N''(1)={d2f1:.2f}, min_D={min_D:.4f}")
