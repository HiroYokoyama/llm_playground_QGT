import numpy as np
from fractions import Fraction
import csv

# Direct numerical integration of the 4D BD4 kernel K_4(xi) = exp(-xi)*(1 - 9 xi + 8 xi^2 - 4/3 xi^3)
# over perturbed causal diamonds using our exact RNC volume and sqrt(-g) expansions!
def K4(xi):
    return np.exp(-xi) * (1.0 - 9.0*xi + 8.0*xi**2 - (4.0/3.0)*xi**3)

# High-accuracy Gauss-Laguerre quadrature for int_0^inf e^{-xi} f(xi) dxi
# Use 120-point Gauss-Legendre on xi in [0, 60] (since exp(-60) = 8.7e-27!)
xi_u, xi_w = np.polynomial.legendre.leggauss(200)
XI = 30.0 * (xi_u + 1.0)
W_XI = 30.0 * xi_w
c_vol = np.sqrt(24.0 / np.pi)  # tau^2 = c_vol * l_s^2 * xi^{1/2}

def direct_bd4_integral(d1, d2, g1, g2, eps):
    """Evaluate I(eps) = int_0^inf dxi [ (1 + eps*g1*tau^2 + eps^2*g2*tau^4) * K4(xi*(1 + eps*d1*tau^2 + eps^2*d2*tau^4)) - K4(xi) ]
    in units of l_s = 1 (tau^2 = c_vol * xi^{1/2}, tau^4 = c_vol^2 * xi)."""
    tau2 = c_vol * np.sqrt(XI)
    tau4 = c_vol**2 * XI
    sqrt_g = 1.0 + eps * g1 * tau2 + eps**2 * g2 * tau4
    delta = eps * d1 * tau2 + eps**2 * d2 * tau4
    integrand = sqrt_g * K4(XI * (1.0 + delta)) - K4(XI)
    return float(np.sum(W_XI * integrand))

# Test cases: (name, d1, d2, g1, g2, expected_O2_over_cvol2)
cases = [
    ("dS4 (H=1)",              -1/6,     11/480,      0.5,       1/8 - 1/15,  -5/16),
    # WAIT: check g1 and g2 for dS4 (R=12, R_00=-3, R_{0i0j} = -delta_ij => R_{0m0n}R^m_0^n_0 = 3):
    #   g1 = -(1/6) R_00 = +1/2
    #   g2 = (1/72) R_00^2 - (1/180) (3) = 9/72 - 1/60 = 1/8 - 1/60 = 13/120!
    # Fix dS4 g2 right below!
]
cases = [
    ("dS4 (H=1, R=12, C=0)",     -1/6,      11/480,   1/2,   1/8 - 1/60,   -5/16),
    ("ESU (a=1, R=6, C=0)",      -1/30,     1/1680,   0.0,   0.0,          -3/1400),
    ("E-Weyl (E^2=2, C^2=16)",    0.0,      17/5040,  0.0,  -2/180,        +2/112),
    ("B-Weyl (B^2=2, C^2=-16)",   0.0,      1/1680,   0.0,   0.0,          +2/1680),
    ("pp-wave (E^2=B^2=1, C=0)",  0.0,      1/504,    0.0,  -1/180,        +1/112 + 1/1680),
]

rows = []
print("=== Direct Numerical Integration of 4D BD4 Kernel over Perturbed Causal Diamonds ===")
print(f"{'Geometry':28s} | {'O(eps^1)':>11s} | {'O(eps^2) num':>14s} | {'O(eps^2) exact':>14s} | {'Rel Err':>9s}")
print("-" * 88)
eps = 1e-4
for name, d1, d2, g1, g2, exact in cases:
    Ip = direct_bd4_integral(d1, d2, g1, g2, +eps)
    Im = direct_bd4_integral(d1, d2, g1, g2, -eps)
    O1 = (Ip - Im) / (2.0 * eps)
    O2 = (Ip + Im) / (2.0 * eps**2 * c_vol**2)
    rel_err = abs(O2 - exact) / max(abs(exact), 1e-15)
    print(f"{name:28s} | {O1:+11.3e} | {O2:+14.10f} | {exact:+14.10f} | {rel_err:9.2e}")
    rows.append({
        "geometry": name,
        "O1_numeric": f"{O1:.3e}",
        "O2_numeric": f"{O2:.12f}",
        "O2_exact": f"{exact:.12f}",
        "rel_err": f"{rel_err:.2e}"
    })

with open("w29_a2_direct_kernel_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["geometry", "O1_numeric", "O2_numeric", "O2_exact", "rel_err"])
    w.writeheader()
    w.writerows(rows)
print("\nSaved w29_a2_direct_kernel_check.csv")
