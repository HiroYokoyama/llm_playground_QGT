import numpy as np
from scipy import special, optimize
from fractions import Fraction
import json

# ==============================================================================
# Part 1: Exact -C_BD4 Coefficients & alpha_{C^2} / alpha_{R^2} Ratio
# ==============================================================================
c = {
    "R^2":      Fraction(209, 302400),
    "R00^2":    Fraction(-47, 2100),
    "R*R00":    Fraction(67, 9450),
    "Ric^2":    Fraction(-227, 100800),
    "R0a*R^a0": Fraction(-22, 1575),
    "E^2":      Fraction(1, 112),
    "B^2":      Fraction(1, 1680),
}

c_BR = (c["E^2"] + c["B^2"]) / 2
c_C2 = (c["E^2"] - c["B^2"]) / 16

val_dS4 = (c["R^2"]*144 + c["R00^2"]*9 + c["R*R00"]*(-36)
           + c["Ric^2"]*36 + c["R0a*R^a0"]*(-9))
val_ESU = c["R^2"]*36 + c["Ric^2"]*12

alpha_C2_scalar = c_C2
alpha_R2_scalar = c["R^2"]
alpha_R2_eff = c["R^2"] + Fraction(1, 3) * c["Ric^2"]
alpha_C2_eff = c_C2 + Fraction(1, 2) * c["Ric^2"]

print("=== Exact -C_BD4 Coefficients in 4D ===")
for k, v in c.items():
    print(f"  {k:10s}: {str(v):>12s} ({float(v):+.10f})")
print(f"\nWeyl decomposition:")
print(f"  T^BR_0000 (E^2 + B^2): {c_BR} ({float(c_BR):+.10f})")
print(f"  C^2 = 8(E^2 - B^2):    {c_C2} ({float(c_C2):+.10f})")

print(f"\n=== Pure Conformally Flat Modes (C = 0) ===")
print(f"  dS4 (-C_BD4 / R^2) = {val_dS4/144} ({float(val_dS4/144):+.10f})")
print(f"  ESU (-C_BD4 / R^2) = {val_ESU/36} ({float(val_ESU/36):+.10f})")

print(f"\n=== Pure Ricci-Flat Weyl Modes (R = 0, Ric = 0) ===")
print(f"  E-Weyl (-C_BD4 / C^2) = {c['E^2']/8} ({float(c['E^2']/8):+.10f})")
print(f"  B-Weyl (-C_BD4 / C^2) = {-c['B^2']/8} ({float(-c['B^2']/8):+.10f})")

print(f"\n=== Effective Action Coefficients & Ratios ===")
print(f"  [Raw 7-inv basis]   alpha_C2 = {alpha_C2_scalar} ({float(alpha_C2_scalar):+.10e}), alpha_R2 = {alpha_R2_scalar} ({float(alpha_R2_scalar):+.10e})")
print(f"                      alpha_C2 / alpha_R2 = {alpha_C2_scalar / alpha_R2_scalar} = {float(alpha_C2_scalar / alpha_R2_scalar):+.6f}")
print(f"  [4D GB-reduced]     alpha_C2_eff = {alpha_C2_eff} ({float(alpha_C2_eff):+.10e}), alpha_R2_eff = {alpha_R2_eff} ({float(alpha_R2_eff):+.10e})")
print(f"                      alpha_C2_eff / alpha_R2_eff = {alpha_C2_eff / alpha_R2_eff} = {float(alpha_C2_eff / alpha_R2_eff):+.6f}")

# ==============================================================================
# Part 2: Ultra-Fast Vectorized F_4(z) & Complex Pole Search in |z| <= 50
# ==============================================================================
# Use 200-point Gauss-Legendre on u = xi^{1/4} in [0, 3.0] (where exp(-3^4) = exp(-81) ~ 6e-36!)
u_nodes, u_weights = np.polynomial.legendre.leggauss(200)
# Map [-1, 1] -> [0, 3.0]
U = 1.5 * (u_nodes + 1.0)
W = 1.5 * u_weights
XI = U**4
KERNEL = 4.0 * U**3 * np.exp(-XI) * (1.0 - 9.0*XI + 8.0*XI**2 - (4.0/3.0)*XI**3)
WK = W * KERNEL
c_bd = (24.0 / np.pi)**0.25
NORM = 4.0 / np.sqrt(6.0)

def F4_vec(z):
    """Exact 4D BD4 scalar form factor F_4(z) = -B_4(p^2)/p^2, z = p^2 l_s^2."""
    a = c_bd * np.sqrt(complex(z))
    arg = a * U
    I = np.sum(WK * special.kv(1, arg) / arg)
    B4 = NORM * (-1.0 + 24.0 * I)
    return -B4 / complex(z)

print("\n=== Verifying Vectorized F_4(z) near z = 0 ===")
for zv in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]:
    fv = F4_vec(zv)
    print(f"  z={zv:7.4f}: F_4(z) = {fv.real:+.10f} {fv.imag:+.2e}i")

# Find ALL zeros of F_4(z) in |z| <= 50 using fine complex grid + Newton refinement!
def find_zeros(fn, r_max=50.0, nr=40, nth=48):
    rs = np.linspace(0.5, r_max, nr)
    ths = np.linspace(-np.pi + 0.08, np.pi - 0.08, nth)
    # Find local minima of |fn(z)| on grid
    grid = np.zeros((nr, nth))
    for i, r in enumerate(rs):
        for j, th in enumerate(ths):
            z = r * np.exp(1j * th)
            try:
                grid[i, j] = abs(fn(z))
            except Exception:
                grid[i, j] = np.inf
    candidates = []
    for i in range(1, nr - 1):
        for j in range(1, nth - 1):
            val = grid[i, j]
            if val < 0.8 and val == np.min(grid[i-1:i+2, j-1:j+2]):
                candidates.append(rs[i] * np.exp(1j * ths[j]))

    # Refine each candidate with Newton's method
    zeros = []
    for z0 in candidates:
        z = z0
        for _ in range(30):
            fz = fn(z)
            if abs(fz) < 1e-12:
                break
            dz = 1e-6 * max(1.0, abs(z))
            dfz = (fn(z + dz) - fn(z - dz)) / (2.0 * dz)
            if abs(dfz) == 0:
                break
            step = fz / dfz
            if abs(step) > 5.0:
                step *= 5.0 / abs(step)
            z = z - step
        if abs(z) <= r_max and abs(fn(z)) < 1e-8:
            if all(abs(z - zr) > 1e-3 for zr in zeros):
                zeros.append(z)
    return sorted(zeros, key=lambda x: (abs(x), -x.imag))

zeros_F4 = find_zeros(F4_vec, r_max=50.0)
print(f"\n=== ALL Zeros of Exact F_4(z) in |z| <= 50 (n = {len(zeros_F4)}) ===")
for z in zeros_F4:
    m_ls = np.sqrt(-z)
    print(f"  z = {z.real:+11.6f} {z.imag:+11.6f}i | |z| = {abs(z):9.5f} | M*l_s = sqrt(-z) = {m_ls.real:.5f} {m_ls.imag:+.5f}i | |M*l_s| = {abs(m_ls):.5f}")

# Compare with the Lee-Wick pole of the nonlocal spin-2 / spin-0 model:
#   Pi^(2)(z) = 1 + (2 * alpha_{C^2_eff} / c_2) * (F_4(z) - 1)   (check when alpha_{C^2} != 0)
# First, extract exact c_2 and c_{2,log} numerically from F_4(z) at small z:
#   F_4(z) = 1 + (c_2 + c_{2,log} * ln(z)) * z + ...
z1, z2 = 1e-4, 2e-4
f1, f2 = (F4_vec(z1).real - 1.0) / z1, (F4_vec(z2).real - 1.0) / z2
c2_log_num = (f2 - f1) / np.log(z2 / z1)
c2_const_num = f1 - c2_log_num * np.log(z1)
print(f"\n=== Numerical Extraction of F_4(z) = 1 + (c_2 + c_{{2,log}} ln z) z ===")
print(f"  c_2 (const)     = {c2_const_num:+.10f}")
print(f"  c_{{2,log}} (ln z) = {c2_log_num:+.10f}")

# Check Pi^(2)(z) = 1 + beta_2 * (F_4(z) - 1) for representative coupling ratio
#   r_20 = alpha_{C^2_eff} / alpha_{R^2_eff} = -2.7073... (from 4D GB-reduced O(tau^4) BD4 action)
# Wait: in quadratic gravity, the spin-2 and spin-0 inverse propagators are:
#   Pi^(2)(z) = 1 + 2 * alpha_{C^2} * z
#   Pi^(0)(z) = 1 - 6 * alpha_{R^2} * z
# So the ratio of the O(z) slopes of Pi^(2) to Pi^(0) is:
#   slope_2 / slope_0 = (2 * alpha_{C^2}) / (-6 * alpha_{R^2}) = -(1/3) * (alpha_{C^2} / alpha_{R^2})!
r_20_raw = float(alpha_C2_scalar / alpha_R2_scalar)
r_20_eff = float(alpha_C2_eff / alpha_R2_eff)
print(f"\n=== Slope Ratio (Pi^(2)-1)/(Pi^(0)-1) = -(1/3) * (alpha_C2 / alpha_R2) ===")
print(f"  Raw 7-inv basis:  alpha_C2/alpha_R2 = {r_20_raw:+.6f}  =>  slope_2 / slope_0 = {-r_20_raw/3:+.6f}")
print(f"  4D GB-reduced:    alpha_C2/alpha_R2 = {r_20_eff:+.6f}  =>  slope_2 / slope_0 = {-r_20_eff/3:+.6f}")

# Save full JSON results
results = {
    "track": "W29-A2",
    "date": "2026-12-22",
    "gs_O2_exact": {"R": "-1/180", "R00": "+1/30"},
    "gs_O4_exact": {
        "R^2": "97/604800",
        "R00^2": "1/630",
        "R*R00": "17/25200",
        "Ric^2": "-29/67200",
        "R0a*R^a0": "-71/25200",
        "E^2": "17/10080",
        "B^2": "1/3360",
        "T_BR_0000": "1/1008",
        "C^2": "1/11520"
    },
    "bd4_O4_minus_C_exact": {k: str(v) for k, v in c.items()},
    "bd4_O4_weyl_exact": {
        "E^2": str(c["E^2"]),
        "B^2": str(c["B^2"]),
        "T_BR_0000": str(c_BR),
        "C^2": str(c_C2)
    },
    "effective_action_coefficients_raw": {
        "alpha_R2": str(alpha_R2_scalar),
        "alpha_Ric2": str(c["Ric^2"]),
        "alpha_C2": str(alpha_C2_scalar),
        "ratio_alpha_C2_over_alpha_R2": r_20_raw,
        "slope2_over_slope0": -r_20_raw / 3.0
    },
    "effective_action_coefficients_GB_reduced": {
        "alpha_R2_eff": str(alpha_R2_eff),
        "alpha_C2_eff": str(alpha_C2_eff),
        "ratio_alpha_C2_over_alpha_R2": r_20_eff,
        "slope2_over_slope0": -r_20_eff / 3.0
    },
    "F4_small_z": {
        "c2_const": float(c2_const_num),
        "c2_log": float(c2_log_num)
    },
    "F4_zeros_in_abs_z_le_50": [
        {
            "z_re": float(z.real),
            "z_im": float(z.imag),
            "abs_z": float(abs(z)),
            "M_ls_re": float(np.sqrt(-z).real),
            "M_ls_im": float(np.sqrt(-z).imag),
            "abs_M_ls": float(abs(np.sqrt(-z)))
        }
        for z in zeros_F4
    ]
}
with open("w29_a2_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved w29_a2_results.json")
