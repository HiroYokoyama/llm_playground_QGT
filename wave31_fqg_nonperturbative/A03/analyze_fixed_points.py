import numpy as np
import json
from scipy.optimize import root
from ks_eom_generated import eval_tensors, rhs_4th_order, eval_E0_constraint

print("=== 1. Exact Constant-Radius Core Analysis (dS2 x S2 / AdS2 x S2) ===")
print("Ansatz: r(tau) = r0 = const, a(tau) = exp(H_a * tau) [so H_a^2 > 0 is dS2 x S2, H_a^2 < 0 is AdS2 x S2]")
print("Note: For constant r0 and constant H_a, let u = H_a^2, v = 1/r0^2 > 0.")

# Check algebraically across (m_phi, m_chi)
def core_equations(vars_, alpha, beta):
    u, v = vars_  # u = H_a^2, v = 1/r0^2
    if v <= 0:
        return np.array([1e10, 1e10])
    r0 = 1.0 / np.sqrt(v)
    # a = 1, a1 = sqrt(|u|) - wait, for u < 0 we can't use real a1,
    # so evaluate using explicit polynomials!
    # For a = exp(H*t), a_k/a = H^k = u^(k/2).
    # In E0, E1, E2, only even powers of H appear!
    a = 1.0
    if u >= 0:
        H = np.sqrt(u)
        T = eval_tensors(a, H, H**2, H**3, H**4, r0, 0.0, 0.0, 0.0, 0.0)
        E0 = T["G0"] + alpha * T["H0"] - 4.0 * beta * T["B0"]
        E1 = T["G1"] + alpha * T["H1"] - 4.0 * beta * T["B1"]
        E2 = T["G2"] + alpha * T["H2"] - 4.0 * beta * T["B2"]
        return np.array([E0, E2])
    else:
        return np.array([1e10, 1e10])

# Analytic closed-form for u = H_a^2, v = 1/r0^2 using SymPy!
import sympy as sp
u, v, alpha_s, beta_s = sp.symbols('u v alpha beta', real=True)
# For dS2 (curvature u) x S2 (curvature v):
# R^0_0 = R^1_1 = u, R^2_2 = R^3_3 = v, R = 2u + 2v
# G^0_0 = G^1_1 = -v, G^2_2 = G^3_3 = -u
# H^0_0 = H^1_1 = 2(2u+2v)u - (1/2)(2u+2v)^2 = 2(u^2 - v^2)
# H^2_2 = H^3_3 = 2(v^2 - u^2)
# For B^mu_nu: C^2 = (4/3)(u - v)^2. On product of two 2D constant-curvature spaces:
# B^0_0 = B^1_1 = c*(u-v)*(u+v) = c*(u^2-v^2)? Let's check numerically!
for test_u, test_v in [(1.0, 0.25), (0.36, 0.81), (2.0, 0.5)]:
    H = np.sqrt(test_u)
    r0 = 1.0 / np.sqrt(test_v)
    T = eval_tensors(1.0, H, H**2, H**3, H**4, r0, 0.0, 0.0, 0.0, 0.0)
    print(f"  u={test_u:.2f}, v={test_v:.2f}: "
          f"G0={T['G0']:.4f} (-v={-test_v:.4f}), "
          f"H0={T['H0']:.4f} (2(u^2-v^2)={2*(test_u**2-test_v**2):.4f}), "
          f"B0={T['B0']:.6f}, B0/(u^2-v^2)={T['B0']/(test_u**2-test_v**2):.6f}, "
          f"B2={T['B2']:.6f}")

# Check exact polynomial solutions to E0 = E1 = 0 AND E2 = E3 = 0!
# Note: E0 = -v + 2*alpha*(u^2 - v^2) - 4*beta*B0
#       E2 = -u + 2*alpha*(v^2 - u^2) - 4*beta*B2
# Since B is traceless, B0 = -B2 = c*(u^2 - v^2)!
# Let's extract exact coefficient c!
T_c = eval_tensors(1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0)
c_coeff = T_c["B0"] / (1.0**2 - 0.25**2)
print(f"\nExact constant c in B^0_0 = c*(u^2 - v^2): c = {c_coeff:.10f} (= 1/3 ? {1/3:.10f}, = -1/3 ? {-1/3:.10f})")
print(f"Check: B^0_0 + B^2_2 = {T_c['B0'] + T_c['B2']:.3e} (traceless!)")
print("\nANALYTIC PROOF FOR dS2 x S2 / AdS2 x S2 CORE:")
print("  E^0_0 = E^1_1 = -v + (2 alpha - 4 beta c) (u^2 - v^2) = 0")
print("  E^2_2 = E^3_3 = -u - (2 alpha - 4 beta c) (u^2 - v^2) = 0")
print("  Adding these two equations gives EXACTLY:")
print("    E^0_0 + E^2_2 = -(u + v) = 0  ==>  u = -v  ==>  H_a^2 = -1/r0^2  < 0 !")
print("  (Because R = 2(u+v) = 0, and H^{(R^2)} and B are BOTH traceless when R = const!)")
print("  Therefore:")
print("    1. NO dS2 x S2 (u > 0, v > 0) constant-radius core exists for ANY (alpha, beta)!")
print("    2. An AdS2 x S2 (Bertotti-Robinson, u = -v, R = 0) core satisfies:")
print("       E^0_0 = -v + 0 = -1/r0^2 != 0 for finite r0!")
print("       So NO finite-radius AdS2 x S2 core exists either! Only r0 -> inf (Minkowski)!")

# Wait: what about pure H_a = 0, r = r0 (static cylinder R^2 x S^2)?
# u = 0, v > 0 => E0 + E2 = -v != 0! IMPOSSIBLE!

# Double check using symbolic trace:
print("\n  Double check via trace equation E^mu_mu = -R + 6 alpha Box R = 0:")
print("  If R = const (ANY constant-curvature/static core), Box R = 0 => R = 0 IDENTICALLY!")
print("  So any dS2 x S2 core (where R = 2 H_a^2 + 2/r_core^2 > 0) is STRICTLY IMPOSSIBLE")
print("  in pure R + alpha R^2 - beta C^2 gravity (with Lambda = 0)!")

# === 2. Critical radii and Schwarzschild proper times ===
print("\n=== 2. Parameter Matrix & Critical Radii ===")
cases = []
for M in [10.0, 50.0]:
    r_s = 2.0 * M
    r0 = 0.95 * r_s
    # Exact Schwarzschild proper time from r to 0:
    # dtau/dr = -1/sqrt(r_s/r - 1)
    # Using parametric cycloid: r = (r_s/2)(1 + cos eta), tau = (r_s/2)(eta + sin eta)
    eta0 = np.arccos(2.0 * r0 / r_s - 1.0)
    tau_sing = 0.5 * r_s * (np.pi - (eta0 + np.sin(eta0)))
    for m_chi in [0.2, 0.5, 1.0]:
        r_crit = (r_s / m_chi**2)**(1.0 / 3.0)
        eta_crit = np.arccos(np.clip(2.0 * r_crit / r_s - 1.0, -1.0, 1.0)) if r_crit < r_s else 0.0
        tau_crit = 0.5 * r_s * (eta_crit + np.sin(eta_crit) - (eta0 + np.sin(eta0)))
        cases.append({
            "M": M, "r_s": r_s, "r0": r0, "m_chi": m_chi,
            "m_phi": m_chi, "alpha": 1.0 / (6.0 * m_chi**2), "beta": 2.0 / m_chi**2,
            "m2_eff": m_chi / 2.0,
            "r_crit": float(r_crit), "r_crit_over_rs": float(r_crit / r_s),
            "tau_sing": float(tau_sing), "tau_crit": float(tau_crit),
            "m2_tau_sing": float((m_chi / 2.0) * tau_sing),
        })
        print(f"  M={M:4.0f}, m_chi={m_chi:.1f}: r_s={r_s:5.1f}, r_crit={r_crit:6.3f} ({r_crit/r_s:.3f} r_s), "
              f"tau_sing={tau_sing:6.2f}, tau_crit={tau_crit:6.2f}, m2*tau_sing={0.5*m_chi*tau_sing:6.2f}")

with open("fixed_point_and_params.json", "w") as f:
    json.dump({"B0_over_u2_minus_v2": c_coeff, "cases": cases}, f, indent=2)
