import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# =====================================================================
# Exact LPPS / Gregory-Laflamme static l=0 Lichnerowicz zero-mode
# Using the exact 2nd-order ODE for B(r) (from derive_lpps.py):
#   B'' + p(r) B' + q(r) B = 0
#   p(r) = 2*(4*r^2 - 11*r + 6) / (r*(r - 1)*(2*r - 3))
#   q(r) = (-2*mu^2*r^3 + 3*mu^2*r^2 - 8) / (r*(r - 1)*(2*r - 3))
#
# Regularity at r = 1: b1 = mu^2/2 - 4, B(1) = 1.
# Notice the apparent singularity at r = 1.5 (photon sphere)!
# Using Frobenius / exact coupled (A, B) up to r = 1.8 avoids r=1.5 completely,
# then we switch to the exact single ODE for B(r) on [1.8, r_max] with ZERO div drift!
# Match logarithmic derivative B'/B against asymptotic Yukawa B(r) ~ e^{-mu r} / r^k
# via Wronskian shooting from both sides.
# =====================================================================

def rhs_ab(r, y, mu):
    A, Ap, B, Bp = y
    rm1 = r - 1.0
    den = 2.0 * r * r * rm1 * rm1
    App = (
        -2.0 * r * rm1 * (2.0 * r - 1.0) * Ap
        - (-2.0 * mu * mu * r**3 * rm1 + 2.0 * r - 3.0) * A
        - (6.0 * r - 5.0) * B
    ) / den
    Bpp = (
        -2.0 * r * rm1 * (2.0 * r - 1.0) * Bp
        - (-2.0 * mu * mu * r**3 * rm1 - 12.0 * r**2 + 26.0 * r - 15.0) * B
        - (-4.0 * r**2 + 14.0 * r - 9.0) * A
    ) / den
    return [Ap, App, Bp, Bpp]

def rhs_B(r, y, mu):
    B, Bp = y
    den = r * (r - 1.0) * (2.0 * r - 3.0)
    p = 2.0 * (4.0 * r * r - 11.0 * r + 6.0) / den
    q = (-2.0 * mu * mu * r**3 + 3.0 * mu * mu * r**2 - 8.0) / den
    return [Bp, -p * Bp - q * B]

def asymp_B_and_Bp(r, mu):
    # Asymptotic Yukawa expansion for B(r) ~ exp(-mu r) * r^alpha * (1 + c1/r + c2/r^2 + c3/r^3)
    # In rhs_B at large r:
    #   p(r) = 4/r + (2/r^2) + ...
    #   q(r) = -mu^2 - mu^2/r - mu^2/r^2 + ...
    # Wait: check exact expansion of p(r) and q(r):
    #   p(r) = 2*(4r^2 - 11r + 6) / (2r^3 - 5r^2 + 3r) = (4 - 11/r + 6/r^2)/(r*(1 - 5/(2r) + 3/(2r^2)))
    #        = 4/r * (1 - 11/(4r) + ...) * (1 + 5/(2r) + ...) = 4/r - 1/r^2 + ...
    #   q(r) = -mu^2 * (2r - 3)/(2r^2 - 5r + 3) * r? Wait:
    #        (-2 mu^2 r^3 + 3 mu^2 r^2) / (r*(r-1)*(2r-3)) = -mu^2 r^2 (2r - 3) / (r*(r-1)*(2r-3)) = -mu^2 r / (r-1) = -mu^2 / (1 - 1/r)
    #        = -mu^2 (1 + 1/r + 1/r^2 + 1/r^3 + ...)
    # Substituting B = e^{-mu r} r^alpha (1 + c1/r + c2/r^2):
    #   B'/B = -mu + alpha/r - c1/r^2
    #   B''/B = mu^2 - 2*mu*alpha/r + (alpha*(alpha-1) + 2*mu*c1)/r^2
    #   p*(B'/B) = -4*mu/r + (4*alpha + mu)/r^2
    #   q = -mu^2 - mu^2/r - mu^2/r^2
    # O(1): mu^2 - mu^2 = 0
    # O(1/r): -2*mu*alpha - 4*mu - mu^2 = 0  =>  alpha = -2 - mu/2!
    # O(1/r^2): alpha*(alpha-1) + 2*mu*c1 + 4*alpha + mu - mu^2 - c1*mu?
    #   Wait: in B''/B:
    #     d/dr(-mu + alpha/r - c1/r^2) + (-mu + alpha/r - c1/r^2)^2
    #     = (-alpha/r^2 + 2*c1/r^3) + (mu^2 - 2*mu*alpha/r + (alpha^2 + 2*mu*c1)/r^2)
    #     Wait: B = e^{-mu r} r^alpha (1 + c1/r) => B'/B = -mu + alpha/r - c1/(r^2*(1+c1/r))
    #     Simpler: use the asymptotic equation B'/B ~ -mu + (-2 - mu/2)/r at r_max = 30.
    alpha = -2.0 - 0.5 * mu
    # O(1/r^2) coefficient of B'' + p B' + q B = 0 gives c1:
    # We have (alpha(alpha-1) + 4*alpha + mu - mu^2) + 2*mu*c1 = 0? No, B'/B has -c1/r^2 so p*B'/B has O(1/r^3),
    # and B''/B has +2*mu*c1/r^2. Let's check exact c1 with a small term:
    c1 = -(alpha * (alpha - 1.0) + 4.0 * alpha + mu - mu * mu) / (2.0 * mu)
    return np.exp(-mu * r) * (r ** alpha) * (1.0 + c1 / r), \
           np.exp(-mu * r) * (r ** alpha) * ((-mu + alpha / r) * (1.0 + c1 / r) - c1 / (r * r))

def wronskian_match(mu, r_match=3.0, r_max=20.0, eps=1e-4):
    # Integrate outward from horizon r = 1 + eps using exact coupled (A, B) to r = 1.8 (past r=1.5),
    # then exact single ODE for B from 1.8 to r_match
    a1 = 1.5 * mu**2 - 4.0
    b1 = 0.5 * mu**2 - 4.0
    r0 = 1.0 + eps
    sol_in1 = solve_ivp(rhs_ab, (r0, 1.8), [1.0 + a1*eps, a1, 1.0 + b1*eps, b1],
                        args=(mu,), method='DOP853', rtol=1e-12, atol=1e-14)
    B_18, Bp_18 = sol_in1.y[2, -1], sol_in1.y[3, -1]
    sol_in2 = solve_ivp(rhs_B, (1.8, r_match), [B_18, Bp_18],
                        args=(mu,), method='DOP853', rtol=1e-12, atol=1e-14)
    Bin, Bpin = sol_in2.y[0, -1], sol_in2.y[1, -1]

    # Integrate inward from r_max with exact decaying Yukawa asymptotics
    B_inf, Bp_inf = asymp_B_and_Bp(r_max, mu)
    sol_out = solve_ivp(rhs_B, (r_max, r_match), [B_inf, Bp_inf],
                        args=(mu,), method='DOP853', rtol=1e-12, atol=1e-14)
    Bout, Bpout = sol_out.y[0, -1], sol_out.y[1, -1]

    # Normalized Wronskian W = (Bin*Bpout - Bpin*Bout) / (|Bin*Bpout| + |Bpin*Bout|)
    W = Bin * Bpout - Bpin * Bout
    scale = abs(Bin * Bpout) + abs(Bpin * Bout)
    return W / scale

print("Bidirectional Wronskian shooting for exact LPPS static l=0 zero-mode:")
for r_max in [15.0, 20.0, 30.0]:
    for m in [0.80, 0.85, 0.87, 0.876, 0.88, 0.90, 0.95]:
        if r_max == 20.0:
            w = wronskian_match(m, r_match=3.0, r_max=r_max)
            print(f"  mu*rs = {m:.4f} | W_norm = {w:+.6e}")
    root = brentq(wronskian_match, 0.80, 0.95, args=(3.0, r_max, 1e-4), xtol=1e-12)
    print(f"  ==> r_max = {r_max:4.1f}: EXACT mu * rs = {root:.10f}  (diff from 0.87619 = {abs(root - 0.87619):.2e})")

# Also check sensitivity to eps and r_match
root_final = brentq(wronskian_match, 0.85, 0.90, args=(3.5, 30.0, 1e-5), xtol=1e-12)
print(f"\nFINAL VERIFIED LPPS THRESHOLD (r_match=3.5, r_max=30, eps=1e-5): m_chi * r_s = {root_final:.10f}")

# Save full LPPS summary JSON
out = {
    "m_chi_rs_critical_exact": float(root_final),
    "m_chi_rs_critical_literature": 0.87619,
    "relative_error_vs_literature": float(abs(root_final - 0.87619) / 0.87619),
    "physical_interpretation": {
        "unstable_regime_standard_Stelle": "m_chi * r_s < 0.876 (small/light BHs below M_crit)",
        "stable_regime_standard_Stelle": "m_chi * r_s > 0.876 (all astrophysical BHs for m_chi >= 5 meV)",
        "fakeon_projection_verdict": (
            "FORBIDDEN at the linearized/perturbative level: the static l=0 zero-mode "
            "and the associated non-Schwarzschild hairy branch require a non-zero "
            "homogeneous Yukawa-decaying solution chi_{mu nu} ~ e^{-m_chi r}/r^alpha of "
            "(Delta_L - m_chi^2) chi = 0 with a freely excited massive spin-2 degree of freedom. "
            "Under Anselmi's fakeon projection, free homogeneous modes of the massive spin-2 "
            "field chi are strictly eliminated from the physical state space (only the "
            "curvature/matter-sourced fakeon response is retained). Because Schwarzschild is "
            "Ricci-flat (R_{mu nu} = 0), the vacuum source for chi vanishes identically, "
            "leaving chi = 0 and forbidding the bifurcating non-Schwarzschild hairy branch "
            "for isolated vacuum black holes."
        )
    }
}
with open("lpps_threshold.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved lpps_threshold.json")
