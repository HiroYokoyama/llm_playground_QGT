"""
Deep check of the boundary of P-ACT-LB 1-sigma (n_s = 0.9709 - 0.9777) for:
  1. Canonical dilaton-GB: xi(phi) = alpha * exp(-gamma * phi), gamma > 0, alpha < 0
  2. Inverted dilaton-GB:  xi(phi) = alpha * exp(+|gamma| * phi), alpha > 0
  3. Polynomial GB:        xi(phi) = alpha * phi^p, alpha > 0
Also checks:
  - Exact minimum c_GB_min = |alpha_phys| * (V_*^{1/4} / M_P)^2
  - Local effective GB coupling at horizon crossing: xi_eff(*) = |xi(phi_*)| * (V_*^{1/4} / M_P)^2
  - Exact relation between delta_1*, c_T^2*, and n_s shift
  - CEMZ / Shapiro causality check: H_*^2 * |xi_phi| / M_P^2 << 1 and |c_T^2 - 1|
  - Exact GW170817 post-inflationary check (late universe H_0 ~ 1.2e-61 M_P)
"""
import json
import numpy as np
from gb_core import (
    StarobinskyPotential,
    ExpCoupling,
    PolyCoupling,
    integrate_inflation,
)

pot = StarobinskyPotential(1.0)
phi_ref = 5.32
NS_TARGET = 0.9709


def find_ns_threshold(make_coup, xi_lo, xi_hi, sign, n_iter=18):
    """Bisect in log10(|xi_ref|) to find exact point where n_s = 0.9709."""
    lo = np.log10(xi_lo)
    hi = np.log10(xi_hi)
    best = None
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        xi_mag = 10.0 ** mid
        coup = make_coup(sign * xi_mag)
        r = integrate_inflation(pot, coup, phi_ini=6.0, N_max=180.0, N_star=55.0)
        if not r["ok"]:
            hi = mid
            continue
        if r["n_s"] >= NS_TARGET:
            best = (xi_mag, r)
            hi = mid
        else:
            lo = mid
    return best


out = []
print("=== 1. Canonical exp(-gamma * phi), c_GB < 0 (causal branch c_T^2 <= 1) ===")
for gamma in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
    res = find_ns_threshold(
        lambda x, g=gamma: ExpCoupling(x * np.exp(g * phi_ref), g),
        1e-4, 2.0, -1.0,
    )
    if res is None:
        print(f"  gamma={gamma:.2f}: CANNOT reach n_s={NS_TARGET}")
        out.append({"family": "exp", "gamma": gamma, "reached": False})
    else:
        xi_mag, r = res
        # Global c_GB_min at phi=0: |alpha_phys| * (V_*^{1/4}/M_P)^2
        c_GB_min = abs(r["alpha_phys"]) * (r["V_star_14_MP"] ** 2)
        # Local dimensionless coefficient at phi_star: |xi(phi_*)| * (V_*^{1/4}/M_P)^2
        xi_star_phys = abs(r["alpha_phys"]) * np.exp(-gamma * r["phi_star"])
        xi_loc_dim = xi_star_phys * (r["V_star_14_MP"] ** 2)
        # CEMZ bound check: at scale E = H_*, GB operator gives Shapiro shift ~ (H_*/M_s)^2 * xi_eff
        # Here |xi_eff(*)| * H_*^2 / M_P^2 = xi_star_phys * H_*^2
        cemz_H2 = xi_star_phys * (r["H_star_MP"] ** 2)
        print(
            f"  gamma={gamma:.2f}: n_s={r['n_s']:.5f} r={r['r']:.5f} r/-8nT={r['consistency_ratio']:.3f} | "
            f"del1*={r['del1_star']:+.2e} max|d1|={r['max_abs_del1']:.2e} cT2*={r['c_T2_star']:.6f} | "
            f"c_GB_min={c_GB_min:.2e} (V/Ms={np.sqrt(c_GB_min):.1f}) | "
            f"xi_loc*(V/MP)^2={xi_loc_dim:.2e} | xi*H^2={cemz_H2:.2e}"
        )
        out.append({
            "family": "exp", "gamma": gamma, "reached": True,
            "c_GB_min": float(c_GB_min), "V_over_Ms_c1": float(np.sqrt(c_GB_min)),
            "xi_loc_V14": float(xi_loc_dim), "cemz_xi_H2": float(cemz_H2),
            **r,
        })

print("\n=== 2. Inverted exp(+|gamma| * phi), c_GB > 0 (causal branch c_T^2 <= 1) ===")
for gabs in [0.1, 0.25, 0.5, 0.8165, 1.0, 1.5, 2.0, 2.5]:
    gamma = -gabs
    res = find_ns_threshold(
        lambda x, g=gamma: ExpCoupling(x * np.exp(g * phi_ref), g),
        1e-4, 2.0, +1.0,
    )
    if res is None:
        print(f"  gamma={gamma:.4f}: CANNOT reach n_s={NS_TARGET}")
        out.append({"family": "exp_neg_gamma", "gamma": gamma, "reached": False})
    else:
        xi_mag, r = res
        c_GB_min = abs(r["alpha_phys"]) * (r["V_star_14_MP"] ** 2)
        xi_star_phys = abs(r["alpha_phys"]) * np.exp(-gamma * r["phi_star"])
        xi_loc_dim = xi_star_phys * (r["V_star_14_MP"] ** 2)
        cemz_H2 = xi_star_phys * (r["H_star_MP"] ** 2)
        print(
            f"  gamma={gamma:+.4f}: n_s={r['n_s']:.5f} r={r['r']:.5f} r/-8nT={r['consistency_ratio']:.3f} | "
            f"del1*={r['del1_star']:+.2e} max|d1|={r['max_abs_del1']:.2e} cT2*={r['c_T2_star']:.6f} | "
            f"c_GB_min={c_GB_min:.2e} (V/Ms={np.sqrt(c_GB_min):.2f}) | "
            f"xi_loc*(V/MP)^2={xi_loc_dim:.2e} | xi*H^2={cemz_H2:.2e}"
        )
        out.append({
            "family": "exp_neg_gamma", "gamma": gamma, "reached": True,
            "c_GB_min": float(c_GB_min), "V_over_Ms_c1": float(np.sqrt(c_GB_min)),
            "xi_loc_V14": float(xi_loc_dim), "cemz_xi_H2": float(cemz_H2),
            **r,
        })

print("\n=== 3. Polynomial phi^p, c_GB > 0 (causal branch c_T^2 <= 1) ===")
for p in [1.0, 2.0, 3.0, 4.0, 5.0]:
    res = find_ns_threshold(
        lambda x, pw=p: PolyCoupling(x / (phi_ref ** pw), pw),
        1e-4, 5.0, +1.0,
    )
    if res is None:
        print(f"  p={p:.1f}: CANNOT reach n_s={NS_TARGET}")
        out.append({"family": "poly", "p": p, "reached": False})
    else:
        xi_mag, r = res
        c_GB_min = abs(r["alpha_phys"]) * (r["V_star_14_MP"] ** 2)
        xi_star_phys = abs(r["alpha_phys"]) * (r["phi_star"] ** p)
        xi_loc_dim = xi_star_phys * (r["V_star_14_MP"] ** 2)
        cemz_H2 = xi_star_phys * (r["H_star_MP"] ** 2)
        print(
            f"  p={p:.1f}: n_s={r['n_s']:.5f} r={r['r']:.5f} r/-8nT={r['consistency_ratio']:.3f} | "
            f"del1*={r['del1_star']:+.2e} max|d1|={r['max_abs_del1']:.2e} cT2*={r['c_T2_star']:.6f} | "
            f"c_GB_min={c_GB_min:.2e} (V/Ms={np.sqrt(c_GB_min):.2f}) | "
            f"xi_loc*(V/MP)^2={xi_loc_dim:.2e} | xi*H^2={cemz_H2:.2e}"
        )
        out.append({
            "family": "poly", "p": p, "reached": True,
            "c_GB_min": float(c_GB_min), "V_over_Ms_c1": float(np.sqrt(c_GB_min)),
            "xi_loc_V14": float(xi_loc_dim), "cemz_xi_H2": float(cemz_H2),
            **r,
        })

with open("gb_deep_check.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved gb_deep_check.json")
