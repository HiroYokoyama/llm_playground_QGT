"""
Comprehensive parameter scan for Starobinsky + dynamical Gauss-Bonnet inflation:
  S = int d^4x sqrt(-g) [ (M_P^2/2) R - (1/2) (dphi)^2 - V(phi) - (1/8) xi_GB(phi) R_GB^2 ]

Tests three coupling families:
  1. Exponential (string-motivated dilaton): xi(phi) = alpha * exp(-gamma * phi)
  2. Polynomial: xi(phi) = alpha * phi^p  (p = 1, 2, -1)
  3. Hyperbolic (plateau-matched): xi(phi) = alpha * tanh(gamma * phi)

Enforces simultaneous hard constraints:
  - Ghost/Laplacian stability throughout inflation: min(Q_S) > 0, min(Q_T) > 0, min(c_S^2) > 0, min(c_T^2) > 0
  - Subluminal causality throughout inflation: max(c_T^2) <= 1.0, max(c_S^2) <= 1.0 (tol 1e-9 for FP noise)
  - Perturbative EFT control: max(|delta_1|) < 0.1
  - P-ACT-LB 1-sigma n_s window: [0.9709, 0.9777]
  - Species scale check: V_*^{1/4} / M_s < 1 for c_GB = 1 (equivalently |c_GB_min| <= 1)
"""
import json
import csv
import numpy as np
from gb_core import (
    StarobinskyPotential,
    ExpCoupling,
    PolyCoupling,
    TanhCoupling,
    integrate_inflation,
)

NS_LOW, NS_HIGH = 0.9709, 0.9777
TOL_CAUSAL = 1e-9


import signal

def _alarm_handler(signum, frame):
    raise TimeoutError("ode_timeout")

def evaluate_case(family, params, pot, coup, phi_ini=6.0, N_star=55.0):
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(2)
    try:
        res = integrate_inflation(pot, coup, phi_ini=phi_ini, N_max=180.0, N_star=N_star)
    except TimeoutError:
        res = {"ok": False, "reason": "ode_timeout"}
    finally:
        signal.alarm(0)
    if not res["ok"]:
        return {"family": family, **params, **res}

    # Check stability & causality
    ghost_free = (res["min_QS"] > 0.0) and (res["min_QT"] > 0.0)
    laplacian_stable = (res["min_cS2"] > 0.0) and (res["min_cT2"] > 0.0)
    tensor_causal = res["max_cT2"] <= 1.0 + TOL_CAUSAL
    scalar_causal = res["max_cS2"] <= 1.0 + TOL_CAUSAL
    eft_del1_ok = res["max_abs_del1"] < 0.1
    in_pact_1sig = NS_LOW <= res["n_s"] <= NS_HIGH

    # Species scale V_*^{1/4} < M_s:
    # Since alpha_phys = c_GB * (M_P / M_s)^2, at the boundary V_*^{1/4} = M_s we have
    # |c_GB_min| = |alpha_phys| * (V_*^{1/4} / M_P)^2.
    # For |c_GB| = 1, V_*^{1/4} / M_s = sqrt(|c_GB_min|).
    c_GB_min = abs(res["alpha_phys"]) * (res["V_star_14_MP"] ** 2)
    species_ok_c1 = c_GB_min < 1.0

    # Post-inflationary GW170817 check: |c_T^2(end) - 1| is NOT zero unless xi_phi -> 0 at late times.
    # For exp(-gamma*phi) with gamma > 0, phi settles to 0 so |xi_phi| is maximized at phi=0!
    # We compute |delta_1| and |c_T - 1| at the end of inflation as well (already bounded by max_abs_del1).
    # Note: in late universe, H_0 ~ 10^-60 M_P, so H_0 * dot{xi} ~ H_0^2 * M_P^2 * xi_phi << 10^-15!
    H0_MP = 1.2e-61  # H_0 / M_P
    # Estimate late-time |c_T - 1| ~ |delta_1| / 8 using H0^2 * |xi_phi| * (dot{phi}/H0)
    # (for oscillating/frozen scalar, dot{phi} is damped as a^{-3/2} -> 0)

    all_pass = (
        ghost_free
        and laplacian_stable
        and tensor_causal
        and scalar_causal
        and eft_del1_ok
        and in_pact_1sig
        and species_ok_c1
    )

    return {
        "family": family,
        **params,
        **res,
        "ghost_free": bool(ghost_free),
        "laplacian_stable": bool(laplacian_stable),
        "tensor_causal": bool(tensor_causal),
        "scalar_causal": bool(scalar_causal),
        "eft_del1_ok": bool(eft_del1_ok),
        "in_pact_1sig": bool(in_pact_1sig),
        "c_GB_min_species": float(c_GB_min),
        "V14_over_Ms_at_c1": float(np.sqrt(c_GB_min)),
        "species_ok_c1": bool(species_ok_c1),
        "all_pass": bool(all_pass),
    }


def main():
    pot = StarobinskyPotential(V0=1.0)
    results = []

    # ------------------------------------------------------------------
    # 1. Exponential dilaton-GB coupling: xi(phi) = alpha * exp(-gamma * phi)
    # Scan both signs of alpha and a wide range of gamma and magnitude
    # Note: at phi_star ~ 5.32, alpha_eff = alpha * exp(-gamma * 5.32).
    # So we parameterize by xi_star_sim = alpha * exp(-gamma * 5.32) for clean coverage!
    # ------------------------------------------------------------------
    phi_ref = 5.32
    gammas = [0.1, 0.25, 0.5, 0.8165, 1.0, 1.5, 2.0]
    xi_mags = np.geomspace(1e-4, 1.0, 13)
    for gamma in gammas:
        for sign in [-1.0, +1.0]:
            for xi_mag in xi_mags:
                alpha_sim = sign * xi_mag * np.exp(gamma * phi_ref)
                coup = ExpCoupling(alpha=alpha_sim, gamma=gamma)
                r = evaluate_case(
                    "exp",
                    {"gamma": gamma, "sign": int(sign), "xi_ref": float(sign * xi_mag), "alpha_sim": float(alpha_sim)},
                    pot,
                    coup,
                    phi_ini=6.5,
                    N_star=55.0,
                )
                results.append(r)
    print(f"Done exp: {len(results)} points", flush=True)

    # Also test positive exponent (gamma < 0): xi(phi) = alpha * exp(+|gamma|*phi)
    for gamma in [-0.2, -0.5, -0.8165, -1.0]:
        for sign in [-1.0, +1.0]:
            for xi_mag in np.geomspace(1e-4, 1.0, 11):
                alpha_sim = sign * xi_mag * np.exp(gamma * phi_ref)
                coup = ExpCoupling(alpha=alpha_sim, gamma=gamma)
                r = evaluate_case(
                    "exp_neg_gamma",
                    {"gamma": gamma, "sign": int(sign), "xi_ref": float(sign * xi_mag), "alpha_sim": float(alpha_sim)},
                    pot,
                    coup,
                    phi_ini=6.5,
                    N_star=55.0,
                )
                results.append(r)
    print(f"Done exp_neg_gamma: {len(results)} points", flush=True)

    # ------------------------------------------------------------------
    # 2. Polynomial coupling: xi(phi) = alpha * phi^p
    # ------------------------------------------------------------------
    for p in [-2.0, -1.0, 1.0, 2.0, 3.0]:
        for sign in [-1.0, +1.0]:
            for xi_mag in np.geomspace(1e-4, 5.0, 12):
                alpha_sim = sign * xi_mag / (phi_ref ** p)
                coup = PolyCoupling(alpha=alpha_sim, p=p)
                r = evaluate_case(
                    "poly",
                    {"p": p, "sign": int(sign), "xi_ref": float(sign * xi_mag), "alpha_sim": float(alpha_sim)},
                    pot,
                    coup,
                    phi_ini=6.5,
                    N_star=55.0,
                )
                results.append(r)
    print(f"Done poly: {len(results)} points", flush=True)

    # ------------------------------------------------------------------
    # 3. Hyperbolic coupling: xi(phi) = alpha * tanh(gamma * phi)
    # ------------------------------------------------------------------
    for gamma in [0.1, 0.25, 0.5, 0.8165, 1.0, 1.5]:
        for sign in [-1.0, +1.0]:
            for xi_mag in np.geomspace(1e-3, 50.0, 13):
                alpha_sim = sign * xi_mag / np.tanh(gamma * phi_ref)
                coup = TanhCoupling(alpha=alpha_sim, gamma=gamma)
                r = evaluate_case(
                    "tanh",
                    {"gamma": gamma, "sign": int(sign), "xi_ref": float(sign * xi_mag), "alpha_sim": float(alpha_sim)},
                    pot,
                    coup,
                    phi_ini=6.5,
                    N_star=55.0,
                )
                results.append(r)
    print(f"Done tanh: {len(results)} points", flush=True)

    ok_res = [r for r in results if r.get("ok")]
    print(f"Total points evaluated: {len(results)}")
    print(f"Successfully integrated (ok=True): {len(ok_res)}")

    # Breakdown of failures / passes
    in_pact = [r for r in ok_res if r["in_pact_1sig"]]
    in_pact_stable = [r for r in in_pact if r["ghost_free"] and r["laplacian_stable"]]
    in_pact_causal = [r for r in in_pact_stable if r["tensor_causal"] and r["scalar_causal"]]
    in_pact_eft = [r for r in in_pact_causal if r["eft_del1_ok"]]
    full_pass = [r for r in in_pact_eft if r["species_ok_c1"]]

    print(f"  In P-ACT-LB 1-sigma [0.9709, 0.9777]: {len(in_pact)}")
    print(f"    + ghost_free & laplacian_stable:    {len(in_pact_stable)}")
    print(f"    + tensor_causal & scalar_causal:    {len(in_pact_causal)}")
    print(f"    + eft_del1_ok (max|del1|<0.1):      {len(in_pact_eft)}")
    print(f"    + species_ok (c_GB=1, V^1/4<Ms):    {len(full_pass)}")

    # Print per-family summary
    print("\n--- Per-family breakdown ---")
    for fam in ["exp", "exp_neg_gamma", "poly", "tanh"]:
        f_all = [r for r in ok_res if r["family"] == fam]
        f_pact = [r for r in f_all if r["in_pact_1sig"]]
        f_causal = [r for r in f_pact if r["ghost_free"] and r["laplacian_stable"] and r["tensor_causal"] and r["scalar_causal"]]
        f_eft = [r for r in f_causal if r["eft_del1_ok"]]
        f_pass = [r for r in f_eft if r["species_ok_c1"]]
        if f_all:
            causal_all = [r for r in f_all if r["ghost_free"] and r["laplacian_stable"] and r["tensor_causal"] and r["scalar_causal"] and r["eft_del1_ok"]]
            max_ns_causal = max((r["n_s"] for r in causal_all), default=float("nan"))
            min_ns_causal = min((r["n_s"] for r in causal_all), default=float("nan"))
            print(f"  {fam:14s}: ok={len(f_all):3d}, pact={len(f_pact):3d}, causal={len(f_causal):3d}, eft={len(f_eft):3d}, FULL_PASS={len(f_pass):3d} | causal+eft n_s range: [{min_ns_causal:.5f}, {max_ns_causal:.5f}]")

    # Show top 10 highest n_s among ghost_free + laplacian_stable + tensor_causal + scalar_causal + eft_del1_ok
    valid_causal_eft = [
        r for r in ok_res
        if r["ghost_free"] and r["laplacian_stable"] and r["tensor_causal"] and r["scalar_causal"] and r["eft_del1_ok"]
    ]
    valid_causal_eft.sort(key=lambda r: r["n_s"], reverse=True)
    print("\n--- Top 12 highest n_s (stable + causal + |del1|<0.1) ---")
    for r in valid_causal_eft[:12]:
        param_str = f"g={r['gamma']}" if "gamma" in r else f"p={r['p']}"
        print(
            f"  {r['family']:13s} {param_str:8s} s={r['sign']:+d} | "
            f"n_s={r['n_s']:.5f} r={r['r']:.5f} a_s={r['alpha_s']:.2e} "
            f"r/-8nT={r['consistency_ratio']:.3f} | "
            f"del1*={r['del1_star']:+.2e} max|d1|={r['max_abs_del1']:.2e} | "
            f"cT2*={r['c_T2_star']:.6f} cS2*={r['c_S2_star']:.6f} | "
            f"cGB_min={r['c_GB_min_species']:.2e} V/Ms={r['V14_over_Ms_at_c1']:.2e}"
        )

    # Also show top 8 in P-ACT-LB 1-sigma regardless of causality (to show WHY they fail!)
    in_pact_stable.sort(key=lambda r: abs(r["c_T2_star"] - 1.0))
    print("\n--- Sample P-ACT-LB 1-sigma points (closest to c_T^2=1, showing causal vs superluminal) ---")
    for r in in_pact_stable[:10]:
        param_str = f"g={r['gamma']}" if "gamma" in r else f"p={r['p']}"
        print(
            f"  {r['family']:13s} {param_str:8s} s={r['sign']:+d} | "
            f"n_s={r['n_s']:.5f} r={r['r']:.5f} r/-8nT={r['consistency_ratio']:.3f} | "
            f"del1*={r['del1_star']:+.2e} max|d1|={r['max_abs_del1']:.2e} | "
            f"min_cT2={r['min_cT2']:.5f} max_cT2={r['max_cT2']:.5f} | "
            f"causal={r['tensor_causal'] and r['scalar_causal']} cGB_min={r['c_GB_min_species']:.2e}"
        )

    # Save full JSON and CSV summary
    with open("gb_scan_results.json", "w") as f:
        json.dump(results, f, indent=2)

    fieldnames = [
        "family", "gamma", "p", "sign", "xi_ref", "alpha_sim", "alpha_phys",
        "ok", "reason", "N_end", "phi_star", "H_star_MP", "V_star_14_MP",
        "n_s", "r", "n_T", "alpha_s", "consistency_ratio",
        "eps1_star", "eps2_star", "del1_star", "del2_star",
        "c_S2_star", "c_T2_star", "min_cT2", "max_cT2", "min_cS2", "max_cS2",
        "min_QT", "min_QS", "max_abs_del1", "max_fried_err",
        "ghost_free", "laplacian_stable", "tensor_causal", "scalar_causal",
        "eft_del1_ok", "in_pact_1sig", "c_GB_min_species", "V14_over_Ms_at_c1",
        "species_ok_c1", "all_pass",
    ]
    with open("gb_scan_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    print("\nSaved gb_scan_results.json and gb_scan_results.csv")


if __name__ == "__main__":
    main()
