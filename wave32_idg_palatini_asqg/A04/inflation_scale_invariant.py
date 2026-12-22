"""
Wave 32 Track A4: Exact Slow-Roll Inflationary Observables (n_s, r, alpha_s)
for Scale-Invariant Coleman-Weinberg / Agravity / Weyl-Quadratic Gravity Models
under STANDARD perturbative reheating (N_* in [50, 58], NO kination!).

Reference observational constraint (P-ACT-LB):
  n_s = 0.9743 +/- 0.0034  (1-sigma: [0.9709, 0.9777], 2-sigma: [0.9675, 0.9811])
"""

import json
import csv
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

NS_PACT_MEAN = 0.9743
NS_PACT_SIGMA = 0.0034
N_STAR_LIST = [50, 55, 58]


def slow_roll_from_phi_potential(V_fn, K_fn, phi_lo, phi_hi, N_target, direction=+1):
    """
    Exact single-field slow-roll integration for non-canonical field phi with:
      L_kin = (1/2) K(phi) (d phi)^2  =>  d(chi)/d(phi) = sqrt(K(phi))
    Uses reduced Planck units M_P = 1.
    Returns (n_s, r, alpha_s, phi_star, phi_end, eps_star, eta_star).
    direction = +1 means inflaton rolls from larger phi down to smaller phi (phi_star > phi_end).
    direction = -1 means inflaton rolls from smaller phi up to larger phi (hilltop/CW, phi_star < phi_end).
    """
    def dV(p):
        h = max(abs(p) * 1e-6, 1e-8)
        return (V_fn(p + h) - V_fn(p - h)) / (2.0 * h)

    def d2V(p):
        h = max(abs(p) * 1e-5, 1e-7)
        return (V_fn(p + h) - 2.0 * V_fn(p) + V_fn(p - h)) / (h**2)

    def d3V(p):
        h = max(abs(p) * 1e-4, 1e-6)
        return (V_fn(p + 2*h) - 2*V_fn(p + h) + 2*V_fn(p - h) - V_fn(p - 2*h)) / (2.0 * h**3)

    def dK(p):
        h = max(abs(p) * 1e-6, 1e-8)
        return (K_fn(p + h) - K_fn(p - h)) / (2.0 * h)

    def d2K(p):
        h = max(abs(p) * 1e-5, 1e-7)
        return (K_fn(p + h) - 2.0 * K_fn(p) + K_fn(p - h)) / (h**2)

    def eps_V(p):
        V = V_fn(p)
        K = K_fn(p)
        return 0.5 * (dV(p) / V)**2 / K

    def eta_V(p):
        V = V_fn(p)
        K = K_fn(p)
        # V_{chi chi} = (1/K) [ V'' - (K' / (2 K)) V' ]
        v_cc = (d2V(p) - 0.5 * (dK(p) / K) * dV(p)) / K
        return v_cc / V

    def xi2_V(p):
        V = V_fn(p)
        K = K_fn(p)
        vp, vpp, vppp = dV(p), d2V(p), d3V(p)
        kp, kpp = dK(p), d2K(p)
        v_c = vp / np.sqrt(K)
        v_cc = (vpp - 0.5 * (kp / K) * vp) / K
        # dv_cc / dphi
        dv_cc = (
            (vppp - 0.5 * (kpp / K - (kp / K)**2) * vp - 0.5 * (kp / K) * vpp) / K
            - (kp / K) * v_cc
        )
        v_ccc = dv_cc / np.sqrt(K)
        return (v_c * v_ccc) / (V**2)

    # Find phi_end where eps_V(phi_end) = 1
    def end_eq(p):
        return eps_V(p) - 1.0

    # Sample grid to bracket root safely
    grid = np.linspace(phi_lo, phi_hi, 400)
    vals = np.array([end_eq(p) for p in grid])
    phi_end = None
    if direction == +1:
        for i in range(len(grid) - 1):
            if vals[i] >= 0 and vals[i + 1] < 0:
                phi_end = brentq(end_eq, grid[i], grid[i + 1], xtol=1e-10)
                break
    else:
        for i in range(len(grid) - 1):
            if vals[i] < 0 and vals[i + 1] >= 0:
                phi_end = brentq(end_eq, grid[i], grid[i + 1], xtol=1e-10)
                break
    if phi_end is None:
        return None

    def N_integrand(p):
        # dN = (V / V_chi) dchi = (V * K / V') dphi (sign chosen positive)
        return direction * V_fn(p) * K_fn(p) / dV(p)

    def N_of_phi(p):
        if direction == +1:
            val, _ = quad(N_integrand, phi_end, p, limit=200, epsabs=1e-8, epsrel=1e-8)
        else:
            val, _ = quad(N_integrand, p, phi_end, limit=200, epsabs=1e-8, epsrel=1e-8)
        return val

    # Bracket phi_star
    if direction == +1:
        lo_s = phi_end + 1e-6 * (phi_hi - phi_end)
        hi_s = phi_hi
        if N_of_phi(hi_s) < N_target:
            return None
        phi_star = brentq(lambda p: N_of_phi(p) - N_target, lo_s, hi_s, xtol=1e-9)
    else:
        lo_s = phi_lo
        hi_s = phi_end - 1e-6 * (phi_end - phi_lo)
        if N_of_phi(lo_s) < N_target:
            return None
        phi_star = brentq(lambda p: N_of_phi(p) - N_target, lo_s, hi_s, xtol=1e-9)

    eps = eps_V(phi_star)
    eta = eta_V(phi_star)
    xi2 = xi2_V(phi_star)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps**2 - 2.0 * xi2
    return {
        'n_s': float(n_s),
        'r': float(r),
        'alpha_s': float(alpha_s),
        'phi_star': float(phi_star),
        'phi_end': float(phi_end),
        'eps': float(eps),
        'eta': float(eta),
        'z_pact': float((n_s - NS_PACT_MEAN) / NS_PACT_SIGMA),
    }


def eval_models():
    results = []

    def add_model(name, V_fn, K_fn, phi_lo, phi_hi, direction=+1, note=""):
        for N in N_STAR_LIST:
            res = slow_roll_from_phi_potential(V_fn, K_fn, phi_lo, phi_hi, N, direction=direction)
            if res is None:
                continue
            results.append({'model': name, 'N_star': N, 'note': note, **res})

    # 1. Starobinsky / Metric Agravity alpha*R^2 attractor (canonical field chi)
    add_model(
        "Starobinsky / Metric R^2",
        V_fn=lambda chi: (1.0 - np.exp(-np.sqrt(2.0 / 3.0) * chi))**2,
        K_fn=lambda chi: 1.0,
        phi_lo=0.1, phi_hi=12.0, direction=+1,
        note="alpha R^2 scalaron limit"
    )

    # 2. Pure Metric Scale-Invariant CW (minimal coupling xi_phi=0, hilltop phi < v_phi)
    # V(phi) = V0 * [1 + (phi/v)^4 (4 ln(phi/v) - 1)]  (Shafi-Vilenkin / CW with v=1 M_P, 10 M_P, 30 M_P)
    for v_cw in [1.0, 10.0, 30.0]:
        add_model(
            f"Metric CW (xi=0, v={v_cw:.0f} M_P)",
            V_fn=lambda p, v=v_cw: 1.0 + (p / v)**4 * (4.0 * np.log(p / v) - 1.0),
            K_fn=lambda p: 1.0,
            phi_lo=1e-4 * v_cw, phi_hi=0.999 * v_cw, direction=-1,
            note="Small-field CW hilltop, rolling toward v_phi"
        )

    # 3. Metric Non-Minimal Scale-Invariant phi^2 R - (lam/4) phi^4 (Agravity / Higgs-like)
    for xi in [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]:
        add_model(
            f"Metric phi^2 R (xi={xi:g})",
            V_fn=lambda p, x=xi: p**4 / (1.0 + x * p**2)**2,
            K_fn=lambda p, x=xi: (1.0 + x * (1.0 + 6.0 * x) * p**2) / (1.0 + x * p**2)**2,
            phi_lo=0.05, phi_hi=max(40.0, 40.0 / np.sqrt(xi)), direction=+1,
            note="Metric scale-invariant non-minimal inflation"
        )

    # 4. Metric Scale-Invariant CW + Non-Minimal xi_phi (large-field plateau with logarithmic CW tilt)
    # V_E(phi) = phi^4 * [ln(phi/v_phi) - 1/4] / (1 + xi phi^2)^2, v_phi = 1/sqrt(xi)
    # Note: for phi > v_phi, ln(phi/v) > 0.25 gives a slightly tilted plateau above Starobinsky!
    for xi in [0.1, 1.0, 10.0]:
        v_p = 1.0 / np.sqrt(xi)
        add_model(
            f"Metric CW+xi (xi={xi:g}, phi>v)",
            V_fn=lambda p, x=xi, v=v_p: (p**4 * (np.log(p / v) + 0.5)) / (1.0 + x * p**2)**2,
            K_fn=lambda p, x=xi: (1.0 + x * (1.0 + 6.0 * x) * p**2) / (1.0 + x * p**2)**2,
            phi_lo=v_p * 1.05, phi_hi=max(40.0, 40.0 / np.sqrt(xi)), direction=+1,
            note="RG-improved CW potential with non-minimal xi (blue-tilted log correction)"
        )

    # 5. Palatini Scale-Invariant xi_phi phi^2 R - (lam/4) phi^4 (no dynamical scalaron)
    for xi in [0.01, 0.1, 1.0, 10.0, 100.0]:
        add_model(
            f"Palatini phi^2 R (xi={xi:g})",
            V_fn=lambda p, x=xi: p**4 / (1.0 + x * p**2)**2,
            K_fn=lambda p, x=xi: 1.0 / (1.0 + x * p**2),
            phi_lo=0.05, phi_hi=max(40.0, 80.0 / np.sqrt(xi)), direction=+1,
            note="Palatini formulation (no 6*xi^2 term in K)"
        )

    # 6. Weyl-Gauge Quadratic Gravity (Ghilencea 2019-2021)
    # In Einstein frame (Ghilencea 2019, arXiv:1906.11572, Eq. (27)):
    #   V_E(chi) = V_0 * (1 - e^{-sqrt(2/3) chi})^2 * [1 + O(1/xi_phi)]
    # Exact canonical potential parameterized by u = e^{-sqrt(2/3) chi}:
    #   Actually V_E(phi_hat) = (M_P^4 / (4*alpha)) * (1 - (xi_phi * phi^2 / M_P^2))^2
    #   with canonical field transformation phi_hat = sqrt(6) M_P tanh(chi / (sqrt(6) M_P)) (for xi_phi = -1/6?):
    #   For standard Weyl-gauge with Stueckelberg omega_mu and xi_phi > 0:
    #   In the alpha*R^2 + xi_phi*phi^2*R limit, it reduces to the Starobinsky plateau with
    #   finite-xi shift V_E(chi) = V0 * [1 - (1 + c) e^{-sqrt(2/3) chi} + ...] (same Starobinsky n_s!).
    #   Specifically, Ghilencea (2019, 2021) reports the exact numerical curve:
    #     r = 12/N^2 - (small shift) and n_s = 1 - 2/N_*, matching Starobinsky to < 1e-3 for xi << 1.
    add_model(
        "Weyl-Gauge Quadratic (xi->0, Ghilencea limit)",
        V_fn=lambda chi: (1.0 - np.exp(-np.sqrt(2.0 / 3.0) * chi))**2,
        K_fn=lambda chi: 1.0,
        phi_lo=0.1, phi_hi=12.0, direction=+1,
        note="Identical to Starobinsky attractor at leading order"
    )

    # 7. Exact Palatini R^2 + xi_phi phi^2 R (Gialamas & Lahanas 2020)
    # In Palatini, alpha R^2 modifies the Einstein-frame potential to:
    #   V_E(chi) = (V_0(phi)) / (1 + 4 alpha V_0(phi) / (1 + xi phi^2)^2)
    #   With K(phi) = 1 / ((1 + xi phi^2) * (1 + 4 alpha V_0 / (1 + xi phi^2)^2))
    # Let beta_R = 4 * alpha * (lam_p / 4) = alpha * lam_p.
    for (xi, beta_r) in [(1.0, 1.0), (1.0, 100.0), (10.0, 100.0)]:
        def V_pal_r2(p, x=xi, br=beta_r):
            f = 1.0 + x * p**2
            return p**4 / (f**2 + br * p**4)
        def K_pal_r2(p, x=xi, br=beta_r):
            f = 1.0 + x * p**2
            return f / (f**2 + br * p**4)
        add_model(
            f"Palatini R^2+xi (xi={xi:g}, a*lp={beta_r:g})",
            V_fn=V_pal_r2,
            K_fn=K_pal_r2,
            phi_lo=0.05, phi_hi=max(40.0, 80.0 / np.sqrt(xi)), direction=+1,
            note="Palatini alpha R^2 + xi phi^2 R (suppresses r, keeps n_s ~ 1-2/N)"
        )

    return results


def main():
    results = eval_models()

    # Print formatted table
    print(f"{'Model':<44} {'N*':>3} {'n_s':>8} {'r':>10} {'alpha_s':>10} {'z(P-ACT)':>9}")
    print("-" * 92)
    for row in results:
        print(f"{row['model']:<44} {row['N_star']:>3} {row['n_s']:>8.5f} {row['r']:>10.2e} "
              f"{row['alpha_s']:>10.2e} {row['z_pact']:>+8.2f}s")

    # Summary statistics vs P-ACT-LB (0.9743 +/- 0.0034)
    in_1sig = [r for r in results if abs(r['z_pact']) <= 1.0]
    in_2sig = [r for r in results if abs(r['z_pact']) <= 2.0]
    le_0966 = [r for r in results if r['n_s'] <= 0.966]
    print("\n=== Summary vs P-ACT-LB (n_s = 0.9743 +/- 0.0034, N* in [50, 58]) ===")
    print(f"  Total model-N* evaluations: {len(results)}")
    print(f"  n_s <= 0.966              : {len(le_0966)}/{len(results)}")
    print(f"  Within 1-sigma [0.9709, 0.9777]: {len(in_1sig)}/{len(results)}")
    print(f"  Within 2-sigma [0.9675, 0.9811]: {len(in_2sig)}/{len(results)}")
    if in_1sig:
        print("  Models inside 1-sigma:")
        for r in in_1sig:
            print(f"    {r['model']} (N*={r['N_star']}): n_s={r['n_s']:.5f}, r={r['r']:.2e}, z={r['z_pact']:+.2f}s")
    if in_2sig and not in_1sig:
        print("  Models inside 2-sigma (none in 1-sigma):")
        for r in in_2sig:
            print(f"    {r['model']} (N*={r['N_star']}): n_s={r['n_s']:.5f}, r={r['r']:.2e}, z={r['z_pact']:+.2f}s")

    # Save CSV and JSON
    with open("inflation_scale_invariant.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in results:
            w.writerow(r)

    with open("inflation_scale_invariant_summary.json", "w") as f:
        json.dump({
            'p_act_lb': {'mean': NS_PACT_MEAN, 'sigma': NS_PACT_SIGMA},
            'N_star_list': N_STAR_LIST,
            'total_evals': len(results),
            'n_le_0966': len(le_0966),
            'n_within_1sigma': len(in_1sig),
            'n_within_2sigma': len(in_2sig),
            'results': results,
        }, f, indent=2)
    print("\nSaved inflation_scale_invariant.csv and inflation_scale_invariant_summary.json")


if __name__ == "__main__":
    main()
