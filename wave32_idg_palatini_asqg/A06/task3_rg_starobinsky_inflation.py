import json
import csv
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

# Observational targets
NS_PACTLB = 0.9743
NS_PACTLB_ERR = 0.0034
NS_PLANCK18 = 0.9649
NS_PLANCK18_ERR = 0.0042
SIGMA_R_LITEBIRD = 0.0010
SIGMA_R_CMBS4 = 0.0007

# ==============================================================================
# Exact parametric Einstein-frame conversion for f(R) (in units M_P = 1)
#   f(R) = 0.5 * R + 0.5 * alpha_R(R) * R^2
#   chi = f'(R), phi = sqrt(3/2) * ln(2 * f'(R))
#   V(R) = 0.25 * (R * f'(R) - f(R)) / f'(R)^2
# Using dimensionless rescaled curvature x = R / R_0 where alpha_0 * R_0 = 1.
# ==============================================================================

def f_and_V_powerlaw(x, delta=0.0, alpha0=1.0):
    """
    Power-law RG-improved Starobinsky:
      f(R) = 0.5 * R + 0.5 * alpha0 * R_0^delta * R^{2 - delta}
    In dimensionless variable x = R / R_0 with R_0 = 1 / alpha0 (so alpha0*R_0 = 1):
      2 * f'(R) = 1 + (2 - delta) * x^{1 - delta}
      V(x) = [0.5 * (1 - delta) * x^{2 - delta}] / [1 + (2 - delta) * x^{1 - delta}]^2
    Note: normalized by overall constant 1/(4*alpha0), which cancels in slow-roll!
    """
    # Avoid x <= 0
    fp2 = 1.0 + (2.0 - delta) * x**(1.0 - delta)
    phi = np.sqrt(1.5) * np.log(fp2)
    V = (1.0 - delta) * (x**(2.0 - delta)) / (fp2**2)
    return phi, V

def f_and_V_log(x, c_R=0.0):
    """
    Logarithmic RG-improved Starobinsky (1-loop / IR-FRG regime):
      f(R) = 0.5 * R + 0.5 * alpha0 * [1 + c_R * ln(x)] * R^2
    In dimensionless variable x = R / R_0 with alpha0 * R_0 = 1:
      2 * f'(R) = 1 + x * [2 + c_R * (2 * ln(x) + 1)]
      2 * (R f'(R) - f(R)) = x^2 * [1 + c_R * (ln(x) + 1)]
      V(x) = [x^2 * (1 + c_R * (ln(x) + 1))] / (2 * f'(R))^2
    """
    lx = np.log(x)
    eff_a = 1.0 + c_R * lx
    fp2 = 1.0 + x * (2.0 * eff_a + c_R)
    phi = np.sqrt(1.5) * np.log(fp2)
    V = (x**2 * (eff_a + c_R)) / (fp2**2)
    return phi, V

def compute_observables(phi_arr, V_arr, N_targets=(50.0, 54.0, 58.0)):
    # Ensure strictly increasing phi and positive V
    mask = np.isfinite(phi_arr) & np.isfinite(V_arr) & (V_arr > 0)
    phi = phi_arr[mask]
    V = V_arr[mask]
    if len(phi) < 200 or np.any(np.diff(phi) <= 0):
        return None

    # Compute numerical derivatives with respect to phi using gradient (non-uniform grid)
    dV = np.gradient(V, phi, edge_order=2)
    d2V = np.gradient(dV, phi, edge_order=2)
    d3V = np.gradient(d2V, phi, edge_order=2)

    eps = 0.5 * (dV / V)**2
    eta = d2V / V
    xi2 = (dV * d3V) / (V**2)

    # Locate phi_end: where eps crosses 1 from above (starting at small phi)
    # In Starobinsky, eps > 1 for phi < phi_end and eps < 1 for phi > phi_end
    idx_cross = None
    for i in range(len(eps) - 1):
        if eps[i] >= 1.0 and eps[i + 1] < 1.0:
            idx_cross = i
            break
    if idx_cross is None:
        return None

    # Restrict to inflationary branch phi >= phi_end where dV > 0 (or find maximum of V if turnover occurs)
    phi_inf = phi[idx_cross:]
    V_inf = V[idx_cross:]
    eps_inf = eps[idx_cross:]
    eta_inf = eta[idx_cross:]
    xi2_inf = xi2[idx_cross:]
    dV_inf = dV[idx_cross:]

    # Stop at potential turnover if dV turns negative (happens for delta > 0!)
    turn_idx = np.where(dV_inf <= 0)[0]
    if len(turn_idx) > 0:
        cut = turn_idx[0]
        if cut < 50:
            return None
        phi_inf = phi_inf[:cut]
        V_inf = V_inf[:cut]
        eps_inf = eps_inf[:cut]
        eta_inf = eta_inf[:cut]
        xi2_inf = xi2_inf[:cut]

    # Exact e-folds N(phi) = int_{phi_end}^{phi} dphi / sqrt(2 * eps)
    integrand = 1.0 / np.sqrt(np.maximum(2.0 * eps_inf, 1e-30))
    N_arr = np.concatenate([[0.0], cumulative_trapezoid(integrand, phi_inf)])

    N_max = float(N_arr[-1])
    out = {"N_max": N_max, "obs": {}}
    for Nt in N_targets:
        if Nt > N_max:
            out["obs"][f"N{int(Nt)}"] = None
            continue
        eps_star = float(interp1d(N_arr, eps_inf, kind='linear')(Nt))
        eta_star = float(interp1d(N_arr, eta_inf, kind='linear')(Nt))
        xi2_star = float(interp1d(N_arr, xi2_inf, kind='linear')(Nt))
        phi_star = float(interp1d(N_arr, phi_inf, kind='linear')(Nt))

        ns = 1.0 - 6.0 * eps_star + 2.0 * eta_star
        r = 16.0 * eps_star
        alpha_s = 16.0 * eps_star * eta_star - 24.0 * eps_star**2 - 2.0 * xi2_star
        pull_pactlb = (ns - NS_PACTLB) / NS_PACTLB_ERR

        out["obs"][f"N{int(Nt)}"] = {
            "phi_star_MP": phi_star,
            "epsilon_V": eps_star,
            "eta_V": eta_star,
            "n_s": ns,
            "r": r,
            "alpha_s": alpha_s,
            "pull_PACTLB_sigma": pull_pactlb,
            "within_1sigma_PACTLB": bool(abs(pull_pactlb) <= 1.0),
            "within_2sigma_PACTLB": bool(abs(pull_pactlb) <= 2.0),
        }
    return out

def main():
    # High-resolution log-spaced curvature grid x = R / R_0
    x_grid = np.geomspace(0.05, 1e6, 20000)

    # 1. Pure Starobinsky baseline (delta = 0)
    phi0, V0 = f_and_V_powerlaw(x_grid, delta=0.0)
    base = compute_observables(phi0, V0, N_targets=(50.0, 54.0, 58.0))

    # 2. Power-law ASQG scan: f(R) = R/2 + (alpha0/2) R_0^delta R^{2-delta}
    deltas = [-0.04, -0.03, -0.025, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.03]
    pl_results = []
    for d in deltas:
        phi, V = f_and_V_powerlaw(x_grid, delta=d)
        res = compute_observables(phi, V, N_targets=(50.0, 54.0, 58.0))
        pl_results.append({"delta": d, "result": res})

    # 3. Logarithmic IR-FRG scan: alpha_R(R) = alpha0 * (1 + c_R * ln(R/R_0))
    c_Rs = [-0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03]
    log_results = []
    for c in c_Rs:
        phi, V = f_and_V_log(x_grid, c_R=c)
        res = compute_observables(phi, V, N_targets=(50.0, 54.0, 58.0))
        log_results.append({"c_R": c, "result": res})

    output = {
        "targets": {
            "P_ACT_LB_ns": NS_PACTLB,
            "P_ACT_LB_ns_err": NS_PACTLB_ERR,
            "Planck18_ns": NS_PLANCK18,
            "Planck18_ns_err": NS_PLANCK18_ERR,
            "LiteBIRD_sigma_r": SIGMA_R_LITEBIRD,
            "CMBS4_sigma_r": SIGMA_R_CMBS4,
        },
        "pure_starobinsky": base,
        "powerlaw_ASQG_scan": pl_results,
        "log_FRG_scan": log_results,
    }

    with open("task3_results.json", "w") as f:
        json.dump(output, f, indent=2)

    with open("task3_powerlaw_scan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delta", "N_star", "n_s", "r", "alpha_s", "pull_PACTLB_sigma", "within_1sigma"])
        for row in pl_results:
            d = row["delta"]
            res = row["result"]
            if res is None:
                continue
            for key in ["N50", "N54", "N58"]:
                o = res["obs"][key]
                if o is None:
                    continue
                w.writerow([f"{d:+.4f}", key[1:], f"{o['n_s']:.6f}", f"{o['r']:.6f}",
                            f"{o['alpha_s']:.6e}", f"{o['pull_PACTLB_sigma']:+.2f}", o["within_1sigma_PACTLB"]])

    print("=== PURE STAROBINSKY BASELINE (delta = 0) ===")
    for key in ["N50", "N54", "N58"]:
        o = base["obs"][key]
        print(f"  N*={key[1:]}: n_s={o['n_s']:.5f}, r={o['r']:.5f}, alpha_s={o['alpha_s']:.2e}, P-ACT-LB pull={o['pull_PACTLB_sigma']:+.2f} sigma")

    print("\n=== POWER-LAW ASQG SCAN f(R) ~ R + R^{2-delta} (N* = 54) ===")
    for row in pl_results:
        d = row["delta"]
        res = row["result"]
        if res is None or res["obs"]["N54"] is None:
            print(f"  delta={d:+.4f}: NO VALID N*=54 (N_max={res['N_max'] if res else 0:.1f})")
            continue
        o = res["obs"]["N54"]
        print(f"  delta={d:+.4f} | n_s={o['n_s']:.5f} | r={o['r']:.5f} | alpha_s={o['alpha_s']:.2e} | pull={o['pull_PACTLB_sigma']:+.2f} sigma | 1sig={o['within_1sigma_PACTLB']}")

    print("\n=== LOG-RUNNING IR-FRG SCAN alpha_R(R) = alpha0*(1 + c_R*ln(R/R0)) (N* = 54) ===")
    for row in log_results:
        c = row["c_R"]
        res = row["result"]
        if res is None or res["obs"]["N54"] is None:
            print(f"  c_R={c:+.4f}: NO VALID N*=54")
            continue
        o = res["obs"]["N54"]
        print(f"  c_R={c:+.4f} | n_s={o['n_s']:.5f} | r={o['r']:.5f} | alpha_s={o['alpha_s']:.2e} | pull={o['pull_PACTLB_sigma']:+.2f} sigma | 1sig={o['within_1sigma_PACTLB']}")

if __name__ == "__main__":
    main()
