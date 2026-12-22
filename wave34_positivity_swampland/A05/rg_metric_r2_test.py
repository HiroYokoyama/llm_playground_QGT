"""
Exact test of Realization (b): RG-improved Metric Singlet + R^2 UV-completion.
Uses the ACTUAL 2-loop RG-running lam_phi(mu) from rge_2loop.py with mu = phi (Jordan frame)
in the exact Einstein-frame single-field attractor potential:
  V_E(sigma) = (M_P^4 / (8 * (alpha + xi^2 / (2 * lam_phi(phi(sigma)))))) * (1 - exp(-sqrt(2/3) sigma/M_P))^2
where along the valley:
  phi^2 / M_P^2 = [ (Omega^2 - 1) * (xi / (2*alpha)) ] / [ lam_phi + xi^2 / (2*alpha) ]
  and Omega^2 = exp(sqrt(2/3) sigma / M_P).
Note: For alpha = 0 (pure Metric), Omega^2 - 1 = xi * phi^2 / M_P^2.
"""
import json
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from rge_2loop import M_P, PDG_MH, PDG_MT, PDG_ALPHAS, run_rge
from analyze_inflation import A_S_OBS, NS_LOW, NS_HIGH, R_MAX_BK18, compute_N_star_reheating, G_STAR_REH


def test_rg_metric_r2(lam_Hphi_thr=0.30, M_phi=1e3, lam_phi_thr=0.01, alpha_over_xi2_list=(0.0, 0.5, 1.0, 2.0, 5.0, 10.0)):
    # 1. Run exact 2-loop RGEs from Mt to M_P
    rge = run_rge(MH=PDG_MH, Mt=PDG_MT, alphas=PDG_ALPHAS,
                  M_phi=M_phi, lam_Hphi_thr=lam_Hphi_thr, lam_phi_thr=lam_phi_thr,
                  use_threshold_jump=False, max_step=0.05, n_points=800)
    assert rge["stable_to_MP"], f"Not stable for lam_Hphi={lam_Hphi_thr}"

    log_mu = np.log(rge["mu"])
    # Interpolate lam_phi(log mu) smoothly
    f_lamp = interp1d(log_mu, rge["lamp"], kind="cubic", fill_value="extrapolate")
    # Also compute d lam_phi / d ln mu numerically on the grid
    d_lamp_grid = np.gradient(rge["lamp"], log_mu)
    f_dlamp = interp1d(log_mu, d_lamp_grid, kind="cubic", fill_value="extrapolate")

    results = []
    a = np.sqrt(2.0 / 3.0)

    for c_alpha in alpha_over_xi2_list:
        # Solve for xi such that A_s = 2.10e-9 at self-consistent N_*
        def eval_for_xi(xi):
            alpha = c_alpha * xi**2

            def get_phi_and_lam(x):
                # x = sigma / M_P, Om2 = exp(a*x)
                Om2 = np.exp(a * x)
                dOm2 = Om2 - 1.0
                if c_alpha == 0.0:
                    phi_MP = np.sqrt(max(dOm2 / xi, 1e-30))
                    lp = float(f_lamp(np.log(max(phi_MP * M_P, M_phi))))
                    return phi_MP, max(lp, 1e-6), lp
                # Iterative fixed-point for phi^2(lp)
                lp = float(f_lamp(np.log(0.1 * M_P)))
                for _ in range(6):
                    phi2 = dOm2 * (xi / (2.0 * alpha)) / (lp + xi**2 / (2.0 * alpha))
                    phi_MP = np.sqrt(max(phi2, 1e-30))
                    mu_val = np.clip(phi_MP * M_P, M_phi, 0.99 * M_P)
                    lp_new = float(f_lamp(np.log(mu_val)))
                    lp_new = max(lp_new, 1e-6)
                    if abs(lp_new - lp) < 1e-8:
                        lp = lp_new
                        break
                    lp = lp_new
                return phi_MP, lp, lp

            def V_dimless(x):
                # V_E / M_P^4
                Om2 = np.exp(a * x)
                f = (1.0 - 1.0 / Om2)**2
                _, lp, _ = get_phi_and_lam(x)
                denom = 8.0 * (alpha + xi**2 / (2.0 * lp))
                return f / denom

            # Compute derivatives numerically with small step
            def sr_params(x):
                h = 1e-3
                v0 = V_dimless(x)
                vp = V_dimless(x + h)
                vm = V_dimless(x - h)
                d1 = (vp - vm) / (2.0 * h)
                d2 = (vp - 2.0 * v0 + vm) / (h**2)
                eps = 0.5 * (d1 / v0)**2
                eta = d2 / v0
                return v0, d1, eps, eta

            # Find x_end where eps = 1
            x_end = brentq(lambda x: sr_params(x)[2] - 1.0, 0.2, 3.0)

            # Integrate N(x) forward from x_end using simple RK/trapezoid grid
            x_grid = np.linspace(x_end, 10.0, 400)
            inv_d1 = np.zeros_like(x_grid)
            for i, xg in enumerate(x_grid):
                v0, d1, _, _ = sr_params(xg)
                inv_d1[i] = v0 / max(d1, 1e-30)
            N_grid = np.zeros_like(x_grid)
            N_grid[1:] = np.cumsum(0.5 * (inv_d1[:-1] + inv_d1[1:]) * np.diff(x_grid))
            f_x_of_N = interp1d(N_grid, x_grid, kind="linear", fill_value="extrapolate")

            N_target = 55.5
            for _ in range(8):
                x_star = float(f_x_of_N(N_target))
                v_s, _, e_s, et_s = sr_params(x_star)
                v_e = V_dimless(x_end)
                V_star = v_s * M_P**4
                V_end = v_e * M_P**4
                N_new, T_reh, _ = compute_N_star_reheating(V_star, V_end, T_reh=None, w_reh=0.0)
                if abs(N_new - N_target) < 1e-3:
                    N_target = N_new
                    break
                N_target = N_new

            ns = 1.0 - 6.0 * e_s + 2.0 * et_s
            r = 16.0 * e_s
            A_s = v_s / (24.0 * np.pi**2 * e_s)
            phi_s, lp_s, _ = get_phi_and_lam(x_star)
            return A_s, {
                "N_star": N_target, "ns": ns, "r": r,
                "V_star": V_star, "T_reh": T_reh,
                "phi_star_MP": phi_s, "lam_phi_star": lp_s,
                "alpha_r2": alpha, "x_star": x_star,
            }

        log_xi = brentq(lambda lx: np.log10(eval_for_xi(10.0**lx)[0]) - np.log10(A_S_OBS), 1.5, 5.5)
        xi = 10.0**log_xi
        _, info = eval_for_xi(xi)

        H_star = np.sqrt(info["V_star"] / (3.0 * M_P**2))
        V_star_q = info["V_star"]**0.25
        # Unitarity cutoff: Lambda_UV ~ M_P when alpha >= xi^2, else M_P / xi
        if c_alpha >= 1.0:
            Lambda_UV = M_P
        elif c_alpha == 0.0:
            Lambda_UV = M_P / xi
        else:
            Lambda_UV = M_P / xi * np.sqrt(1.0 + c_alpha)  # rough interpolation below unitarization threshold
            # Better: conservative M_P / xi unless c_alpha >= 1
            Lambda_UV = M_P / xi

        frac_r2 = info["alpha_r2"] / (info["alpha_r2"] + xi**2 / (2.0 * info["lam_phi_star"]))

        row = {
            "lam_Hphi_thr": float(lam_Hphi_thr),
            "alpha_over_xi2": float(c_alpha),
            "xi_phi": float(xi),
            "alpha_r2": float(info["alpha_r2"]),
            "r2_fraction_of_plateau": float(frac_r2),
            "M_scalaron_GeV": float(M_P / np.sqrt(6.0 * info["alpha_r2"])) if info["alpha_r2"] > 0 else None,
            "phi_star_over_MP": float(info["phi_star_MP"]),
            "lam_phi_star": float(info["lam_phi_star"]),
            "N_star": float(info["N_star"]),
            "ns": float(info["ns"]),
            "r": float(info["r"]),
            "V_star_1_4_GeV": float(V_star_q),
            "H_star_GeV": float(H_star),
            "Lambda_UV_GeV": float(Lambda_UV),
            "ns_pass": bool(NS_LOW <= info["ns"] <= NS_HIGH),
            "r_pass": bool(info["r"] < R_MAX_BK18),
            "unitarity_V_pass": bool(Lambda_UV > V_star_q),
            "unitarity_H_pass": bool(Lambda_UV > H_star),
        }
        results.append(row)
        print(f"  lamHp={lam_Hphi_thr:.2f}, a/xi^2={c_alpha:4.1f} (R2frac={frac_r2:.2f}): "
              f"xi={xi:.1e}, lp*={info['lam_phi_star']:.4f}, N*={info['N_star']:.2f}, "
              f"ns={info['ns']:.5f} ({'PASS' if row['ns_pass'] else 'FAIL'}), "
              f"r={info['r']:.4f}, V*1/4={V_star_q:.2e}, Lam_UV={Lambda_UV:.2e} "
              f"({'PASS' if row['unitarity_V_pass'] else 'FAIL'})")
    return results


if __name__ == "__main__":
    all_res = {}
    for lhp in [0.30, 0.35, 0.40]:
        print(f"\n=== RG-Improved Metric Singlet + R^2 (M_phi=1 TeV, lam_Hphi={lhp:.2f}) ===")
        all_res[f"lamHp_{lhp:.2f}"] = test_rg_metric_r2(lam_Hphi_thr=lhp, M_phi=1e3, lam_phi_thr=0.01)
    with open("rg_metric_r2_results.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print("\nSaved rg_metric_r2_results.json")
