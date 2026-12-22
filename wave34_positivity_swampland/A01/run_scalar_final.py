"""Finalize Wave 34 Track A1 Part 1 (Scalar-Graviton EFT) with n_basis=10, c_n5<=0, and save JSON/CSV."""
import json
import csv
import numpy as np
import scalar_graviton_bootstrap as sg


def main():
    sg.verify_null_constraints()

    # 1) Quadrature artifact check (W33-A8 uniform vs hybrid log-GL)
    quad_checks = []
    for mu_ir in [1e-2, 1e-3, 1e-4]:
        ex, unif, rel_unif = sg.uniform_quadrature_artifact_check(mu_ir, n_pts=128)
        p_h, w_h = sg.build_hybrid_log_quadrature(mu_ir)
        log_approx = float(np.sum(w_h))
        rel_log = abs(log_approx - ex) / ex
        quad_checks.append({
            "mu_ir_over_m_cut": mu_ir,
            "exact_ln": float(ex),
            "uniform_128": float(unif),
            "uniform_rel_err": float(rel_unif),
            "hybrid_n_pts": int(len(p_h)),
            "hybrid_log_gl": float(log_approx),
            "hybrid_rel_err": float(rel_log),
        })

    # 2) Analytic benchmark phi(p) = (1-p)^2
    analytic_bench = []
    for mu_ir in [1e-2, 1e-3, 1e-4]:
        b = sg.build_basis_and_integrals(mu_ir, n_basis=1)
        g2_b = -float(b["I_grav"][0] / b["I_g2"][0])
        analytic_bench.append({
            "mu_ir_over_m_cut": mu_ir,
            "I_grav": float(b["I_grav"][0]),
            "I_g2": float(b["I_g2"][0]),
            "g2_min": g2_b,
            "c2_op_min": 0.5 * g2_b,
        })

    # 3) Exact LP scaling across mu_IR/M_cut in {1e-2, 1e-3, 1e-4} (n_basis=10, c_n5 <= 0)
    ratios = [1e-2, 1e-3, 1e-4]
    scaling = []
    print("\n=== SCALAR-GRAVITON EXACT LP BOUND (n_basis=10, hybrid log-GL, c_n5 <= 0) ===")
    for mu_ir in ratios:
        r_no = sg.solve_g2_bound(mu_ir, use_null=False, subtract_g4=False, n_basis=10)
        r_nu = sg.solve_g2_bound(mu_ir, use_null=True, subtract_g4=False, n_basis=10)
        ln_val = float(np.log(1.0 / mu_ir))
        print(
            f"mu_IR/M_cut={mu_ir:.0e} (ln={ln_val:.4f}) | "
            f"no-null: {r_no['bound']:9.4f} (phi0={r_no['phi_0']:.3f}, viol={r_no['min_uv_violation']:+.1e}) | "
            f"n4+n5: {r_nu['bound']:9.4f} (phi0={r_nu['phi_0']:.3f}, viol={r_nu['min_uv_violation']:+.1e})"
        )
        scaling.append({
            "mu_ir_over_m_cut": mu_ir,
            "ln_m_cut_over_mu_ir": ln_val,
            "g2_min_no_null": r_no["bound"],
            "phi_0_no_null": r_no["phi_0"],
            "viol_no_null": r_no["min_uv_violation"],
            "g2_min_with_null": r_nu["bound"],
            "c2_op_min_with_null": 0.5 * r_nu["bound"],
            "phi_0_with_null": r_nu["phi_0"],
            "c_n4": r_nu["c_n4"],
            "c_n5": r_nu["c_n5"],
            "viol_with_null": r_nu["min_uv_violation"],
        })

    lns = np.array([r["ln_m_cut_over_mu_ir"] for r in scaling])
    fits = {}
    for key in ["g2_min_no_null", "g2_min_with_null"]:
        vals = np.array([r[key] for r in scaling])
        sl, ic = np.polyfit(lns, vals, 1)
        r2 = 1.0 - np.sum((vals - (sl * lns + ic))**2) / np.sum((vals - np.mean(vals))**2)
        fits[key] = {"slope": float(sl), "intercept": float(ic), "R2": float(r2)}
        print(f"Fit ({key}): g2_min = {sl:.4f} * ln(M_cut/mu_IR) + {ic:.4f}  (R^2={r2:.6f})")

    # Also asymptotic 2-point slope (1e-3 -> 1e-4) where phi(0) stabilizes at ~10.7
    sl_asym = (scaling[2]["g2_min_with_null"] - scaling[1]["g2_min_with_null"]) / (scaling[2]["ln_m_cut_over_mu_ir"] - scaling[1]["ln_m_cut_over_mu_ir"])
    print(f"Asymptotic slope (1e-3 -> 1e-4, with n4,n5): {sl_asym:.4f} (matches -phi(0)={-scaling[2]['phi_0_with_null']:.4f})")

    # 4) 2D island boundaries (g_2, g_3) across mu_IR/M_cut
    print("\n=== 2D ISLAND (g_2*M_P^2*M_cut^2, g_3*M_P^2*M_cut^4) WITH n_4, n_5 (n_basis=10) ===")
    island_rows = []
    for mu_ir in ratios:
        r_min = sg.solve_g2_bound(mu_ir, use_null=True, subtract_g4=False, n_basis=10)
        g2_min = r_min["bound"]
        g2_grid = np.unique(np.round(np.concatenate([
            np.linspace(g2_min + 2.0, 0.0, 4),
            np.array([0.0, 5.0, 10.0, 25.0, 50.0, 100.0]),
        ]), 2))
        for g2_v in g2_grid:
            lo = sg.solve_g3_given_g2(mu_ir, g2_v, use_null=True, direction="min", n_basis=10)
            hi = sg.solve_g3_given_g2(mu_ir, g2_v, use_null=True, direction="max", n_basis=10)
            if lo["success"] and hi["success"]:
                island_rows.append({
                    "mu_ir_over_m_cut": mu_ir,
                    "g2_MP2_Mcut2": float(g2_v),
                    "g3_min_MP2_Mcut4": lo["bound"],
                    "g3_max_MP2_Mcut4": hi["bound"],
                    "viol_lo": lo["min_uv_violation"],
                    "viol_hi": hi["min_uv_violation"],
                })
                if g2_v in [0.0, 10.0, 50.0, 100.0]:
                    print(
                        f"  mu={mu_ir:.0e}, g2={g2_v:6.1f} -> "
                        f"g3 in [{lo['bound']:10.3f}, {hi['bound']:10.3f}]  "
                        f"(viols={lo['min_uv_violation']:+.1e}, {hi['min_uv_violation']:+.1e})"
                    )

    dec = sg.solve_decoupling_bounds()
    print(f"\nExact non-gravitational decoupling bound (g_3*M_cut^2 / g_2): n4=[{dec['n4_only']['min']:.6f}, {dec['n4_only']['max']:.6f}]")

    out = {
        "convention": "M(s,t,u) = (1/M_P^2)(su/t + st/u + tu/s) + g_2(s^2+t^2+u^2) + g_3(stu) + g_4(s^2+t^2+u^2)^2 + ...; 8*pi*G_N = 1/M_P^2; g_2 = 2*c_2_op",
        "quadrature_artifact_check": quad_checks,
        "analytic_benchmark_1mp_sq": analytic_bench,
        "scaling": scaling,
        "log_fits": fits,
        "asymptotic_slope_1e3_to_1e4": float(sl_asym),
        "decoupling_g3_over_g2": dec,
        "island_2d": island_rows,
    }
    with open("scalar_graviton_results.json", "w") as f:
        json.dump(out, f, indent=2)
    with open("scalar_graviton_island.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(island_rows[0].keys()))
        w.writeheader()
        w.writerows(island_rows)
    print("Saved scalar_graviton_results.json and scalar_graviton_island.csv")


if __name__ == "__main__":
    main()
