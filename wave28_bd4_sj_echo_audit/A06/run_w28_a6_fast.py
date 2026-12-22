"""
Wave 28 Track A6 (ICSF-HTN) — Fast Multi-Seed Runner with Spacelike Commutator Leak Diagnostic.
Runs 3 seeds at N=1500 and 2 seeds at N=2000 with incremental JSON/CSV saving.
"""

import json
import csv
import time
import math
import numpy as np
from scipy import linalg

from run_w28_a6 import (
    sprinkle_4d_diamond,
    build_causal_and_link_matrices,
    compute_sj_eigensystem,
    construct_truncated_sj,
    sorkin_entropy,
    partition_subdiamonds,
    partition_boundary_wedges,
    check_disjointness,
    compute_tripartite,
    compute_area_law,
)


def spacelike_leak(D: np.ndarray, regs: list) -> dict:
    """Measure violation of spacelike microcausality [phi(x), phi(y)] = i*D(x,y) = 0 for x in A, y in B."""
    A, B, C = regs
    diag_norm = (
        np.linalg.norm(D[np.ix_(A, A)], "fro")
        + np.linalg.norm(D[np.ix_(B, B)], "fro")
        + np.linalg.norm(D[np.ix_(C, C)], "fro")
    ) / 3.0
    off_ab = np.linalg.norm(D[np.ix_(A, B)], "fro")
    off_bc = np.linalg.norm(D[np.ix_(B, C)], "fro")
    off_ac = np.linalg.norm(D[np.ix_(A, C)], "fro")
    off_mean = (off_ab + off_bc + off_ac) / 3.0
    rel_leak = float(off_mean / diag_norm) if diag_norm > 0 else 0.0
    return {
        "diag_fro_mean": float(diag_norm),
        "off_fro_mean": float(off_mean),
        "rel_leak": rel_leak,
        "max_abs_off": float(
            max(
                np.max(np.abs(D[np.ix_(A, B)])) if len(A) and len(B) else 0.0,
                np.max(np.abs(D[np.ix_(B, C)])) if len(B) and len(C) else 0.0,
                np.max(np.abs(D[np.ix_(A, C)])) if len(A) and len(C) else 0.0,
            )
        ),
    }


def main():
    t0_all = time.time()
    configs = [
        {"N": 1500, "seeds": [101, 102, 103]},
        {"N": 2000, "seeds": [201, 202]},
    ]
    fracs = [0.00, 0.005, 0.01, 0.02]
    area_radii = (0.35, 0.44, 0.52, 0.60, 0.68)

    all_results = []
    csv_rows = []
    area_csv_rows = []

    for cfg in configs:
        N = cfg["N"]
        for seed in cfg["seeds"]:
            t_start = time.time()
            pts = sprinkle_4d_diamond(N, L=1.0, seed=seed)
            C, L = build_causal_and_link_matrices(pts)
            n_causal = int(np.sum(C))
            n_links = int(np.sum(L))
            t_cl = time.time() - t_start

            t_eig0 = time.time()
            evals, evecs = compute_sj_eigensystem(L)
            t_eig = time.time() - t_eig0

            reg_defs = {
                "subdiamond_large": partition_subdiamonds(pts, R_c=0.55, h=0.44),
                "subdiamond_inner": partition_subdiamonds(pts, R_c=0.48, h=0.39),
                "boundary_wedges": partition_boundary_wedges(pts, r_min=0.62, t_half=0.14, half_angle_deg=42.0),
            }
            disjoint_checks = {}
            for rname, regs in reg_defs.items():
                set_ov, causal_ov = check_disjointness(C, regs)
                disjoint_checks[rname] = {
                    "sizes": [int(len(r)) for r in regs],
                    "set_overlap": set_ov,
                    "causal_pairs": causal_ov,
                }
                assert set_ov == 0 and causal_ov == 0

            seed_res = {
                "N": N,
                "seed": seed,
                "n_causal_pairs": n_causal,
                "n_links": n_links,
                "time_causal_link_s": round(t_cl, 3),
                "time_eigh_s": round(t_eig, 3),
                "disjoint_checks": disjoint_checks,
                "cutoffs": {},
            }

            print(f"\n=== N={N}, seed={seed} | links={n_links} | cl={t_cl:.2f}s | eigh={t_eig:.2f}s ===", flush=True)
            for rname, chk in disjoint_checks.items():
                print(f"  {rname}: sizes={chk['sizes']} (set_ov={chk['set_overlap']}, causal_ov={chk['causal_pairs']})", flush=True)

            for f in fracs:
                R, D, sj_info = construct_truncated_sj(evals, evecs, f)
                reg_out = {}
                for rname, regs in reg_defs.items():
                    tri = compute_tripartite(R, D, regs)
                    leak = spacelike_leak(D, regs)
                    tri["spacelike_leak"] = leak
                    reg_out[rname] = tri
                    csv_rows.append({
                        "N": N, "seed": seed, "frac": f, "region": rname,
                        "n_pos_modes": sj_info["n_pos_modes"],
                        "nA": tri["sizes"][0], "nB": tri["sizes"][1], "nC": tri["sizes"][2],
                        "SA": round(tri["SA"], 6), "SB": round(tri["SB"], 6), "SC": round(tri["SC"], 6),
                        "SAB": round(tri["SAB"], 6), "SBC": round(tri["SBC"], 6), "SAC": round(tri["SAC"], 6),
                        "SABC": round(tri["SABC"], 6),
                        "I_AB": round(tri["I_AB"], 6), "I_BC": round(tri["I_BC"], 6), "I_AC": round(tri["I_AC"], 6),
                        "I_A_BC": round(tri["I_A_BC"], 6),
                        "SSA_min": round(tri["SSA_min"], 6),
                        "I3": round(tri["I3"], 6),
                        "rel_leak": round(leak["rel_leak"], 6),
                        "MMI_pass": int(tri["MMI_pass"]),
                        "SSA_pass": int(tri["SSA_pass"]),
                    })

                area = compute_area_law(pts, R, D, N, radii=area_radii)
                area_csv_rows.append({
                    "N": N, "seed": seed, "frac": f,
                    "n_pos_modes": sj_info["n_pos_modes"],
                    "rho": round(area["rho"], 4), "lp": round(area["lp"], 6),
                    "gamma": round(area["gamma"], 4), "gamma_r2": round(area["gamma_r2"], 4),
                    "alpha_vs_area": round(area["alpha_vs_area"], 4),
                    "beta_vs_vol": round(area["beta_vs_vol"], 4),
                    "s_area_slope": round(area["s_area_slope"], 5),
                    "chi_eff_CG_slope": round(area["chi_eff_CG_slope"], 4),
                    "chi_eff_CG_median": round(area["chi_eff_CG_median"], 4),
                })

                seed_res["cutoffs"][str(f)] = {
                    "sj_info": sj_info,
                    "regions": reg_out,
                    "area_law": area,
                }
                sd = reg_out["subdiamond_large"]
                si = reg_out["subdiamond_inner"]
                bw = reg_out["boundary_wedges"]
                print(
                    f"  f={f:5.3f} | modes={sj_info['n_pos_modes']:4d} | "
                    f"L:{sd['I3']:+.5f}({'P' if sd['MMI_pass'] else 'F'},lk={sd['spacelike_leak']['rel_leak']:.3f}) | "
                    f"I:{si['I3']:+.5f}({'P' if si['MMI_pass'] else 'F'},ssa={si['SSA_min']:+.3f}) | "
                    f"W:{bw['I3']:+.5f}({'P' if bw['MMI_pass'] else 'F'},ssa={bw['SSA_min']:+.3f}) | "
                    f"gam={area['gamma']:.3f} chi={area['chi_eff_CG_slope']:.2f}",
                    flush=True,
                )

            all_results.append(seed_res)
            # Incremental save after every seed
            with open("w28_a6_results.json", "w") as fp:
                json.dump(all_results, fp, indent=2)
            with open("w28_a6_mmi_summary.csv", "w", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)
            with open("w28_a6_area_law.csv", "w", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(area_csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(area_csv_rows)

    print(f"\nALL DONE in {time.time() - t0_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
