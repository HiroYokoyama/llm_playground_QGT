#!/usr/bin/env python3
"""
Wave 17 Agent 5 Ablation Runner.
Runs controlled one-at-a-time ablations at alpha_H = 3e-2, eta_back = 0.15
and measures 3-grid convergence orders + Richardson extrapolation.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from wave17_evap_ablation import solve_evap_mm_v17


CONFIGS = {
    "BASELINE_W16": dict(ko_mode="fixed", gauge_rate_mode="per_step", probe_mode="index", boundary_mode="w16"),
    "A1_ko_off": dict(ko_mode="off", gauge_rate_mode="per_step", probe_mode="index", boundary_mode="w16"),
    "A2_ko_dv2": dict(ko_mode="dv2", gauge_rate_mode="per_step", probe_mode="index", boundary_mode="w16"),
    "B1_gauge_phys": dict(ko_mode="fixed", gauge_rate_mode="phys", c_rate_limit_phys=6.25, probe_mode="index", boundary_mode="w16"),
    "B2_gauge_uncap": dict(ko_mode="fixed", gauge_rate_mode="uncapped", probe_mode="index", boundary_mode="w16"),
    "C1_probe_vlin": dict(ko_mode="fixed", gauge_rate_mode="per_step", probe_mode="v_linear", v_probe=48.0, boundary_mode="w16"),
    "C2_probe_vcub": dict(ko_mode="fixed", gauge_rate_mode="per_step", probe_mode="v_cubic", v_probe=48.0, boundary_mode="w16"),
    "D1_bnd_pc2": dict(ko_mode="fixed", gauge_rate_mode="per_step", probe_mode="index", boundary_mode="pc2"),
    "UPGRADED": dict(ko_mode="off", gauge_rate_mode="phys", c_rate_limit_phys=6.25, probe_mode="v_cubic", v_probe=48.0, boundary_mode="pc2"),
}


def run_one(args):
    name, nv, dut, mr, cfg = args
    kw = dict(
        N_v=nv, du_tilde_0=dut, max_rows=mr,
        alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
        ode_sub=16, tol=1e-10,
    )
    kw.update(cfg)
    r = solve_evap_mm_v17(**kw)
    r["config"] = name
    return r


def res_order(rc, rf):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (rc, rf)):
        return float("nan")
    return math.log2(rc / rf)


def conv_order(q2, q4, q8):
    if any(x is None or not math.isfinite(x) for x in (q2, q4, q8)):
        return float("nan")
    d1, d2 = abs(q4 - q2), abs(q8 - q4)
    if d1 < 1e-14 or d2 < 1e-14:
        return float("nan")
    return math.log2(d1 / d2)


def richardson(q4, q8, p_obs, p_nom=2.0):
    """Richardson extrapolation using observed order (clipped to [0.5, 4.0]) and nominal p=2."""
    if any(x is None or not math.isfinite(x) for x in (q4, q8)):
        return None
    diff = q8 - q4
    p_use = p_obs if (math.isfinite(p_obs) and 0.5 <= p_obs <= 4.0) else p_nom
    q_ext_obs = q8 + diff / (2.0 ** p_use - 1.0)
    err_obs = abs(diff) / (2.0 ** p_use - 1.0)
    q_ext_p2 = q8 + diff / 3.0
    err_p2 = abs(diff) / 3.0
    return {
        "q400": float(q4),
        "q800": float(q8),
        "p_obs": float(p_obs) if math.isfinite(p_obs) else None,
        "q_ext_obs": float(q_ext_obs),
        "err_obs": float(err_obs),
        "q_ext_p2": float(q_ext_p2),
        "err_p2": float(err_p2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fast", "full"], required=True)
    args = ap.parse_args()

    t0 = time.time()
    if args.stage == "fast":
        grids = [(200, 0.16, 500), (400, 0.08, 1000)]
        names = list(CONFIGS.keys())
        out_file = "wave17_ablation_fast.json"
    else:
        grids = [(200, 0.16, 500), (400, 0.08, 1000), (800, 0.04, 2000)]
        # Full 3-grid on distinct dynamical schemes + UPGRADED
        names = ["BASELINE_W16", "A1_ko_off", "A2_ko_dv2", "B1_gauge_phys", "C2_probe_vcub", "D1_bnd_pc2", "UPGRADED"]
        out_file = "wave17_ablation_full.json"

    jobs = [(name, nv, dut, mr, CONFIGS[name]) for name in names for (nv, dut, mr) in grids]
    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_one, jobs):
            results.append(r)
            print(
                f"{r['config']:14s} N={r['N_v']:3d} | "
                f"Bu={r['B_u_norm_med']:.3e} Bv={r['B_v_norm_med']:.3e} Bn={r['B_res_norm_med']:.3e} | "
                f"Ext(Bu={r['B_u_ext_med']:.2e},Bv={r['B_v_ext_med']:.2e}) Core(Bv={r['B_v_core_med']:.3f}) | "
                f"rmin={r['r_min']:.6f} rc={r['r_core_end']:.5f} mc={r['m_core_end']:.5f} Kc={r['K_core_end']:.5f} "
                f"AAH={r['A_ah_vprobe']:.4f} dc_max={r['dc_max']:.4f} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {}
    print("\n=== CONVERGENCE ORDERS ===")
    for name in names:
        sub = sorted([x for x in results if x["config"] == name], key=lambda x: x["N_v"])
        if len(sub) == 2:
            r2, r4 = sub
            s = {
                "p_Bu_24": res_order(r2["B_u_norm_med"], r4["B_u_norm_med"]),
                "p_Bv_24": res_order(r2["B_v_norm_med"], r4["B_v_norm_med"]),
                "p_Bn_24": res_order(r2["B_res_norm_med"], r4["B_res_norm_med"]),
                "p_Bu_ext_24": res_order(r2["B_u_ext_med"], r4["B_u_ext_med"]),
                "p_Bv_ext_24": res_order(r2["B_v_ext_med"], r4["B_v_ext_med"]),
                "p_Bv_u0_24": res_order(r2["B_v_u0_med"], r4["B_v_u0_med"]),
                "p_Bv_core_24": res_order(r2["B_v_core_med"], r4["B_v_core_med"]),
                "p_Bu_core_24": res_order(r2["B_u_core_med"], r4["B_u_core_med"]),
            }
            summary[name] = s
            print(
                f"{name:14s}: ALL p(Bu)={s['p_Bu_24']:.2f} p(Bv)={s['p_Bv_24']:.2f} p(Bn)={s['p_Bn_24']:.2f} | "
                f"EXT p(Bu)={s['p_Bu_ext_24']:.2f} p(Bv)={s['p_Bv_ext_24']:.2f} p(Bv@u0)={s['p_Bv_u0_24']:.2f} | "
                f"CORE p(Bu)={s['p_Bu_core_24']:.2f} p(Bv)={s['p_Bv_core_24']:.2f}"
            )
        else:
            r2, r4, r8 = sub
            s = {
                "p_Bu_24": res_order(r2["B_u_norm_med"], r4["B_u_norm_med"]),
                "p_Bu_48": res_order(r4["B_u_norm_med"], r8["B_u_norm_med"]),
                "p_Bv_24": res_order(r2["B_v_norm_med"], r4["B_v_norm_med"]),
                "p_Bv_48": res_order(r4["B_v_norm_med"], r8["B_v_norm_med"]),
                "p_Bn_24": res_order(r2["B_res_norm_med"], r4["B_res_norm_med"]),
                "p_Bn_48": res_order(r4["B_res_norm_med"], r8["B_res_norm_med"]),
                "p_Bu_ext_24": res_order(r2["B_u_ext_med"], r4["B_u_ext_med"]),
                "p_Bu_ext_48": res_order(r4["B_u_ext_med"], r8["B_u_ext_med"]),
                "p_Bv_ext_24": res_order(r2["B_v_ext_med"], r4["B_v_ext_med"]),
                "p_Bv_ext_48": res_order(r4["B_v_ext_med"], r8["B_v_ext_med"]),
                "p_Bn_ext_24": res_order(r2["B_n_ext_med"], r4["B_n_ext_med"]),
                "p_Bn_ext_48": res_order(r4["B_n_ext_med"], r8["B_n_ext_med"]),
                "p_Bv_u0_24": res_order(r2["B_v_u0_med"], r4["B_v_u0_med"]),
                "p_Bv_u0_48": res_order(r4["B_v_u0_med"], r8["B_v_u0_med"]),
                "p_Bu_core_24": res_order(r2["B_u_core_med"], r4["B_u_core_med"]),
                "p_Bu_core_48": res_order(r4["B_u_core_med"], r8["B_u_core_med"]),
                "p_Bv_core_24": res_order(r2["B_v_core_med"], r4["B_v_core_med"]),
                "p_Bv_core_48": res_order(r4["B_v_core_med"], r8["B_v_core_med"]),
                "p_r_min": conv_order(r2["r_min"], r4["r_min"], r8["r_min"]),
                "p_r_core": conv_order(r2["r_core_end"], r4["r_core_end"], r8["r_core_end"]),
                "p_m_core": conv_order(r2["m_core_end"], r4["m_core_end"], r8["m_core_end"]),
                "p_K_core": conv_order(r2["K_core_end"], r4["K_core_end"], r8["K_core_end"]),
                "p_A_AH_last": conv_order(r2["A_ah_last"], r4["A_ah_last"], r8["A_ah_last"]),
                "p_A_AH_vprobe": conv_order(r2["A_ah_vprobe"], r4["A_ah_vprobe"], r8["A_ah_vprobe"]),
            }
            s["richardson"] = {
                "r_min": richardson(r4["r_min"], r8["r_min"], s["p_r_min"]),
                "r_core": richardson(r4["r_core_end"], r8["r_core_end"], s["p_r_core"]),
                "m_core": richardson(r4["m_core_end"], r8["m_core_end"], s["p_m_core"]),
                "K_core": richardson(r4["K_core_end"], r8["K_core_end"], s["p_K_core"]),
                "A_AH_vprobe": richardson(r4["A_ah_vprobe"], r8["A_ah_vprobe"], s["p_A_AH_vprobe"]),
            }
            summary[name] = s
            print(
                f"{name:14s}: ALL p(Bu)=[{s['p_Bu_24']:.2f},{s['p_Bu_48']:.2f}] p(Bv)=[{s['p_Bv_24']:.2f},{s['p_Bv_48']:.2f}] p(Bn)=[{s['p_Bn_24']:.2f},{s['p_Bn_48']:.2f}] | "
                f"EXT p(Bu)=[{s['p_Bu_ext_24']:.2f},{s['p_Bu_ext_48']:.2f}] p(Bv)=[{s['p_Bv_ext_24']:.2f},{s['p_Bv_ext_48']:.2f}] | "
                f"p(rmin)={s['p_r_min']:.2f} p(rc)={s['p_r_core']:.2f} p(mc)={s['p_m_core']:.2f} p(Kc)={s['p_K_core']:.2f} p(AAH)={s['p_A_AH_vprobe']:.2f}"
            )

    out = {"runs": results, "summary": summary, "wall_s": time.time() - t0}
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_file} (wall={out['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
