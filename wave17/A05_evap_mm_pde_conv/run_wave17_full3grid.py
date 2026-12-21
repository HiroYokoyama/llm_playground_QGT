#!/usr/bin/env python3
"""
Wave 17 Agent 5: Full 3-grid (N_v = 200, 400, 800) convergence verification
for the cleanest upgraded schemes (UPGRADED_KO_OFF and UPGRADED_KO_DV2)
at strong flux alpha_H = 3e-2, eta_back = 0.15, fixed physical v_probe = 48.0.
"""
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from wave17_evap_ablation import solve_evap_mm_v17


SCHEMES = {
    "UPGRADED_KO_OFF": dict(
        ko_mode="off",
        gauge_rate_mode="phys",
        c_rate_limit_phys=6.25,
        probe_mode="v_cubic",
        v_probe=48.0,
        boundary_mode="pc2",
    ),
    "UPGRADED_KO_DV2": dict(
        ko_mode="dv2",
        gauge_rate_mode="phys",
        c_rate_limit_phys=6.25,
        probe_mode="v_cubic",
        v_probe=48.0,
        boundary_mode="pc2",
    ),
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
    if any(x is None or not math.isfinite(x) for x in (q4, q8)):
        return None
    diff = q8 - q4
    p_use = p_obs if (math.isfinite(p_obs) and 0.5 <= p_obs <= 4.0) else p_nom
    err_obs = abs(diff) / (2.0 ** p_use - 1.0)
    err_p2 = abs(diff) / 3.0
    return {
        "q400": float(q4),
        "q800": float(q8),
        "p_obs": float(p_obs) if math.isfinite(p_obs) else None,
        "q_ext_obs": float(q8 + diff / (2.0 ** p_use - 1.0)),
        "err_obs": float(err_obs),
        "q_ext_p2": float(q8 + diff / 3.0),
        "err_p2": float(err_p2),
    }


def main():
    t0 = time.time()
    grids = [(200, 0.16, 500), (400, 0.08, 1000), (800, 0.04, 2000)]
    jobs = [(name, nv, dut, mr, SCHEMES[name]) for (nv, dut, mr) in grids for name in SCHEMES]

    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_one, jobs):
            results.append(r)
            print(
                f"{r['config']:16s} N={r['N_v']:3d} | "
                f"Bu={r['B_u_norm_med']:.3e} Bv={r['B_v_norm_med']:.3e} Bn={r['B_res_norm_med']:.3e} | "
                f"Ext(Bu={r['B_u_ext_med']:.3e},Bv={r['B_v_ext_med']:.3e},Bn={r['B_n_ext_med']:.3e}) "
                f"Core(Bv={r['B_v_core_med']:.4f}) Bv@u0={r['B_v_u0_med']:.3e} | "
                f"rmin={r['r_min']:.6f} rc={r['r_core_end']:.6f} mc={r['m_core_end']:.6f} Kc={r['K_core_end']:.6f} "
                f"AAH={r['A_ah_vprobe']:.5f} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {}
    print("\n=== 3-GRID CONVERGENCE ORDERS & RICHARDSON EXTRAPOLATION ===")
    for name in SCHEMES:
        sub = sorted([x for x in results if x["config"] == name], key=lambda x: x["N_v"])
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
            "p_Bv_core_24": res_order(r2["B_v_core_med"], r4["B_v_core_med"]),
            "p_Bv_core_48": res_order(r4["B_v_core_med"], r8["B_v_core_med"]),
            "p_Bu_core_24": res_order(r2["B_u_core_med"], r4["B_u_core_med"]),
            "p_Bu_core_48": res_order(r4["B_u_core_med"], r8["B_u_core_med"]),
            "p_r_min": conv_order(r2["r_min"], r4["r_min"], r8["r_min"]),
            "p_r_core": conv_order(r2["r_core_end"], r4["r_core_end"], r8["r_core_end"]),
            "p_m_core": conv_order(r2["m_core_end"], r4["m_core_end"], r8["m_core_end"]),
            "p_K_core": conv_order(r2["K_core_end"], r4["K_core_end"], r8["K_core_end"]),
            "p_A_AH_vprobe": conv_order(r2["A_ah_vprobe"], r4["A_ah_vprobe"], r8["A_ah_vprobe"]),
            "p_A_AH_last": conv_order(r2["A_ah_last"], r4["A_ah_last"], r8["A_ah_last"]),
        }
        s["richardson"] = {
            "r_min": richardson(r4["r_min"], r8["r_min"], s["p_r_min"]),
            "r_core": richardson(r4["r_core_end"], r8["r_core_end"], s["p_r_core"]),
            "m_core": richardson(r4["m_core_end"], r8["m_core_end"], s["p_m_core"]),
            "K_core": richardson(r4["K_core_end"], r8["K_core_end"], s["p_K_core"]),
            "A_AH_vprobe": richardson(r4["A_ah_vprobe"], r8["A_ah_vprobe"], s["p_A_AH_vprobe"]),
        }
        summary[name] = s
        print(f"\n[{name}]")
        print(f"  Global Bianchi : p(Bu)=[{s['p_Bu_24']:.2f}, {s['p_Bu_48']:.2f}]  p(Bv)=[{s['p_Bv_24']:.2f}, {s['p_Bv_48']:.2f}]  p(Bn)=[{s['p_Bn_24']:.2f}, {s['p_Bn_48']:.2f}]")
        print(f"  Ext GR Bianchi : p(Bu)=[{s['p_Bu_ext_24']:.2f}, {s['p_Bu_ext_48']:.2f}]  p(Bv)=[{s['p_Bv_ext_24']:.2f}, {s['p_Bv_ext_48']:.2f}]  p(Bn)=[{s['p_Bn_ext_24']:.2f}, {s['p_Bn_ext_48']:.2f}]  p(Bv@u0)=[{s['p_Bv_u0_24']:.2f}, {s['p_Bv_u0_48']:.2f}]")
        print(f"  Core MM Bianchi: p(Bu)=[{s['p_Bu_core_24']:.2f}, {s['p_Bu_core_48']:.2f}]  p(Bv)=[{s['p_Bv_core_24']:.2f}, {s['p_Bv_core_48']:.2f}]")
        print(f"  Observables    : p(r_min)={s['p_r_min']:.2f}  p(r_core)={s['p_r_core']:.2f}  p(m_core)={s['p_m_core']:.2f}  p(K_core)={s['p_K_core']:.2f}  p(A_AH@v48)={s['p_A_AH_vprobe']:.2f}  p(A_AH_last)={s['p_A_AH_last']:.2f}")
        for k, rv in s["richardson"].items():
            if rv:
                print(f"  Rich({k:11s}): q_ext_obs={rv['q_ext_obs']:.6f} +/- {rv['err_obs']:.6f} (p={rv['p_obs']:.2f}) | q_ext_p2={rv['q_ext_p2']:.6f} +/- {rv['err_p2']:.6f}")

    out = {"runs": results, "summary": summary, "wall_s": time.time() - t0}
    with open("wave17_full3grid.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave17_full3grid.json (wall={out['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
