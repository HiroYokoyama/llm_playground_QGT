#!/usr/bin/env python3
"""
Wave 18 Agent 6: Full 3-grid (N_v = 200, 400, 800) convergence verification
of the fully covariant core Bianchi closure for the evaporating 4D Kruskal MM PDE
at alpha_H = 0.03, eta_back = 0.15, fixed physical v_probe = 48.0.

Compares:
  1. MINIMAL_COV_BIANCHI (exact W17-A5 PDE, covariant Bianchi closure)
  2. COVARIANT_SCALAR    (nabla_mu[G_eff(K) nabla^mu phi] = 0 + covariant Bianchi closure)
"""
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from wave18_cov_bianchi_solver import solve_evap_mm_v18


def run_one(args):
    name, nv, dut, mr, scalar_mode = args
    r = solve_evap_mm_v18(
        N_v=nv, du_tilde_0=dut, max_rows=mr,
        alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
        ode_sub=32, tol=1e-10, v_probe=48.0,
        scalar_mode=scalar_mode,
    )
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
    return {
        "q400": float(q4),
        "q800": float(q8),
        "p_obs": float(p_obs) if math.isfinite(p_obs) else None,
        "q_ext_obs": float(q8 + diff / (2.0 ** p_use - 1.0)),
        "err_obs": float(abs(diff) / (2.0 ** p_use - 1.0)),
        "q_ext_p2": float(q8 + diff / 3.0),
        "err_p2": float(abs(diff) / 3.0),
    }


def main():
    t0 = time.time()
    grids = [(200, 0.16, 500), (400, 0.08, 1000), (800, 0.04, 2000)]
    configs = [
        ("MINIMAL_COV_BIANCHI", "minimal"),
        ("COVARIANT_SCALAR", "covariant"),
    ]
    jobs = [(name, nv, dut, mr, sm) for (nv, dut, mr) in grids for (name, sm) in configs]

    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_one, jobs):
            results.append(r)
            print(
                f"{r['config']:20s} N={r['N_v']:3d} | "
                f"BareCore(Bu={r['B_u_bare_core']:.3e},Bv={r['B_v_bare_core']:.4f}) | "
                f"DiffCovAll(Bu={r['B_u_diff_cov_all']:.3e},Bv={r['B_v_diff_cov_all']:.3e}) | "
                f"DiffCovCore(Bu={r['B_u_diff_cov_core']:.3e},Bv={r['B_v_diff_cov_core']:.3e}) | "
                f"IntCovCore(Bu={r['B_u_int_cov_core']:.3e},Bv={r['B_v_int_cov_core']:.3e}) | "
                f"rmin={r['r_min']:.6f} Kc={r['K_core_end']:.5f} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {}
    print("\n=== WAVE 18 3-GRID CONVERGENCE ORDERS & RICHARDSON EXTRAPOLATION ===")
    for name, _ in configs:
        sub = sorted([x for x in results if x["config"] == name], key=lambda x: x["N_v"])
        r2, r4, r8 = sub
        s = {}
        for metric in [
            "B_u_bare_all", "B_v_bare_all", "B_u_bare_ext", "B_v_bare_ext",
            "B_u_bare_core", "B_v_bare_core", "B_v_u0_med",
            "B_u_diff_cov_all", "B_v_diff_cov_all", "B_u_diff_cov_core", "B_v_diff_cov_core",
            "B_u_int_cov_all", "B_v_int_cov_all", "B_u_int_cov_ext", "B_v_int_cov_ext",
            "B_u_int_cov_core", "B_v_int_cov_core",
        ]:
            s[f"p_{metric}_24"] = res_order(r2[metric], r4[metric])
            s[f"p_{metric}_48"] = res_order(r4[metric], r8[metric])
        for obs in ["r_min", "r_core_end", "m_core_end", "K_core_end", "A_ah_vprobe"]:
            s[f"p_{obs}"] = conv_order(r2[obs], r4[obs], r8[obs])
        s["richardson"] = {
            obs: richardson(r4[obs], r8[obs], s[f"p_{obs}"])
            for obs in ["r_min", "r_core_end", "m_core_end", "K_core_end", "A_ah_vprobe"]
        }
        summary[name] = s

        print(f"\n[{name}]")
        print(f"  Bare Raychaudhuri (W17-A5): p(Bv_core)=[{s['p_B_v_bare_core_24']:.2f}, {s['p_B_v_bare_core_48']:.2f}]  p(Bv@u0)=[{s['p_B_v_u0_med_24']:.2f}, {s['p_B_v_u0_med_48']:.2f}]")
        print(f"  Diff Cov Bianchi GLOBAL   : p(Bu)=[{s['p_B_u_diff_cov_all_24']:.2f}, {s['p_B_u_diff_cov_all_48']:.2f}]  p(Bv)=[{s['p_B_v_diff_cov_all_24']:.2f}, {s['p_B_v_diff_cov_all_48']:.2f}]")
        print(f"  Diff Cov Bianchi CORE<2   : p(Bu)=[{s['p_B_u_diff_cov_core_24']:.2f}, {s['p_B_u_diff_cov_core_48']:.2f}]  p(Bv)=[{s['p_B_v_diff_cov_core_24']:.2f}, {s['p_B_v_diff_cov_core_48']:.2f}]")
        print(f"  Int  Cov Raych   GLOBAL   : p(Bu)=[{s['p_B_u_int_cov_all_24']:.2f}, {s['p_B_u_int_cov_all_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_all_24']:.2f}, {s['p_B_v_int_cov_all_48']:.2f}]")
        print(f"  Int  Cov Raych   CORE<2   : p(Bu)=[{s['p_B_u_int_cov_core_24']:.2f}, {s['p_B_u_int_cov_core_48']:.2f}]  p(Bv)=[{s['p_B_v_int_cov_core_24']:.2f}, {s['p_B_v_int_cov_core_48']:.2f}]")
        print(f"  Observables               : p(r_min)={s['p_r_min']:.2f}  p(r_core)={s['p_r_core_end']:.2f}  p(m_core)={s['p_m_core_end']:.2f}  p(K_core)={s['p_K_core_end']:.2f}  p(A_AH@48)={s['p_A_ah_vprobe']:.2f}")
        for obs, rv in s["richardson"].items():
            if rv:
                print(f"  Rich({obs:11s}): q_ext={rv['q_ext_obs']:.6f} +/- {rv['err_obs']:.6f} (p={rv['p_obs']:.2f})")

    out = {"runs": results, "summary": summary, "wall_s": time.time() - t0}
    with open("wave18_full3grid.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave18_full3grid.json (wall={out['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
