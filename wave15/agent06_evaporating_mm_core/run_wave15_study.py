#!/usr/bin/env python3
"""
Wave 15 Agent 6 Study Runner:
- Part A: Evaporation strength sweep alpha_H in {0, 1e-4, 5e-4, 2e-3, 1e-2}
          + strong-evaporation probe alpha_H in {2e-2, 3e-2, 5e-2}
- Part B: 3-resolution convergence study (N_v = 150, 300, 600) for alpha_H = 0 and alpha_H = 1e-2
- Part C: Phase-space trajectories & core fate diagnostics (T->B->A->W)
"""

import json
import math
import time
import numpy as np
from wave15_evap_mm import solve_evap_mm


def print_row(label, r):
    print(
        f"{label:22s} | Nv={r['N_v']:3d} dM/M={r['frac_M_evap']*100:5.2f}% "
        f"r_min={r['r_min']:.5f} m_max={r['m_max']:.5f} K_max={r['K_max']:.4f} | "
        f"T={r['trapped_cells']:6d} B={r['bounce_cells']:5d} A={r['antitrapped_cells']:5d} W={r['post_wh_cells']:4d} | "
        f"Bu={r['B_u_norm_med']:.2e} Bv={r['B_v_norm_med']:.2e} Bn={r['B_res_norm_med']:.2e} | "
        f"seq={r['reg_seq_probe']} fate={r['fate']} ({r['elapsed_s']:.1f}s)"
    )


def convergence_metrics(r150, r300, r600, keys):
    out = {}
    for k in keys:
        v1, v2, v3 = r150[k], r300[k], r600[k]
        if v1 is None or v2 is None or v3 is None or not (math.isfinite(v1) and math.isfinite(v2) and math.isfinite(v3)):
            out[k] = None
            continue
        d12 = abs(v2 - v1)
        d23 = abs(v3 - v2)
        rel_23_pct = 100.0 * d23 / max(abs(v3), 1e-12)
        p_obs = math.log(d12 / d23) / math.log(2.0) if (d12 > 1e-14 and d23 > 1e-14) else None
        out[k] = {
            "v150": float(v1),
            "v300": float(v2),
            "v600": float(v3),
            "rel_diff_300_600_pct": float(rel_23_pct),
            "p_obs": float(p_obs) if p_obs is not None else None,
        }
    return out


def summarize_phase_space(res):
    f = res["fields"]
    r = f["r"]
    s = f["sig"]
    u_phys = f["u_phys"]
    u_tilde = f["u_tilde"]
    v = f["v"]
    reg = f["region"]
    dv = v[1] - v[0]
    n_rows, N_v = r.shape
    j_p = N_v - 3

    # Track region-transition checkpoints and oscillation extrema along j_p
    samples = []
    r_series = []
    ut_series = []
    m_series = []
    K_series = []
    reg_series = []

    for i in range(1, n_rows - 1):
        if np.isnan(r[i - 1, j_p]) or np.isnan(r[i, j_p]) or np.isnan(r[i + 1, j_p]):
            continue
        hm = u_phys[i] - u_phys[i - 1]
        hp = u_phys[i + 1] - u_phys[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        ru = (r[i + 1, j_p] - r[i - 1, j_p]) / (hm + hp)
        rv = (r[i, j_p + 1] - r[i, j_p - 1]) / (2.0 * dv)
        om2 = math.exp(max(-80.0, min(80.0, 2.0 * s[i, j_p])))
        rc = max(r[i, j_p], 1e-4)
        ml = 0.5 * rc * (1.0 + 4.0 * ru * rv / om2)
        Kl = 48.0 * ml * ml / (rc ** 6)
        r_series.append(rc)
        ut_series.append(float(u_tilde[i]))
        m_series.append(ml)
        K_series.append(Kl)
        reg_series.append(int(reg[i, j_p]))

    r_arr_s = np.array(r_series)
    ut_arr_s = np.array(ut_series)
    m_arr_s = np.array(m_series)
    K_arr_s = np.array(K_series)

    # Downsampled phase-space checkpoints
    idxs = np.linspace(0, len(r_arr_s) - 1, min(16, len(r_arr_s)), dtype=int) if len(r_arr_s) > 0 else []
    reg_names = {0: "N", 1: "T", 2: "B", 3: "A", 4: "W", -1: "?"}
    for k in idxs:
        samples.append({
            "ut": round(float(ut_arr_s[k]), 2),
            "r": round(float(r_arr_s[k]), 4),
            "m": round(float(m_arr_s[k]), 4),
            "K": round(float(K_arr_s[k]), 4),
            "reg": reg_names.get(reg_series[k], "?"),
        })

    # Find exact local extrema of r(u_tilde) inside the core (r < 2.0)
    core_mask = r_arr_s < 2.0
    extrema = []
    if np.sum(core_mask) > 4:
        c_idx = np.where(core_mask)[0]
        for m in range(1, len(c_idx) - 1):
            k0, k1, k2 = c_idx[m - 1], c_idx[m], c_idx[m + 1]
            if (r_arr_s[k1] <= r_arr_s[k0] and r_arr_s[k1] <= r_arr_s[k2]) or (
                r_arr_s[k1] >= r_arr_s[k0] and r_arr_s[k1] >= r_arr_s[k2]
            ):
                extrema.append({
                    "type": "min" if r_arr_s[k1] <= r_arr_s[k0] else "max",
                    "ut": round(float(ut_arr_s[k1]), 3),
                    "r": round(float(r_arr_s[k1]), 5),
                    "m": round(float(m_arr_s[k1]), 5),
                    "K": round(float(K_arr_s[k1]), 4),
                })

    # Also measure outer apparent horizon r_AH(v) along u=0..end (first row where r_v <= 0)
    ah_v_first = None
    ah_r_first = None
    ah_v_last = None
    ah_r_last = None
    for j in range(1, N_v):
        col_rv = np.diff(r[:, j - 1:j + 1], axis=1).ravel() / dv
        if len(col_rv) == n_rows:
            neg = np.where(np.isfinite(col_rv) & (col_rv <= 0.0))[0]
            if len(neg) > 0:
                if ah_v_first is None:
                    ah_v_first = float(v[j])
                    ah_r_first = float(r[neg[0], j])
                ah_v_last = float(v[j])
                ah_r_last = float(r[neg[0], j])

    # Check exact u=0 final mass and flux
    return {
        "alpha_H": res["alpha_H"],
        "M_0": res["M_0"],
        "M_init_final": res["M_init_final"],
        "frac_M_evap": res["frac_M_evap"],
        "F_H_max": res["F_H_max"],
        "F_H_end": res["F_H_end"],
        "r_min": res["r_min"],
        "m_max": res["m_max"],
        "K_max": res["K_max"],
        "r_AH_first": ah_r_first,
        "v_AH_first": ah_v_first,
        "r_AH_last": ah_r_last,
        "v_AH_last": ah_v_last,
        "samples_probe": samples,
        "core_extrema": extrema[:12],
        "n_core_extrema": len(extrema),
        "r_core_end": round(float(r_arr_s[-1]), 5) if len(r_arr_s) > 0 else None,
        "m_core_end": round(float(m_arr_s[-1]), 5) if len(m_arr_s) > 0 else None,
        "K_core_end": round(float(K_arr_s[-1]), 4) if len(K_arr_s) > 0 else None,
    }


def main():
    t_start = time.time()
    all_out = {}

    print("=== PART A: EVAPORATION STRENGTH SWEEP (N_v=200, v_max=50.0, u_tilde_end~80) ===")
    sweep_aH = [0.0, 1e-4, 5e-4, 2e-3, 1e-2, 2e-2, 3e-2, 5e-2]
    partA = {}
    for aH in sweep_aH:
        r = solve_evap_mm(
            N_v=200, du_tilde_0=0.16, v_max=50.0, max_rows=500,
            alpha_H=aH, M_scale=0.5, v_on=8.0, dv_on=2.0,
        )
        key = f"aH_{aH:.0e}" if aH > 0 else "aH_0"
        partA[key] = r
        print_row(key, r)
    all_out["partA_evap_sweep"] = partA

    print("\n=== PART B: 3-RESOLUTION CONVERGENCE STUDY (N_v = 150, 300, 600) ===")
    partB = {}
    for tag, aH in [("classical_aH_0", 0.0), ("evap_aH_1e-2", 1e-2)]:
        print(f"\n--- Convergence series: {tag} (alpha_H={aH}) ---")
        r150 = solve_evap_mm(
            N_v=150, du_tilde_0=0.32, v_max=50.0, max_rows=250,
            alpha_H=aH, M_scale=0.5, v_on=8.0, dv_on=2.0,
        )
        print_row(f"{tag}_150", r150)
        r300 = solve_evap_mm(
            N_v=300, du_tilde_0=0.16, v_max=50.0, max_rows=500,
            alpha_H=aH, M_scale=0.5, v_on=8.0, dv_on=2.0,
        )
        print_row(f"{tag}_300", r300)
        r600 = solve_evap_mm(
            N_v=600, du_tilde_0=0.08, v_max=50.0, max_rows=1000,
            alpha_H=aH, M_scale=0.5, v_on=8.0, dv_on=2.0,
        )
        print_row(f"{tag}_600", r600)

        conv = convergence_metrics(
            r150, r300, r600,
            ["r_min", "m_max", "K_max", "M_init_final", "B_u_norm_med", "B_v_norm_med", "B_res_norm_med"],
        )
        print("  Convergence summary:")
        for k, v in conv.items():
            if v is not None:
                p_str = f"{v['p_obs']:.2f}" if v["p_obs"] is not None else "n/a"
                print(
                    f"    {k:14s}: 150={v['v150']:.6g}, 300={v['v300']:.6g}, 600={v['v600']:.6g} | "
                    f"rel(300,600)={v['rel_diff_300_600_pct']:.4f}% | p_obs={p_str}"
                )
        partB[tag] = {"N150": r150, "N300": r300, "N600": r600, "convergence": conv}
    all_out["partB_convergence"] = partB

    print("\n=== PART C: PHASE-SPACE TRAJECTORIES & FATE DIAGNOSTICS (N_v=200, v_max=50.0) ===")
    partC = {}
    for tag, aH in [("aH_0", 0.0), ("aH_1e-2", 1e-2), ("aH_3e-2", 3e-2), ("aH_5e-2", 5e-2)]:
        res = solve_evap_mm(
            N_v=200, du_tilde_0=0.16, v_max=50.0, max_rows=500,
            alpha_H=aH, M_scale=0.5, v_on=8.0, dv_on=2.0,
            return_fields=True,
        )
        ps = summarize_phase_space(res)
        partC[tag] = ps
        print(
            f"\n[{tag}] dM/M={ps['frac_M_evap']*100:.2f}% | M_0={ps['M_0']:.4f} -> M_end={ps['M_init_final']:.4f} | "
            f"F_H_max={ps['F_H_max']:.5f} F_H_end={ps['F_H_end']:.5f}"
        )
        print(
            f"  r_min={ps['r_min']:.5f} m_max={ps['m_max']:.5f} K_max={ps['K_max']:.4f} | "
            f"core_end=(r={ps['r_core_end']}, m={ps['m_core_end']}, K={ps['K_core_end']}) | "
            f"n_extrema={ps['n_core_extrema']}"
        )
        print(f"  extrema: {ps['core_extrema'][:6]}")
        print(f"  sample trajectory (ut, r, m, K, reg):")
        for sp in ps["samples_probe"][::2]:
            print(f"    ut={sp['ut']:5.1f} r={sp['r']:6.4f} m={sp['m']:6.4f} K={sp['K']:7.4f} reg={sp['reg']}")
    all_out["partC_phase_space"] = partC

    out_path = "/working_dir/c_776615eacf701fc8/wave15_results.json"
    with open(out_path, "w") as fp:
        json.dump(all_out, fp, indent=2)
    print(f"\nSaved results to {out_path} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
