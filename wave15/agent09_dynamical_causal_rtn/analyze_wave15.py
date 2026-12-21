"""
Print complete numerical tables and statistical summary from wave15_results.json.
"""
import json
import numpy as np

with open("/working_dir/c_07847170e527ffbe/wave15_results.json") as f:
    data = json.load(f)

geoms = ["Minkowski", "dS4_H1.0", "dS4_H1.5", "Kasner"]

for key, res in data.items():
    cfg = res["config"]
    print("=" * 92)
    print(f"SUITE: {key}  (chi={cfg['chi']}, N={cfg['N']}, T={cfg['T']}, dt={cfg['dt']}, t0={cfg['t0']}, target_links={cfg['target_links']}, n_ens={cfg['n_ens']})")
    print("=" * 92)

    # 1. Link matching & layer-by-layer profile
    print("\n--- 1. Link-Density Calibration & Layer-by-Layer Causal Links ---")
    print(f"{'Geometry':10s} {'box_L':>7s} {'Total Links':>14s} {'Ratio(E/L)':>11s}  Layer Links (k=0..5)")
    for g in geoms:
        m = res["means"][g]
        ll = res["trajectories"][g]["layer_links_mean"]
        ll_str = " ".join(f"{v:5.2f}" for v in ll)
        print(f"{g:10s} {res['boxes'][g]:7.4f} {m['total_links']['mean']:6.2f}+/-{m['total_links']['std']:<5.2f} {m['link_ratio']['mean']:10.2f}  [{ll_str}]")

    # 2. Scalar Observables Summary
    print("\n--- 2. Dynamical Observables (Raw Mean +/- SD) ---")
    mets = [
        ("v_E_early", "v_E (0..2)"),
        ("v_E_mid", "v_E (0..4)"),
        ("v_LC", "v_LC (0..3)"),
        ("S_final", "S_half(T)"),
        ("t_mono", "t_mono"),
        ("I3_mid", "I3(t=3)"),
        ("I3_min", "I3_min"),
        ("I3_final", "I3(T)"),
        ("scram_rate", "|dI3/dt|_max"),
        ("F_d2_early_end", "F_Petz d2 early"),
        ("F_d2_late_end", "F_Petz d2 late"),
        ("F_d3_early_end", "F_Petz d3 early"),
        ("F_d3_late_end", "F_Petz d3 late"),
    ]
    print(f"{'Metric':17s} " + " ".join(f"{g:>16s}" for g in geoms))
    for k_met, label in mets:
        row_str = []
        for g in geoms:
            mm = res["means"][g][k_met]["mean"]
            ss = res["means"][g][k_met]["std"]
            row_str.append(f"{mm:7.3f}+/-{ss:<6.3f}")
        print(f"{label:17s} " + " ".join(f"{s:>16s}" for s in row_str))

    # 3. Trajectories S_half(t), lc_spread(t), I3(t)
    print("\n--- 3a. Half-Chain Entanglement S_half(t) [bits] ---")
    hdr = " ".join(f"t={k*cfg['dt']:.2f}" for k in range(cfg["T"] + 1))
    print(f"{'Geometry':10s} {hdr}")
    for g in geoms:
        vals = res["trajectories"][g]["S_half_mean"]
        print(f"{g:10s} " + " ".join(f"{v:6.3f}" for v in vals))

    print("\n--- 3b. Light-Cone Spread <|Delta x|(t)> [sites] ---")
    print(f"{'Geometry':10s} {hdr}")
    for g in geoms:
        vals = res["trajectories"][g]["lc_spread_mean"]
        print(f"{g:10s} " + " ".join(f"{v:6.3f}" for v in vals))

    print("\n--- 3c. Tripartite Mutual Information I_3(t) [bits] ---")
    print(f"{'Geometry':10s} {hdr}")
    for g in geoms:
        vals = res["trajectories"][g]["I3_mean"]
        print(f"{g:10s} " + " ".join(f"{v:6.3f}" for v in vals))

    print("\n--- 3d. Petz Recovery Fidelity F_Petz(t) ---")
    for pkey in ["d2_early", "d2_late", "d3_early", "d3_late"]:
        print(f"  [{pkey}]")
        for g in geoms:
            vals = res["trajectories"][g]["petz_mean"][pkey]
            s = " ".join(f"{v:6.3f}" if v is not None else "   -  " for v in vals)
            print(f"    {g:10s} {s}")

    # 4. Link-residualized pairwise t-tests & Hubble monotonicity
    print("\n--- 4. Link-Residualized Separation & Hubble Monotonicity (H in {0, 1.0, 1.5}) ---")
    print(f"{'Metric':17s} {'Mink vs dS1.0':>18s} {'Mink vs dS1.5':>18s} {'dS1.0 vs dS1.5':>18s} {'Mink vs Kas':>18s} {'rho_H (p)':>16s}")
    for k_met, label in mets + [("link_ratio", "link_ratio(E/L)")]:
        st = res["stats"][k_met]
        def fmt(pk):
            d = st["pairs"][pk]
            return f"t={d['t']:+5.2f}({d['p']:.1e})"
        rho_s = f"{st['spearman_H']:+5.2f}({st['spearman_p']:.1e})"
        print(
            f"{label:17s} {fmt('Minkowski_vs_dS4_H1.0'):>18s} {fmt('Minkowski_vs_dS4_H1.5'):>18s} "
            f"{fmt('dS4_H1.0_vs_dS4_H1.5'):>18s} {fmt('Minkowski_vs_Kasner'):>18s} {rho_s:>16s}"
        )
    print()
