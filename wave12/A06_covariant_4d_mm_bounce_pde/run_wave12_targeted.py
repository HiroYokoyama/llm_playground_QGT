#!/usr/bin/env python3
"""
Targeted Wave 12 Agent 6 follow-up:
1. Fair test of Model A (Hayward-inspired AS closure) with smaller omega so
   it does NOT trigger an unphysical de Sitter explosion on the regular flat axis r=0.
2. Clean verification of Model B (Markov-Mukhanov limiting-curvature) around
   the analytical bounce threshold beta_LC * K_crit > 1, checking both r_min, K_max
   convergence AND whether MS_res / B_res stay bounded (non-crashing bounce).
"""

import json
import time
import numpy as np
from wave12_solver import solve_double_null


def fmt(val, fmt_str=".4f"):
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    return format(val, fmt_str)


def run_case(label, model, params, resolutions=(250, 500)):
    results = {}
    for N in resolutions:
        t0 = time.time()
        res = solve_double_null(
            N=N,
            u_max=14.0,
            v_max=14.0,
            A_phi=0.05,
            v0=10.0,
            w=0.45,
            model=model,
            params=params,
            r_floor=1e-4,
            n_iter=4,
            stretch=2.0,
        )
        res["elapsed_s"] = round(time.time() - t0, 2)
        results[N] = res
        print(
            f"[{label}] N={N}: trap={res['n_trapped']:5d} "
            f"bounce={str(res['bounce_found']):5s}({res['sustained_bounce_pts']:4d}) "
            f"type={res['bounce_type']:15s} "
            f"r_min={fmt(res['r_min'], '.5f')} K_max={fmt(res['K_max'], '.3e')} "
            f"u_b={fmt(res['u_bounce'], '.3f')} v_b={fmt(res['v_bounce'], '.3f')} "
            f"B_res={fmt(res['b_res_max'], '.3e')} MS_res={fmt(res['ms_res_max'], '.3e')} "
            f"crash={res['crashed']} ({res['elapsed_s']}s)"
        )

    r250 = results[250]
    r500 = results[500]
    conv_r = r500["r_min"] / r250["r_min"] if (r250["r_min"] and np.isfinite(r250["r_min"]) and r250["r_min"] > 0 and np.isfinite(r500["r_min"])) else None
    conv_K = r500["K_max"] / r250["K_max"] if (r250["K_max"] and np.isfinite(r250["K_max"]) and r250["K_max"] > 0 and np.isfinite(r500["K_max"])) else None
    print(f"   -> Conv(500/250): r_min ratio={fmt(conv_r, '.4f')}, K_max ratio={fmt(conv_K, '.4f')}")
    return {"label": label, "model": model, "params": params, "N250": r250, "N500": r500, "conv_r": conv_r, "conv_K": conv_K}


def main():
    t0 = time.time()
    cases = [
        # Model A with smaller omega so it only turns on at genuinely high curvature K >> 1
        ("Model A (L=8.4, w=0.01)", "A", {"Lambda_crit": 8.4, "omega": 0.01}),
        ("Model A (L=50, w=0.01)", "A", {"Lambda_crit": 50.0, "omega": 0.01}),
        ("Model A (L=200, w=0.01)", "A", {"Lambda_crit": 200.0, "omega": 0.01}),
        ("Model A (L=50, w=0.001)", "A", {"Lambda_crit": 50.0, "omega": 0.001}),
        # Model B clean sweep around bounce onset (beta_LC * K_crit > 1)
        ("Model B (b=1.5, Kc=5)", "B", {"beta_LC": 1.5, "K_crit": 5.0}),
        ("Model B (b=2.0, Kc=5)", "B", {"beta_LC": 2.0, "K_crit": 5.0}),
        ("Model B (b=1.0, Kc=10)", "B", {"beta_LC": 1.0, "K_crit": 10.0}),
        ("Model B (b=1.5, Kc=10)", "B", {"beta_LC": 1.5, "K_crit": 10.0}),
    ]

    all_results = []
    for label, model, params in cases:
        all_results.append(run_case(label, model, params))

    with open("/working_dir/c_66d9ce446a6a7713/wave12_targeted_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nTotal targeted sweep time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
