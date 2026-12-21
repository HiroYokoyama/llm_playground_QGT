#!/usr/bin/env python3
"""
Focused post-bounce continuation probe for Wave 13 Agent 6:
Uses algebraic_smooth (p=2, B_norm_med ~ 1e-4) and an earlier pulse (v_c=3.0)
so the bounce occurs near v ~ 14-16 and we have v in [16, 32] to cleanly observe
the post-bounce fate (anti-trapped white-hole / de Sitter expansion vs oscillation vs shock).
"""

import json
import math
import time
import numpy as np
from wave13_full_study import solve_double_null_mm

print("=== Post-Bounce Continuation Probe (algebraic_smooth p=2, v_c=3.0, r0=8.0, u_max=14.0, v_max=30.0) ===")
probe = {}
for sw, pw in [("rational", 1.0), ("algebraic_smooth", 2.0), ("tanh", 2.0)]:
    r = solve_double_null_mm(
        N_u=160, N_v=200, u_max=14.0, v_max=30.0, r0=8.0,
        amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
        switch_type=sw, power=pw, ko_eps=0.02, substeps=4,
        adaptive_u=True, du_min_factor=0.01, stiffness_target=0.20,
        max_rows=500,
    )
    probe[f"{sw}_p{int(pw)}"] = r
    print(
        f"sw={sw:16s} p={pw:.0f} M0={r['M_0']:.3f} | crash={str(r['crashed']):5s} "
        f"v_end={r['v_max_reached']:5.2f} u_end={r['u_max_reached']:5.2f} "
        f"r_min={r['r_min']:.4f}@(u={r['u_rmin']:.2f},v={r['v_rmin']:.2f}) "
        f"r_end_b={r['r_end_bounce']} K_max={r['K_max']:.3e} "
        f"trap={r['trapped_cells']:5d} bounce={r['bounce_cells']:5d} anti={r['antitrapped_cells']:5d} "
        f"v_b0={r['bounce_v_min']} tau_v={r['tau_bounce_v']} "
        f"B_norm_med={r['B_res_norm_med']:.2e} B_raw_max={r['B_res_raw_max']:.2e} "
        f"cap={r['sigma_cap_hits']:2d} shrink={r['adaptive_shrinks']:2d} "
        f"fate={r['fate']} ({r['elapsed_s']:.1f}s)"
    )

print("\n=== 3-Resolution Convergence on algebraic_smooth (p=2, best residual closure) ===")
conv2 = []
for N in [150, 300, 600]:
    r = solve_double_null_mm(
        N_u=N, N_v=N, u_max=14.0, v_max=28.0, r0=8.0,
        amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
        switch_type="algebraic_smooth", power=2.0, ko_eps=0.02, substeps=4,
        adaptive_u=True, du_min_factor=0.01, stiffness_target=0.20,
        max_rows=int(2.0 * N),
    )
    conv2.append(r)
    print(
        f"N={N:3d} (rows={r['rows_taken']:3d}) | crash={str(r['crashed']):5s} "
        f"v_end={r['v_max_reached']:5.2f} u_end={r['u_max_reached']:5.2f} "
        f"r_min={r['r_min']:.5f} K_max={r['K_max']:.4e} m_max={r['m_max']:.4f} "
        f"trap={r['trapped_cells']:6d} bounce={r['bounce_cells']:6d} anti={r['antitrapped_cells']:6d} "
        f"B_raw_med={r['B_res_raw_med']:.2e} B_norm_med={r['B_res_norm_med']:.2e} "
        f"cap={r['sigma_cap_hits']:2d} fate={r['fate']} ({r['elapsed_s']:.1f}s)"
    )

for key in ["r_min", "K_max", "m_max"]:
    v1, v2, v3 = conv2[0][key], conv2[1][key], conv2[2][key]
    d12 = abs(v2 - v1)
    d23 = abs(v3 - v2)
    rel12 = d12 / max(abs(v2), 1e-12) * 100.0
    rel23 = d23 / max(abs(v3), 1e-12) * 100.0
    p_obs = math.log2(d12 / d23) if d23 > 0 and d12 > 0 else float("nan")
    print(f"  p=2 Convergence {key:6s}: 150->300 diff={rel12:.2f}%, 300->600 diff={rel23:.2f}%, p_obs={p_obs:.2f}")

with open("/working_dir/c_171ace49759291e5/wave13_probe.json", "w") as f:
    json.dump({"probe": probe, "conv_p2": conv2}, f, indent=2)
print("Saved /working_dir/c_171ace49759291e5/wave13_probe.json")
