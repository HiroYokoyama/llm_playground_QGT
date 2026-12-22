#!/usr/bin/env python3
"""
Quick targeted check: find whether any 2-step point in Region A (lam_Hp = 0.70)
or Region B (lam_Hp = 1.5 - 2.0) crosses S_3(T)/T = 140, and compute exact
GW spectrum + LISA/DECIGO/BBO SNRs.
"""
import json
import numpy as np
from solve_2step_bounces import analyze_2step

cases = [
    # Region A (lam_Hp = 0.70): tune lam_p right near the boundary where T_c is high enough to nucleate
    ("A_130_l07_p006",  130.0, 0.70, 0.0, 0.06),
    ("A_130_l07_p008",  130.0, 0.70, 0.0, 0.08),
    ("A_120_l07_p015",  120.0, 0.70, 0.0, 0.15),
    ("A_120_l07_p020",  120.0, 0.70, 0.0, 0.20),
    # Region B (lam_Hp = 1.50 - 2.00): textbook LISA/DECIGO 2-step benchmarks
    ("B_200_l15_p020",  200.0, 1.50, 0.0, 0.20),
    ("B_200_l15_p030",  200.0, 1.50, 0.0, 0.30),
    ("B_180_l15_p020",  180.0, 1.50, 0.0, 0.20),
    ("B_250_l25_p020",  250.0, 2.50, 0.0, 0.20),
]

out = []
for c in cases:
    out.append(analyze_2step(*c))

with open('/working_dir/c_95e26e162b7204d5/sw35_nucleation_window.json', 'w') as f:
    json.dump(out, f, indent=2)
print("\nSaved nucleation window check to sw35_nucleation_window.json.")
