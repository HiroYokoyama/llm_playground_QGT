#!/usr/bin/env python3
"""
Inspect the exact physical fate of the post-bounce region in Wave 14:
Is r_max_anti ~ 1.415 a white-hole horizon exit to flat space,
a regular oscillating core (r bouncing between 1.15 and 1.42),
or a de Sitter baby-universe throat?
"""
import numpy as np
from wave14_compact_mm import solve_compact_mm

res = solve_compact_mm(
    N_v=200, du_tilde_0=0.16, v_max=50.0, r0=8.0,
    amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
    ko_eps=0.02, substeps=4, gauge_mode="kruskal_max",
    max_rows=500, c_rate_limit=1.0, r_ceil=1e4, return_fields=True
)
print(
    f"rows={res['rows_taken']} crash={res['crashed']} u_end={res['u_phys_end']:.4f} "
    f"ut_end={res['u_tilde_end']:.2f} r_min={res['r_min']:.4f} r_max_anti={res['r_max_anti']:.4f} "
    f"trap={res['trapped_cells']} bounce={res['bounce_cells']} anti={res['antitrapped_cells']} pWH={res['post_wh_cells']} "
    f"Bn_med={res['B_res_norm_med']:.2e}"
)

f = res["fields"]
ut = f["u_tilde"]
up = f["u_phys"]
v = f["v"]
r = f["r"]
sig = f["sig"]
reg = f["region"]
dv = v[1] - v[0]

# Find the (u_tilde, v) range containing bounce (2), anti-trapped (3), post-WH (4)
b_pts = np.argwhere(reg >= 2)
i_lo, j_lo = b_pts.min(axis=0)
i_hi, j_hi = b_pts.max(axis=0)
print(f"\nBounce/Anti/pWH region bounds:")
print(f"  rows i in [{i_lo}, {i_hi}]  -> u_tilde in [{ut[i_lo]:.2f}, {ut[i_hi]:.2f}], u_phys in [{up[i_lo]:.5f}, {up[i_hi]:.5f}]")
print(f"  cols j in [{j_lo}, {j_hi}]  -> v in [{v[j_lo]:.2f}, {v[j_hi]:.2f}]")

# Print ASCII Penrose-like map around the bounce core
print("\nASCII Penrose map (. = normal, T = trapped, B = bounce ru>=0 rv<=0, A = anti-trapped ru>0 rv>0, W = post-WH ru<0 rv>0):")
chars = {-1: " ", 0: ".", 1: "T", 2: "B", 3: "A", 4: "W"}
step_i = max(1, (min(len(ut)-1, i_hi+10) - max(0, i_lo-25)) // 22)
step_j = max(1, (min(len(v)-1, j_hi+5) - max(0, j_lo-25)) // 60)
j_idx = list(range(max(0, j_lo-25), min(len(v), j_hi+5), step_j))
print("  u_tilde \\ v: " + "".join(f"{int(v[j])%10}" for j in j_idx))
for i in range(max(0, i_lo-25), min(len(ut), i_hi+10), step_i):
    line = "".join(chars[int(reg[i, j])] for j in j_idx)
    print(f"  {ut[i]:7.2f}    : {line}")

# Print detailed 1D slice along a constant-v column that contains pWH cells
pwh_pts = np.argwhere(reg == 4)
if len(pwh_pts) > 0:
    j_star = int(np.median(pwh_pts[:, 1]))
    print(f"\n=== Constant-v slice at j={j_star}, v={v[j_star]:.2f} ===")
    print("   i   u_tilde   u_phys      r        r_ut        r_v       sig      reg")
    start_i = max(1, i_lo - 10)
    end_i = min(len(ut), i_hi + 5)
    stride = max(1, (end_i - start_i) // 35)
    for i in range(start_i, end_i, stride):
        if np.isnan(r[i, j_star]) or np.isnan(r[i-1, j_star]) or np.isnan(r[i, j_star-1]):
            continue
        dut = ut[i] - ut[i-1]
        ru = (r[i, j_star] - r[i-1, j_star]) / dut
        rv = (r[i, j_star] - r[i, j_star-1]) / dv
        print(f" {i:3d}  {ut[i]:7.2f}  {up[i]:8.5f}  {r[i,j_star]:7.4f}  {ru:+10.5f}  {rv:+9.5f}  {sig[i,j_star]:6.2f}   {chars[int(reg[i,j_star])]}")

# Also print the last valid rows' r range and region distribution
print("\n=== Last 5 rows summary ===")
for i in range(len(ut)-5, len(ut)):
    valid = np.isfinite(r[i])
    rv_vals = reg[i, valid]
    print(
        f"  row {i:3d} ut={ut[i]:6.2f} u_phys={up[i]:.5f} sig_max={np.nanmax(sig[i]):5.2f} "
        f"r_min={np.nanmin(r[i]):.4f} r_max={np.nanmax(r[i]):.4f} "
        f"counts: .= {np.sum(rv_vals==0)}, T={np.sum(rv_vals==1)}, B={np.sum(rv_vals==2)}, A={np.sum(rv_vals==3)}, W={np.sum(rv_vals==4)}"
    )

# Also inspect constant-u_tilde slice at the row with maximum r_max_anti
anti_pts = np.argwhere(reg == 3)
if len(anti_pts) > 0:
    vals = [r[p[0], p[1]] for p in anti_pts]
    best = anti_pts[int(np.argmax(vals))]
    i_a, j_a = int(best[0]), int(best[1])
    print(f"\n=== Peak anti-trapped point: i={i_a}, j={j_a}, ut={ut[i_a]:.2f}, v={v[j_a]:.2f}, r_max_anti={r[i_a, j_a]:.4f} ===")
    print("  Check neighborhood along constant v (j={j_a}):")
    for ii in range(max(1, i_a - 6), min(len(ut), i_a + 12)):
        if np.isnan(r[ii, j_a]):
            continue
        dut = ut[ii] - ut[ii-1]
        ru = (r[ii, j_a] - r[ii-1, j_a]) / dut
        rv = (r[ii, j_a] - r[ii, j_a-1]) / dv
        print(f"    i={ii:3d} ut={ut[ii]:6.2f} r={r[ii,j_a]:.4f} r_ut={ru:+.5f} r_v={rv:+.5f} sig={sig[ii,j_a]:.2f} reg={chars[int(reg[ii,j_a])]}")
