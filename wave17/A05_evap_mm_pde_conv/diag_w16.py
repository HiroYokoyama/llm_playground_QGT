#!/usr/bin/env python3
"""Quick diagnostic of Wave 16 Bianchi residuals at aH=3e-2, eta=0.15."""
import sys, math
import numpy as np
sys.path.insert(0, "/working_dir/c_5987e823499445e7")
from wave16_evap_strong import solve_evap_mm_v16

for nv, dut, mr in [(200, 0.16, 500), (400, 0.08, 1000)]:
    res = solve_evap_mm_v16(
        N_v=nv, du_tilde_0=dut, max_rows=mr,
        alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
        ode_sub=16, tol=1e-10, return_fields=True,
    )
    print(f"=== N_v={nv} rows={res['rows_taken']} t={res['elapsed_s']:.1f}s ===")
    print(f"  substep_triggers={res['substep_triggers']} sigma_cap_hits={res['sigma_cap_hits']} r_ceil_hits={res['r_ceil_hits']}")
    print(f"  c_gauge_max={res['c_gauge_max']:.4f} u_phys_end={res['u_phys_end']:.4f} u_tilde_end={res['u_tilde_end']:.4f}")
    print(f"  Bu_med={res['B_u_norm_med']:.4e} Bv_med={res['B_v_norm_med']:.4e} Bn_med={res['B_res_norm_med']:.4e}")
    print(f"  B_raw_med={res['B_res_raw_med']:.4e} B_raw_max={res['B_res_raw_max']:.4e}")
    f = res["fields"]
    r_arr = f["r"]
    s_arr = f["sig"]
    p_arr = f["phi"]
    u_phys = f["u_phys"]
    u_tilde = f["u_tilde"]
    c_arr = f["c_gauge"]
    F_H = f["F_H"]
    F_back = f["F_back"]
    v_arr = f["v"]
    dv = res["dv"]
    n_rows = r_arr.shape[0]
    dc = np.diff(c_arr)
    print(f"  c_gauge: max|dc|={np.max(np.abs(dc)):.4f}, num |dc|>=0.999: {np.sum(np.abs(dc)>=0.999)}, num |dc|>0.01: {np.sum(np.abs(dc)>0.01)}")

    # Compute spatial distribution of B_v and B_u
    inv_Kc = 1.0 / 10.0
    bu_map = np.full((n_rows, nv), np.nan)
    bv_map = np.full((n_rows, nv), np.nan)
    for i in range(1, n_rows - 1):
        hm = u_phys[i] - u_phys[i - 1]
        hp = u_phys[i + 1] - u_phys[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        denom_u = hm * hp * (hm + hp)
        scale_u = math.exp(-2.0 * min(c_arr[i], 300.0))
        su2 = scale_u * scale_u
        rm, rc, rp = r_arr[i-1, 1:-1], r_arr[i, 1:-1], r_arr[i+1, 1:-1]
        rl, rr = r_arr[i, :-2], r_arr[i, 2:]
        ok = np.isfinite(rm) & np.isfinite(rc) & np.isfinite(rp) & np.isfinite(rl) & np.isfinite(rr)
        if not np.any(ok):
            continue
        r_u = (hm**2 * rp[ok] + (hp**2 - hm**2) * rc[ok] - hp**2 * rm[ok]) / denom_u
        r_uu = 2.0 * (hm * rp[ok] - (hm + hp) * rc[ok] + hp * rm[ok]) / denom_u
        s_u = (hm**2 * s_arr[i+1, 1:-1][ok] + (hp**2 - hm**2) * s_arr[i, 1:-1][ok] - hp**2 * s_arr[i-1, 1:-1][ok]) / denom_u
        p_u = (hm**2 * p_arr[i+1, 1:-1][ok] + (hp**2 - hm**2) * p_arr[i, 1:-1][ok] - hp**2 * p_arr[i-1, 1:-1][ok]) / denom_u
        r_v = (rr[ok] - rl[ok]) / (2.0 * dv)
        r_vv = (rr[ok] - 2.0 * rc[ok] + rl[ok]) / (dv * dv)
        s_v = (s_arr[i, 2:][ok] - s_arr[i, :-2][ok]) / (2.0 * dv)
        p_v = (p_arr[i, 2:][ok] - p_arr[i, :-2][ok]) / (2.0 * dv)
        om2 = np.exp(np.clip(2.0 * s_arr[i, 1:-1][ok], -80, 80))
        rc_s = np.maximum(rc[ok], 1e-4)
        m_loc = 0.5 * rc_s * (1.0 + 4.0 * r_u * r_v / om2)
        K_loc = 48.0 * m_loc**2 / rc_s**6
        x = np.minimum(np.maximum(0.0, K_loc) * inv_Kc, 1e10)
        Ge = 1.0 - x**2 / (1.0 + x**2)
        Cu = (r_uu - 2.0 * s_u * r_u + rc_s * Ge * p_u**2 + F_back[i] / rc_s) * su2
        su = (np.abs(r_uu) + np.abs(2.0 * s_u * r_u) + np.abs(rc_s * Ge * p_u**2) + np.abs(F_back[i] / rc_s)) * su2 + 1e-6
        Cv = r_vv - 2.0 * s_v * r_v + rc_s * Ge * p_v**2 - F_H[1:-1][ok] / rc_s
        sv = np.abs(r_vv) + np.abs(2.0 * s_v * r_v) + np.abs(rc_s * Ge * p_v**2) + np.abs(F_H[1:-1][ok] / rc_s) + 1e-6
        idx = np.where(ok)[0] + 1
        bu_map[i, idx] = np.abs(Cu) / su
        bv_map[i, idx] = np.abs(Cv) / sv

    # Slice by u_tilde and v
    print("  Bv_med by v range:")
    for v0, v1 in [(0, 6), (6, 15), (15, 30), (30, 50)]:
        m = (v_arr >= v0) & (v_arr < v1)
        vals = bv_map[:, m]
        vals = vals[np.isfinite(vals)]
        print(f"    v in [{v0:2d},{v1:2d}): Bv_med={np.median(vals):.3e} Bv_p90={np.percentile(vals,90):.3e} Bv_max={np.max(vals):.3e}")
    print("  Bv_med by row band (i/n_rows):")
    for f0, f1 in [(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
        i0, i1 = int(f0 * n_rows), int(f1 * n_rows)
        vals = bv_map[i0:i1, :]
        vals = vals[np.isfinite(vals)]
        buv = bu_map[i0:i1, :]
        buv = buv[np.isfinite(buv)]
        if len(vals):
            print(f"    rows [{i0:3d},{i1:3d}): Bv_med={np.median(vals):.3e} Bu_med={np.median(buv):.3e} r_med={np.nanmedian(r_arr[i0:i1,:]):.3f}")
    # Check boundary vs interior
    print("  Bv_med at row i=1 (near u=0):", np.nanmedian(bv_map[1, :]), "max:", np.nanmax(bv_map[1, :]))
    print("  Bv_med at row i=2:", np.nanmedian(bv_map[2, :]), "max:", np.nanmax(bv_map[2, :]))
    print("  Bu_med at col j=1 (near v=0):", np.nanmedian(bu_map[:, 1]), "max:", np.nanmax(bu_map[:, 1]))
    print("  Bu_med at col j=2:", np.nanmedian(bu_map[:, 2]), "max:", np.nanmax(bu_map[:, 2]))
    # Check region around r_min
    mask_core = np.isfinite(r_arr) & (r_arr < 2.0) & np.isfinite(bv_map)
    print(f"  Core (r<2): count={np.sum(mask_core)} Bv_med={np.median(bv_map[mask_core]):.3e} Bu_med={np.median(bu_map[mask_core]):.3e}")
    # Check exterior (r>3)
    mask_ext = np.isfinite(r_arr) & (r_arr > 3.0) & np.isfinite(bv_map)
    print(f"  Ext  (r>3): count={np.sum(mask_ext)} Bv_med={np.median(bv_map[mask_ext]):.3e} Bu_med={np.median(bu_map[mask_ext]):.3e}")
