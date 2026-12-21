#!/usr/bin/env python3
"""Inspect individual terms of Cv and Cu where residuals are large."""
import sys, math
import numpy as np
sys.path.insert(0, "/working_dir/c_5987e823499445e7")
from wave16_evap_strong import solve_evap_mm_v16

res = solve_evap_mm_v16(
    N_v=200, du_tilde_0=0.16, max_rows=500,
    alpha_H=3e-2, M_scale=0.5, M_cut=0.05, eta_back=0.15,
    ode_sub=16, tol=1e-10, return_fields=True,
)
f = res["fields"]
r_arr, s_arr, p_arr = f["r"], f["sig"], f["phi"]
u_phys, c_arr = f["u_phys"], f["c_gauge"]
F_H, F_back, v_arr = f["F_H"], f["F_back"], f["v"]
dv = res["dv"]
n_rows, nv = r_arr.shape
inv_Kc = 1.0 / 10.0

def inspect_point(i, j, label):
    hm = u_phys[i] - u_phys[i - 1]
    hp = u_phys[i + 1] - u_phys[i]
    denom_u = hm * hp * (hm + hp)
    scale_u = math.exp(-2.0 * min(c_arr[i], 300.0))
    su2 = scale_u * scale_u
    r_u = (hm**2 * r_arr[i+1,j] + (hp**2 - hm**2) * r_arr[i,j] - hp**2 * r_arr[i-1,j]) / denom_u
    r_uu = 2.0 * (hm * r_arr[i+1,j] - (hm + hp) * r_arr[i,j] + hp * r_arr[i-1,j]) / denom_u
    s_u = (hm**2 * s_arr[i+1,j] + (hp**2 - hm**2) * s_arr[i,j] - hp**2 * s_arr[i-1,j]) / denom_u
    p_u = (hm**2 * p_arr[i+1,j] + (hp**2 - hm**2) * p_arr[i,j] - hp**2 * p_arr[i-1,j]) / denom_u
    r_v = (r_arr[i,j+1] - r_arr[i,j-1]) / (2*dv)
    r_vv = (r_arr[i,j+1] - 2*r_arr[i,j] + r_arr[i,j-1]) / (dv*dv)
    s_v = (s_arr[i,j+1] - s_arr[i,j-1]) / (2*dv)
    p_v = (p_arr[i,j+1] - p_arr[i,j-1]) / (2*dv)
    om2 = math.exp(max(-80, min(80, 2*s_arr[i,j])))
    rc = max(r_arr[i,j], 1e-4)
    m_loc = 0.5 * rc * (1 + 4*r_u*r_v/om2)
    K_loc = 48*m_loc**2 / rc**6
    x = min(max(0.0, K_loc)*inv_Kc, 1e10)
    Ge = 1.0 - x**2 / (1.0 + x**2)
    fh = F_H[j] / rc
    fb = F_back[i] / rc
    Cv = r_vv - 2*s_v*r_v + rc*Ge*p_v**2 - fh
    sv = abs(r_vv) + abs(2*s_v*r_v) + abs(rc*Ge*p_v**2) + abs(fh) + 1e-6
    Cu = (r_uu - 2*s_u*r_u + rc*Ge*p_u**2 + fb)*su2
    su = (abs(r_uu) + abs(2*s_u*r_u) + abs(rc*Ge*p_u**2) + abs(fb))*su2 + 1e-6
    print(f"[{label}] i={i}, j={j} (v={v_arr[j]:.2f}, r={rc:.4f}, m={m_loc:.4f}, K={K_loc:.4f}, Ge={Ge:.4f}):")
    print(f"  Cv={Cv:.3e} |norm|={abs(Cv)/sv:.4f} | r_vv={r_vv:.3e}, -2sv*rv={-2*s_v*r_v:.3e}, r*Ge*pv^2={rc*Ge*p_v**2:.3e}, -FH/r={-fh:.3e}")
    print(f"  Cu={Cu:.3e} |norm|={abs(Cu)/su:.4f} | r_uu*s2={r_uu*su2:.3e}, -2su*ru*s2={-2*s_u*r_u*su2:.3e}, r*Ge*pu^2*s2={rc*Ge*p_u**2*su2:.3e}, Fb/r*s2={fb*su2:.3e}")

inspect_point(1, 12, "row1_j12")
inspect_point(200, 160, "core_mid")
inspect_point(400, 160, "core_late")
inspect_point(400, 195, "core_end")
inspect_point(300, 50, "mid_v12")
inspect_point(100, 1, "col1_i100")
inspect_point(1, 1, "corner_1_1")
