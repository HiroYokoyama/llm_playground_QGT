"""
Analyze w33_a2_results.json and compute exact scheme spreads,
physical mass poles, and IR RG running summary.
"""
import json
import math
import numpy as np

with open('w33_a2_results.json') as f:
    data = json.load(f)

runs = data['runs']
ir_flows = data['ir_flows']
meta = data['metadata']

# Matched 5-coupling branches with beta_C2* > 0 and compact alpha_R* (|alpha_R*| < 0.2):
# - 5c_SM_litim_T1: FP[0] (n_rel=5, xi~0.29) and FP[2] (n_rel=3, xi~-0.006)
# - 5c_SM_litim_T2: FP[1] (n_rel=5, xi~0.29) and FP[2] (n_rel=3, xi~-0.001)
# - 5c_SM_exp_T1:   FP[1] (n_rel=5, xi~0.49) and FP[2] (n_rel=4, xi~0.002)
# - 5c_SM_exp_T2:   FP[0] (n_rel=5, xi~0.53)

def print_spread(title, branch_map):
    print(f"\n=== SCHEME SPREAD: {title} ===")
    keys = ['g_star', 'lambda_star', 'alpha_R_star', 'beta_C2_star', 'xi_H_star']
    for k in keys:
        vals = [fp[k] for fp in branch_map.values()]
        print(f"  {k:14s}: min={min(vals):+.6f}, max={max(vals):+.6f}, span={max(vals)-min(vals):.6f}, vals={[round(v,5) for v in vals]}")
    for i in range(5):
        vals = [fp['thetas_real'][i] for fp in branch_map.values()]
        print(f"  Re(theta_{i+1})   : min={min(vals):+.4f}, max={max(vals):+.4f}, span={max(vals)-min(vals):.4f}, vals={[round(v,4) for v in vals]}")
    n_rels = {lbl: fp['n_relevant'] for lbl, fp in branch_map.items()}
    print(f"  n_relevant    : {n_rels}")
    m2_vals = {lbl: round(fp['m2_sq_over_MP2'], 4) for lbl, fp in branch_map.items() if 'm2_sq_over_MP2' in fp}
    print(f"  m2^2 / M_P^2  : {m2_vals}")

# Branch A: Non-minimal Higgs branch (xi_H* ~ 0.29 - 0.53, converges in ALL 4 schemes!)
branch_A = {
    'litim_T1': runs['5c_SM_litim_T1'][0],
    'litim_T2': runs['5c_SM_litim_T2'][1],
    'exp_T1':   runs['5c_SM_exp_T1'][1],
    'exp_T2':   runs['5c_SM_exp_T2'][0],
}
print_spread("Branch A (5c, beta_C2* > 0, non-minimal xi_H* ~ 0.29..0.53, ALL 4 schemes)", branch_A)

# Branch B: Near-minimal Higgs branch (xi_H* ~ 0, 3 of 4 schemes)
branch_B = {
    'litim_T1': runs['5c_SM_litim_T1'][2],
    'litim_T2': runs['5c_SM_litim_T2'][2],
    'exp_T1':   runs['5c_SM_exp_T1'][2],
}
print_spread("Branch B (5c, beta_C2* > 0, near-minimal xi_H* ~ 0, 3 schemes)", branch_B)

# Check if ANY 4c or 5c FP has BOTH alpha_R* > 0 AND beta_C2* > 0
print("\n=== CHECK: FPs WITH BOTH alpha_R* > 0 AND beta_C2* > 0 ===")
both_pos = []
for cfg, fps in runs.items():
    if cfg.startswith('3c'):
        continue
    for fp in fps:
        if fp['alpha_R_star'] > 0 and fp['beta_C2_star'] > 0:
            both_pos.append((cfg, fp['index'], fp['g_star'], fp['lambda_star'], fp['alpha_R_star'], fp['beta_C2_star'], fp['xi_H_star'], fp['n_relevant']))
            print(f"  {cfg} FP[{fp['index']}]: g={fp['g_star']:.5f}, lam={fp['lambda_star']:.5f}, alpha_R={fp['alpha_R_star']:.5f}, beta_C2={fp['beta_C2_star']:.5f}, xi_H={fp['xi_H_star']:.5f}, n_rel={fp['n_relevant']}")
if not both_pos:
    print("  NONE found!")

# Analytical 1-loop C^2 coefficient check
b_grav = meta['B_C_GRAV_1LOOP']
b_sm = meta['B_C_SM']
b_tot = (b_grav + b_sm) / ((4 * math.pi) ** 2)
print(f"\n=== 1-LOOP WEYL-SQUARED RUNNING CHECK ===")
print(f"  b_C_grav = {b_grav:.4f}, b_C_SM = {b_sm:.6f}, sum = {b_grav+b_sm:.6f}")
print(f"  beta_C2^(1-loop) = +(b_grav + b_sm) / (16 pi^2) = +{b_tot:.6f} > 0")
print(f"  => As k decreases in IR (t = ln(k/k_UV) < 0), beta_C2(k) DECREASES toward 0.")
for lbl, fl in ir_flows.items():
    b_uv = fl['y_uv'][3]
    b_ir = fl['y_ir'][3]
    t_end = fl['t_end']
    t0 = fl['t_zero_1loop_analytic']
    m2_uv = fl['m2_sq_over_MP2_uv']
    m2_ir = fl['m2_sq_over_MP2_ir']
    print(f"  {lbl:15s}: beta_C2 {b_uv:.5f} -> {b_ir:.5f} (t=0->{t_end:.2f}), m2^2/M_P^2 {m2_uv:.3f} -> {m2_ir:.3f}, t_1loop_zero={t0:.3f} (k/k_UV={math.exp(t0):.3e})")
