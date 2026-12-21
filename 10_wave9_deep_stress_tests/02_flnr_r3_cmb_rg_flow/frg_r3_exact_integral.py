import numpy as np
from scipy.integrate import solve_ivp
from frg_r3_analysis import UV, beta

H_inf = 6.1e-6
M_St = 1.24e-5
u2_bar = 1.0 / (6.0 * M_St**2)  # 1.0839e9 M_Pl^-2
planck_2sig = 3.075e-6

print("=== EXACT MATCHED FRG lambda_3(k) -> CMB gamma_3(k_inf) ===")
print(f"H_inf = {H_inf:.3e} M_Pl, M_St = {M_St:.3e} M_Pl, u2_bar = {u2_bar:.4e} M_Pl^-2")
print(f"Planck 2018 2-sigma bound: |gamma_3| <= {planck_2sig:.3e}\n")

for conv_name, factor in [("Unreduced (G = M_Pl^-2)", 1.0), ("Reduced (8pi G = M_Pl^-2)", 8*np.pi)]:
    print(f"==================== {conv_name} ====================")
    l1_inf = -factor / H_inf**2
    l2_inf = -factor * u2_bar
    t_max = np.log(1.0 / H_inf)

    def rhs_bg(t, y3):
        return beta(t, np.array([y3[0], y3[1], y3[2], 0.0]))[:3]
    def ev_uv(t, y3):
        return y3[1] + factor * 1.0
    ev_uv.terminal = True

    sol_up = solve_ivp(rhs_bg, (0.0, t_max + 0.8), [0.0, l1_inf, l2_inf],
                       method='Radau', rtol=1e-8, atol=1e-8, dense_output=True, events=[ev_uv])
    t_uv = sol_up.t[-1]
    t_ext = np.log(0.1) # k = 0.1 H_inf
    sol_dn = solve_ivp(rhs_bg, (0.0, t_ext), [0.0, l1_inf, l2_inf],
                       method='Radau', rtol=1e-8, atol=1e-8, dense_output=True)

    # Build exact q3(t) from the linear-in-l3 approximation:
    # beta_3(t, l3=0) = q3(t). For |l3| << |l2|, d(beta_3)/d(l3) ~ +2.
    # Exact integral solution of dl3/dt = 2*l3 + q3(t) going downward from t_uv to t:
    #   l3(t) = e^{2(t - t_uv)} l3(t_uv) - e^{2t} * int_t^{t_uv} e^{-2s} q3(s) ds
    ts_int = np.linspace(t_ext, t_uv, 2000)
    q3_vals = np.array([
        beta(s, np.array([*(sol_up.sol(s) if s >= 0 else sol_dn.sol(s)), 0.0]))[3]
        for s in ts_int
    ])
    # Compute cumulative integral from t_uv downward using trapezoid rule
    integrand = np.exp(-2.0 * ts_int) * q3_vals
    # Integrate from t_i to t_uv
    I_from_t_to_uv = np.zeros_like(ts_int)
    for i in range(len(ts_int) - 2, -1, -1):
        I_from_t_to_uv[i] = I_from_t_to_uv[i + 1] + 0.5 * (integrand[i] + integrand[i + 1]) * (ts_int[i + 1] - ts_int[i])
    l3_part = -np.exp(2.0 * ts_int) * I_from_t_to_uv

    # Check linear prediction at k_inf = H_inf (t = 0)
    i0 = np.argmin(np.abs(ts_int - 0.0))
    l3_part_0 = l3_part[i0]
    gam3_part_0 = l1_inf * l3_part_0 / (36.0 * l2_inf**2)
    print(f"Background t_uv = {t_uv:.4f} (k_UV = {H_inf*np.exp(t_uv):.3f} M_Pl)")
    print(f"Particular (inhomogeneous quantum-induced) solution at k_inf = H_inf:")
    print(f"  lam_3^part(H_inf) = {l3_part_0:+.6e}")
    print(f"  gam_3^part(H_inf) = {gam3_part_0:+.6e}  (|gam3|/bound = {abs(gam3_part_0)/planck_2sig:.3e})")

    # Print table over lam_3(M_Pl)
    print(f"\n  {'lam_3(k_UV)':>12} | {'lam_3^hom(H_inf)':>16} | {'lam_3^tot(H_inf)':>16} | {'gam3(H_inf)':>13} | {'|gam3|/bound':>12}")
    for l3_uv in [-1e6, -1e2, -0.4867, 0.0, +0.4867, +1e2, +1e6]:
        l3_hom = np.exp(-2.0 * t_uv) * l3_uv
        l3_tot = l3_hom + l3_part_0
        gam3 = l1_inf * l3_tot / (36.0 * l2_inf**2)
        print(f"  {l3_uv:+12.3e} | {l3_hom:+16.4e} | {l3_tot:+16.4e} | {gam3:+13.5e} | {abs(gam3)/planck_2sig:12.3e}")

    # Now check nonlinear correction! Verify q3 with l3 = l3_part(t) vs l3 = 0
    print(f"\n  --- Trajectory Table ({conv_name}), lam_3(k_UV) = -0.4867 ---")
    print(f"  {'t=ln(k/k_UV)':>12} | {'k/M_Pl':>9} | {'lam_1':>10} | {'lam_2':>10} | {'lam_3^lin':>11} | {'q3(l3=0)':>11} | {'q3(l3=lin)':>11} | {'gam3(k)':>12}")
    sample_idx = np.linspace(len(ts_int)-1, i0, 11, dtype=int)
    for k in sample_idx:
        s = ts_int[k]
        bg = sol_up.sol(s) if s >= 0 else sol_dn.sol(s)
        l3_k = np.exp(2.0*(s - t_uv))*(-0.4867) + l3_part[k]
        q3_lin = beta(s, np.array([bg[0], bg[1], bg[2], l3_k]))[3] - 2.0 * l3_k
        gam3_k = bg[1] * l3_k / (36.0 * bg[2]**2)
        print(f"  {s - t_uv:12.3f} | {H_inf*np.exp(s):9.3e} | {bg[1]:+10.3e} | {bg[2]:+10.3e} | {l3_k:+11.3e} | {q3_vals[k]:+11.3e} | {q3_lin:+11.3e} | {gam3_k:+12.4e}")

    # Sensitivity scan over k_inf / H_inf in [0.1, 10]
    print(f"\n  --- Sensitivity Scan: k_inf / H_inf in [0.1, 10] ({conv_name}) ---")
    print(f"  {'k_inf/H_inf':>11} | {'k_inf/M_Pl':>10} | {'lam_3(k_inf)':>12} | {'gam3(k_inf)':>12} | {'|gam3|/bound':>12} | {'Status':>6}")
    for alpha in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]:
        ta = np.log(alpha)
        j = np.argmin(np.abs(ts_int - ta))
        bg = sol_up.sol(ts_int[j]) if ts_int[j] >= 0 else sol_dn.sol(ts_int[j])
        l3a = np.exp(2.0*(ts_int[j] - t_uv))*(-0.4867) + l3_part[j]
        gam3a = bg[1] * l3a / (36.0 * bg[2]**2)
        ratio = abs(gam3a) / planck_2sig
        print(f"  {alpha:11.2f} | {alpha*H_inf:10.3e} | {l3a:+12.4e} | {gam3a:+12.4e} | {ratio:12.3e} | {'PASS' if ratio <= 1 else 'FAIL':>6}")
    print()
