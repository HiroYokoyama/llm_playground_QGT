import numpy as np
from scipy.integrate import solve_ivp
from frg_r3_analysis import UV, beta

H_inf = 6.1e-6
M_St = 1.24e-5
u2_bar = 1.0 / (6.0 * M_St**2)  # 1.0839e9 M_Pl^-2
planck_2sig = 3.075e-6

print("=== CLEAN MATCHED FRG RG-FLOW (NO LAMBDA_0 POLE ARTIFACT) ===")
print(f"H_inf = {H_inf:.3e} M_Pl, M_St = {M_St:.3e} M_Pl, u2_bar = {u2_bar:.4e} M_Pl^-2")
print(f"Planck 2018 2-sigma bound: |gamma_3| <= {planck_2sig:.3e}\n")

for conv_name, factor in [("Unreduced (G = M_Pl^-2)", 1.0), ("Reduced (8pi G = M_Pl^-2)", 8*np.pi)]:
    print(f"==================== {conv_name} ====================")
    l1_inf = -factor / H_inf**2
    l2_inf = -factor * u2_bar
    t_max = np.log(1.0 / H_inf) # k_inf -> M_Pl

    # Step 1: Integrate (l0, l1, l2) UPWARD with l3=0 (or small) using exactRadau
    # so Lambda_IR = 0 is imposed EXACTLY at k_inf!
    def rhs_bg(t, y3):
        b = beta(t, np.array([y3[0], y3[1], y3[2], 0.0]))
        return b[:3]

    def ev_uv(t, y3):
        return y3[1] + factor * 1.0  # stop at k = M_Pl (g = 1 or 8pi g = 1)
    ev_uv.terminal = True

    sol_up = solve_ivp(
        rhs_bg, (0.0, t_max + 0.5),
        np.array([0.0, l1_inf, l2_inf]),
        method='Radau', rtol=1e-8, atol=1e-8, dense_output=True, events=[ev_uv]
    )
    t_uv = sol_up.t[-1]
    y_uv = sol_up.y[:, -1]
    print(f"Step 1 (upward Lambda_IR=0 background): success={sol_up.success}, t_uv={t_uv:.4f}")
    print(f"  At k = M_Pl: l0={y_uv[0]:+.4f}, l1={y_uv[1]:+.4f}, l2={y_uv[2]:+.4e}")
    print(f"  At k = k_inf: l0=0.0, l1={l1_inf:+.4e}, l2={l2_inf:+.4e}")
    print(f"  (Check: DT0 > -1? max DT0 along flow = {max(UV([sol_up.y[0,i], sol_up.y[1,i], sol_up.y[2,i], 0.0])[2] for i in range(len(sol_up.t))):+.3e})")
    print(f"  (Check: DS0 > -1? max DS0 along flow = {max(UV([sol_up.y[0,i], sol_up.y[1,i], sol_up.y[2,i], 0.0])[3] for i in range(len(sol_up.t))):+.3e})")

    # Step 2: Print exact q3(t) = beta_3(t) - 2*l3 along this smooth Lambda_IR=0 trajectory
    # and integrate the EXACT nonlinear l3(t) ODE DOWNWARD from t = t_uv to t = 0
    # with background (l0(t), l1(t), l2(t)) = sol_up.sol(t)[:3]!
    def rhs_l3_down(t, l3_arr):
        bg = sol_up.sol(t)
        y = np.array([bg[0], bg[1], bg[2], l3_arr[0]])
        return np.array([beta(t, y)[3]])

    print("\n  Exact downward integration of lambda_3(k) from k = M_Pl -> k_inf = H_inf:")
    print(f"  {'lam_3(M_Pl)':>12} | {'lam_3(H_inf)':>13} | {'gam3(H_inf)':>13} | {'|gam3|/bound':>12} | {'Status':>6}")
    results_l3 = {}
    for l3_uv in [-1e6, -1e2, -10.0, -0.4867, 0.0, +0.4867, +10.0, +1e2, +1e6]:
        sol_l3 = solve_ivp(rhs_l3_down, (t_uv, 0.0), [l3_uv], method='Radau', rtol=1e-9, atol=1e-12, dense_output=True)
        l3_ir = sol_l3.y[0, -1]
        gam3_ir = l1_inf * l3_ir / (36.0 * l2_inf**2)
        ratio = abs(gam3_ir) / planck_2sig
        status = "PASS" if ratio <= 1.0 else "FAIL"
        results_l3[l3_uv] = (l3_ir, gam3_ir, sol_l3)
        print(f"  {l3_uv:+12.3e} | {l3_ir:+13.5f} | {gam3_ir:+13.5e} | {ratio:12.3e} | {status:>6}")

    # Step 3: Print detailed RG trajectory table for the Wave 5 NGFP value lam_3(M_Pl) = -0.4867
    sol_l3_ngfp = results_l3[-0.4867][2]
    print(f"\n  --- Exact RG Trajectory Table ({conv_name}), lam_3(M_Pl) = -0.4867 ---")
    print(f"  {'t=ln(k/M_Pl)':>12} | {'k/M_Pl':>9} | {'g_raw=-1/l1':>11} | {'lam_0':>9} | {'lam_1':>10} | {'lam_2':>10} | {'lam_3':>11} | {'q3':>9} | {'gam3(k)':>12}")
    t_grid = np.linspace(t_uv, 0.0, 13)
    for ti in t_grid:
        bg = sol_up.sol(ti)
        l3_i = float(sol_l3_ngfp.sol(ti)[0])
        yi = np.array([bg[0], bg[1], bg[2], l3_i])
        q3_i = beta(ti, yi)[3] - 2.0 * l3_i
        k_mpl = H_inf * np.exp(ti)
        g_raw = -1.0 / bg[1]
        gam3_i = bg[1] * l3_i / (36.0 * bg[2]**2)
        print(f"  {ti - t_uv:12.3f} | {k_mpl:9.3e} | {g_raw:11.3e} | {bg[0]:+9.4f} | {bg[1]:+10.3e} | {bg[2]:+10.3e} | {l3_i:+11.4e} | {q3_i:+9.4f} | {gam3_i:+12.4e}")

    # Step 4: Sensitivity scan over k_inf / H_inf in [0.1, 10]
    # Note: extend upward trajectory down to k = 0.1 H_inf first!
    t_ext = np.log(0.1) # -2.3026 below H_inf
    sol_down_bg = solve_ivp(
        rhs_bg, (0.0, t_ext),
        np.array([0.0, l1_inf, l2_inf]),
        method='Radau', rtol=1e-8, atol=1e-8, dense_output=True
    )
    def bg_any(t):
        return sol_up.sol(t) if t >= 0.0 else sol_down_bg.sol(t)
    def rhs_l3_any(t, l3_arr):
        bg = bg_any(t)
        return np.array([beta(t, np.array([bg[0], bg[1], bg[2], l3_arr[0]]))[3]])

    sol_l3_ext = solve_ivp(rhs_l3_any, (t_uv, t_ext), [-0.4867], method='Radau', rtol=1e-9, atol=1e-12, dense_output=True)
    print(f"\n  --- Sensitivity to k_inf / H_inf in [0.1, 10] ({conv_name}), lam_3(M_Pl) = -0.4867 ---")
    print(f"  {'k_inf/H_inf':>11} | {'k_inf/M_Pl':>10} | {'lam_3(k_inf)':>12} | {'gam3(k_inf)':>12} | {'|gam3|/bound':>12} | {'Status':>6}")
    for alpha in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]:
        ta = np.log(alpha)
        bg = bg_any(ta)
        l3a = float(sol_l3_ext.sol(ta)[0])
        gam3a = bg[1] * l3a / (36.0 * bg[2]**2)
        ratio = abs(gam3a) / planck_2sig
        print(f"  {alpha:11.2f} | {alpha*H_inf:10.3e} | {l3a:+12.4e} | {gam3a:+12.4e} | {ratio:12.3e} | {'PASS' if ratio <= 1 else 'FAIL':>6}")
    print()
