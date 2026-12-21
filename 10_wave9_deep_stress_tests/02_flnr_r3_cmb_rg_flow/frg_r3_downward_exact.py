import numpy as np
from frg_r3_analysis import UV, beta, rk4_integrate

H_inf = 6.1e-6
M_St = 1.24e-5
u2_bar = 1.0 / (6.0 * M_St**2)  # 1.0839e9 M_Pl^-2
planck_2sig = 3.075e-6

print("=== EXACT DOWNWARD RG FLOW: k_start = M_Pl -> k_inf = alpha * H_inf ===")
print("For large |lam_2| = 1.084e9, we start at k_start = M_Pl with lam_0 = 0.119, lam_1 = -1.0,")
print("lam_2 = -1.084e9 (fixed by A_s = 2.1e-9), and various UV values of lam_3(M_Pl).")

for conv_name, factor in [("Unreduced (G = M_Pl^-2)", 1.0), ("Reduced (8pi G = M_Pl^-2)", 8*np.pi)]:
    print(f"\n==================== {conv_name} ====================")
    l2_0 = -factor * u2_bar
    # Start at k = 1.0 M_Pl where g = 1.0 (unreduced) or 8*pi*g_red = 1.0
    l1_0 = -factor * 1.0
    l0_0 = 0.1194 # matches Lambda_IR = 0 asymptotically
    t_end = np.log(H_inf) # ~ -12.007

    for l3_0 in [-1e6, -1e2, -0.4867, 0.0, +0.4867, +1e2, +1e6]:
        y0 = np.array([l0_0, l1_0, l2_0, l3_0])
        ts, ys = rk4_integrate(y0, 0.0, t_end, n_steps=1500)
        yf = ys[-1]
        gam3_f = yf[1] * yf[3] / (36.0 * yf[2]**2)
        ratio = abs(gam3_f) / planck_2sig
        print(f"  lam_3(M_Pl)={l3_0:+10.3e} | lam_3(H_inf)={yf[3]:+11.4e} | "
              f"lam_1(H_inf)={yf[1]:+10.3e} | lam_2(H_inf)={yf[2]:+10.3e} | "
              f"gam3(H_inf)={gam3_f:+11.4e} | |gam3|/bound={ratio:.3e}")

    # Full trajectory table for lam_3(M_Pl) = -0.4867 (exact Wave 5 NGFP value!)
    y0 = np.array([l0_0, l1_0, l2_0, -0.4867])
    ts, ys = rk4_integrate(y0, 0.0, t_end, n_steps=1500)
    print(f"\n  --- Detailed Downward Trajectory ({conv_name}), lam_3(M_Pl) = -0.4867 ---")
    print(f"  {'t=ln(k/M_Pl)':>12} | {'k/M_Pl':>9} | {'lam_0':>10} | {'lam_1':>10} | {'lam_2':>10} | {'lam_3':>11} | {'gam3(k)':>12}")
    idxs = np.linspace(0, len(ts)-1, 13, dtype=int)
    for i in idxs:
        y = ys[i]
        k_mpl = np.exp(ts[i])
        gam3 = y[1] * y[3] / (36.0 * y[2]**2)
        print(f"  {ts[i]:12.3f} | {k_mpl:9.3e} | {y[0]:+10.3e} | {y[1]:+10.3e} | {y[2]:+10.3e} | {y[3]:+11.4e} | {gam3:+12.4e}")

# Sensitivity scan over k_inf / H_inf in [0.1, 10]
print("\n=== SENSITIVITY SCAN: k_inf / H_inf in [0.1, 10] (lam_3(M_Pl) = -0.4867) ===")
for conv_name, factor in [("Unreduced (G = M_Pl^-2)", 1.0), ("Reduced (8pi G = M_Pl^-2)", 8*np.pi)]:
    print(f"\n  [{conv_name}]")
    l2_0 = -factor * u2_bar
    l1_0 = -factor * 1.0
    l0_0 = 0.1194
    y0 = np.array([l0_0, l1_0, l2_0, -0.4867])
    t_min = np.log(0.1 * H_inf)
    ts, ys = rk4_integrate(y0, 0.0, t_min, n_steps=2000)
    print(f"  {'k_inf/H_inf':>11} | {'k_inf/M_Pl':>10} | {'lam_3(k_inf)':>12} | {'gam3(k_inf)':>12} | {'|gam3|/bound':>12} | {'Status':>8}")
    for alpha in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]:
        t_target = np.log(alpha * H_inf)
        j = np.argmin(np.abs(ts - t_target))
        y = ys[j]
        gam3 = y[1] * y[3] / (36.0 * y[2]**2)
        ratio = abs(gam3) / planck_2sig
        status = "PASS" if ratio <= 1.0 else "FAIL"
        print(f"  {alpha:11.2f} | {alpha*H_inf:10.3e} | {y[3]:+12.4e} | {gam3:+12.4e} | {ratio:12.3e} | {status:>8}")
