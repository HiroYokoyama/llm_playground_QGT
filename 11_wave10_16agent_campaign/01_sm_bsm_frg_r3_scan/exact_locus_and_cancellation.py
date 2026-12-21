import numpy as np
from scipy.optimize import root, brentq
from matter_rg_scanner import eval_AB, beta, find_fp, stability_eigs, gamma3_of

PLANCK_BOUND = 3.075e-6
GHOST_WALL = 1.9002e-2
WAVE9_PG = -2.8088e-2

# ------------------------------------------------------------------------------
# 1. Exact Type-I cancellation locus: where g3* = 0 (gamma3* = 0) at UV NGFP
# ------------------------------------------------------------------------------
print("=== 1. TYPE-I UV NGFP CANCELLATION LOCUS (g3* = 0, gamma3* = 0) ===")
g_sm_t1 = find_fp(4, 22.5, 12, "type1", [-6.78, -5.26, 1.16, 0.005]).x

def gam3_vs_NV(nv, ns=4.0, nd=22.5, g_init=None):
    # continue from SM (4,22.5,12) to (ns, nd, nv)
    g = g_sm_t1.copy() if g_init is None else g_init.copy()
    for f in np.linspace(0.1, 1.0, 15):
        sol = find_fp(4 + f*(ns-4), 22.5 + f*(nd-22.5), 12 + f*(nv-12), "type1", g)
        if sol.success and np.linalg.norm(sol.fun) < 1e-8:
            g = sol.x
    return gamma3_of(g), g

print("  At N_S=4, N_D=22.5, varying N_V in [0, 12]:")
for nv in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]:
    gam, g = gam3_vs_NV(nv)
    print(f"    NV={nv:2d}: g1*={g[1]:+.4f}, G*={-np.pi/g[1]:.4f}, g2*={g[2]:.4f}, g3*={g[3]:+.6f}, gamma3*={gam:+.4e}")

# Find exact zero crossing NV_crit at (NS=4, ND=22.5)
nv_crit = brentq(lambda x: gam3_vs_NV(x)[0], 0.0, 6.0, xtol=1e-6)
gam_c, g_c = gam3_vs_NV(nv_crit)
print(f"  --> Exact cancellation locus at (NS=4, ND=22.5): N_V^crit = {nv_crit:.4f} "
      f"(g1*={g_c[1]:.4f}, G*={-np.pi/g_c[1]:.4f}, g2*={g_c[2]:.4f}, g3*={g_c[3]:+.2e}, gamma3*={gam_c:+.2e})")

# Also check width of the Planck-allowed band |gamma3*| <= 3.075e-6 around N_V^crit
dgam_dnv = (gam3_vs_NV(nv_crit + 0.05)[0] - gam3_vs_NV(nv_crit - 0.05)[0]) / 0.1
half_width = PLANCK_BOUND / abs(dgam_dnv)
print(f"  --> Slope d(gamma3*)/dN_V = {dgam_dnv:+.4e} => Planck 2-sigma band width: delta_N_V = +/- {half_width:.4f}")

# Check cancellation locus for several (NS, ND) pairs:
print("\n  Cancellation locus N_V^crit across (NS, ND):")
for ns, nd in [(0, 0), (4, 0), (4, 22.5), (4, 24.0), (10, 22.5), (20, 22.5), (30, 22.5), (4, 30.0), (4, 40.0)]:
    try:
        nvc = brentq(lambda x: gam3_vs_NV(x, ns=ns, nd=nd)[0], 0.0, 25.0, xtol=1e-5)
        print(f"    (NS={ns:2d}, ND={nd:4.1f}) -> N_V^crit = {nvc:.4f}")
    except ValueError:
        g0, _ = gam3_vs_NV(0.0, ns=ns, nd=nd)
        g25, _ = gam3_vs_NV(25.0, ns=ns, nd=nd)
        print(f"    (NS={ns:2d}, ND={nd:4.1f}) -> no root in [0,25] (gamma3(0)={g0:+.3e}, gamma3(25)={g25:+.3e})")

# ------------------------------------------------------------------------------
# 2. Clean Type-II table (single continuous physical branch starting from SM)
# ------------------------------------------------------------------------------
print("\n=== 2. TYPE-II UV NGFP CLEAN BRANCH (single physical SM branch) ===")
g_sm_t2 = find_fp(4, 22.5, 12, "type2", [-8.023, -1.510, 0.215, -0.0436]).x
g_smnu_t2 = find_fp(4, 24.0, 12, "type2", g_sm_t2).x
print(f"  SM (4,22.5,12)      : g*=({g_sm_t2[0]:.4f}, {g_sm_t2[1]:.4f}, {g_sm_t2[2]:.4f}, {g_sm_t2[3]:.5f}), G*={-np.pi/g_sm_t2[1]:.4f}, gamma3*={gamma3_of(g_sm_t2):+.4e}")
print(f"  SM+3nu_R (4,24,12)  : g*=({g_smnu_t2[0]:.4f}, {g_smnu_t2[1]:.4f}, {g_smnu_t2[2]:.4f}, {g_smnu_t2[3]:.5f}), G*={-np.pi/g_smnu_t2[1]:.4f}, gamma3*={gamma3_of(g_smnu_t2):+.4e}")

# Exact scalar & fermion G* pole (g1* = 0) in Type II:
g_s = g_sm_t2.copy()
for ns in np.linspace(4, 18, 29):
    sol = find_fp(ns, 22.5, 12, "type2", g_s)
    if sol.success and np.linalg.norm(sol.fun) < 1e-8:
        g_s = sol.x
        if g_s[1] > 0:
            print(f"  Type-II scalar sign-flip (G*<0 unphysical) crossed near N_S ~ {ns:.1f} (g1*={g_s[1]:+.4f})")
            break

g_f = g_sm_t2.copy()
for nd in np.linspace(22.5, 42, 40):
    sol = find_fp(4, nd, 12, "type2", g_f)
    if sol.success and np.linalg.norm(sol.fun) < 1e-8:
        g_f = sol.x
        if g_f[1] > 0:
            print(f"  Type-II fermion sign-flip (G*<0 unphysical) crossed near N_D ~ {nd:.1f} (g1*={g_f[1]:+.4f})")
            break

# ------------------------------------------------------------------------------
# 3. Direct IR forcing decomposition at k_inf = 6.1e-6 M_Pl
# ------------------------------------------------------------------------------
print("\n=== 3. DIRECT IR FORCING AT k_inf = 6.1e-6 M_Pl (M_St = 1.24e-5 M_Pl) ===")
k_inf = 6.1e-6
M_St = 1.24e-5
g1_inf = -8.0 * np.pi**2 / k_inf**2
g2_inf = abs(g1_inf) / (6.0 * (M_St / k_inf)**2)
print(f"  g1(k_inf) = {g1_inf:.4e}, g2(k_inf) = {g2_inf:.4e}, lambda2(k_inf) = {g2_inf/(4*np.pi)**2:.4e}")
for scheme in ["type2", "type1"]:
    for label, (ns, nd, nv) in [("Pure Grav", (0,0,0)), ("SM", (4,22.5,12)), ("SM+3nu_R", (4,24,12)), ("NV=24", (4,22.5,24))]:
        g_test = np.array([0.0, g1_inf, g2_inf, 0.0])
        _, b_rhs = eval_AB(g_test, ns, nd, nv, scheme)
        c3_rhs = b_rhs[3] # since g3=0, lhs_0[3]=0 => b_rhs[3] = c3
        g3_qfp = c3_rhs / 2.0 # exact solution to dg3 = 2*g3 + c3 = 0 => g3 = -c3/2, wait: lhs is dg3 - 2*g3 = c3 => g3 = -c3/2
        g3_qfp = -c3_rhs / 2.0
        gam3_qfp = g1_inf * g3_qfp / (36.0 * g2_inf**2)
        print(f"  [{scheme:5s}] {label:10s}: c3_total={c3_rhs:+.5e}, g3_qfp(k_inf)={g3_qfp:+.5e}, gamma3_qfp(k_inf)={gam3_qfp:+.4e}")
        
# Compare direct matter r^3 forcing to pure gravity at k_inf (Type I) and UV scale:
print("\n=== 4. R^2-THRESHOLD VS MATTER r^3 COMPARISON (Wave 9 benchmark) ===")
print(f"  Wave 9 pure-gravity benchmark: gamma3^FRG = {WAVE9_PG:+.4e}")
print(f"  Planck 2018 2-sigma bound:     |gamma3| <= {PLANCK_BOUND:.3e} (ratio: {abs(WAVE9_PG)/PLANCK_BOUND:.2f}x)")
print(f"  Scalaron ghost wall:           |gamma3|  = {GHOST_WALL:.4e} (ratio: {abs(WAVE9_PG)/GHOST_WALL:.3f}x)")
# In Type II (exact Litim): matter r^3 = 0 identically!
print("  Type-II exact Litim direct matter r^3 coefficient = 0 (CANNOT directly cancel R^2-threshold induction)")
print("  Type-I  exact Litim direct matter r^3 coefficient = -N_V / 192 (scalar & Dirac = 0)")
# In Wave 9 normalization, how large a direct matter contribution at k_inf would be needed
# to produce delta_gamma3 = +2.8088e-2?
# Since gamma3 = g1*g3 / (36*g2^2):
#   At k_inf: g3_needed = 36 * g2_inf^2 / g1_inf * (+2.8088e-2)
g3_needed_inf = 36.0 * g2_inf**2 / g1_inf * (-WAVE9_PG)
g3_needed_th  = 36.0 * (abs(-8*np.pi**2/M_St**2)/6.0)**2 / (-8*np.pi**2/M_St**2) * (-WAVE9_PG)
print(f"  Required g3 shift at k_inf to cancel Wave 9:  delta_g3(k_inf) = {g3_needed_inf:+.4e}")
print(f"  Required g3 shift at M_St  to cancel Wave 9:  delta_g3(M_St)  = {g3_needed_th:+.4e}")
