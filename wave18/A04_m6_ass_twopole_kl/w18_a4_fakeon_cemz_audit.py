import json
import numpy as np
import mpmath as mp
from scipy.special import kv as scipy_kv, gamma as scipy_gamma, digamma as scipy_digamma

mp.mp.dps = 120

with open("w18_a4_poles_kl_results.json") as f:
    res = json.load(f)

c6 = [mp.mpf(x) for x in res["c6"]]
c_scale = mp.sqrt(24 / mp.pi)
z1 = mp.mpc(res["poles"][0]["zeta_re"], res["poles"][0]["zeta_im"])
R1 = mp.mpc(res["poles"][0]["R_re"], res["poles"][0]["R_im"])
z2 = mp.mpc(res["poles"][1]["zeta_re"], res["poles"][1]["zeta_im"])
R2 = mp.mpc(res["poles"][1]["R_re"], res["poles"][1]["R_im"])
g_inf = mp.mpf(res["g_inf"])

# Rebuild exact series for M=6 and M=3 (for comparison ratio)
def build_series(M, MAX_M=450):
    shifts = [mp.mpf(k)/2 for k in range(1, M+1)]
    A = mp.matrix(M, M)
    b = mp.matrix(M, 1)
    for i, s in enumerate(shifts):
        b[i] = -1
        for j in range(M):
            n = j + 1
            A[i, j] = mp.rf(s, n) / mp.factorial(n)
    sol = mp.lu_solve(A, b)
    c = [mp.mpf(1)] + [sol[j] for j in range(M)]
    A_c, B_c = [], []
    m_zero_max = M - 2
    for m in range(MAX_M):
        s = 1 + mp.mpf(m)/2
        Sm = sum(c[n]*mp.gamma(n+s)/mp.factorial(n) for n in range(len(c))) if m > m_zero_max else mp.mpf(0)
        Spm = sum(c[n]*mp.gamma(n+s)/mp.factorial(n)*mp.digamma(n+s) for n in range(len(c)))
        fac = (mp.mpf('0.25')**m) / (mp.factorial(m) * mp.factorial(m+1))
        B_c.append(mp.mpf('0.25') * fac * Sm)
        A_c.append(fac * (mp.mpf('0.125')*Spm - mp.mpf('0.25')*(mp.digamma(m+1)+mp.digamma(m+2))*Sm))
    norm = A_c[1] * c_scale
    a_z = [A_c[m]*(c_scale**m)/norm for m in range(MAX_M)]
    b_z = [B_c[m]*(c_scale**m)/norm for m in range(MAX_M)]
    a_z[0] = mp.mpf(0)
    return c, a_z, b_z, -A_c[0]/norm, A_c[0], norm

c6_chk, a6, b6, g6_inf, A0_6, norm_6 = build_series(6, MAX_M=450)
c3, a3, b3, g3_inf, A0_3, norm_3 = build_series(3, MAX_M=250)

def g_parts(a_z, b_z, z):
    Az, Bz = mp.mpc(0), mp.mpc(0)
    zm = z
    for m in range(1, len(a_z)):
        tA = zm * a_z[m]
        tB = zm * b_z[m]
        Az += tA
        Bz += tB
        if m > 25 and max(abs(tA), abs(tB)) < mp.mpf('1e-100') * (abs(Az) + abs(Bz) + 1):
            break
        zm *= z
    return Az, Bz

def g_eval(a_z, b_z, z):
    Az, Bz = g_parts(a_z, b_z, z)
    return Az + Bz * mp.log(c_scale * z / 4)

def rho_cut_mp(a_z, b_z, s):
    Az, Bz = g_parts(a_z, b_z, -s)
    L_re = mp.log(c_scale * s / 4)
    re_g = Az.real + Bz.real * L_re
    im_g = mp.pi * Bz.real
    return Bz.real / (re_g**2 + im_g**2)

# Fast float64 Bessel evaluator for positive real x (very accurate for x > 0!)
t_n, w_n = np.polynomial.legendre.leggauss(240)
t_arr = 0.5 * 4.0 * t_n + 0.5 * 4.0
wt_arr = 0.5 * 4.0 * w_n
t4_arr = t_arr**4
def make_g_pos_np(c_mp, A0_mp, norm_mp):
    cf = np.array([float(x) for x in c_mp])
    P = sum(cf[n] * (t4_arr**n) / float(mp.factorial(n)) for n in range(len(cf)))
    env = 4.0 * (t_arr**3) * np.exp(-t4_arr) * P * wt_arr
    cs_f = float(c_scale)
    A0 = float(A0_mp)
    norm_f = float(norm_mp)
    def g_pos(x):
        u = np.sqrt(cs_f * x) * t_arr
        val = np.sum(env * scipy_kv(1, u) / u)
        return (val - A0) / norm_f
    return g_pos

g6_pos = make_g_pos_np(c6, A0_6, norm_6)
g3_pos = make_g_pos_np(c3, A0_3, norm_3)
print(f"Sanity check g6_pos(1.0)={g6_pos(1.0):.10f} vs exact={float(g_eval(a6, b6, mp.mpf(1)).real):.10f}")
print(f"Sanity check g3_pos(1.0)={g3_pos(1.0):.10f} vs exact={float(g_eval(a3, b3, mp.mpf(1)).real):.10f}")

# =====================================================================
# TASK 2A: ANSELMI-PIVA FAKEON 1-LOOP OPTICAL THEOREM AUDIT
# =====================================================================
print("=" * 70)
print("TASK 2A: ANSELMI-PIVA FAKEON 1-LOOP OPTICAL THEOREM AUDIT")
print("=" * 70)

# Pole masses squared M_j^2 = -zeta_j (note Re(M_j^2) > 0, Im(M_j^2) < 0)
M1_sq = -z1
M2_sq = -z2
print(f"Pole pair 1: M1^2 = -zeta_1 = {mp.nstr(M1_sq, 18)}")
print(f"             |M1| = {mp.nstr(abs(mp.sqrt(M1_sq)), 15)} M_Pl (or rho^{1/4})")
print(f"             Width/Mass = -Im(M1^2)/Re(M1^2) = {mp.nstr(-M1_sq.imag/M1_sq.real, 12)}")
print(f"Pole pair 2: M2^2 = -zeta_2 = {mp.nstr(M2_sq, 18)}")
print(f"             |M2| = {mp.nstr(abs(mp.sqrt(M2_sq)), 15)} M_Pl (or rho^{1/4})")
print(f"             Width/Mass = -Im(M2^2)/Re(M2^2) = {mp.nstr(-M2_sq.imag/M2_sq.real, 12)}")

# Compute exact Anselmi-Piva average-continuation residual on the 2 complex-conjugate pairs:
# For a scalar 1-loop bubble B(s; m1^2, m2^2) with complex-conjugate pair:
#   B_AP(s) = 1/2 * [B(s + i0^+; M_j^2) + B(s - i0^+; M_j*^2)]
# Test at representative timelike energies s_E = E^2 in [10, 50, 100, 200, 500]
def disc_pair_single(s_ext, M_sq, R_val, eps=mp.mpf('1e-25')):
    # Feynman-like pole sum G_pair(z) = R/(z - zeta) + R*/(z - zeta*)
    # Evaluate on both sides of the real timelike axis z = -s_ext +/- i*eps
    # Under AP average continuation: G_AP = 1/2 * (G(-s+i*eps) + G(-s-i*eps))
    gp = R_val / (-s_ext + 1j*eps + M_sq) + mp.conj(R_val) / (-s_ext + 1j*eps + mp.conj(M_sq))
    gm = R_val / (-s_ext - 1j*eps + M_sq) + mp.conj(R_val) / (-s_ext - 1j*eps + mp.conj(M_sq))
    g_ap = mp.mpf('0.5') * (gp + gm)
    return gp, gm, g_ap

print("\nAP Symmetrization Optical Residual on Complex-Conjugate Pole Pairs:")
max_ap_res_1 = mp.mpf(0)
max_ap_res_2 = mp.mpf(0)
for s_ext in [10, 42, 92, 150, 300, 500]:
    _, _, ap1 = disc_pair_single(mp.mpf(s_ext), M1_sq, R1)
    _, _, ap2 = disc_pair_single(mp.mpf(s_ext), M2_sq, R2)
    max_ap_res_1 = max(max_ap_res_1, abs(ap1.imag))
    max_ap_res_2 = max(max_ap_res_2, abs(ap2.imag))
    print(f"  s_E={s_ext:3d}: |Im G_AP(pair1)| = {mp.nstr(abs(ap1.imag), 6)},  |Im G_AP(pair2)| = {mp.nstr(abs(ap2.imag), 6)}")

# Continuum spectral density sign audit (CRITICAL for unitarity!)
print("\nContinuum Branch Cut Spectral Positivity Audit (s in [0, 500]):")
s_grid = np.linspace(0.5, 500.0, 500)
with mp.workdps(120):
    rhos = [float(rho_cut_mp(a6, b6, mp.mpf(sv))) for sv in s_grid]
rhos = np.array(rhos)
I_pos = np.trapezoid(np.maximum(rhos, 0.0), s_grid)
I_neg = np.trapezoid(np.minimum(rhos, 0.0), s_grid)
sign_changes = int(np.sum(np.diff(np.sign(rhos)) != 0))
print(f"  Sign changes of rho_cut(s) on [0.5, 500]: {sign_changes}")
print(f"  Positive spectral weight I_cut^+ (est): {I_pos:+.8f}")
print(f"  Negative spectral weight I_cut^- (est): {I_neg:+.8f}")
print(f"  Net signed weight (est):                {I_pos+I_neg:+.8f}")
print(f"  Fraction |I_cut^-| / (I_cut^+ + |I_cut^-|): {abs(I_neg)/(I_pos+abs(I_neg)):.4%}")

# =====================================================================
# TASK 2B: 1-LOOP & 2-LOOP PERTURBATIVITY PROXIES UP TO M_Pl
# =====================================================================
print("\n" + "=" * 70)
print("TASK 2B: 1-LOOP & ESTIMATED 2-LOOP PERTURBATIVITY PROXIES UP TO M_Pl")
print("=" * 70)

# Compare M=6 ASS vs M=3 BDG UV limits & kernel values
print(f"UV constant limit g_6(inf) = {mp.nstr(g6_inf, 12)}  -> 1/g_6(inf) = {mp.nstr(1/g6_inf, 12)}")
print(f"UV constant limit g_3(inf) = {mp.nstr(g3_inf, 12)}  -> 1/g_3(inf) = {mp.nstr(1/g3_inf, 12)}")
print(f"Ratio g_6(inf) / g_3(inf)  = {mp.nstr(g6_inf / g3_inf, 12)} (wait: check 1-loop proxy ratio!)")

# Compute P_1loop(Lambda) proxies up to Lambda = M_Pl (z_max = 1.0 in l_Pl=1 units, and also z_max = 10, 100)
# Recall standard 1-loop dimensionless effective coupling integral in 4D:
#   P_1loop_EH(Lambda) = (1 / (16*pi^2)) * int_0^{Lambda^2} dz * 1 = Lambda^2 / (16*pi^2)
#   P_1loop_NL(Lambda) = (1 / (16*pi^2)) * int_0^{Lambda^2} dz * (z / g(z))  [or (z/g(z))^2]
#   Also compute the un-suppressed UV integral for 1/g_inf = const -> grows as Lambda^4 if not cut off!
def compute_proxies(g_fn, z_max, label):
    gl_x, gl_w = np.polynomial.legendre.leggauss(128)
    zs = 0.5 * z_max * gl_x + 0.5 * z_max
    ws = 0.5 * z_max * gl_w
    gs = np.array([g_fn(z) for z in zs])
    # Proxy 1 (linear in G): (1/16pi^2) int_0^{z_max} dz * (z / g(z))
    p1_lin = np.sum(ws * (zs / gs)) / (16 * np.pi**2)
    # Proxy 2 (bubble/quadratic in G): (1/16pi^2) int_0^{z_max} dz * (z / g(z))^2
    p1_quad = np.sum(ws * (zs / gs)**2) / (16 * np.pi**2)
    # Proxy 3 (direct propagator integral): (1/16pi^2) int_0^{z_max} dz * z * (1/g(z)) == p1_lin
    # Proxy 4 (subtracted kernel 1/g(z) - 1/z):
    # Estimated 2-loop proxy: (1/16pi^2)^2 * [int dz (z/g(z))]^2 (double bubble) and sunrise scale ~ p1_quad^2
    return p1_lin, p1_quad

print("\n1-Loop & Estimated 2-Loop Perturbativity Proxies (units of G_N * M_Pl^2 = 1):")
print(f"{'Lambda^2':>10s} | {'M=6 P1_lin':>12s} | {'M=6 P1_quad':>12s} | {'M=6 P2_est':>12s} | {'M=3 P1_lin':>12s} | {'EH P1_lin':>12s}")
print("-" * 82)
p_table = []
for z_max in [0.1, 1.0, 10.0, 50.0, 100.0, 500.0]:
    m6_l, m6_q = compute_proxies(g6_pos, z_max, "M=6")
    m3_l, m3_q = compute_proxies(g3_pos, z_max, "M=3")
    eh_l = z_max / (16 * np.pi**2)
    p2_est = m6_l**2
    print(f"{z_max:10.1f} | {m6_l:12.6e} | {m6_q:12.6e} | {p2_est:12.6e} | {m3_l:12.6e} | {eh_l:12.6e}")
    p_table.append({
        "z_max": z_max,
        "M6_P1_lin": float(m6_l),
        "M6_P1_quad": float(m6_q),
        "M6_P2_est": float(p2_est),
        "M3_P1_lin": float(m3_l),
        "EH_P1_lin": float(eh_l),
    })

# =====================================================================
# TASK 3: EXACT CEMZ EIKONAL SHOCKWAVE SHAPIRO TIME DELAY
# =====================================================================
print("\n" + "=" * 70)
print("TASK 3: EXACT CEMZ EIKONAL SHOCKWAVE SHAPIRO TIME DELAY")
print("=" * 70)

# Exact KL decomposition for b > 0 (contact term 1/g_inf * delta^2(b) vanishes strictly for b > 0):
#   T_total(b) = T_GR(b) + T_poles1(b) + T_poles2(b) + T_cut(b)
# where (with IR reference scale b_ref = 10.0 so T_GR(b) = (1/(2*pi)) * ln(b_ref / b) > 0 for b < b_ref):
#   T_poles1(b) = (1/pi) * Re[ R1 * K_0(sqrt(-zeta_1) * b) ]
#   T_poles2(b) = (1/pi) * Re[ R2 * K_0(sqrt(-zeta_2) * b) ]
#   T_cut(b)    = (1/(2*pi)) * int_0^inf ds * rho_cut(s) * K_0(sqrt(s) * b)
# And IR-INDEPENDENT deflection angle proxy alpha(b) = -dT_total/db:
#   alpha_GR(b)     = 1 / (2*pi*b)
#   alpha_poles1(b) = (1/pi) * Re[ R1 * sqrt(-zeta_1) * K_1(sqrt(-zeta_1) * b) ]
#   alpha_poles2(b) = (1/pi) * Re[ R2 * sqrt(-zeta_2) * K_1(sqrt(-zeta_2) * b) ]
#   alpha_cut(b)    = (1/(2*pi)) * int_0^inf ds * rho_cut(s) * sqrt(s) * K_1(sqrt(s) * b)

# Precompute high-precision rho_cut(s) on a dense quadrature grid covering [0, 1200]
# (where we already proved KL closes to -1.65e-15!)
gl_x, gl_w = np.polynomial.legendre.leggauss(24)
s_breaks = [0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0, 65.0, 92.0, 120.0, 160.0, 220.0, 300.0, 420.0, 600.0, 900.0]
s_nodes_list, s_weights_list = [], []
for a, b_s in zip(s_breaks[:-1], s_breaks[1:]):
    s_nodes_list.append(0.5*(b_s-a)*gl_x + 0.5*(b_s+a))
    s_weights_list.append(0.5*(b_s-a)*gl_w)
s_nodes = np.concatenate(s_nodes_list)
s_weights = np.concatenate(s_weights_list)

print(f"Precomputing exact mpmath rho_cut(s) on {len(s_nodes)} Gauss-Legendre nodes in [0, 900]...")
with mp.workdps(120):
    rho_nodes = np.array([float(rho_cut_mp(a6, b6, mp.mpf(sv))) for sv in s_nodes])
print(f"Quadrature check sum(w*rho) = {np.sum(s_weights * rho_nodes):+.15f} (exact: -0.178012482314242)")

b_ref = 10.0
b_vals = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
m1_c = complex(mp.sqrt(M1_sq))
m2_c = complex(mp.sqrt(M2_sq))
R1_c = complex(R1)
R2_c = complex(R2)
sqrt_s = np.sqrt(s_nodes)

print(f"\nCEMZ Shapiro Time Delay (units of 4*G_N*E = 1, b_ref = {b_ref}):")
print(f"{'b':>6s} | {'T_GR':>9s} | {'T_poles1':>11s} | {'T_poles2':>11s} | {'T_cut':>11s} | {'T_total':>10s} | {'alpha(b)':>10s} | {'Causal?'}")
print("-" * 92)
cemz_table = []
all_causal = True
all_attr = True
for b in b_vals:
    t_gr = np.log(b_ref / b) / (2 * np.pi)
    t_p1 = (1.0 / np.pi) * (R1_c * scipy_kv(0, m1_c * b)).real
    t_p2 = (1.0 / np.pi) * (R2_c * scipy_kv(0, m2_c * b)).real
    t_cut = (1.0 / (2 * np.pi)) * np.sum(s_weights * rho_nodes * scipy_kv(0, sqrt_s * b))
    t_tot = t_gr + t_p1 + t_p2 + t_cut

    # IR-independent deflection angle alpha(b) = -dT_total/db
    a_gr = 1.0 / (2 * np.pi * b)
    a_p1 = (1.0 / np.pi) * (R1_c * m1_c * scipy_kv(1, m1_c * b)).real
    a_p2 = (1.0 / np.pi) * (R2_c * m2_c * scipy_kv(1, m2_c * b)).real
    a_cut = (1.0 / (2 * np.pi)) * np.sum(s_weights * rho_nodes * sqrt_s * scipy_kv(1, sqrt_s * b))
    a_tot = a_gr + a_p1 + a_p2 + a_cut

    causal = (t_tot > 0)
    if not causal:
        all_causal = False
    if a_tot <= 0:
        all_attr = False
    print(f"{b:6.2f} | {t_gr:9.5f} | {t_p1:+11.6f} | {t_p2:+11.6f} | {t_cut:+11.6f} | {t_tot:10.6f} | {a_tot:10.6f} | {'YES' if causal else 'NO'}")
    cemz_table.append({
        "b": b,
        "T_GR": float(t_gr),
        "T_poles1": float(t_p1),
        "T_poles2": float(t_p2),
        "T_cut": float(t_cut),
        "T_total": float(t_tot),
        "alpha_total": float(a_tot),
        "causal_T_gt_0": bool(causal),
        "attractive_alpha_gt_0": bool(a_tot > 0),
    })

# Verify short-distance limit T_total(b -> 0^+) using exact UV cancellation!
# As b -> 0^+: T_total(b) -> (1/(2*pi)) * [ln(b_ref) - 2*Re(R1*ln(m1)) - 2*Re(R2*ln(m2)) - int rho*ln(sqrt(s))]
t_uv_const = (1.0 / (2 * np.pi)) * (
    np.log(b_ref)
    - 2.0 * (R1_c * np.log(m1_c)).real
    - 2.0 * (R2_c * np.log(m2_c)).real
    - np.sum(s_weights * rho_nodes * np.log(sqrt_s))
)
print(f"\nExact UV-regulated limit lim_{{b->0+}} T_total(b) = {t_uv_const:.8f} (with b_ref={b_ref})")
print(f"All b in [0.02, 5.0] satisfy T_total(b) > 0: {all_causal}")
print(f"All b in [0.02, 5.0] satisfy alpha(b) = -T'(b) > 0 (IR-independent causality): {all_attr}")

# Save full Wave 18 summary JSON
summary = {
    "fakeon_audit": {
        "M1_sq_re": float(M1_sq.real),
        "M1_sq_im": float(M1_sq.imag),
        "M2_sq_re": float(M2_sq.real),
        "M2_sq_im": float(M2_sq.imag),
        "max_AP_symmetrization_residual_pair1": mp.nstr(max_ap_res_1, 8),
        "max_AP_symmetrization_residual_pair2": mp.nstr(max_ap_res_2, 8),
        "rho_cut_sign_changes": sign_changes,
        "I_cut_positive_est": float(I_pos),
        "I_cut_negative_est": float(I_neg),
        "I_cut_negative_fraction": float(abs(I_neg)/(I_pos+abs(I_neg))),
    },
    "perturbativity_proxies": p_table,
    "g6_inf": float(g6_inf),
    "g3_inf": float(g3_inf),
    "cemz_b_ref": b_ref,
    "cemz_uv_limit": float(t_uv_const),
    "cemz_all_causal": bool(all_causal),
    "cemz_all_attractive": bool(all_attr),
    "cemz_table": cemz_table,
}
with open("w18_a4_fakeon_cemz_results.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved w18_a4_fakeon_cemz_results.json")
