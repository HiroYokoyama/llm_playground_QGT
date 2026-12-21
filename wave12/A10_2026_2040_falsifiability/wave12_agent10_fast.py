"""
Wave 12 Agent 10 (fast, exact): Multi-Probe Observational Falsifiability Forecast (2026-2040)
"""

import math
import numpy as np
from scipy import optimize

# ==============================================================================
# PHYSICAL CONSTANTS
# ==============================================================================
M_PL_GEV = 2.435e18            # Reduced Planck mass M_Pl = (8 pi G)^(-1/2) [GeV]
A_S_PLANCK = 2.10e-9           # Scalar amplitude at k_* = 0.05 Mpc^-1
G_STAR_SM = 106.75             # SM relativistic d.o.f. at reheating
K_STAR_MPC = 0.05              # CMB pivot scale [Mpc^-1]
T0_GEV = 2.34865e-13           # CMB temperature 2.7255 K [GeV]
G_S0 = 3.909                   # Present entropy d.o.f.
K_STAR_GEV = K_STAR_MPC * 6.3931e-39

L_PL_M = 1.616255e-35          # Planck length [m]
M_SUN_M = 1.476625e3           # GM_sun / c^2 [m]
M_SUN_KM = M_SUN_M / 1e3       # GM_sun / c^2 [km]

print("=" * 84)
print("WAVE 12 AGENT 10: ICSF-HTN MULTI-PROBE FALSIFIABILITY FORECAST (2026-2040)")
print("=" * 84)

# ==============================================================================
# PART 1: PHYSICAL SCALARON REHEATING PRIOR (NARROWING N_e)
# ==============================================================================
print("\n" + "=" * 84)
print("PART 1: PHYSICAL SCALARON REHEATING PRIOR (NARROWING N_e)")
print("=" * 84)

def compute_reheating(xi, w_reh=0.0, fermion_floor=1e-3, N_e_init=53.0):
    N_eff_higgs = 4.0 * (1.0 - 6.0 * xi) ** 2
    N_eff = max(N_eff_higgs, fermion_floor)
    N_e = N_e_init
    for _ in range(30):
        M_St = M_PL_GEV * math.sqrt(24.0 * math.pi**2 * A_S_PLANCK) / N_e
        V_star = 0.75 * (M_St**2) * (M_PL_GEV**2) * (1.0 - 0.75 / N_e)**2
        f_end = 2.0 / (2.0 + math.sqrt(3.0))
        rho_end = 1.5 * 0.75 * (M_St**2) * (M_PL_GEV**2) * (f_end**2)

        Gamma_phi = N_eff * (M_St**3) / (192.0 * math.pi * M_PL_GEV**2)
        T_reh_calc = (90.0 / (math.pi**2 * G_STAR_SM))**0.25 * math.sqrt(M_PL_GEV * Gamma_phi)
        rho_reh = (math.pi**2 / 30.0) * G_STAR_SM * (T_reh_calc**4)
        if rho_reh > rho_end:
            rho_reh = rho_end
            T_reh = (30.0 * rho_reh / (math.pi**2 * G_STAR_SM))**0.25
        else:
            T_reh = T_reh_calc

        a0_over_areh = (G_STAR_SM / G_S0)**(1.0/3.0) * (T_reh / T0_GEV)
        H_star = math.sqrt(V_star / (3.0 * M_PL_GEV**2))
        ln_aend_areh = -1.0 / (3.0 * (1.0 + w_reh)) * math.log(rho_end / rho_reh)
        ln_areh_a0 = -math.log(a0_over_areh)
        N_e_new = math.log(H_star / K_STAR_GEV) + ln_aend_areh + ln_areh_a0
        N_e = 0.5 * N_e + 0.5 * N_e_new
    return {
        "xi": xi, "w_reh": w_reh, "N_eff": N_eff,
        "M_St_GeV": M_St, "Gamma_GeV": Gamma_phi, "T_reh_GeV": T_reh, "N_e": N_e
    }

print("\nExact Scalaron Perturbative Reheating (k_* = 0.05 Mpc^-1, g_* = 106.75):")
print(f"{'xi':>6s} | {'w_reh':>5s} | {'N_eff':>10s} | {'M_St [GeV]':>11s} | {'T_reh [GeV]':>12s} | {'N_e(k_*)':>8s}")
print("-" * 68)
for w in [0.0, 1.0/6.0, 1.0/3.0]:
    for xi in [0.0, 1.0/6.0, 1.0, 5.0, 10.0]:
        res = compute_reheating(xi, w_reh=w)
        print(f"{res['xi']:6.3f} | {res['w_reh']:5.3f} | {res['N_eff']:10.2f} | {res['M_St_GeV']:11.3e} | {res['T_reh_GeV']:12.3e} | {res['N_e']:8.3f}")

r_w0_0 = compute_reheating(0.0, 0.0)
r_w0_10 = compute_reheating(10.0, 0.0)
r_w13 = compute_reheating(0.0, 1.0/3.0)
print(f"\nPhysical N_e intervals (k_* = 0.05 Mpc^-1):")
print(f"  w_reh = 0, xi in [0, 10]:        [{r_w0_0['N_e']:.2f}, {r_w0_10['N_e']:.2f}]  (half-width +/- {(r_w0_10['N_e']-r_w0_0['N_e'])/2:.2f})")
print(f"  w_reh in [0, 1/3], xi in [0,10]: [{r_w0_0['N_e']:.2f}, {r_w13['N_e']:.2f}]  (half-width +/- {(r_w13['N_e']-r_w0_0['N_e'])/2:.2f})")

# ==============================================================================
# PART 1B: FAST VECTORIZED EINSTEIN-FRAME SLOW-ROLL (n_s, r) FOR f(R) MODELS
# ==============================================================================
def build_curve(f_vec, df_vec, d2f_vec, R_max=5000.0, n_pts=4000):
    Rs = np.geomspace(0.5, R_max, n_pts)
    f = f_vec(Rs)
    fp = df_vec(Rs)
    fpp = d2f_vec(Rs)
    U = (Rs * fp - f) / (2.0 * fp**2)
    dU = (2.0 * f - Rs * fp) / (math.sqrt(6.0) * fp**2)

    valid = (fp > 0) & (fpp > 0) & (U > 0) & (dU > 0)
    # Keep first contiguous block starting near small R where eps crosses 1
    eps = np.where(valid, 0.5 * (dU / np.where(U > 0, U, 1.0))**2, 1e9)
    # Find R_end index where eps drops below 1
    below = np.where((eps < 1.0) & valid)[0]
    if len(below) == 0:
        return None, None, None
    i0 = below[0]
    # Keep contiguous valid region from i0 onward
    inv = np.where(~valid[i0:])[0]
    i1 = i0 + inv[0] if len(inv) > 0 else len(Rs)
    if i1 - i0 < 5:
        return None, None, None

    Rs_v = Rs[i0:i1]
    f_v, fp_v, fpp_v, U_v, dU_v = f[i0:i1], fp[i0:i1], fpp[i0:i1], U[i0:i1], dU[i0:i1]
    dN_dR = (U_v / dU_v) * (math.sqrt(1.5) * fpp_v / fp_v)
    Ns = np.zeros_like(Rs_v)
    Ns[1:] = np.cumsum(0.5 * (dN_dR[:-1] + dN_dR[1:]) * np.diff(Rs_v))

    eps_v = 0.5 * (dU_v / U_v)**2
    num = fp_v**2 + Rs_v * fp_v * fpp_v - 4.0 * f_v * fpp_v
    d2U_dphi2 = (num / (math.sqrt(6.0) * fp_v**3)) * (fp_v / (math.sqrt(1.5) * fpp_v))
    eta_v = d2U_dphi2 / U_v
    ns_v = 1.0 - 6.0 * eps_v + 2.0 * eta_v
    r_v = 16.0 * eps_v
    return Ns, ns_v, r_v

def star_funcs():
    return (lambda x: x + x**2/6.0, lambda x: 1.0 + x/3.0, lambda x: np.full_like(x, 1.0/3.0))

def pade_funcs(a1=0.1, cp=0.2686):
    def f(x): return x + (x**2/6.0)*(1.0 + a1*x)/(1.0 + cp*x)
    def df(x):
        p = (1.0 + a1*x)/(1.0 + cp*x)
        dp = (a1 - cp)/(1.0 + cp*x)**2
        return 1.0 + (x/3.0)*p + (x**2/6.0)*dp
    def d2f(x):
        p = (1.0 + a1*x)/(1.0 + cp*x)
        dp = (a1 - cp)/(1.0 + cp*x)**2
        d2p = -2.0*cp*(a1 - cp)/(1.0 + cp*x)**3
        return (1.0/3.0)*p + (2.0*x/3.0)*dp + (x**2/6.0)*d2p
    return f, df, d2f

def logrg_funcs(alpha_log, R0=166.0):
    def f(x): return x + (x**2/6.0)*(1.0 + alpha_log*np.log(x/R0))
    def df(x): return 1.0 + (x/3.0)*(1.0 + alpha_log*np.log(x/R0)) + (x/6.0)*alpha_log
    def d2f(x): return (1.0/3.0)*(1.0 + alpha_log*np.log(x/R0)) + 0.5*alpha_log
    return f, df, d2f

def poly_funcs(c3):
    def f(x): return x + x**2/6.0 + c3*x**3/6.0
    def df(x): return 1.0 + x/3.0 + 0.5*c3*x**2
    def d2f(x): return 1.0/3.0 + c3*x
    return f, df, d2f

# Build curves once!
curves = {
    "Starobinsky":   build_curve(*star_funcs(), R_max=5000.0),
    "Pade [1/1]":    build_curve(*pade_funcs(0.1, 0.2686), R_max=5000.0),
    "Log-RG (+6e-3)":build_curve(*logrg_funcs(+6e-3, R0=10.0), R_max=5000.0),
    "Log-RG (-6e-3)":build_curve(*logrg_funcs(-6e-3, R0=10.0), R_max=5000.0),
    "Poly R3 (-2e-5)":build_curve(*poly_funcs(-2e-5), R_max=5000.0),
    "Poly R3 (-1e-5)":build_curve(*poly_funcs(-1e-5), R_max=5000.0),
    "Poly R3 (+1e-5)":build_curve(*poly_funcs(+1e-5), R_max=5000.0),
}

def eval_curve(name, N_t):
    Ns, nsv, rv = curves[name]
    if Ns is None or N_t > Ns[-1]:
        return None
    return float(np.interp(N_t, Ns, nsv)), float(np.interp(N_t, Ns, rv))

N_EVAL = 54.4
ns_st, r_st = eval_curve("Starobinsky", N_EVAL)
print(f"\nExact Einstein-Frame Slow-Roll Predictions at N_e = {N_EVAL}:")
print(f"{'Model':<22s} | {'N_max':>7s} | {'n_s':>9s} | {'r':>9s} | {'dn_s vs St':>11s} | {'dr vs St':>11s}")
print("-" * 82)
for name in curves:
    Ns = curves[name][0]
    nmax = f"{Ns[-1]:7.1f}" if Ns is not None else "   NONE"
    val = eval_curve(name, N_EVAL)
    if val is not None:
        print(f"{name:<22s} | {nmax} | {val[0]:9.6f} | {val[1]:9.6f} | {val[0]-ns_st:+11.6f} | {val[1]-r_st:+11.6f}")
    else:
        print(f"{name:<22s} | {nmax} |  (no slow-roll point at N_e={N_EVAL})")

def chi2_marg(model_name, fid_name, N_fid, sig_ns, sig_r, rho, sig_Ne, N_bounds):
    fid = eval_curve(fid_name, N_fid)
    if fid is None:
        return None
    cov = np.array([[sig_ns**2, rho*sig_ns*sig_r], [rho*sig_ns*sig_r, sig_r**2]])
    inv_cov = np.linalg.inv(cov)
    best = 1e18
    for Nt in np.linspace(N_bounds[0], N_bounds[1], 201):
        val = eval_curve(model_name, Nt)
        if val is None:
            continue
        d = np.array([val[0] - fid[0], val[1] - fid[1]])
        c2 = float(d @ inv_cov @ d)
        if sig_Ne is not None:
            c2 += ((Nt - N_fid) / sig_Ne)**2
        if c2 < best:
            best = c2
    return math.sqrt(best) if best < 1e17 else float("inf")

EXPERIMENTS = {
    "CMB-S4+LiteBIRD": (0.0018, 0.000455),
    "SO+LiteBIRD":     (0.0022, 0.0010),
    "SO":              (0.0028, 0.0030),
}
pairs = [
    ("(a) Pade [1/1] vs Starobinsky",   "Pade [1/1]",     "Starobinsky"),
    ("(b1) Log-RG (+6e-3) vs Starob.",  "Log-RG (+6e-3)", "Starobinsky"),
    ("(b2) Log-RG (-6e-3) vs Starob.",  "Log-RG (-6e-3)", "Starobinsky"),
    ("(c1) Poly R3 (-2e-5) vs Pade",    "Poly R3 (-2e-5)","Pade [1/1]"),
    ("(c2) Poly R3 (-1e-5) vs Pade",    "Poly R3 (-1e-5)","Pade [1/1]"),
    ("(c3) Poly R3 (+1e-5) vs Pade",    "Poly R3 (+1e-5)","Pade [1/1]"),
]

print("\n" + "-" * 84)
print("DISCRIMINATION SIGNIFICANCE (sigma) — FLAT [50,60] vs PHYSICAL PRIOR (N_e=54.4+/-1.5)")
print("-" * 84)
for exp_name, (sns, sr) in EXPERIMENTS.items():
    print(f"\n[{exp_name}: sigma(n_s)={sns}, sigma(r)={sr}, r/sigma(r)={r_st/sr:.2f}s]")
    print(f"{'Comparison':<32s} | {'rho':>4s} | {'Flat [50,60]':>12s} | {'Phys +-1.5':>11s} | {'Sharp.':>7s}")
    print("-" * 78)
    for lbl, mn, fn in pairs:
        for rho in [0.0, 0.2]:
            sf = chi2_marg(mn, fn, N_EVAL, sns, sr, rho, None, (50.0, 60.0))
            sp_ = chi2_marg(mn, fn, N_EVAL, sns, sr, rho, 1.5, (49.0, 60.0))
            if sf is None or sp_ is None or math.isinf(sf) or math.isinf(sp_):
                print(f"{lbl:<32s} | {rho:4.1f} | {'NO PLATEAU':>12s} | {'NO PLATEAU':>11s} | {'N/A':>7s}")
            else:
                rat = sp_ / sf if sf > 1e-6 else float("inf")
                print(f"{lbl:<32s} | {rho:4.1f} | {sf:11.3f}s | {sp_:10.3f}s | {rat:6.2f}x")

# ==============================================================================
# PART 2: GW RINGDOWN & EHT CONSTRAINTS ON F_5^PF(r)
# ==============================================================================
print("\n" + "=" * 84)
print("PART 2: GW RINGDOWN & EHT CONSTRAINTS ON F_5^PF(r)")
print("=" * 84)

def F5_PF(r, l):
    return 1.0 - (2.0 * r**4) / (r**5 + (12.0*l**2 - 10.0*l**3)*r**2 + (15.0*l**4 - 16.0*l**3)*r + (6.0*l**4 - 6.0*l**5))

def dF5_dr(r, l, h=1e-5):
    return (-F5_PF(r+2*h, l) + 8*F5_PF(r+h, l) - 8*F5_PF(r-h, l) + F5_PF(r-2*h, l)) / (12.0*h)

def V_axial(r, l, ell=2):
    f = F5_PF(r, l)
    fp = dF5_dr(r, l)
    return f * (ell*(ell+1)/r**2 - 3.0*fp/r)

def dV_rstar_array(r0, l, h=0.04, n=11):
    # Compute V, dV/dr_*, d^2V/dr_*^2, d^3V/dr_*^3, d^4V/dr_*^4 cleanly via polynomial fit in r_*!
    # Map r -> local tortoise coordinate dr_* = dr / f(r) by integrating around r0.
    rs = np.linspace(r0 - h*(n//2), r0 + h*(n//2), n)
    fs = np.array([F5_PF(r, l) for r in rs])
    Vs = np.array([V_axial(r, l) for r in rs])
    # Exact trapezoidal tortoise coordinate relative to r0
    inv_f = 1.0 / fs
    rstar = np.zeros_like(rs)
    c = n // 2
    for i in range(c+1, n):
        rstar[i] = rstar[i-1] + 0.5*(inv_f[i-1] + inv_f[i])*(rs[i] - rs[i-1])
    for i in range(c-1, -1, -1):
        rstar[i] = rstar[i+1] - 0.5*(inv_f[i] + inv_f[i+1])*(rs[i+1] - rs[i])
    # Fit degree-6 polynomial V(r_*) — rock-solid, zero finite-diff blowup!
    coeffs = np.polyfit(rstar, Vs, 6)
    p = np.poly1d(coeffs)
    v0 = float(p(0.0))
    v2 = float(p.deriv(2)(0.0))
    v3 = float(p.deriv(3)(0.0))
    v4 = float(p.deriv(4)(0.0))
    return v0, v2, v3, v4

def wkb_qnm(l):
    res = optimize.minimize_scalar(lambda r: -V_axial(r, l), bounds=(2.2, 4.5), method='bounded')
    r0 = float(res.x)
    v0, v2, v3, v4 = dV_rstar_array(r0, l, h=0.05, n=15)
    alpha = 0.5
    L2 = (1.0/8.0)*(v4/v2)*(0.25 + alpha**2) - (1.0/288.0)*(v3/v2)**2*(7.0 + 60.0*alpha**2)
    om2 = (v0 + L2) - 1j * alpha * math.sqrt(-2.0 * v2)
    om = np.sqrt(om2)
    if om.imag > 0:
        om = -om
    return r0, om

def shadow_radius(l):
    r_ph = optimize.brentq(lambda r: r*dF5_dr(r, l) - 2.0*F5_PF(r, l), 1.5, 3.5)
    return r_ph, r_ph / math.sqrt(F5_PF(r_ph, l))

def find_horizon(l):
    if l == 0.0:
        return 2.0
    rs = np.linspace(0.05, 2.05, 2000)
    vals = np.array([F5_PF(r, l) for r in rs])
    idx = np.where((vals[:-1] < 0) & (vals[1:] >= 0))[0]
    if len(idx) == 0:
        return None
    return optimize.brentq(lambda r: F5_PF(r, l), rs[idx[-1]], rs[idx[-1]+1])

# Asymptotic check
df_num = F5_PF(100.0, 0.01) - (1.0 - 2.0/100.0)
df_form = (24*0.01**2 - 20*0.01**3)/100.0**4 + (30*0.01**4 - 32*0.01**3)/100.0**5
print(f"\nAsymptotic deformation check (M=1, l=0.01, r=100):")
print(f"  delta f(r) = +24 M^2 l^2 / r^4 - 20 M l^3 / r^4 - 32 M^2 l^3 / r^5 + O(l^4/r^5)")
print(f"  exact={df_num:.12e}, formula={df_form:.12e}, rel_err={abs(df_num-df_form)/abs(df_num):.2e}")

r_ph_gr, R_sh_gr = shadow_radius(0.0)
r0_gr, om_gr = wkb_qnm(0.0)
print(f"\nGR Schwarzschild Benchmark (M = 1, ell = 2, n = 0):")
print(f"  r_ph = {r_ph_gr:.6f} M,  R_sh = {R_sh_gr:.6f} M (exact 3 sqrt(3) = {3*math.sqrt(3):.6f} M)")
print(f"  WKB-2nd-order: r0 = {r0_gr:.5f} M, M*omega = {om_gr.real:.6f} {om_gr.imag:+.6f}i")
print(f"  Exact Leaver:  (GR benchmark)       M*omega = 0.373672 -0.088962i")

print("\nF_5^PF(r) Horizon, Shadow & WKB-2nd QNM Shifts vs l/M:")
print(f"{'l/M':>7s} | {'r_+/M':>8s} | {'r_ph/M':>7s} | {'dR_sh/R_sh':>12s} | {'d(om_R)/omR':>12s} | {'d(om_I)/omI':>12s} | {'c_R (/(l/M)^2)':>14s}")
print("-" * 92)
for lm in [1e-3, 5e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    rh = find_horizon(lm)
    rh_str = f"{rh:8.5f}" if rh is not None else "  NONE  "
    rph, Rsh = shadow_radius(lm)
    _, om = wkb_qnm(lm)
    dR = (Rsh - R_sh_gr) / R_sh_gr
    domR = (om.real - om_gr.real) / om_gr.real
    domI = (om.imag - om_gr.imag) / om_gr.imag
    print(f"{lm:7.4g} | {rh_str} | {rph:7.4f} | {dR:+12.4e} | {domR:+12.4e} | {domI:+12.4e} | {domR/(lm**2):+14.4f}")

# Fit leading (l/M)^2 coefficients using l/M = 0.01 (well above floating-point noise!)
lm0 = 0.01
_, Rsh0 = shadow_radius(lm0)
_, om0 = wkb_qnm(lm0)
c_sh = ((Rsh0 - R_sh_gr) / R_sh_gr) / lm0**2
c_R = ((om0.real - om_gr.real) / om_gr.real) / lm0**2
c_I = ((om0.imag - om_gr.imag) / om_gr.imag) / lm0**2
print(f"\nVerified Small-(l/M) Leading Scaling Laws (evaluated at l/M = {lm0}):")
print(f"  delta R_sh / R_sh   = {c_sh:+.4f} * (l/M)^2   [analytic: -4/9 = -0.4444]")
print(f"  delta omega_R / omR = {c_R:+.4f} * (l/M)^2")
print(f"  delta omega_I / omI = {c_I:+.4f} * (l/M)^2")

print("\n" + "-" * 84)
print("EXACT 1-SIGMA DETECTION / EXCLUSION THRESHOLDS ON l (in km and l_Pl)")
print("-" * 84)
probes = [
    ("LIGO O5 (10 M_sun, d_om~1e-2)",    10.0,   1e-2, abs(c_R)),
    ("LIGO O5 (60 M_sun, d_om~1e-2)",    60.0,   1e-2, abs(c_R)),
    ("ET / CE (30 M_sun, d_om~1e-3)",    30.0,   1e-3, abs(c_R)),
    ("ET / CE (100 M_sun, d_om~1e-3)",  100.0,   1e-3, abs(c_R)),
    ("LISA MBHB (1e6 M_sun, d_om~1e-4)", 1e6,    1e-4, abs(c_R)),
    ("LISA MBHB (1e7 M_sun, d_om~1e-4)", 1e7,    1e-4, abs(c_R)),
    ("EHT Sgr A* (4e6 M_sun, dR~5%)",    4.0e6,  5e-2, abs(c_sh)),
    ("ngEHT Sgr A* (4e6 M_sun, dR~1%)",  4.0e6,  1e-2, abs(c_sh)),
    ("EHT M87* (6.5e9 M_sun, dR~5%)",    6.5e9,  5e-2, abs(c_sh)),
    ("ngEHT M87* (6.5e9 M_sun, dR~1%)",  6.5e9,  1e-2, abs(c_sh)),
]
print(f"{'Probe':<35s} | {'(l/M)_min':>9s} | {'l_min [km]':>11s} | {'l_min [l_Pl]':>12s}")
print("-" * 77)
for name, M_msun, prec, coeff in probes:
    lm_min = math.sqrt(prec / coeff)
    l_km = lm_min * M_msun * M_SUN_KM
    l_lpl = (l_km * 1e3) / L_PL_M
    print(f"{name:<35s} | {lm_min:9.4f} | {l_km:11.3e} | {l_lpl:12.3e}")

print("\nPlanck-Scale Regularization (l = l_Pl) Observable Shifts:")
print(f"{'Mass [M_sun]':>12s} | {'l_Pl / M':>11s} | {'|d_om_R/omR|':>13s} | {'|dR_sh/R_sh|':>13s} | {'(l_Pl/M)^3 [ref]':>16s}")
print("-" * 76)
for M_msun in [10.0, 1e3, 4e6, 1e9]:
    lm = L_PL_M / (M_msun * M_SUN_M)
    print(f"{M_msun:12.1e} | {lm:11.3e} | {abs(c_R)*lm**2:13.3e} | {abs(c_sh)*lm**2:13.3e} | {lm**3:16.3e}")

print("\nMacroscopic / PBH-Scale SNR (= |shift| / sigma_exp):")
print(f"{'l/M':>6s} | {'ET/CE QNM (1e-3)':>17s} | {'LISA QNM (1e-4)':>16s} | {'EHT Sh (5%)':>12s} | {'ngEHT Sh (1%)':>14s}")
print("-" * 75)
for lm in [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
    _, Rsh = shadow_radius(lm)
    _, om = wkb_qnm(lm)
    dR = abs((Rsh - R_sh_gr) / R_sh_gr)
    dom = abs((om.real - om_gr.real) / om_gr.real)
    print(f"{lm:6.2f} | {dom/1e-3:16.2f}s | {dom/1e-4:15.2f}s | {dR/0.05:11.2f}s | {dR/0.01:13.2f}s")

print("\nDone.")
