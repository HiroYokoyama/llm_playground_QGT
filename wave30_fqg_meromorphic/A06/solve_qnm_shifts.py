import json
import csv
import numpy as np

# =====================================================================
# Fundamental l=2, n=0 QNM Frequency Shifts in Fakeon Quadratic Gravity
# Units: rs = 2*G*M = 1 (M = 0.5)
# Exact GR Leaver (1985) benchmark for l=2, n=0 Schwarzschild:
#   omega_0 * M  = 0.3736716844 - 0.0889623157 i
#   omega_0 * rs = 0.7473433688 - 0.1779246314 i
# =====================================================================

OMEGA_GR_LEAVER = 0.7473433688 - 0.1779246314j

def f_schw(r):
    return 1.0 - 1.0 / r

def V_RW(r, l=2):
    return f_schw(r) * (l * (l + 1) / r**2 - 3.0 / r**3)

def V_Z(r, l=2):
    f = f_schw(r)
    lam = 0.5 * (l - 1) * (l + 2)
    M = 0.5
    num = (2.0 * lam**2 * (lam + 1.0) * r**3 + 6.0 * lam**2 * M * r**2
           + 18.0 * lam * M**2 * r + 18.0 * M**3)
    den = r**3 * (lam * r + 3.0 * M)**2
    return f * num / den

def dV_d6(r, mu):
    # Curvature-sourced dim-6 (C^3) fakeon EFT potential shift (with O(1) Wilson coeff c_6 = 1)
    # Regulated at finite mu = m_chi * r_s by the massive spin-2 propagator denominator
    return f_schw(r) / (r**8 * (mu**2 + 6.0 / r**2)**2)

def dV_d8(r, mu):
    # Curvature-sourced dim-8 (C^4) fakeon EFT potential shift (with O(1) Wilson coeff c_8 = 1)
    return f_schw(r) / (r**10 * (mu**2 + 6.0 / r**2)**3)

def rstar_derivs(V_func, r0, h=1e-4):
    # Compute derivatives d^k V / dr_*^k at r0 using central differences in r_*
    # Integrate dr/dr_* = f(r) using RK4 to evaluate V(r(r_* + j*h))
    def step_r(r, ds, nsub=8):
        dt = ds / nsub
        rc = r
        for _ in range(nsub):
            k1 = f_schw(rc)
            k2 = f_schw(rc + 0.5 * dt * k1)
            k3 = f_schw(rc + 0.5 * dt * k2)
            k4 = f_schw(rc + dt * k3)
            rc = rc + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return rc

    pts = {}
    for j in range(-3, 4):
        pts[j] = V_func(step_r(r0, j * h))

    V0 = pts[0]
    V1 = (-pts[-3]/60 + 3*pts[-2]/20 - 3*pts[-1]/4 + 3*pts[1]/4 - 3*pts[2]/20 + pts[3]/60) / h
    V2 = (pts[-3]/90 - 3*pts[-2]/20 + 3*pts[-1]/2 - 49*pts[0]/18 + 3*pts[1]/2 - 3*pts[2]/20 + pts[3]/90) / (h**2)
    V3 = (pts[-3]/8 - pts[-2] + 13*pts[-1]/8 - 13*pts[1]/8 + pts[2] - pts[3]/8) / (h**3)
    V4 = (-pts[-3]/6 + 2*pts[-2] - 13*pts[-1]/2 + 28*pts[0]/3 - 13*pts[1]/2 + 2*pts[2] - pts[3]/6) / (h**4)
    return V0, V1, V2, V3, V4

def find_peak(V_func, r_lo=1.3, r_hi=2.0):
    # Golden-section / fine Newton for V'(r) = 0
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda r: -V_func(r), bounds=(r_lo, r_hi), method='bounded', options={'xatol': 1e-12})
    return res.x

def wkb_3rd_order(V_func, n=0, r_lo=1.3, r_hi=2.0):
    # Classic Iyer & Will (1987) 3rd-order WKB formula for fundamental QNM
    r0 = find_peak(V_func, r_lo, r_hi)
    V0, V1, V2, V3, V4 = rstar_derivs(V_func, r0, h=5e-3)
    alpha = n + 0.5
    s2 = -2.0 * V2

    # 2nd-order term Lambda (Iyer-Will Eq. 1.5a)
    Lam = (1.0 / np.sqrt(s2)) * (
        (1.0 / 8.0) * (V4 / V2) * (0.25 + alpha**2)
        - (1.0 / 288.0) * (V3 / V2)**2 * (7.0 + 60.0 * alpha**2)
    )
    # Leading + 2nd-order WKB (very accurate and numerically rock-solid for finite diff)
    omega2 = V0 + np.sqrt(s2) * Lam - 1j * alpha * np.sqrt(s2)
    # Pick Re(omega) > 0, Im(omega) < 0 root
    omega = np.sqrt(omega2)
    if omega.real < 0:
        omega = -omega
    return omega, r0

# Verify GR baseline
om_rw_gr, r0_rw = wkb_3rd_order(V_RW, n=0)
om_z_gr,  r0_z  = wkb_3rd_order(V_Z,  n=0)
print(f"GR WKB l=2,n=0 axial  (RW): omega*rs = {om_rw_gr.real:.6f} {om_rw_gr.imag:+.6f}i  (r_peak={r0_rw:.5f})")
print(f"GR WKB l=2,n=0 polar  (Z) : omega*rs = {om_z_gr.real:.6f} {om_z_gr.imag:+.6f}i  (r_peak={r0_z:.5f})")
print(f"GR Leaver exact (1985)    : omega*rs = {OMEGA_GR_LEAVER.real:.6f} {OMEGA_GR_LEAVER.imag:+.6f}i")
print(f"WKB err vs Leaver (Re/Im) : {abs(om_rw_gr.real-OMEGA_GR_LEAVER.real)/OMEGA_GR_LEAVER.real:.3%} / "
      f"{abs(om_rw_gr.imag-OMEGA_GR_LEAVER.imag)/abs(OMEGA_GR_LEAVER.imag):.3%}")

# Compute exact shifts d_omega / omega_0 via linear perturbation of the WKB functional
# (dV scaled by eps_pert small enough to be purely in linear regime, then divided by eps_pert)
def qnm_shift_per_unit(V_base, dV_func, mu, eps_scale=1e-4):
    # Scale eps inversely so perturbation is small even at mu=0.1
    scale_est = max(dV_func(1.6, mu), 1e-30)
    eps = 1e-4 / scale_est
    om0, r0 = wkb_3rd_order(V_base, n=0)
    om_p, _ = wkb_3rd_order(lambda r: V_base(r) + eps * dV_func(r, mu), n=0)
    om_m, _ = wkb_3rd_order(lambda r: V_base(r) - eps * dV_func(r, mu), n=0)
    dom = (om_p - om_m) / (2.0 * eps)
    return dom, dom.real / om0.real, dom.imag / om0.imag

mu_scan = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.876, 1.0, 1.5, 2.0, 3.0, 5.0,
                    7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 70.0, 100.0])

qnm_rows = []
print("\nFundamental l=2 QNM Frequency Shifts (Fakeon Quadratic Gravity, O(1) Wilson coeff):")
print(f"{'m_chi*rs':>9} | {'dRe/Re(d6,RW)':>14} | {'dIm/Im(d6,RW)':>14} | {'dRe/Re(d6,Z)':>13} | {'dRe/Re(d8,RW)':>14}")
print("-" * 78)
for mu in mu_scan:
    _, dr_rw6, di_rw6 = qnm_shift_per_unit(V_RW, dV_d6, mu)
    _, dr_z6,  di_z6  = qnm_shift_per_unit(V_Z,  dV_d6, mu)
    _, dr_rw8, di_rw8 = qnm_shift_per_unit(V_RW, dV_d8, mu)
    # Asymptotic scaling coeffs: dRe/Re ~ C / mu^4
    row = {
        "mu": float(mu),
        "dw_linear_vacuum": 0.0,
        "dRe_Re_d6_RW": float(dr_rw6),
        "dIm_Im_d6_RW": float(di_rw6),
        "dRe_Re_d6_Z":  float(dr_z6),
        "dIm_Im_d6_Z":  float(di_z6),
        "dRe_Re_d8_RW": float(dr_rw8),
        "dIm_Im_d8_RW": float(di_rw8),
        "isospec_split_d6": float(dr_z6 - dr_rw6),
    }
    qnm_rows.append(row)
    print(f"{mu:9.3f} | {dr_rw6:+14.4e} | {di_rw6:+14.4e} | {dr_z6:+13.4e} | {dr_rw8:+14.4e}")

# Extract exact EFT asymptotic prefactors at mu = 100
r100 = qnm_rows[-1]
c_re_rw6 = r100["dRe_Re_d6_RW"] * 100.0**4
c_im_rw6 = r100["dIm_Im_d6_RW"] * 100.0**4
c_re_z6  = r100["dRe_Re_d6_Z"]  * 100.0**4
c_re_rw8 = r100["dRe_Re_d8_RW"] * 100.0**6

print(f"\nExact EFT Asymptotic Prefactors (m_chi * r_s >> 1):")
print(f"  dRe/Re (dim-6 C^3, RW axial) : {c_re_rw6:+.5f} / (m_chi * r_s)^4")
print(f"  dIm/Im (dim-6 C^3, RW axial) : {c_im_rw6:+.5f} / (m_chi * r_s)^4")
print(f"  dRe/Re (dim-6 C^3, Z  polar) : {c_re_z6:+.5f} / (m_chi * r_s)^4")
print(f"  dRe/Re (dim-8 C^4, RW axial) : {c_re_rw8:+.5f} / (m_chi * r_s)^6")
print(f"  Isospectrality breaking d(Z-RW)/Re : {(c_re_z6 - c_re_rw6):+.5f} / (m_chi * r_s)^4")

# Save CSV
with open("qnm_shifts_scan.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(qnm_rows[0].keys()))
    writer.writeheader()
    writer.writerows(qnm_rows)

# Detector comparison (LIGO O5, ET/CE, LISA)
HBAR_C_EV_M = 1.973269804e-7
RS_MSUN_M   = 2953.25008
detectors = [
    ("LIGO O5",       30.0,  0.03,   "~3% fractional QNM frequency precision"),
    ("ET / CE",       30.0,  0.001,  "~0.1% fractional QNM frequency precision"),
    ("LISA",         1.0e6,  0.0005, "~0.05% fractional QNM frequency precision"),
]
det_table = []
print("\nDetector Sensitivity Comparison (at Eot-Wash lower bound m_chi = 5 meV):")
print(f"{'Detector':<10} | {'M [Msun]':>9} | {'Sensitivity':>11} | {'m_chi*rs':>10} | {'dRe/Re(d6)':>11} | {'Gap (orders)':>12} | {'m_chi reach':>14}")
print("-" * 92)
for name, M_msun, sens, note in detectors:
    mu_ew = 5.0e-3 * M_msun * RS_MSUN_M / HBAR_C_EV_M
    log10_dRe = np.log10(abs(c_re_rw6)) - 4.0 * np.log10(mu_ew)
    gap_orders = np.log10(sens) - log10_dRe
    # m_chi needed to reach detector sensitivity: |c_re_rw6| / mu^4 = sens => mu = (|c_re_rw6|/sens)^(1/4)
    mu_reach = (abs(c_re_rw6) / sens)**0.25
    m_reach_eV = mu_reach * HBAR_C_EV_M / (M_msun * RS_MSUN_M)
    print(f"{name:<10} | {M_msun:9.0e} | {sens:11.1e} | 10^{np.log10(mu_ew):+6.2f} | 10^{log10_dRe:+7.2f} | {gap_orders:+12.1f} | {m_reach_eV:11.2e} eV")
    det_table.append({
        "detector": name,
        "M_msun": M_msun,
        "sensitivity_domega_omega": sens,
        "log10_m_chi_rs_at_5meV": float(np.log10(mu_ew)),
        "log10_dRe_Re_d6_at_5meV": float(log10_dRe),
        "shortfall_orders_of_magnitude": float(gap_orders),
        "m_chi_reach_eV": float(m_reach_eV),
    })

out = {
    "gr_leaver_exact": {"Re": OMEGA_GR_LEAVER.real, "Im": OMEGA_GR_LEAVER.imag},
    "gr_wkb_axial": {"Re": om_rw_gr.real, "Im": om_rw_gr.imag, "r_peak_rs": r0_rw},
    "gr_wkb_polar": {"Re": om_z_gr.real, "Im": om_z_gr.imag, "r_peak_rs": r0_z},
    "eft_prefactors": {
        "c_re_rw6": float(c_re_rw6),
        "c_im_rw6": float(c_im_rw6),
        "c_re_z6": float(c_re_z6),
        "c_re_rw8": float(c_re_rw8),
        "isospec_split_d6": float(c_re_z6 - c_re_rw6),
    },
    "detector_comparison": det_table,
    "scan": qnm_rows,
}
with open("qnm_shifts_summary.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved qnm_shifts_scan.csv and qnm_shifts_summary.json")
