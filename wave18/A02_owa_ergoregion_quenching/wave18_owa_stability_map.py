#!/usr/bin/env python3
"""
Wave 18 Agent 2: Complete Exact Superradiance + OWA Boltzmann Reflectivity
Stability Map & Observable Echo Window Analysis for Rotating F5^PF / Kerr.

Computes:
  1. Exact superradiant amplification Z_{slm}(omega) for:
       - s = 0 (scalar): (l,m) = (1,1), (2,2)
       - s = -2 (gravitational, exact Sasaki-Nakamura): (l,m) = (2,2), (2,1)
     at spins a/M in {0.70, 0.90, 0.99}, using far-zone O(1/r) correction
     so the threshold Z(m*Omega_H) = 0 is verified accurately.
  2. Exact critical OWA amplitude R0_crit(a, T_eff/T_H) for complete quenching
     (Im(wM) < 0 for all superradiant modes m=1,2).
  3. Exact cavity eigenvalue Im(wM) and instability timescale tau_inst
     for near-horizon membrane r0 = r_+ + delta (L/M = 50, 100, 200) and
     horizonless over-spinning F5^PF (a=0.99, l/M=0.05 calibrated to l_max/M=0.030183).
  4. Simultaneous "stable + observable echo" window check against
     R0_eff >= 0.0719 - 0.0943 (5-sigma detectable in 5-yr ET+CE).

Pure local Python (numpy/scipy).
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from wave18_kerr_f5pf_superradiance import swsh_eigenvalue, kerr_params


# ---------------------------------------------------------------------------
# 1. Exact Scalar (s=0) with improved far-zone matching
# ---------------------------------------------------------------------------
def scalar_Z(a, l, m, omega):
    rp, rm, omega_h, kappa, t_h = kerr_params(a)
    wtilde = omega - m * omega_h
    if abs(wtilde) < 1e-10 or omega <= 0:
        return 0.0
    c = a * omega
    Alm = swsh_eigenvalue(0, l, m, c)
    lam = Alm + a**2 * omega**2 - 2.0 * a * m * omega
    L_eff = Alm + a**2 * omega**2

    def rstar_of_r(r):
        return r + (rp**2 + a**2) / (rp - rm) * np.log(r - rp) - (rm**2 + a**2) / (rp - rm) * np.log(r - rm)

    def V0(r):
        delta = r**2 - 2.0 * r + a**2
        r2a2 = r**2 + a**2
        K = r2a2 * omega - a * m
        G = r * delta / (r2a2**2)
        dG_dr = ((delta + r * (2.0 * r - 2.0)) * r2a2 - 4.0 * r**2 * delta) / (r2a2**3)
        dG_drs = dG_dr * delta / r2a2
        return (K**2 - lam * delta) / (r2a2**2) - G**2 - dG_drs

    x_in = -26.0
    r_out = max(180.0 / omega, 160.0)
    x_out = np.log(r_out - rp)

    # Start at r_in with ingoing wave u = e^{-i wtilde r_*}
    rs_in = rstar_of_r(rp + np.exp(x_in))
    u0 = np.exp(-1j * wtilde * rs_in)
    du0 = -1j * wtilde * u0

    def rhs(x, y):
        r = rp + np.exp(x)
        r2a2 = r**2 + a**2
        drs = r2a2 / (r - rm)
        v = V0(r)
        u = y[0] + 1j * y[1]
        du = y[2] + 1j * y[3]
        ddu = -v * u
        return [du.real * drs, du.imag * drs, ddu.real * drs, ddu.imag * drs]

    sol = solve_ivp(rhs, (x_in, x_out), [u0.real, u0.imag, du0.real, du0.imag],
                    method="DOP853", rtol=1e-10, atol=1e-12)
    y_out = sol.y[:, -1]
    u_out = y_out[0] + 1j * y_out[1]
    du_out = y_out[2] + 1j * y_out[3]
    rs_out = rstar_of_r(r_out)
    # Include 1/r centrifugal correction in local wavenumber k(r) = sqrt(omega^2 - L_eff/r^2)
    # Using exact Wronskian with u_pm = exp(+- i omega r_*) * (1 +- i L_eff / (2 omega r))
    b1 = 1j * L_eff / (2.0 * omega)
    dr_drs = (r_out**2 - 2.0 * r_out + a**2) / (r_out**2 + a**2)
    fp = (1.0 + b1 / r_out) * np.exp(1j * omega * rs_out)
    dfp = (1j * omega * (1.0 + b1 / r_out) - b1 / r_out**2 * dr_drs) * np.exp(1j * omega * rs_out)
    fm = np.conj(fp)
    dfm = np.conj(dfp)
    # Solve B_in * fm + B_out * fp = u_out, B_in * dfm + B_out * dfp = du_out
    det = fm * dfp - fp * dfm
    B_in = (u_out * dfp - du_out * fp) / det
    B_out = (fm * du_out - dfm * u_out) / det
    return float(abs(B_out / B_in)**2 - 1.0)


# ---------------------------------------------------------------------------
# 2. Exact Gravitational (s=-2) Sasaki-Nakamura with O(1/r) far-zone basis
# ---------------------------------------------------------------------------
def sn_Z(a, l, m, omega):
    rp, rm, omega_h, kappa, t_h = kerr_params(a)
    wtilde = omega - m * omega_h
    if abs(wtilde) < 1e-10 or omega <= 0:
        return 0.0
    c = a * omega
    Alm = swsh_eigenvalue(-2, l, m, c)
    lam = Alm + a**2 * omega**2 - 2.0 * a * m * omega

    c0 = -12.0j * omega + lam * (lam + 2.0) - 12.0 * a * omega * (a * omega - m)
    c1 = 8.0j * a * (3.0 * a * omega - lam * (a * omega - m))
    c2 = -24.0j * a * (a * omega - m) + 12.0 * a**2 * (1.0 - 2.0 * (a * omega - m)**2)
    c3 = 24.0j * a**3 * (a * omega - m) - 24.0 * a**2
    c4 = 12.0 * a**4

    C2 = ((lam + 2.0)**2 + 4.0 * a * m * omega - 4.0 * a**2 * omega**2) * \
         (lam**2 + 36.0 * a * m * omega - 36.0 * a**2 * omega**2) + \
         (2.0 * lam + 3.0) * (96.0 * a**2 * omega**2 - 48.0 * a * m * omega) + \
         144.0 * omega**2 * (1.0 - a**2)
    c0_sq = abs(c0)**2

    def sn_coeffs(r):
        delta = r**2 - 2.0 * r + a**2
        ddelta = 2.0 * r - 2.0
        r2a2 = r**2 + a**2
        K = r2a2 * omega - a * m
        dK = 2.0 * r * omega
        inv_r = 1.0 / r
        eta = c0 + inv_r * (c1 + inv_r * (c2 + inv_r * (c3 + inv_r * c4)))
        deta = -inv_r**2 * (c1 + inv_r * (2.0 * c2 + inv_r * (3.0 * c3 + inv_r * 4.0 * c4)))
        F = (deta / eta) * (delta / r2a2)
        V = -(K**2 + 4.0j * (r - 1.0) * K) / delta + 8.0j * omega * r + lam
        p = 2.0 * (-1j * K + r - 1.0 - 2.0 * delta / r)
        dp = 2.0 * (-1j * dK + 1.0 - 2.0 * (1.0 - a**2 / r**2))
        ddp = 2.0 * (-2.0j * omega - 4.0 * a**2 / r**3)
        b_over_d = dp + (ddelta / delta) * p
        db_over_d = ddp + (2.0 / delta - (ddelta / delta)**2) * p + (ddelta / delta) * dp
        alpha = -1j * (K / delta) * p + 3.0j * dK + lam + 6.0 * delta / (r**2)
        dk_over_d = (dK * delta - K * ddelta) / (delta**2)
        dalpha = -1j * (dk_over_d * p + (K / delta) * dp) + 6.0j * omega + 6.0 * (ddelta * r - 2.0 * delta) / (r**3)
        g_func = -ddelta / r2a2 + r * delta / (r2a2**2)
        dg_dr = -2.0 / r2a2 + ddelta * (2.0 * r) / (r2a2**2) + ((delta + r * ddelta) * r2a2 - 4.0 * r**2 * delta) / (r2a2**3)
        dg_drs = dg_dr * delta / r2a2
        U1 = V + (delta / p) * (2.0 * dalpha + db_over_d - (deta / eta) * (alpha + b_over_d))
        U = (delta * U1) / (r2a2**2) + g_func**2 + dg_drs - F * g_func
        return F, U

    def rstar_of_r(r):
        return r + (rp**2 + a**2) / (rp - rm) * np.log(r - rp) - (rm**2 + a**2) / (rp - rm) * np.log(r - rm)

    x_in = -24.0
    # Use r_out large enough + exact 1/r basis expansion!
    r_out = max(180.0 / omega, 250.0)
    x_out = np.log(r_out - rp)
    rs_in = rstar_of_r(rp + np.exp(x_in))
    X0 = np.exp(-1j * wtilde * rs_in)
    dX0 = -1j * wtilde * X0

    def rhs(x, y):
        r = rp + np.exp(x)
        drs = (r**2 + a**2) / (r - rm)
        F, U = sn_coeffs(r)
        X = y[0] + 1j * y[1]
        dX = y[2] + 1j * y[3]
        ddX = F * dX + U * X
        return [dX.real * drs, dX.imag * drs, ddX.real * drs, ddX.imag * drs]

    sol = solve_ivp(rhs, (x_in, x_out), [X0.real, X0.imag, dX0.real, dX0.imag],
                    method="DOP853", rtol=1e-10, atol=1e-12)
    y_out = sol.y[:, -1]
    X_out = y_out[0] + 1j * y_out[1]
    dX_out = y_out[2] + 1j * y_out[3]
    rs_out = rstar_of_r(r_out)

    # Exact O(1/r) asymptotic basis for X'' - F X' - U X = 0 as r -> inf:
    #   F = -c1/(c0 r^2) + O(r^-3)
    #   U = -omega^2 + L_eff / r^2 + O(r^-3), where L_eff = lam + 2 a m omega = Alm + a^2 omega^2
    # Wait: plug X_out = e^{+i w r_*} (1 + b1/r) into X'' - F X' - U X = 0:
    #   -2 i w b1 / r^2 + i w c1 / (c0 r^2) - L_eff / r^2 = 0
    #   => b1 = c1 / (2 c0) + i L_eff / (2 w)
    # And for X_in = e^{-i w r_*} (1 + d1/r):
    #   +2 i w d1 / r^2 - i w c1 / (c0 r^2) - L_eff / r^2 = 0
    #   => d1 = c1 / (2 c0) - i L_eff / (2 w)
    L_eff = Alm + a**2 * omega**2
    b1_out = c1 / (2.0 * c0) + 1j * L_eff / (2.0 * omega)
    d1_in = c1 / (2.0 * c0) - 1j * L_eff / (2.0 * omega)
    dr_drs = (r_out**2 - 2.0 * r_out + a**2) / (r_out**2 + a**2)
    fp = (1.0 + b1_out / r_out) * np.exp(1j * omega * rs_out)
    dfp = (1j * omega * (1.0 + b1_out / r_out) - b1_out / r_out**2 * dr_drs) * np.exp(1j * omega * rs_out)
    fm = (1.0 + d1_in / r_out) * np.exp(-1j * omega * rs_out)
    dfm = (-1j * omega * (1.0 + d1_in / r_out) - d1_in / r_out**2 * dr_drs) * np.exp(-1j * omega * rs_out)
    det = fm * dfp - fp * dfm
    B_in = (X_out * dfp - dX_out * fp) / det
    B_out = (fm * dX_out - dfm * X_out) / det
    Z = (C2 / c0_sq) * abs(B_out / B_in)**2 - 1.0
    return float(Z)


# ---------------------------------------------------------------------------
# 3. Kerr fundamental QNM frequency Re(M * omega_220) (Berti et al. 2006 fit)
# ---------------------------------------------------------------------------
def kerr_qnm_220_re(a):
    """Exact Berti, Cardoso, Will (2006) fitting formula for (l=2, m=2, n=0)."""
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    return f1 + f2 * (1.0 - a)**f3


# ---------------------------------------------------------------------------
# 4. Compute critical OWA reflectivity R0_crit(a, T_eff/T_H)
# ---------------------------------------------------------------------------
def main():
    spins = [0.70, 0.90, 0.99]
    t_ratios = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, np.inf]

    print("=================================================================")
    print("STEP 1: Verify exact threshold Z(m*Omega_H) = 0 with O(1/r) basis")
    print("=================================================================")
    for a in spins:
        _, _, Oh, _, _ = kerr_params(a)
        z_thr = sn_Z(a, 2, 2, 0.999 * 2.0 * Oh)
        z_sup = sn_Z(a, 2, 2, 1.001 * 2.0 * Oh)
        print(f"  s=-2 l=2 m=2 a={a:.2f}: Z(0.999*2Oh)={z_thr*100:+.4f}%, Z(1.001*2Oh)={z_sup*100:+.4f}%")

    print("\n=================================================================")
    print("STEP 2: Dense Superradiance Profiles Z_{slm}(omega)")
    print("=================================================================")
    profiles = {}
    for a in spins:
        rp, rm, Oh, kappa, Th = kerr_params(a)
        # Scalar s=0: (l=1,m=1), (l=2,m=2)
        for (l, m) in [(1, 1), (2, 2)]:
            ws = np.linspace(0.05 * m * Oh, 0.995 * m * Oh, 60)
            Zs = np.array([scalar_Z(a, l, m, w) for w in ws])
            imax = int(np.argmax(Zs))
            print(f"  s= 0 l={l} m={m} a={a:.2f}: Z_max={Zs[imax]*100:+.4f}% at w/(mOh)={ws[imax]/(m*Oh):.3f} (wM={ws[imax]:.5f})")
            profiles[f"s0_l{l}_m{m}_a{int(round(a*100))}"] = (ws, Zs)

        # Gravitational s=-2: (l=2,m=2), (l=2,m=1)
        for (l, m) in [(2, 2), (2, 1)]:
            ws = np.linspace(0.05 * m * Oh, 0.995 * m * Oh, 60)
            Zs = np.array([sn_Z(a, l, m, w) for w in ws])
            imax = int(np.argmax(Zs))
            print(f"  s=-2 l={l} m={m} a={a:.2f}: Z_max={Zs[imax]*100:+.4f}% at w/(mOh)={ws[imax]/(m*Oh):.3f} (wM={ws[imax]:.5f})")
            profiles[f"sm2_l{l}_m{m}_a{int(round(a*100))}"] = (ws, Zs)

    print("\n=================================================================")
    print("STEP 3: Exact Critical OWA Reflectivity R0_crit(a, T_eff/T_H)")
    print("  Condition: Im(wM) < 0 for ALL 0 < w < m*Omega_H <=> ")
    print("  R0 < R0_crit = min_w [ exp(+|wtilde|/(2 T_eff)) / sqrt(1 + Z(w)) ]")
    print("  Note: If R0_crit >= 1.0, even a PERFECT mirror (R0=1) is stable!")
    print("=================================================================")

    summary_table = {}
    for s_tag, mode_list in [("s0", [(1, 1), (2, 2)]), ("sm2", [(2, 1), (2, 2)])]:
        print(f"\n--- {s_tag} modes ---")
        for a in spins:
            rp, rm, Oh, kappa, Th = kerr_params(a)
            for (l, m) in mode_list:
                ws, Zs = profiles[f"{s_tag}_l{l}_m{m}_a{int(round(a*100))}"]
                wt_abs = m * Oh - ws  # |wtilde| > 0
                amp = np.sqrt(np.maximum(1.0 + Zs, 1.0))  # |R_BH'| = sqrt(1+Z)
                row = {}
                for tr in t_ratios:
                    if np.isinf(tr):
                        # Flat reflectivity (no Boltzmann suppression)
                        r_crit_arr = 1.0 / amp
                        label = "inf"
                    else:
                        Teff = tr * Th
                        r_crit_arr = np.exp(wt_abs / (2.0 * Teff)) / amp
                        label = f"{tr:.2f}"
                    imin = int(np.argmin(r_crit_arr))
                    row[label] = {
                        "R0_crit": float(r_crit_arr[imin]),
                        "w_crit_over_mOh": float(ws[imin] / (m * Oh)),
                        "Z_at_crit": float(Zs[imin]),
                    }
                key = f"{s_tag}_l{l}_m{m}_a{int(round(a*100))}"
                summary_table[key] = row
                vals = " | ".join([f"{k}:{v['R0_crit']:.4f}" for k, v in row.items()])
                print(f"  a={a:.2f} l={l} m={m} | {vals}")

    # -----------------------------------------------------------------------
    # STEP 4: Envelope across ALL modes m=1,2 for each (a, T_eff/T_H)
    # -----------------------------------------------------------------------
    print("\n=================================================================")
    print("STEP 4: Global R0_crit(a, T_eff/T_H) = min over ALL (s, l, m)")
    print("=================================================================")
    global_crit = {}
    for a in spins:
        global_crit[f"{a:.2f}"] = {}
        print(f"\nSpin a/M = {a:.2f}:")
        for tr in t_ratios:
            label = "inf" if np.isinf(tr) else f"{tr:.2f}"
            best_r = np.inf
            best_mode = ""
            best_wfrac = 0.0
            for key in [f"s0_l1_m1_a{int(round(a*100))}", f"s0_l2_m2_a{int(round(a*100))}",
                        f"sm2_l2_m1_a{int(round(a*100))}", f"sm2_l2_m2_a{int(round(a*100))}"]:
                val = summary_table[key][label]["R0_crit"]
                if val < best_r:
                    best_r = val
                    best_mode = key
                    best_wfrac = summary_table[key][label]["w_crit_over_mOh"]
            global_crit[f"{a:.2f}"][label] = {
                "R0_crit_global": float(best_r),
                "limiting_mode": best_mode,
                "w_over_mOh": float(best_wfrac),
            }
            stable_R0_1 = "YES (R0=1 stable!)" if best_r >= 1.0 else f"NO (need R0 < {best_r:.4f})"
            print(f"  T_eff/T_H={label:>4s}: R0_crit = {best_r:.5f}  (limiting: {best_mode} at w/mOh={best_wfrac:.3f}) -> {stable_R0_1}")

    # -----------------------------------------------------------------------
    # STEP 5: Simultaneous "Stable + Observable Echo" Window Check
    # -----------------------------------------------------------------------
    print("\n=================================================================")
    print("STEP 5: Simultaneous Stable + Observable Echo Window Check")
    print("  ET+CE 5-yr 5-sigma threshold: R0_eff >= 0.0719 (optimistic) - 0.0943 (conservative)")
    print("  Echo frequency: w_echo = Re(w_220^QNM(a)) [Berti et al. 2006]")
    print("  R0_eff(R0) = R0 * exp(-|w_echo - 2*Omega_H| / (2*T_eff))")
    print("=================================================================")
    R_DET_LOW = 0.0719
    R_DET_HIGH = 0.0943
    echo_window = {}
    for a in spins:
        rp, rm, Oh, kappa, Th = kerr_params(a)
        w220 = kerr_qnm_220_re(a)
        wt_echo = w220 - 2.0 * Oh
        echo_window[f"{a:.2f}"] = {}
        print(f"\na={a:.2f}: M*w_220={w220:.4f}, 2M*Oh={2*Oh:.4f}, M*wtilde_echo={wt_echo:+.4f}, M*T_H={Th:.5f}")
        for tr in t_ratios:
            label = "inf" if np.isinf(tr) else f"{tr:.2f}"
            R0_crit = global_crit[f"{a:.2f}"][label]["R0_crit_global"]
            # Passive membrane requires R0 <= 1.0
            R0_max_stable = min(1.0, R0_crit)
            if np.isinf(tr):
                boltz_echo = 1.0
            else:
                Teff = tr * Th
                boltz_echo = float(np.exp(-abs(wt_echo) / (2.0 * Teff)))
            R_eff_max_stable = R0_max_stable * boltz_echo
            # Minimum R0 needed for 5-sigma detection
            R0_det_low = R_DET_LOW / boltz_echo if boltz_echo > 0 else np.inf
            R0_det_high = R_DET_HIGH / boltz_echo if boltz_echo > 0 else np.inf

            # Check window
            if R_eff_max_stable >= R_DET_HIGH:
                status = "FULL WINDOW (PASS)"
            elif R_eff_max_stable >= R_DET_LOW:
                status = "PARTIAL WINDOW"
            else:
                status = "NO WINDOW (FAIL)"

            echo_window[f"{a:.2f}"][label] = {
                "R0_max_stable": float(R0_max_stable),
                "R0_crit_global": float(R0_crit),
                "boltz_at_w220": float(boltz_echo),
                "R_eff_max_stable": float(R_eff_max_stable),
                "R0_det_5sig_low": float(R0_det_low),
                "R0_det_5sig_high": float(R0_det_high),
                "status": status,
            }
            print(f"  T_eff/T_H={label:>4s}: boltz={boltz_echo:.4f}, R0_max_st={R0_max_stable:.4f}, "
                  f"R_eff_max={R_eff_max_stable:.4f} | det R0>=[{R0_det_low:.4f}, {R0_det_high:.4f}] -> {status}")

    # -----------------------------------------------------------------------
    # STEP 6: Growth rates Im(wM) and tau_inst for unquenched / horizonless case
    # -----------------------------------------------------------------------
    print("\n=================================================================")
    print("STEP 6: Maximum Instability Growth Rate Im(wM) for s=-2 (l=m=2) at a=0.99")
    print("  Formula: Im(wM) = (1 / (2*L)) * ln(R0 * exp(-|wt|/(2*T_eff)) * sqrt(1+Z(w)))")
    print("  For horizonless F5^PF (a=0.99, l/M=0.05), tau_echo = 2L.")
    print("  Compare to Waves 16-17 benchmark: Im(wM) = +1.24e-5 (tau ~ 8.1e4 M)")
    print("=================================================================")
    rp, rm, Oh, kappa, Th = kerr_params(0.99)
    ws99, Zs99 = profiles["sm2_l2_m2_a99"]
    wt99 = 2.0 * Oh - ws99
    amp99 = np.sqrt(np.maximum(1.0 + Zs99, 1.0))

    # Calibrate effective cavity length L_eff for horizonless F5^PF (a=0.99, l/M=0.05):
    # For R0=1, T_eff=inf (pure reflective core): max ln(sqrt(1+Z)) = 0.5*ln(1+Z_max)
    ln_amp_max = float(np.max(np.log(amp99)))
    L_implied = ln_amp_max / (2.0 * 1.24e-5)
    print(f"  s=-2 l=m=2 a=0.99: max(0.5*ln(1+Z)) = {ln_amp_max:.5f} => L_eff for Im(wM)=1.24e-5 is ~{L_implied:.1f} M")

    # Compute Im(wM) for Planckian membrane L/M = 100 (typical M=10 M_sun: delta ~ l_P => |r_{*,0}| ~ 100 M)
    # and for L/M = 50, 200, and for T_eff/T_H in {0.5, 1.0, 2.0, 5.0, 10.0, inf} at R0 = 1.0
    print("\n  Max Im(wM) at a=0.99, R0=1.0, s=-2 (l=m=2) for L/M = 100 (Planckian cavity):")
    cavity_table = {}
    for L in [50.0, 100.0, 200.0]:
        cavity_table[f"L={int(L)}"] = {}
        for tr in [0.5, 1.0, 2.0, 5.0, 10.0, np.inf]:
            label = "inf" if np.isinf(tr) else f"{tr:.1f}"
            if np.isinf(tr):
                ln_gain = np.log(amp99)
            else:
                ln_gain = np.log(amp99) - wt99 / (2.0 * tr * Th)
            max_ln = float(np.max(ln_gain))
            im_wM = max_ln / (2.0 * L)
            imax = int(np.argmax(ln_gain))
            tau_M = 1.0 / im_wM if im_wM > 0 else np.inf
            # 10 M_sun: G*M/c^3 = 4.9255e-5 s
            tau_sec = tau_M * 4.9255e-5 if np.isfinite(tau_M) else np.inf
            cavity_table[f"L={int(L)}"][label] = {
                "max_Im_wM": float(im_wM),
                "w_peak_over_2Oh": float(ws99[imax] / (2.0 * Oh)),
                "tau_M": float(tau_M) if np.isfinite(tau_M) else "stable",
                "tau_s_10Msun": float(tau_sec) if np.isfinite(tau_sec) else "stable",
            }
            if L == 100.0:
                tstr = f"tau={tau_M:.2e} M ({tau_sec:.3f} s)" if im_wM > 0 else "STABLE (damped)"
                print(f"    T_eff/T_H={label:>4s}: max Im(wM)={im_wM:+.4e} at w/(2Oh)={ws99[imax]/(2*Oh):.3f} | {tstr}")

    # Save all outputs
    out = {
        "kerr_params": {f"{a:.2f}": {
            "rp": float(kerr_params(a)[0]),
            "rm": float(kerr_params(a)[1]),
            "Omega_H": float(kerr_params(a)[2]),
            "kappa": float(kerr_params(a)[3]),
            "T_H": float(kerr_params(a)[4]),
            "w_220_QNM": float(kerr_qnm_220_re(a)),
        } for a in spins},
        "superradiance_peaks": {
            k: {
                "Z_max": float(np.max(v[1])),
                "w_peak": float(v[0][int(np.argmax(v[1]))]),
            } for k, v in profiles.items()
        },
        "R0_crit_by_mode": summary_table,
        "R0_crit_global": global_crit,
        "echo_window": echo_window,
        "cavity_a99_R0_1": cavity_table,
    }
    with open("wave18_owa_stability_map.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved wave18_owa_stability_map.json")


if __name__ == "__main__":
    main()
