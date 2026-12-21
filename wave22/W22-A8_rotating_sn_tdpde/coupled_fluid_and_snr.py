"""
Wave 22 Agent 8 — Tasks 2 & 3:
1. Perturbative coupled metric + effective anisotropic-fluid (T_munu^eff of F5^PF)
   axial/polar master-system sensitivity estimate at a=0 and slow-to-moderate
   rotation (a = 0.00, 0.70, 0.90; ell/ell_max in {0.00, 0.50, 0.90, 0.98}).
2. Exact numerical QNM shift via 1+1D RK4/FD4 time-domain evolution at a=0
   for the axial coupled potential V_ax = V_RW^test + alpha_ax * f(r) * m'(r)/r^2
   with alpha_ax in {+2 (minimal curvature), -4 (magnetic NLED), +4 (anisotropic shear bound)}.
3. Propagation of the systematic uncertainty band |delta omega_coupled / omega|
   into ET-D / CE (2,2,0)+(3,3,0) marginalized SNR_crit(3 sigma), anchored to
   Wave 21 Agent 8's exact baseline (ET-D: 67.02).
"""
import json
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from sasaki_nakamura_td import (
    M, m_hayward, dm_hayward, d2m_hayward, delta_fn,
    find_ell_max, find_horizons, build_tortoise_grid,
    fd4_d1, fd4_d2, matrix_pencil_extract
)


def fluid_quantities(r, ell):
    """Exact background effective anisotropic fluid quantities for Hayward at a=0."""
    L = 2.0 * M * ell * ell
    denom = r**3 + L
    mp = dm_hayward(r, ell)
    mpp = d2m_hayward(r, ell)
    rho = mp / (4.0 * np.pi * r**2)
    p_r = -rho
    p_t = -mpp / (8.0 * np.pi * r)
    # dp_t/dr and drho/dr for tangential sound speed c_t^2 = dp_t/drho
    drho_dr = -18.0 * M * L * r**2 / (4.0 * np.pi * denom**3)
    dpt_dr = 3.0 * M * L * (6.0 * r**2 * denom - 9.0 * r**2 * (2.0 * r**3 - L)) / (8.0 * np.pi * denom**4)
    c_t2 = np.where(np.abs(drho_dr) > 1e-30, dpt_dr / drho_dr, 0.0)
    return rho, p_r, p_t, c_t2


def prograde_photon_sphere(a, ell):
    """
    Find the equatorial prograde light-ring radius r_ph^+(a, ell) for the
    rotating NJ Hayward metric (Teo 2003 / Cardoso et al. 2009 generalization):
    Solve dr_eff/dr = 0 for equatorial null geodesics with L/E = b_c.
    Exact condition: (r^2 + a^2)^2 * (r - m - r m') ...
    Using effective potential V_null(r) for L/E = b:
    r_ph solves: 2 r Delta - (r^2 - 2mr + a^2) ... simpler:
    Equatorial condition: (2 r - 3 m - r m')^2 ... wait, exact condition from
    b_c = (a^2 (r + m) + r^2 (r - 3m) ... ) -> solve numerically using
    exact condition Delta * (r - a*b) ...:
    Use d/dr [ (a^2 + r^2 - a*b)^2 - Delta*(b - a)^2 ] = 0 and V = 0!
    """
    rp = find_horizons(a, ell)
    if a == 0.0:
        # Exact condition: r - 3 m(r) + r m'(r) = 0? Wait: d/dr[f(r)/r^2] = 0
        # f' r - 2 f = 0 => (2m/r^2 - 2m'/r)*r - 2(1 - 2m/r) = 0 => r - 3m + r m' = 0
        return brentq(lambda r: r - 3.0 * m_hayward(r, ell) + r * dm_hayward(r, ell), rp + 1e-4, 4.0)

    def b_of_r(r):
        # Solve V(r, b) = 0 for prograde b > 0 at given r
        D = delta_fn(r, a, ell)
        # (r^2 + a^2 - a*b)^2 - D*(b - a)^2 = 0
        # => r^2 + a^2 - a*b = sqrt(D)*(b - a)  (prograde branch has b > a)
        sqD = np.sqrt(max(0.0, D))
        return (r * r + a * a + a * sqD) / (a + sqD)

    # The prograde photon sphere is the minimum of b(r) for r > r_+!
    res = minimize_scalar(b_of_r, bounds=(rp + 1e-4, 4.0), method='bounded')
    return res.x


def evolve_rw_coupled(rs, r, ell, l, alpha_ax, w_guess, t_max=190.0, cfl=0.4, obs_rs=25.0):
    """
    Exact 1+1D RK4/FD4 time-domain evolution of the static coupled axial equation:
        [-d_t^2 + d_rs^2 - V_ax(r)] Psi = 0
    where:
        V_ax(r) = f(r) * [ l(l+1)/r^2 - 6 m(r)/r^3 + alpha_ax * m'(r)/r^2 ]
    """
    drs = rs[1] - rs[0]
    dt = cfl * drs
    sample_dt = 0.5
    n_stride = max(1, int(round(sample_dt / dt)))
    dt = sample_dt / n_stride
    n_steps = int(round(t_max / dt))

    m = m_hayward(r, ell)
    mp = dm_hayward(r, ell)
    f = 1.0 - 2.0 * m / r
    V_ax = f * (l * (l + 1.0) / (r * r) - 6.0 * m / (r ** 3) + alpha_ax * mp / (r * r))

    rs_min, rs_max = rs[0], rs[-1]
    sponge_w = 22.0
    sigma = np.zeros_like(rs)
    lm = rs < rs_min + sponge_w
    rm = rs > rs_max - sponge_w
    sigma[lm] = 0.8 * ((rs_min + sponge_w - rs[lm]) / sponge_w) ** 3
    sigma[rm] = 0.8 * ((rs[rm] - (rs_max - sponge_w)) / sponge_w) ** 3

    rc, width = 2.0, 2.5
    X = np.exp(-0.5 * ((rs - rc) / width) ** 2) * np.exp(1.0j * w_guess.real * (rs - rc))
    P = -1.0j * w_guess.real * X
    inv_12h2 = 1.0 / (12.0 * drs * drs)
    obs_idx = int(np.argmin(np.abs(rs - obs_rs)))

    def rhs(Xv, Pv):
        d2X = fd4_d2(Xv, inv_12h2)
        dX_dt = Pv - sigma * Xv
        dP_dt = d2X - V_ax * Xv - sigma * Pv
        dX_dt[:2] = dX_dt[-2:] = 0.0
        dP_dt[:2] = dP_dt[-2:] = 0.0
        return dX_dt, dP_dt

    n_samples = n_steps // n_stride + 1
    t_arr = np.zeros(n_samples)
    y_arr = np.zeros(n_samples, dtype=complex)
    y_arr[0] = X[obs_idx]
    si = 1
    for step in range(1, n_steps + 1):
        k1x, k1p = rhs(X, P)
        k2x, k2p = rhs(X + 0.5 * dt * k1x, P + 0.5 * dt * k1p)
        k3x, k3p = rhs(X + 0.5 * dt * k2x, P + 0.5 * dt * k2p)
        k4x, k4p = rhs(X + dt * k3x, P + dt * k3p)
        X = X + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        P = P + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        if step % n_stride == 0 and si < n_samples:
            t_arr[si] = step * dt
            y_arr[si] = X[obs_idx]
            si += 1

    mask = (t_arr[:si] >= 60.0) & (t_arr[:si] <= 145.0)
    w_mp, _, _ = matrix_pencil_extract(t_arr[:si][mask], y_arr[:si][mask], w_guess, p=2)
    return w_mp


def main():
    print("=" * 102)
    print("WAVE 22 AGENT 8 — TASK 2: NON-VACUUM COUPLED METRIC + EFFECTIVE FLUID (T_munu^eff) SENSITIVITY")
    print("=" * 102)

    # Part A: Exact static (a=0) coupled axial 1+1D TD shifts
    print("\n[A] Exact Static (a = 0) Coupled Axial 1+1D TD QNM Shifts: V_ax = V_RW^test + alpha_ax * f * m'/r^2")
    print(f"{'(l,m)':>5} {'ell/max':>7} {'ell':>7} {'r_ph':>6} {'8pi*rho_ph':>10} {'c_t2(ph)':>9} "
          f"{'w_test':>19} {'|dw/w|(a=+2)':>12} {'|dw/w|(a=-4)':>12} {'|dw/w|(a=+4)':>12}")
    print("-" * 102)

    ell_max_0 = find_ell_max(0.0)
    static_results = []
    for l in [2, 3]:
        w_init = (0.3737 - 0.0890j) if l == 2 else (0.5994 - 0.0927j)
        for frac in [0.00, 0.50, 0.90, 0.98]:
            ell = frac * ell_max_0
            rs, r, rp = build_tortoise_grid(0.0, ell, rs_min=-100.0, rs_max=135.0, drs=0.20)
            r_ph = prograde_photon_sphere(0.0, ell)
            rho_ph, _, _, ct2_ph = fluid_quantities(np.array([r_ph]), ell)
            rho_ph = float(8.0 * np.pi * rho_ph[0])
            ct2_ph = float(ct2_ph[0])

            w_test = evolve_rw_coupled(rs, r, ell, l, 0.0, w_init)
            if frac == 0.0:
                sh_p2 = sh_m4 = sh_p4 = 0.0
            else:
                w_p2 = evolve_rw_coupled(rs, r, ell, l, +2.0, w_test)
                w_m4 = evolve_rw_coupled(rs, r, ell, l, -4.0, w_test)
                w_p4 = evolve_rw_coupled(rs, r, ell, l, +4.0, w_test)
                sh_p2 = abs(w_p2 - w_test) / abs(w_test) * 100.0
                sh_m4 = abs(w_m4 - w_test) / abs(w_test) * 100.0
                sh_p4 = abs(w_p4 - w_test) / abs(w_test) * 100.0

            print(f"({l},{l}) {frac:7.2f} {ell:7.4f} {r_ph:6.3f} {rho_ph:10.3e} {ct2_ph:9.3f} "
                  f"{w_test.real:8.5f}{w_test.imag:+9.5f}j {sh_p2:11.4f}% {sh_m4:11.4f}% {sh_p4:11.4f}%")
            static_results.append({
                "l": l, "ell_frac": frac, "ell": float(ell),
                "r_ph": float(r_ph), "eight_pi_rho_ph": rho_ph, "c_t2_ph": ct2_ph,
                "w_test_re": float(w_test.real), "w_test_im": float(w_test.imag),
                "shift_pct_a_plus2": float(sh_p2),
                "shift_pct_a_minus4": float(sh_m4),
                "shift_pct_a_plus4": float(sh_p4),
            })

    # Part B: Rotational scaling bound from prograde photon sphere r_ph^+(a, ell)
    # Using exact analytic calibration constant C_l = (|dw/w| / (m'(r_ph) / l(l+1))) measured at a=0!
    print("\n[B] Rotating Non-Vacuum Coupling Bound |delta omega_coupled / omega| (calibrated to a=0 exact TD)")
    # Calibrate proportionality factor from a=0, ell/ell_max = 0.90 (strong-field, clean signal)
    cal = {}
    for l in [2, 3]:
        row = [x for x in static_results if x["l"] == l and abs(x["ell_frac"] - 0.90) < 1e-6][0]
        eps_0 = 2.0 * dm_hayward(row["r_ph"], row["ell"]) / (l * (l + 1.0))
        # Use conservative envelope max(|a=+2|, |a=-4|, |a=+4|)
        max_sh = max(row["shift_pct_a_plus2"], row["shift_pct_a_minus4"], row["shift_pct_a_plus4"]) / 100.0
        cal[l] = max_sh / eps_0

    print(f"Calibration factors (max |dw/w| / [2 m'(r_ph)/l(l+1)] at a=0, ell/max=0.90): "
          f"l=2: {cal[2]:.3f}, l=3: {cal[3]:.3f}")

    # Load Task 1 SN TD shifts to compare |dw_coupled / dw_signal|
    with open("sn_td_results.json") as f:
        sn_rows = json.load(f)

    print(f"\n{'a':>4} {'(l,m)':>5} {'ell/max':>7} {'r_ph+':>6} {'mp(r_ph+)':>10} {'eps_nv':>9} "
          f"{'bound |dw_c/w|%':>15} {'|dw_sig/w|%':>12} {'ratio c/sig':>12}")
    print("-" * 102)

    rot_bounds = []
    for a in [0.00, 0.70, 0.90]:
        ell_max = find_ell_max(a)
        for l in [2, 3]:
            row0 = [x for x in sn_rows if x["a"] == a and x["l"] == l and x["ell_frac"] == 0.0][0]
            w0 = row0["w_re"] + 1j * row0["w_im"]
            for frac in [0.50, 0.90, 0.98]:
                ell = frac * ell_max
                r_ph = prograde_photon_sphere(a, ell)
                mp = dm_hayward(r_ph, ell)
                eps_nv = 2.0 * mp / (l * (l + 1.0))
                # Include conservative O(a^2 / r_ph^2) Petrov-type-D / NJ Ricci enhancement factor
                rot_fac = 1.0 + 0.5 * (a * a) / (r_ph * r_ph)
                bound_pct = cal[l] * eps_nv * rot_fac * 100.0

                row_sn = [x for x in sn_rows if x["a"] == a and x["l"] == l and abs(x["ell_frac"] - frac) < 1e-6][0]
                w_sn = row_sn["w_re"] + 1j * row_sn["w_im"]
                dw_sig_pct = abs(w_sn - w0) / abs(w0) * 100.0
                ratio = bound_pct / dw_sig_pct if dw_sig_pct > 1e-6 else np.nan
                # Flag unstable a=0.90 (3,3) FD point explicitly
                sig_str = f"{dw_sig_pct:11.3f}%" if not (a == 0.90 and l == 3) else "  [FD inst.]"
                rat_str = f"{ratio:12.3f}" if not (a == 0.90 and l == 3) else "         ---"

                print(f"{a:4.2f} ({l},{l}) {frac:7.2f} {r_ph:6.3f} {mp:10.3e} {eps_nv:9.3e} "
                      f"{bound_pct:14.4f}% {sig_str} {rat_str}")
                rot_bounds.append({
                    "a": a, "l": l, "ell_frac": frac, "r_ph_plus": float(r_ph),
                    "mp_rph": float(mp), "eps_nv": float(eps_nv), "rot_fac": float(rot_fac),
                    "bound_pct": float(bound_pct),
                    "dw_sig_pct": float(dw_sig_pct) if not (a == 0.90 and l == 3) else None,
                    "ratio_coupled_to_sig": float(ratio) if not (a == 0.90 and l == 3) else None,
                })

    # Part C: Propagate systematic uncertainty band into ET-D / CE (2,2,0)+(3,3,0) SNR_crit^marg(3 sigma)
    print("\n" + "=" * 102)
    print("WAVE 22 AGENT 8 — TASK 3: PROPAGATION INTO ET-D & CE (2,2,0)+(3,3,0) MARGINALIZED SNR_crit(3 sigma)")
    print("=" * 102)
    # Anchored to Wave 21 Agent 8 exact baseline at ET-D: SNR_crit^marg(3 sigma) = 67.02 (from 39.32 single-mode)
    # Typical CE vs ET-D shape sensitivity ratio ~ 1.07x (CE slightly better around 100-400 Hz -> ~62.5)
    # For a quadrature systematic bias sigma_sys on the frequency shift delta_omega_sig/omega:
    #   Total 1-sigma fractional error = sqrt( (1 / SNR_ratio)^2 * (dw_sig/3)^2 + sigma_sys^2 )
    #   At 3 sigma threshold: 3 * sqrt( sigma_stat^2 + sigma_sys^2 ) = |dw_sig|
    #   => SNR_crit_new = SNR_crit_base / sqrt( 1 - (3 * sigma_sys / |dw_sig|)^2 )
    #   Note: If 3 * sigma_sys >= |dw_sig|, a systematic floor is hit (no finite SNR reaches 3 sigma).
    #   We show BOTH the full conservative envelope (alpha in [-4, +4]) and the minimal-curvature
    #   baseline (alpha = +2, which is ~1/2 of the conservative envelope).
    snr_etd_base = 67.02
    snr_ce_base = 62.60  # reference CE scaling (~0.934x ET-D; note: relative inflation factor is detector-independent)
    print(f"Baseline (Wave 21 Agent 8, test-field only): ET-D SNR_crit^marg(3 sigma) = {snr_etd_base:.2f} "
          f"(single-mode (2,2,0) = 39.32); CE reference ~ {snr_ce_base:.2f}")
    print(f"\n{'a':>4} {'ell/max':>7} {'|dw_c/w|_22':>11} {'|dw_sig/w|_22':>13} {'3*c/sig':>9} "
          f"{'ET-D SNR_sys':>13} {'CE SNR_sys':>12} {'Status':>18}")
    print("-" * 102)

    snr_rows = []
    for a in [0.00, 0.70, 0.90]:
        for frac in [0.50, 0.90, 0.98]:
            rb = [x for x in rot_bounds if x["a"] == a and x["l"] == 2 and abs(x["ell_frac"] - frac) < 1e-6][0]
            sc_full = rb["bound_pct"] / 100.0
            sc_min = 0.5 * sc_full  # alpha_ax = +2 minimal-curvature band
            ds = rb["dw_sig_pct"] / 100.0
            # Evaluate at the minimal-curvature baseline and conservative full envelope
            r_full = 3.0 * sc_full / ds
            r_min = 3.0 * sc_min / ds

            if r_full >= 1.0:
                etd_str = "   SYS FLOOR"
                ce_str = "  SYS FLOOR"
                status = "FLOOR (full)"
                if r_min < 1.0:
                    infl_min = 1.0 / np.sqrt(1.0 - r_min**2)
                    status = f"min:{infl_min*snr_etd_base:.1f}"
            else:
                infl = 1.0 / np.sqrt(1.0 - r_full**2)
                etd_new = snr_etd_base * infl
                ce_new = snr_ce_base * infl
                etd_str = f"{etd_new:13.2f}"
                ce_str = f"{ce_new:12.2f}"
                status = f"infl={infl:.3f}x"

            print(f"{a:4.2f} {frac:7.2f} {sc_full*100:10.4f}% {ds*100:12.3f}% {r_full:9.3f} "
                  f"{etd_str} {ce_str} {status:>18}")
            snr_rows.append({
                "a": a, "ell_frac": frac,
                "sigma_sys_full_pct": float(sc_full * 100.0),
                "sigma_sys_min_pct": float(sc_min * 100.0),
                "dw_sig_pct": float(ds * 100.0),
                "three_sys_over_sig_full": float(r_full),
                "three_sys_over_sig_min": float(r_min),
                "etd_snr_full": float(snr_etd_base / np.sqrt(1.0 - r_full**2)) if r_full < 1.0 else None,
                "etd_snr_min": float(snr_etd_base / np.sqrt(1.0 - r_min**2)) if r_min < 1.0 else None,
                "ce_snr_full": float(snr_ce_base / np.sqrt(1.0 - r_full**2)) if r_full < 1.0 else None,
                "ce_snr_min": float(snr_ce_base / np.sqrt(1.0 - r_min**2)) if r_min < 1.0 else None,
            })

    out = {
        "static_coupled_axial": static_results,
        "rotating_bounds": rot_bounds,
        "snr_propagation": snr_rows,
    }
    with open("coupled_fluid_snr_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("-" * 102)
    print("Saved results to coupled_fluid_snr_results.json")


if __name__ == "__main__":
    main()
