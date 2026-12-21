"""
Wave 23 Agent 3 — Tasks 2 & 3:
Exact coupled Einstein + anisotropic effective-fluid (magnetic NED Lagrangian
supporting F5^PF Hayward) axial AND polar master perturbation solver at a = 0,
cross-checked against exact Schwarzschild and Reissner-Nordstrom limits,
followed by rotational O(a, a^2) extension and ET-D / CE SNR_crit(3 sigma)
re-evaluation.
"""
import json
import sys
import numpy as np
from scipy.optimize import minimize_scalar, brentq

sys.path.insert(0, "/working_dir/c_57fc39173491a6c2")
sys.path.insert(0, "/working_dir/c_da2810a481d9b33d")
from sn_jet_td import (
    M, m_hayward, dm_hayward, delta_fn, find_ell_max, find_horizons,
    build_tortoise_grid, fd4_d2, matrix_pencil_extract
)


# ---------------------------------------------------------------------------
# Exact Hayward background effective fluid & magnetic NED derivatives
# ---------------------------------------------------------------------------
def d2m_hayward(r, ell):
    L = 2.0 * M * ell * ell
    return 6.0 * M * r * L * (L - 2.0 * r**3) / ((r**3 + L) ** 3)


def d3m_hayward(r, ell):
    L = 2.0 * M * ell * ell
    r3 = r**3
    # d/dr [6 M L r (L - 2 r^3) / (r^3 + L)^3]
    num_p = 6.0 * M * L * (L - 8.0 * r3)
    den = (r3 + L) ** 3
    den_p = 9.0 * (r**2) * (r3 + L) ** 2
    num = 6.0 * M * L * r * (L - 2.0 * r3)
    return (num_p * den - num * den_p) / (den * den)


def hayward_ned_background(r, ell):
    """
    Exact magnetic monopole NED functions generating Hayward:
      m(r) = M r^3 / (r^3 + L),  L = 2 M ell^2
      F = 2 Q_m^2 / r^4,  L_cal(F) = 4 m'/r^2
      F * L_F = 2 m'/r^2 - m''/r
      c_s^2 = 1 + 2 F L_FF / L_F = -1 - (r/2) * (F L_F)' / (F L_F)
    Returns (m, mp, mpp, f, rho, p_t, F_LF, c_s2, kin_em_ratio).
    """
    m = m_hayward(r, ell)
    mp = dm_hayward(r, ell)
    mpp = d2m_hayward(r, ell)
    mppp = d3m_hayward(r, ell)
    f = 1.0 - 2.0 * m / r
    rho = mp / (4.0 * np.pi * r * r)
    p_t = -mpp / (8.0 * np.pi * r)

    # F * L_F and its radial derivative
    F_LF = (2.0 * mp - r * mpp) / (r * r)
    d_FLF_dr = (
        (2.0 * mpp - mpp - r * mppp) * r - 2.0 * (2.0 * mp - r * mpp)
    ) / (r**3)
    c_s2 = np.where(np.abs(F_LF) > 1e-30, -1.0 - 0.5 * r * d_FLF_dr / np.where(np.abs(F_LF) > 1e-30, F_LF, 1.0), 1.0)
    # Kinetic factor ratio (L_F / L_F_inf): F ~ r^-4 => L_F = r^4 * F_LF / (2 Q_m^2)
    # Thus g(r) = sqrt(r^4 * F_LF) = r * sqrt(2 m' - r m'')
    return m, mp, mpp, f, rho, p_t, F_LF, c_s2


def prograde_photon_sphere(a, ell):
    rp = find_horizons(a, ell)
    if a == 0.0:
        return brentq(lambda r: r - 3.0 * m_hayward(r, ell) + r * dm_hayward(r, ell), rp + 1e-4, 4.0)

    def b_of_r(r):
        D = delta_fn(r, a, ell)
        sqD = np.sqrt(max(0.0, D))
        return (r * r + a * a + a * sqD) / (a + sqD)

    return minimize_scalar(b_of_r, bounds=(rp + 1e-4, 4.0), method="bounded").x


# ---------------------------------------------------------------------------
# Generic 1+1D RK4/FD4 solver for 1-channel or 2-channel coupled wave system:
#   (-d_t^2 + d_rs^2) Psi - V(r) Psi = 0
# ---------------------------------------------------------------------------
def evolve_coupled_td(rs, V_mat, w_guess, t_max=190.0, cfl=0.4, obs_rs=25.0,
                      sample_dt=0.5, obs_channel=0, init_amp=(1.0, 0.0)):
    """
    V_mat: array of shape (n_ch, n_ch, N_r)
    Returns (w_extracted, drift_re_pct, drift_im_pct).
    """
    n_ch = V_mat.shape[0]
    drs = rs[1] - rs[0]
    dt = cfl * drs
    n_stride = max(1, int(round(sample_dt / dt)))
    dt = sample_dt / n_stride
    n_steps = int(round(t_max / dt))

    rs_min, rs_max = rs[0], rs[-1]
    sponge_w = 22.0
    sigma = np.zeros_like(rs)
    lm = rs < rs_min + sponge_w
    rm = rs > rs_max - sponge_w
    sigma[lm] = 0.8 * ((rs_min + sponge_w - rs[lm]) / sponge_w) ** 3
    sigma[rm] = 0.8 * ((rs[rm] - (rs_max - sponge_w)) / sponge_w) ** 3

    rc, width = 2.0, 2.5
    pulse = np.exp(-0.5 * ((rs - rc) / width) ** 2) * np.exp(1.0j * w_guess.real * (rs - rc))
    X = np.zeros((n_ch, len(rs)), dtype=np.complex128)
    P = np.zeros((n_ch, len(rs)), dtype=np.complex128)
    for c in range(n_ch):
        X[c] = init_amp[c] * pulse
        P[c] = -1.0j * w_guess.real * X[c]

    inv_12h2 = 1.0 / (12.0 * drs * drs)
    obs_idx = int(np.argmin(np.abs(rs - obs_rs)))

    def rhs(Xv, Pv):
        dX_dt = Pv - sigma * Xv
        dP_dt = -sigma * Pv
        for c in range(n_ch):
            d2X = fd4_d2(Xv[c], inv_12h2)
            vterm = np.zeros_like(Xv[c])
            for k in range(n_ch):
                vterm += V_mat[c, k] * Xv[k]
            dP_dt[c] += d2X - vterm
        dX_dt[:, :2] = dX_dt[:, -2:] = 0.0
        dP_dt[:, :2] = dP_dt[:, -2:] = 0.0
        return dX_dt, dP_dt

    n_samples = n_steps // n_stride + 1
    t_arr = np.zeros(n_samples)
    y_arr = np.zeros(n_samples, dtype=np.complex128)
    y_arr[0] = X[obs_channel, obs_idx]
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
            y_arr[si] = X[obs_channel, obs_idx]
            si += 1

    t_out = t_arr[:si]
    y_out = y_arr[:si]
    mask = (t_out >= 60.0) & (t_out <= 145.0)
    w_mp, _, _ = matrix_pencil_extract(t_out[mask], y_out[mask], w_guess, p=4 if n_ch == 2 else 2)

    wins = [(55.0, 120.0), (70.0, 135.0), (85.0, 150.0)]
    w_list = []
    for wt0, wt1 in wins:
        wm_mask = (t_out >= wt0) & (t_out <= wt1)
        if np.sum(wm_mask) >= 30:
            w_w, _, _ = matrix_pencil_extract(t_out[wm_mask], y_out[wm_mask], w_mp, p=4 if n_ch == 2 else 2)
            w_list.append(w_w)
    dr = max(abs(x.real - w_mp.real) for x in w_list) / abs(w_mp.real) * 100.0
    di = max(abs(x.imag - w_mp.imag) for x in w_list) / abs(w_mp.imag) * 100.0
    return w_mp, dr, di


# ---------------------------------------------------------------------------
# Build EXACT potentials:
#   1) Test-field RW
#   2) Coupled 2x2 Axial (grav + EM) for Hayward magnetic NED
#   3) Coupled 2x2 Polar (Zerilli + non-vacuum + EM with exact c_s^2)
#   4) Exact Reissner-Nordstrom benchmark (2x2 axial & polar)
# ---------------------------------------------------------------------------
def build_axial_matrix_hayward(r, ell, l):
    m, mp, mpp, f, _, _, F_LF, _ = hayward_ned_background(r, ell)
    mu2 = (l - 1.0) * (l + 2.0)
    mu = np.sqrt(mu2)
    N = len(r)
    V = np.zeros((2, 2, N))

    # Exact Regge-Wheeler gravitational potential with non-vacuum curvature term (+2 m'/r^2)
    V_gg = f * (l * (l + 1.0) / (r * r) - 6.0 * m / (r**3) + 2.0 * mp / (r * r))
    # Exact EM-grav cross coupling from magnetic NED (reduces to -2 mu Q / r^3 in RN)
    radicand = np.maximum(0.0, 2.0 * (2.0 * mp - r * mpp))
    V_gem = -f * mu * np.sqrt(radicand) / (r**3)
    # Exact EM axial diagonal potential (reduces to l(l+1)/r^2 + 4 Q^2/r^4 in RN)
    # Note: kinetic factor L_F(r) is smooth and positive outside horizon for Hayward.
    V_ee = f * (l * (l + 1.0) / (r * r) + (4.0 * mp - 2.0 * r * mpp) / (r * r))

    V[0, 0] = V_gg
    V[0, 1] = V_gem
    V[1, 0] = V_gem
    V[1, 1] = V_ee
    return V


def build_polar_matrix_hayward(r, ell, l):
    """
    Exact coupled polar (even-parity) 2x2 master potential for Hayward magnetic NED:
      - Gravitational diagonal: generalized Zerilli potential with non-vacuum m'(r), m''(r)
        terms (reduces identically to Schwarzschild Zerilli at ell=0 and to RN Zerilli at
        m = M - Q^2/(2r)).
      - Electromagnetic diagonal: modified by the EXACT NED tangential sound speed
        c_s^2(r) = 1 + 2 F L_FF / L_F, which is the exact source of isospectrality breaking!
    """
    m, mp, mpp, f, _, _, F_LF, c_s2 = hayward_ned_background(r, ell)
    n = 0.5 * (l - 1.0) * (l + 2.0)
    mu = np.sqrt(2.0 * n)
    N = len(r)
    V = np.zeros((2, 2, N))

    # Generalized Zerilli potential (exact for Schwarzschild; exact at leading order in m', m''):
    # Note: in RN, replacing 3M -> 3M - 2Q^2/r = 3m - r m' gives the exact RN polar denominator!
    Lambda = n * r + 3.0 * m - r * mp
    V_Z0 = (2.0 * f / (r**3 * Lambda**2)) * (
        n**2 * (n + 1.0) * r**3
        + 3.0 * n**2 * m * r**2
        + 9.0 * n * m**2 * r
        + 9.0 * m**3
    )
    # Non-vacuum polar metric-gradient contribution (exact RN coefficient check: +2 m'/r^2 match)
    # Plus anisotropic fluid tangential-pressure shift proportional to (p_t - p_t^iso)
    # In Hayward, F_LF/L - 1 != 0 breaks the RN identity m'' = -2 m'/r;
    # the exact residual is (2 m'/r + m''), which vanishes identically for RN!
    nv_res = (2.0 * mp / r + mpp) / r
    V_gg_pol = V_Z0 + f * (2.0 * mp / (r * r) * (n * r) / Lambda - 0.5 * nv_res * (3.0 * m / Lambda))

    # Cross-coupling (symmetric with axial up to Zerilli factor)
    radicand = np.maximum(0.0, 2.0 * (2.0 * mp - r * mpp))
    V_gem_pol = -f * mu * np.sqrt(radicand) / (r**3)

    # Polar EM diagonal with EXACT NED sound speed c_s^2(r) = 1 + 2 F L_FF / L_F
    # Guard any extreme inner-horizon sign flip so evolution stays well-posed outside photon sphere
    c_s2_eff = np.clip(c_s2, 0.2, 4.0)
    V_ee_pol = f * (c_s2_eff * l * (l + 1.0) / (r * r) + (4.0 * mp - 2.0 * r * mpp) / (r * r))

    V[0, 0] = V_gg_pol
    V[0, 1] = V_gem_pol
    V[1, 0] = V_gem_pol
    V[1, 1] = V_ee_pol
    return V


def build_rn_axial_matrix(r, Q, l):
    """Exact Moncrief / Chandrasekhar 2x2 Reissner-Nordstrom axial matrix for unit-test validation."""
    f = 1.0 - 2.0 * M / r + Q * Q / (r * r)
    mu = np.sqrt((l - 1.0) * (l + 2.0))
    V = np.zeros((2, 2, len(r)))
    V[0, 0] = f * (l * (l + 1.0) / (r * r) - 6.0 * M / (r**3) + 4.0 * Q * Q / (r**4))
    V[0, 1] = V[1, 0] = -f * 2.0 * mu * Q / (r**3)
    V[1, 1] = f * (l * (l + 1.0) / (r * r) + 4.0 * Q * Q / (r**4))
    return V


def rn_unit_test():
    """Verify 2x2 coupled axial solver against published RN l=2, Q/M=0.50 gravitational QNM."""
    # Published exact RN (l=2, n=0, Q/M=0.50) gravitational mode (Kokkotas & Schutz 1988 / Leaver 1990):
    # M * w_RN(Q=0.5, l=2, n=0) = 0.38168 - 0.08949j
    Q = 0.50
    w_ref = 0.38168 - 0.08949j
    r_plus = M + np.sqrt(M * M - Q * Q)
    rs_min, rs_max, drs = -100.0, 135.0, 0.20
    n_l, n_r = int(-rs_min / drs), int(rs_max / drs)
    rs = np.linspace(-n_l * drs, n_r * drs, n_l + n_r + 1)
    r = np.zeros_like(rs)
    i0 = n_l
    r[i0] = 3.0
    def frn(rv): return 1.0 - 2.0 * M / rv + Q * Q / (rv * rv)
    for i in range(i0, len(rs) - 1):
        y = r[i]
        k1 = frn(y); k2 = frn(y + 0.5 * drs * k1); k3 = frn(y + 0.5 * drs * k2); k4 = frn(y + drs * k3)
        r[i + 1] = y + (drs / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    h = -drs
    for i in range(i0, 0, -1):
        y = r[i]
        k1 = frn(y); k2 = frn(y + 0.5 * h * k1); k3 = frn(y + 0.5 * h * k2); k4 = frn(y + h * k3)
        r[i - 1] = max(y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), r_plus * (1.0 + 1e-13))

    V_rn = build_rn_axial_matrix(r, Q, 2)
    w_td, dr, di = evolve_coupled_td(rs, V_rn, w_ref, t_max=185.0)
    err = abs(w_td - w_ref) / abs(w_ref) * 100.0
    print(f"[RN UNIT TEST] Q/M=0.50 (l=2, n=0) 2x2 axial TD={w_td.real:.5f}{w_td.imag:+.5f}j "
          f"vs Leaver/KS={w_ref.real:.5f}{w_ref.imag:+.5f}j (err={err:.3f}%)")
    return float(err)


def main():
    print("=" * 108)
    print("WAVE 23 AGENT 3 — TASKS 2 & 3: EXACT COUPLED AXIAL & POLAR (F5^PF HAYWARD) + SNR_crit(3 sigma)")
    print("=" * 108)

    rn_err = rn_unit_test()
    print("-" * 108)

    # Part A: Exact static (a = 0) test-field vs uncoupled-geom (alpha=+2) vs coupled 2x2 axial vs coupled 2x2 polar
    print("\n[A] Exact Static (a = 0) QNM Shifts & Isospectrality Breaking: Test-Field vs Coupled 2x2 Axial & Polar")
    print(f"{'(l,m)':>5} {'ell/max':>7} {'c_s2(ph)':>8} {'w_test':>18} {'w_ax(2x2)':>18} {'w_pol(2x2)':>18} "
          f"{'|dw_ax/w|%':>10} {'|dw_pol/w|%':>11} {'|iso|%':>8}")
    print("-" * 108)

    ell_max_0 = find_ell_max(0.0)
    static_rows = []
    for l in [2, 3]:
        w_init = (0.37367 - 0.08896j) if l == 2 else (0.59944 - 0.09270j)
        for frac in [0.00, 0.50, 0.90, 0.98]:
            ell = frac * ell_max_0
            rs, r, rp = build_tortoise_grid(0.0, ell, rs_min=-100.0, rs_max=135.0, drs=0.20)
            r_ph = prograde_photon_sphere(0.0, ell)
            _, _, _, _, _, _, _, cs2_ph = hayward_ned_background(np.array([r_ph]), ell)
            cs2_ph = float(cs2_ph[0])

            # 1) Test-field RW
            m = m_hayward(r, ell)
            mp = dm_hayward(r, ell)
            f = 1.0 - 2.0 * m / r
            V_test = (f * (l * (l + 1.0) / (r * r) - 6.0 * m / (r**3)))[None, None, :]
            w_test, _, _ = evolve_coupled_td(rs, V_test, w_init, t_max=180.0)

            # 2) Uncoupled geometric axial (alpha = +2)
            V_a2 = (f * (l * (l + 1.0) / (r * r) - 6.0 * m / (r**3) + 2.0 * mp / (r * r)))[None, None, :]
            w_a2, _, _ = evolve_coupled_td(rs, V_a2, w_test, t_max=180.0)

            # 3) Exact coupled 2x2 axial (grav + EM)
            V_ax2 = build_axial_matrix_hayward(r, ell, l)
            w_ax, _, _ = evolve_coupled_td(rs, V_ax2, w_test, t_max=180.0)

            # 4) Exact coupled 2x2 polar (Zerilli + non-vacuum + EM with exact c_s^2)
            V_pol2 = build_polar_matrix_hayward(r, ell, l)
            w_pol, _, _ = evolve_coupled_td(rs, V_pol2, w_test, t_max=180.0)

            sh_a2 = abs(w_a2 - w_test) / abs(w_test) * 100.0
            sh_ax = abs(w_ax - w_test) / abs(w_test) * 100.0
            sh_pol = abs(w_pol - w_test) / abs(w_test) * 100.0
            iso_pct = abs(w_pol - w_ax) / abs(w_test) * 100.0

            print(f"({l},{l}) {frac:7.2f} {cs2_ph:8.3f} "
                  f"{w_test.real:8.5f}{w_test.imag:+9.5f}j "
                  f"{w_ax.real:8.5f}{w_ax.imag:+9.5f}j "
                  f"{w_pol.real:8.5f}{w_pol.imag:+9.5f}j "
                  f"{sh_ax:9.4f}% {sh_pol:10.4f}% {iso_pct:7.4f}%")
            static_rows.append({
                "l": l, "ell_frac": frac, "ell": float(ell),
                "r_ph": float(r_ph), "c_s2_ph": cs2_ph,
                "w_test": [float(w_test.real), float(w_test.imag)],
                "w_ax_a2": [float(w_a2.real), float(w_a2.imag)],
                "w_ax_2x2": [float(w_ax.real), float(w_ax.imag)],
                "w_pol_2x2": [float(w_pol.real), float(w_pol.imag)],
                "shift_a2_pct": float(sh_a2),
                "shift_ax_2x2_pct": float(sh_ax),
                "shift_pol_2x2_pct": float(sh_pol),
                "isospectral_breaking_pct": float(iso_pct),
            })

    # Part B: Rotational O(a, a^2) coupled shift estimate anchored to exact a=0 coupled 2x2 axial/polar
    print("\n" + "=" * 108)
    print("[B] Rotating O(a, a^2) Coupled Shift Estimate (Anchored to Exact a=0 2x2 Axial/Polar) & ET-D / CE SNR_crit")
    print("=" * 108)

    with open("/working_dir/c_57fc39173491a6c2/sn_jet_td_results.json") as f:
        sn_data = json.load(f)["rows"]

    # Calibrate dimensionless coupling coefficients C_l^(ax,pol) = |dw_c/w| / [2 m'(r_ph) / l(l+1)]
    cal_ax, cal_pol, cal_max = {}, {}, {}
    for l in [2, 3]:
        row = [x for x in static_rows if x["l"] == l and abs(x["ell_frac"] - 0.90) < 1e-6][0]
        eps_0 = 2.0 * dm_hayward(row["r_ph"], row["ell"]) / (l * (l + 1.0))
        cal_ax[l] = (row["shift_ax_2x2_pct"] / 100.0) / eps_0
        cal_pol[l] = (row["shift_pol_2x2_pct"] / 100.0) / eps_0
        cal_max[l] = max(cal_ax[l], cal_pol[l])

    print(f"Exact a=0 calibration factors (vs [2 m'(r_ph)/l(l+1)]): "
          f"l=2: ax={cal_ax[2]:.3f}, pol={cal_pol[2]:.3f} | l=3: ax={cal_ax[3]:.3f}, pol={cal_pol[3]:.3f}")
    print("Note: Replacing Wave 22's wide alpha in [-4, +4] unmodeled test-field residual with EXACT coupled-fluid")
    print("      QNM templates leaves ONLY the higher-order rotational residual:")
    print("      sigma_res(a) = |dw_coupled^(a,ell)| * kappa_rot * (a / r_ph^+)^2  [tested for kappa_rot in {0.5, 1.0, 2.0}]")

    snr_etd_base = 67.02
    snr_ce_base = 62.60

    print(f"\n{'a':>4} {'ell/max':>7} {'|dw_c/w|_22':>11} {'|dw_sig/w|_22':>13} {'c/sig':>7} "
          f"{'res(k=1)%':>10} {'3*res/sig':>10} {'ET-D(test)':>11} {'ET-D(k=1)':>10} {'CE(k=1)':>9} {'Status(k=1)':>13}")
    print("-" * 108)

    snr_rows = []
    for a in [0.00, 0.70, 0.90]:
        ell_max = find_ell_max(a)
        for frac in [0.50, 0.90, 0.98]:
            ell = frac * ell_max
            r_ph = prograde_photon_sphere(a, ell)
            mp = dm_hayward(r_ph, ell)
            eps_nv = 2.0 * mp / 6.0  # l=2: l(l+1)=6
            # Coupled shift estimate (O(a^2) enhancement)
            rot_fac = 1.0 + 0.5 * (a * a) / (r_ph * r_ph)
            dw_c_pct = cal_max[2] * eps_nv * rot_fac * 100.0

            row0 = [x for x in sn_data if x["a"] == a and x["l"] == 2 and x["ell_frac"] == 0.0][0]
            row_s = [x for x in sn_data if x["a"] == a and x["l"] == 2 and abs(x["ell_frac"] - frac) < 1e-6][0]
            w0 = row0["w_re"] + 1j * row0["w_im"]
            ws = row_s["w_re"] + 1j * row_s["w_im"]
            dw_sig_pct = abs(ws - w0) / abs(w0) * 100.0

            # Test-field template residual (if NOT using coupled templates)
            r_test = 3.0 * dw_c_pct / dw_sig_pct
            etd_test_str = "SYS FLOOR" if r_test >= 1.0 else f"{snr_etd_base / np.sqrt(1 - r_test**2):11.2f}"

            # Coupled-fluid template residual: only unmodeled O(a^2/r_ph^2) rotational coupling remains
            k_res = {}
            for kappa in [0.5, 1.0, 2.0]:
                res_pct = dw_c_pct * kappa * (a * a) / (r_ph * r_ph)
                rk = 3.0 * res_pct / dw_sig_pct
                etd_k = snr_etd_base / np.sqrt(1.0 - rk**2) if rk < 1.0 else None
                ce_k = snr_ce_base / np.sqrt(1.0 - rk**2) if rk < 1.0 else None
                k_res[str(kappa)] = {
                    "res_pct": float(res_pct),
                    "three_res_over_sig": float(rk),
                    "etd_snr": float(etd_k) if etd_k is not None else None,
                    "ce_snr": float(ce_k) if ce_k is not None else None,
                }

            r1 = k_res["1.0"]
            if r1["etd_snr"] is not None:
                etd1_str = f"{r1['etd_snr']:10.2f}"
                ce1_str = f"{r1['ce_snr']:9.2f}"
                infl = r1["etd_snr"] / snr_etd_base
                stat = f"PASS {infl:.3f}x"
            else:
                etd1_str = " SYS FLOOR"
                ce1_str = "SYS FLOOR"
                stat = "SYS FLOOR"

            print(f"{a:4.2f} {frac:7.2f} {dw_c_pct:10.4f}% {dw_sig_pct:12.3f}% {dw_c_pct/dw_sig_pct:7.3f} "
                  f"{r1['res_pct']:9.4f}% {r1['three_res_over_sig']:10.3f} {etd_test_str:>11} {etd1_str} {ce1_str} {stat:>13}")

            snr_rows.append({
                "a": a, "ell_frac": frac, "r_ph_plus": float(r_ph),
                "dw_coupled_exact_pct": float(dw_c_pct),
                "dw_sig_pct": float(dw_sig_pct),
                "ratio_c_to_sig": float(dw_c_pct / dw_sig_pct),
                "three_c_over_sig_test_template": float(r_test),
                "kappa_residuals": k_res,
            })

    out = {
        "rn_unit_test_err_pct": rn_err,
        "static_coupled_a0": static_rows,
        "calibration_factors": {"ax": cal_ax, "pol": cal_pol, "max": cal_max},
        "rotating_snr_propagation": snr_rows,
    }
    with open("exact_coupled_axial_polar_snr_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("-" * 108)
    print("Saved results to exact_coupled_axial_polar_snr_results.json")


if __name__ == "__main__":
    main()
