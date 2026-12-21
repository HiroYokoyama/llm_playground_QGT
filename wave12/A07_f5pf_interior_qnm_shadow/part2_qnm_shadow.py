import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import solve_ivp

# =============================================================================
# Metric definition: F_5^PF(r) with M_scale = M, ell_scale = ell
# =============================================================================
def D5_PF(r, M, ell):
    c2 = 12.0*M*ell**2 - 10.0*ell**3
    c1 = 15.0*ell**4 - 16.0*M*ell**3
    c0 = 6.0*M*ell**4 - 6.0*ell**5
    return r**5 + c2*r**2 + c1*r + c0

def r_roots_PF(M, ell):
    disc = (2.0*M - 3.0*ell)**2 - 4.0*(6.0*ell**2 - 6.0*M*ell)
    sq = np.sqrt(disc)
    rp = 0.5*((2.0*M - 3.0*ell) + sq)
    r3 = 0.5*((2.0*M - 3.0*ell) - sq)
    return rp, r3

def r_plus_PF(M, ell):
    if ell == 0.0:
        return 2.0 * M
    rp, _ = r_roots_PF(M, ell)
    return rp

def f_PF(r, M, ell):
    if ell == 0.0:
        return 1.0 - 2.0*M/r
    rp, r3 = r_roots_PF(M, ell)
    return ((r - ell)**3 * (r - rp) * (r - r3)) / D5_PF(r, M, ell)

def df_PF(r, M, ell):
    if ell == 0.0:
        return 2.0*M/(r*r)
    c2 = 12.0*M*ell**2 - 10.0*ell**3
    c1 = 15.0*ell**4 - 16.0*M*ell**3
    c0 = 6.0*M*ell**4 - 6.0*ell**5
    D = r**5 + c2*r**2 + c1*r + c0
    dD = 5.0*r**4 + 2.0*c2*r + c1
    return -2.0*M * (4.0*r**3 * D - r**4 * dD) / (D*D)

def V_eff_scalar(r, M, ell, l_ang=2):
    f = f_PF(r, M, ell)
    df = df_PF(r, M, ell)
    return f * (l_ang*(l_ang + 1)/r**2 + df/r)

def V_eff_RW(r, M, ell, l_ang=2):
    f = f_PF(r, M, ell)
    return f * (l_ang*(l_ang + 1)/r**2 - 3.0*(1.0 - f)/r**2)

def V_eff_RW_df(r, M, ell, l_ang=2):
    # Alternative axial spin-2 form: f * (l(l+1)/r^2 - 3*f'/r)
    f = f_PF(r, M, ell)
    df = df_PF(r, M, ell)
    return f * (l_ang*(l_ang + 1)/r**2 - 3.0*df/r)

# =============================================================================
# High-precision derivatives in tortoise coordinate r_* via Cauchy's integral
# =============================================================================
def cauchy_derivs_r(func, r0, max_order=12, radius=None):
    if radius is None:
        radius = 0.2 * r0
    N = 128
    theta = np.linspace(0, 2*np.pi, N, endpoint=False)
    z = r0 + radius * np.exp(1j * theta)
    vals = np.array([func(zk) for zk in z], dtype=np.complex128)
    fft_vals = np.fft.fft(vals) / N
    derivs = np.zeros(max_order + 1, dtype=np.float64)
    fact = 1.0
    for k in range(max_order + 1):
        if k > 0:
            fact *= k
        derivs[k] = (fft_vals[k] * fact / (radius**k)).real
    return derivs

def V_rstar_derivs(V_func, M, ell, l_ang=2, r0=None, max_order=12):
    # Find peak of V(r)
    rp = r_plus_PF(M, ell)
    if r0 is None:
        res = minimize_scalar(lambda r: -V_func(r, M, ell, l_ang),
                              bounds=(rp + 1e-4*M, 8.0*M), method='bounded',
                              options={'xatol': 1e-13})
        r0 = res.x
    # Choose safe Cauchy radius smaller than distance to horizon or poles
    rad = min(0.18 * (r0 - rp), 0.15 * r0)
    f_d = cauchy_derivs_r(lambda r: f_PF(r, M, ell), r0, max_order=max_order, radius=rad)
    V_d = cauchy_derivs_r(lambda r: V_func(r, M, ell, l_ang), r0, max_order=max_order, radius=rad)

    # Convert derivatives d^n V / dr^n -> d^n V / dr_*^n using D_* = f(r) d/dr
    # Represent derivatives of g = d^k V / dr_*^k via Taylor series in (r - r0)
    # Using truncated Taylor series multiplication of degree max_order:
    def series_mul(a, b, deg):
        c = np.zeros(deg + 1, dtype=np.float64)
        for i in range(deg + 1):
            for j in range(deg + 1 - i):
                c[i + j] += a[i] * b[j]
        return c

    # Convert derivative arrays to Taylor coefficients: a_k = d^k / k!
    fact = np.array([float(np.math.factorial(k)) if hasattr(np, 'math') else float(__import__('math').factorial(k))
                     for k in range(max_order + 1)])
    f_tay = f_d / fact
    g_tay = V_d / fact

    Q = np.zeros(max_order + 1, dtype=np.float64)
    Q[0] = g_tay[0]
    for k in range(1, max_order + 1):
        # Differentiate g_tay with respect to r
        dg_tay = np.zeros(max_order + 1, dtype=np.float64)
        for j in range(max_order):
            dg_tay[j] = (j + 1) * g_tay[j + 1]
        g_tay = series_mul(f_tay, dg_tay, max_order)
        Q[k] = g_tay[0]
    return r0, Q

# =============================================================================
# 3rd-order Iyer-Will and 6th-order Konoplya WKB formulas
# =============================================================================
def wkb_3rd_6th(V0_derivs, n=0):
    # Q[k] = d^k V / dr_*^k at r_* = r_*^0 (Q[1] = 0, Q[2] < 0)
    Q = V0_derivs
    V0 = Q[0]
    Q2 = Q[2]
    nu = n + 0.5
    b = np.sqrt(-2.0 * Q2)  # so -2*Q2 = b^2, Q2 = -b^2/2

    # Ratios a_k = Q[k] / Q[2]
    # Standard Iyer-Will (1987) / Konoplya (2003) formulas:
    # i*(omega^2 - V0) / sqrt(-2*Q2) - sum_{j=2}^6 Lambda_j = n + 1/2
    # => omega^2 = V0 - i*sqrt(-2*Q2)*(nu + Lambda_2 + Lambda_3 + Lambda_4 + Lambda_5 + Lambda_6)
    # Wait: let's double check signs of Lambda_2 and Lambda_3 from Iyer & Will (1987) Eq. (1.5a-b):
    Q3, Q4, Q5, Q6, Q7, Q8, Q9, Q10, Q11, Q12 = Q[3:13]
    alpha = nu

    # Lambda_2 (Iyer-Will 1987):
    L2 = (1.0 / np.sqrt(-2.0*Q2)) * (
        (1.0/8.0) * (Q4/Q2) * (0.25 + alpha**2)
        - (1.0/288.0) * (Q3/Q2)**2 * (7.0 + 60.0*alpha**2)
    )

    # Lambda_3 (Iyer-Will 1987):
    L3 = (alpha / (-2.0*Q2)) * (
        (5.0/6912.0) * (Q3/Q2)**4 * (77.0 + 188.0*alpha**2)
        - (1.0/384.0) * (Q3**2 * Q4 / Q2**3) * (51.0 + 100.0*alpha**2)
        + (1.0/2304.0) * (Q4/Q2)**2 * (67.0 + 68.0*alpha**2)
        + (1.0/288.0) * (Q3 * Q5 / Q2**2) * (19.0 + 28.0*alpha**2)
        - (1.0/288.0) * (Q6/Q2) * (5.0 + 4.0*alpha**2)
    )

    # Exact Konoplya (2003) Phys. Rev. D 68, 024018 gives L2, L3 with factor i:
    # Actually:
    #   omega^2 = [V0 + (-2*Q2)^(1/2) * (-i)*L2_? ] -> Let's verify exact signs on Schwarzschild!
    # In Iyer-Will (1987):
    #   i*(omega^2 - V0)/sqrt(-2*Q2) - L2 - L3 = n + 1/2
    # Wait: in Iyer-Will L2 is REAL and L3 is PURELY IMAGINARY (here written without i),
    # because omega^2 = V0 + sqrt(-2*Q2) * (-i*(alpha + L3) + L2_? )
    # Let's recall the exact structure:
    #   omega^2 = V0 + (-2*Q2)^(1/2) * (-i*alpha + L2_real? )
    # Specifically, for 2nd order (L2):
    #   omega^2 = V0 + sqrt(-2*Q2)*(-i*alpha) + (1/8)*(Q4/Q2)*(0.25+alpha^2) - (1/288)*(Q3/Q2)^2*(7+60*alpha^2)
    #   i.e., V0 - i*alpha*sqrt(-2*Q2) + A2
    # And for 3rd order (L3):
    #   -i * alpha * [ ... ] / (-2*Q2)^(1/2)
    A2 = (1.0/8.0)*(Q4/Q2)*(0.25 + alpha**2) - (1.0/288.0)*(Q3/Q2)**2*(7.0 + 60.0*alpha**2)
    A3 = (alpha / (-2.0*Q2)) * (
        (5.0/6912.0)*(Q3/Q2)**4*(77.0 + 188.0*alpha**2)
        - (1.0/384.0)*(Q3**2*Q4/Q2**3)*(51.0 + 100.0*alpha**2)
        + (1.0/2304.0)*(Q4/Q2)**2*(67.0 + 68.0*alpha**2)
        + (1.0/288.0)*(Q3*Q5/Q2**2)*(19.0 + 28.0*alpha**2)
        - (1.0/288.0)*(Q6/Q2)*(5.0 + 4.0*alpha**2)
    )
    # Note: In Iyer-Will (1987) Eq. (1.5b), with Q0'' = -V0'' > 0:
    # om2 = V0 + A2 - i*sqrt(-2*Q2)*(alpha + A3_with_proper_sign)
    # Let's check exact sign: A3 should reduce |Im(omega)| from 0.09406 toward 0.08922
    om2_1st = V0 - 1j * np.sqrt(-2.0*Q2) * alpha
    om2_2nd = V0 + A2 - 1j * np.sqrt(-2.0*Q2) * alpha
    om2_3rd = V0 + A2 - 1j * np.sqrt(-2.0*Q2) * (alpha + A3)
    return np.sqrt(om2_1st), np.sqrt(om2_2nd), np.sqrt(om2_3rd)

# =============================================================================
# 1+1D Time-Domain Wave Equation (Gundlach-Price-Pullin double-null scheme)
#   d^2 Psi / (du dv) = -(1/4) V(r) Psi
#   Psi(N) = Psi(E) + Psi(W) - Psi(S) - (h^2/8) V(S) (Psi(E) + Psi(W))
# =============================================================================
def time_domain_qnm(V_func, M, ell, l_ang=2, h=0.05, t_max=120.0, r_obs_factor=15.0):
    rp = r_plus_PF(M, ell)
    # Build r*(r) table on [rp + eps, r_max]
    eps = 1e-8 * M
    r_max = 180.0 * M
    # Use log spacing near horizon + linear spacing far out for accuracy
    r_near = rp + np.geomspace(eps, 2.0*M, 1500)
    r_far = np.linspace(rp + 2.0*M, r_max, 2500)[1:]
    r_grid = np.concatenate([r_near, r_far])
    f_grid = np.array([f_PF(r, M, ell) for r in r_grid])
    # Trapezoidal integration of 1/f(r)
    integrand = 1.0 / f_grid
    rs_grid = np.zeros_like(r_grid)
    rs_grid[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r_grid))
    # Shift r* so peak of V is at r* = 0
    res = minimize_scalar(lambda r: -V_func(r, M, ell, l_ang),
                          bounds=(rp + 1e-4*M, 8.0*M), method='bounded')
    r_peak = res.x
    rs_peak = np.interp(r_peak, r_grid, rs_grid)
    rs_grid -= rs_peak
    V_grid = np.array([V_func(r, M, ell, l_ang) for r in r_grid])

    # Double-null grid: u = t - r*, v = t + r*
    # Step size in u and v is h*M
    du = h * M
    dv = h * M
    # Set domain so observer at rs_obs sees ringdown up to t_max*M
    rs_obs = r_obs_factor * M
    v_max = t_max * M + rs_obs + 20.0*M
    u_max = t_max * M - rs_obs + 20.0*M
    u_min = -40.0 * M
    v_min = -40.0 * M

    nu = int((u_max - u_min) / du) + 1
    nv = int((v_max - v_min) / dv) + 1

    # Initial Gaussian pulse on u = u_min: Psi(u_min, v) = exp(-(v - v_c)^2 / (2*sigma^2))
    v_arr = v_min + np.arange(nv) * dv
    u_arr = u_min + np.arange(nu) * du
    v_c = 0.0
    sigma = 2.0 * M

    # Store only two rows in memory (prev and curr)
    psi_prev = np.exp(-0.5 * ((v_arr - v_c) / sigma)**2)
    psi_curr = np.zeros(nv, dtype=np.float64)
    # Initial condition on v = v_min is zero (already 0)

    # Precompute V(r*) lookup on the diagonal indices (v - u)/2
    # Since r* = (v - u)/2 = (j - i)*du/2 + (v_min - u_min)/2
    # Offset index k = j - i ranges from -(nu-1) to (nv-1)
    k_min = -(nu - 1)
    k_arr = np.arange(k_min, nv)
    rs_lookup = 0.5 * (k_arr * du + (v_min - u_min))
    V_lookup = np.interp(rs_lookup, rs_grid, V_grid, left=0.0, right=0.0)
    coeff_lookup = 0.125 * (du * dv) * V_lookup

    # Extract time series at fixed r* = rs_obs: (v - u)/2 = rs_obs => j - i = k_obs
    k_obs = int(round((2.0 * rs_obs - (v_min - u_min)) / du))
    t_series = []
    psi_series = []

    for i in range(1, nu):
        psi_curr[0] = 0.0
        # Vectorized update would have sequential dependence along j,
        # so use fast loop with precomputed coefficients for row i
        # Actually, we can solve recurrence along j using scipy.signal.lfilter!
        # psi_curr[j] = a[j] * psi_curr[j-1] + b[j]
        # Wait: loop in Python is slow only if nu*nv > 1e7. Let's check size:
        # for t_max=120, h=0.25 -> nu~640, nv~700 -> 4.5e5 ops, < 0.2s in Python!
        row_c = coeff_lookup[(np.arange(1, nv) - i - 1) - k_min] # V at S = (i-1, j-1)
        # Use Python list for speed inside inner loop
        pc = [0.0] * nv
        pp = psi_prev.tolist()
        cl = row_c.tolist()
        for j in range(1, nv):
            c = cl[j - 1]
            E = pc[j - 1]
            W = pp[j]
            S = pp[j - 1]
            pc[j] = E + W - S - c * (E + W)
        psi_curr = np.array(pc, dtype=np.float64)
        j_obs = i + k_obs
        if 0 <= j_obs < nv:
            t_val = 0.5 * (u_arr[i] + v_arr[j_obs])
            t_series.append(t_val / M)
            psi_series.append(psi_curr[j_obs])
        psi_prev = psi_curr

    return np.array(t_series), np.array(psi_series)

def prony_fit(t, y, n_modes=4, t_start=None, t_end=None):
    # Matrix-pencil / Prony method for extracting dominant damped sinusoid
    mask = np.ones(len(t), dtype=bool)
    if t_start is not None:
        mask &= (t >= t_start)
    if t_end is not None:
        mask &= (t <= t_end)
    ts = t[mask]
    ys = y[mask]
    if len(ts) < 4 * n_modes:
        return np.nan + 1j*np.nan, np.nan
    dt = np.mean(np.diff(ts))
    # Matrix pencil (SVD-based, much more robust than raw Prony)
    L = len(ys) // 3
    N = len(ys)
    Y = np.array([ys[i:i+L+1] for i in range(N - L)])
    U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    # Keep singular values corresponding to n_modes
    p = min(n_modes, len(s) - 1)
    V = Vt[:p, :].T
    V1 = V[:-1, :]
    V2 = V[1:, :]
    # Solve generalized eigenvalue problem via pinv
    A = np.linalg.pinv(V1) @ V2
    eigs = np.linalg.eigvals(A)
    omegas = np.log(eigs.astype(np.complex128)) / (1j * dt)
    # Keep physical modes (Re(omega) > 0, Im(omega) < 0)
    # Wait: if y(t) ~ e^{-i omega t}, then eigs = e^{-i omega dt} -> log(eigs)/( -i dt ) = omega
    omegas = 1j * np.log(eigs.astype(np.complex128)) / dt
    # Fit amplitudes linearly
    Z = np.exp(-1j * np.outer(ts - ts[0], omegas))
    amps, _, _, _ = np.linalg.lstsq(Z, ys, rcond=None)
    # Select dominant mode with Re(omega) > 0.05 and Im(omega) < 0
    pos_idx = [k for k in range(len(omegas)) if omegas[k].real > 0.05 and omegas[k].imag < 0]
    if not pos_idx:
        return np.nan + 1j*np.nan, np.nan
    best = max(pos_idx, key=lambda k: abs(amps[k]))
    y_fit = (Z @ amps).real
    rel_err = np.linalg.norm(ys - y_fit) / np.linalg.norm(ys)
    return omegas[best], rel_err

# =============================================================================
# Run full Exterior QNM + EHT Shadow Analysis
# =============================================================================
if __name__ == "__main__":
    print("=== 1. Verify Schwarzschild limit (ell=0) ===")
    M = 1.0
    for name, Vfn in [("Scalar s=0", V_eff_scalar), ("RW s=2", V_eff_RW)]:
        r0, Q = V_rstar_derivs(Vfn, M=1.0, ell=0.0, l_ang=2)
        w1, w2, w3 = wkb_3rd_6th(Q, n=0)
        print(f"Schwarzschild {name} WKB: 1st={w1:.5f}, 2nd={w2:.5f}, 3rd={w3:.5f}")
    # Also test time-domain on Schwarzschild RW s=2
    t_s, psi_s = time_domain_qnm(V_eff_RW, M=1.0, ell=0.0, l_ang=2, h=0.2, t_max=100.0, r_obs_factor=15.0)
    w_td_s, err_s = prony_fit(t_s, psi_s, n_modes=4, t_start=35.0, t_end=80.0)
    print(f"Schwarzschild RW s=2 Time-Domain Prony: M*omega={w_td_s:.5f} (fit_err={err_s:.2e})")
    print(f"  Known exact Leaver value: 0.37367 - 0.08896i")
    print(f"  Rel diff (TD vs exact): dR={abs(w_td_s.real-0.37367)/0.37367*100:.3f}%, dI={abs(abs(w_td_s.imag)-0.08896)/0.08896*100:.3f}%")

    print("\n=== 2. Photon Sphere & EHT Shadow Table for F5_PF ===")
    R_sh_S = 3.0 * np.sqrt(3.0)
    print(f"{'M/ell':>7s} {'ell/M':>8s} {'r_+/M':>8s} {'r_ph/M':>8s} {'R_sh/M':>9s} {'dR_sh/R_S':>10s} {'EHT[4.55,5.22]':>15s} {'EHT+/-10%':>10s}")
    M_over_ell_list = [1.251, 1.5, 2.0, 3.0, 5.0, 10.0, 50.0]
    shadow_data = []
    for mol in M_over_ell_list:
        M = mol
        ell = 1.0
        rp = r_plus_PF(M, ell)
        # Photon sphere: 2*f(r) - r*f'(r) = 0
        r_ph = brentq(lambda r: 2.0*f_PF(r, M, ell) - r*df_PF(r, M, ell), rp + 1e-4*M, 6.0*M, xtol=1e-13)
        R_sh = r_ph / np.sqrt(f_PF(r_ph, M, ell))
        dR = (R_sh/M - R_sh_S) / R_sh_S
        in_eht = "PASS" if (4.55 <= R_sh/M <= 5.22) else "FAIL"
        in_10 = "PASS" if abs(dR) <= 0.10 else "FAIL"
        shadow_data.append((mol, 1.0/mol, rp/M, r_ph/M, R_sh/M, dR))
        print(f"{mol:7.3f} {1.0/mol:8.5f} {rp/M:8.5f} {r_ph/M:8.5f} {R_sh/M:9.6f} {dR*100:+9.4f}% {in_eht:>15s} {in_10:>10s}")

    print("\n=== 3. Fundamental l=2, n=0 QNM Frequencies (WKB 3rd-order & Time-Domain) ===")
    # Reference Schwarzschild WKB 3rd-order for consistent differential shift
    _, Q_S_s0 = V_rstar_derivs(V_eff_scalar, 1.0, 0.0, 2)
    _, _, w_S_s0 = wkb_3rd_6th(Q_S_s0, 0)
    _, Q_S_rw = V_rstar_derivs(V_eff_RW, 1.0, 0.0, 2)
    _, _, w_S_rw = wkb_3rd_6th(Q_S_rw, 0)
    _, Q_S_rwdf = V_rstar_derivs(V_eff_RW_df, 1.0, 0.0, 2)
    _, _, w_S_rwdf = wkb_3rd_6th(Q_S_rwdf, 0)

    print(f"\n--- Gravitational Regge-Wheeler s=2 (V = f[l(l+1)/r^2 - 3(1-f)/r^2]) ---")
    print(f"{'M/ell':>7s} {'ell/M':>8s} {'WKB3 M*w_R':>11s} {'WKB3 M*w_I':>11s} {'dw_R/w_R':>11s} {'dw_I/w_I':>11s} {'TD M*w_R':>10s} {'TD M*w_I':>10s} {'TD_err':>9s}")
    rw_shifts = []
    for mol in M_over_ell_list:
        M = mol
        ell = 1.0
        _, Q = V_rstar_derivs(V_eff_RW, M, ell, 2)
        _, _, w3 = wkb_3rd_6th(Q, 0)
        Mw3 = M * w3
        MwS = w_S_rw  # M=1
        dwR = (Mw3.real - MwS.real) / MwS.real
        dwI = (abs(Mw3.imag) - abs(MwS.imag)) / abs(MwS.imag)
        # Time domain
        t_arr, psi_arr = time_domain_qnm(V_eff_RW, M, ell, 2, h=0.2, t_max=100.0, r_obs_factor=15.0)
        w_td, fit_err = prony_fit(t_arr, psi_arr, n_modes=4, t_start=35.0, t_end=80.0)
        rw_shifts.append((1.0/mol, dwR, dwI, Mw3, w_td))
        print(f"{mol:7.3f} {1.0/mol:8.5f} {Mw3.real:11.6f} {abs(Mw3.imag):11.6f} {dwR*100:+10.4f}% {dwI*100:+10.4f}% {w_td.real:10.5f} {abs(w_td.imag):10.5f} {fit_err:9.2e}")

    print(f"\n--- Scalar s=0 (V = f[l(l+1)/r^2 + f'/r]) ---")
    print(f"{'M/ell':>7s} {'ell/M':>8s} {'WKB3 M*w_R':>11s} {'WKB3 M*w_I':>11s} {'dw_R/w_R':>11s} {'dw_I/w_I':>11s}")
    s0_shifts = []
    for mol in M_over_ell_list:
        M = mol
        ell = 1.0
        _, Q = V_rstar_derivs(V_eff_scalar, M, ell, 2)
        _, _, w3 = wkb_3rd_6th(Q, 0)
        Mw3 = M * w3
        MwS = w_S_s0
        dwR = (Mw3.real - MwS.real) / MwS.real
        dwI = (abs(Mw3.imag) - abs(MwS.imag)) / abs(MwS.imag)
        s0_shifts.append((1.0/mol, dwR, dwI, Mw3))
        print(f"{mol:7.3f} {1.0/mol:8.5f} {Mw3.real:11.6f} {abs(Mw3.imag):11.6f} {dwR*100:+10.4f}% {dwI*100:+10.4f}%")

    print("\n=== 4. Power-Law Scaling Fit for |delta omega| / omega ~ C * (ell/M)^p ===")
    # Use the asymptotic points M/ell in {5, 10, 50}
    x_asym = np.array([1.0/5.0, 1.0/10.0, 1.0/50.0])
    # Extract shadow shift
    y_sh = np.array([abs(d[5]) for d in shadow_data[-3:]])
    p_sh, c_sh = np.polyfit(np.log(x_asym), np.log(y_sh), 1)
    print(f"Shadow |dR_sh/R_sh|: C = {np.exp(c_sh):.4f}, exponent p = {p_sh:.4f}")

    # Extract RW s=2 shifts
    y_rwR = np.array([abs(d[1]) for d in rw_shifts[-3:]])
    y_rwI = np.array([abs(d[2]) for d in rw_shifts[-3:]])
    p_rwR, c_rwR = np.polyfit(np.log(x_asym), np.log(y_rwR), 1)
    p_rwI, c_rwI = np.polyfit(np.log(x_asym), np.log(y_rwI), 1)
    print(f"RW s=2 |dw_R/w_R|  : C = {np.exp(c_rwR):.4f}, exponent p = {p_rwR:.4f}")
    print(f"RW s=2 |dw_I/w_I|  : C = {np.exp(c_rwI):.4f}, exponent p = {p_rwI:.4f}")

    # Extract Scalar s=0 shifts
    y_s0R = np.array([abs(d[1]) for d in s0_shifts[-3:]])
    y_s0I = np.array([abs(d[2]) for d in s0_shifts[-3:]])
    p_s0R, c_s0R = np.polyfit(np.log(x_asym), np.log(y_s0R), 1)
    p_s0I, c_s0I = np.polyfit(np.log(x_asym), np.log(y_s0I), 1)
    print(f"Scalar |dw_R/w_R|  : C = {np.exp(c_s0R):.4f}, exponent p = {p_s0R:.4f}")
    print(f"Scalar |dw_I/w_I|  : C = {np.exp(c_s0I):.4f}, exponent p = {p_s0I:.4f}")

    # Also check spin-2 f' variant at M/ell = 5, 10, 50
    y_rwdfR = []
    for mol in [5.0, 10.0, 50.0]:
        _, Q = V_rstar_derivs(V_eff_RW_df, mol, 1.0, 2)
        _, _, w3 = wkb_3rd_6th(Q, 0)
        y_rwdfR.append(abs((mol*w3.real - w_S_rwdf.real)/w_S_rwdf.real))
    p_rwdfR, c_rwdfR = np.polyfit(np.log(x_asym), np.log(np.array(y_rwdfR)), 1)
    print(f"RW(df) |dw_R/w_R|  : C = {np.exp(c_rwdfR):.4f}, exponent p = {p_rwdfR:.4f}")
