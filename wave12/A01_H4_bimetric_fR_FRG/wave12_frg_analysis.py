"""
Wave 12 Agent 1: Fluctuation-Field / Bi-Metric f(R) FRG & H^4 Hyperbolic Background Analysis
Tests:
  1. Baseline S^4 OPV(2015) eq. (5) verification (Type-I & Type-II, N=8 and N=10)
  2. H^4 negative-curvature continuation r in [-20, 0] (with & without S^4 discrete-mode subtractions)
     via shooting + Chebyshev collocation + singularity/asymptotic analysis
  3. Bi-metric / fluctuation-field anomalous dimension eta_h(r) = eta_0 / (1 + c_eta * r^2)
     and split-symmetry denominator shifts across eta_0 in [-1.5, +0.5]
"""

import numpy as np
import scipy.optimize as opt
from scipy.integrate import solve_ivp
from fractions import Fraction
import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Exact OPV(2015) eq. (5) coefficients with optional H^4 & eta_h(r)
# ==============================================================================

def opv_poly_coeffs(alpha, beta, gamma, subtract_s4=True):
    """Return polynomial coefficients [c0, c1, c2, c3] in ascending powers of r
    for c1, c2, c3, c4, c5 of OPV(2015) eq. (5)."""
    c1 = np.array([
        5.0,
        5.0 * (3.0*alpha - 0.5),
        15.0*alpha**2 - 5.0*alpha - 1.0/72.0,
        5.0*alpha**3 - 2.5*alpha**2 - alpha/72.0 + 311.0/9072.0
    ])
    c2 = np.array([
        40.0,
        15.0 * (6.0*alpha - 1.0),
        60.0*alpha**2 - 20.0*alpha - 1.0/18.0,
        10.0*alpha**3 - 5.0*alpha**2 - alpha/36.0 + 311.0/4536.0
    ])
    c3 = 0.5 * np.array([
        1.0,
        3.0*beta + 0.5,
        3.0*beta**2 + beta - 511.0/360.0,
        beta**3 + 0.5*beta**2 - (511.0/360.0)*beta + 3817.0/9072.0
    ])
    c4 = np.array([
        3.0,
        6.0*beta + 1.0,
        3.0*beta**2 + beta - 511.0/360.0,
        0.0
    ])
    c5 = np.array([
        12.0,
        2.0*(12.0*gamma + 1.0),
        12.0*gamma**2 + 2.0*gamma - 607.0/180.0,
        0.0
    ])
    if not subtract_s4:
        # Remove S^4 discrete-mode subtractions (continuous spectrum H^4):
        # Spin-0: restore n=0 (D=1, lam=-beta*r) and n=1 (D=5, lam=(1/3-beta)*r)
        # Verified: -511/360 + 3/2 = +29/360 = 6 * b4_scalar(S^4) EXACT
        c4[2] += 1.5
        c3[2] += 0.5 * 1.5
        c3[3] += 0.5 * (1.5*beta - 5.0/12.0)
        # Spin-1 ghost: restore 10 Killing vectors (n=1, D=10)
        # Verified: -607/180 + 10/3 = -7/180 = 8 * b4_T EXACT
        c5[2] += 10.0/3.0
    return c1, c2, c3, c4, c5

def poly_eval(c, r):
    return c[0] + c[1]*r + c[2]*r**2 + c[3]*r**3

def eta_h_func(r, eta0, c_eta):
    return eta0 / (1.0 + c_eta * r**2)

def eta_h_weighted_poly(c_base, r, eta0, c_eta, weights=(1/6, 1/4, 1/2, 1/2)):
    """Apply Litim threshold anomalous-dimension factors (1 - eta_h(r) * w_m) to each
    heat-kernel order m = 0, 1, 2, 3 (in d=4: w_0=1/6, w_1=1/4, w_2=1/2, w_3=1/2)."""
    if eta0 == 0.0:
        return poly_eval(c_base, r)
    eh = eta_h_func(r, eta0, c_eta)
    return (c_base[0]*(1.0 - eh*weights[0])
            + c_base[1]*(1.0 - eh*weights[1])*r
            + c_base[2]*(1.0 - eh*weights[2])*r**2
            + c_base[3]*(1.0 - eh*weights[3])*r**3)

def opv_fpe_rhs(r, phi, dphi, d2phi, d3phi, alpha, beta, gamma,
                subtract_s4=True, eta0=0.0, c_eta=0.0, mu_h=0.0, mu_s=0.0, delta_split=0.0):
    """Evaluate the fixed-point equation residual (beta_phi = 0) at r."""
    c1, c2, c3, c4, c5 = opv_poly_coeffs(alpha, beta, gamma, subtract_s4=subtract_s4)
    c1v = poly_eval(c1, r)
    c2v = eta_h_weighted_poly(c2, r, eta0, c_eta)
    c3v = poly_eval(c3, r)
    c4v = eta_h_weighted_poly(c4, r, eta0, c_eta)
    c5v = poly_eval(c5, r)

    # Denominators with optional bi-metric mass shifts (mu_h, mu_s) and split-symmetry shift
    den2 = dphi * (6.0*(1.0 + mu_h) + (6.0*alpha + 1.0)*(1.0 + delta_split)*r)
    den0 = d2phi * (3.0*(1.0 + mu_s) + (3.0*beta - 1.0)*(1.0 + delta_split)*r) + dphi
    den1 = 4.0 + (4.0*gamma - 1.0)*(1.0 + delta_split)*r

    num2 = -2.0*r*c1v*d2phi + c2v*dphi
    num0 = -2.0*r*c3v*d3phi + c4v*d2phi

    qterm = (1.0/(32.0*np.pi**2)) * (num2/den2 + num0/den0 - c5v/den1)
    return -4.0*phi + 2.0*r*dphi + qterm

def opv_d3phi(r, phi, dphi, d2phi, alpha, beta, gamma,
              subtract_s4=True, eta0=0.0, c_eta=0.0, mu_h=0.0, mu_s=0.0, delta_split=0.0):
    """Solve beta_phi = 0 explicitly for phi'''(r) (normal form of the 3rd-order ODE)."""
    c1, c2, c3, c4, c5 = opv_poly_coeffs(alpha, beta, gamma, subtract_s4=subtract_s4)
    c1v = poly_eval(c1, r)
    c2v = eta_h_weighted_poly(c2, r, eta0, c_eta)
    c3v = poly_eval(c3, r)
    c4v = eta_h_weighted_poly(c4, r, eta0, c_eta)
    c5v = poly_eval(c5, r)

    den2 = dphi * (6.0*(1.0 + mu_h) + (6.0*alpha + 1.0)*(1.0 + delta_split)*r)
    den0 = d2phi * (3.0*(1.0 + mu_s) + (3.0*beta - 1.0)*(1.0 + delta_split)*r) + dphi
    den1 = 4.0 + (4.0*gamma - 1.0)*(1.0 + delta_split)*r

    if abs(r) < 1e-14 or abs(c3v) < 1e-14:
        return np.nan
    num2 = -2.0*r*c1v*d2phi + c2v*dphi
    rhs = 32.0*np.pi**2 * (4.0*phi - 2.0*r*dphi) - num2/den2 + c5v/den1
    # (-2*r*c3v*d3phi + c4v*d2phi) / den0 = rhs
    return (c4v*d2phi - rhs*den0) / (2.0*r*c3v)

# ==============================================================================
# 2. High-accuracy Taylor expansion solver (exact truncated series arithmetic)
# ==============================================================================

def series_mul(a, b, N):
    res = np.zeros(N+1)
    for i in range(N+1):
        if a[i] == 0.0:
            continue
        for j in range(N+1-i):
            res[i+j] += a[i]*b[j]
    return res

def series_inv(a, N):
    """Inverse of power series a[0] + a[1]*r + ... up to order N."""
    b = np.zeros(N+1)
    b[0] = 1.0 / a[0]
    for k in range(1, N+1):
        s = 0.0
        for j in range(1, k+1):
            s += a[j]*b[k-j]
        b[k] = -s / a[0]
    return b

def series_div(a, b, N):
    return series_mul(a, series_inv(b, N), N)

def taylor_beta_vector(g, alpha, beta, gamma, N, subtract_s4=True,
                       eta0=0.0, c_eta=0.0, mu_h=0.0, mu_s=0.0, delta_split=0.0,
                       gd=None):
    """Compute exact Taylor coefficients [beta_0, ..., beta_N] of dot{phi}(r)
    for phi(r) = sum_{n=0}^N g_n r^n, dot{phi}(r) = sum_{n=0}^N gd_n r^n.
    If gd is None, sets gd = 0 (fixed-point equation).
    """
    if gd is None:
        gd = np.zeros(N+1)
    c1, c2, c3, c4, c5 = opv_poly_coeffs(alpha, beta, gamma, subtract_s4=subtract_s4)

    def pad(c):
        p = np.zeros(N+1)
        m = min(len(c), N+1)
        p[:m] = c[:m]
        return p

    c1s, c2s, c3s, c4s, c5s = pad(c1), pad(c2), pad(c3), pad(c4), pad(c5)

    # Apply eta_h(r) = eta0 / (1 + c_eta * r^2) series to c2 and c4
    if eta0 != 0.0:
        den_eta = np.zeros(N+1)
        den_eta[0] = 1.0
        if N >= 2:
            den_eta[2] = c_eta
        eh_s = series_inv(den_eta, N) * eta0
        one = np.zeros(N+1); one[0] = 1.0
        w = (1.0/6.0, 1.0/4.0, 1.0/2.0, 1.0/2.0)
        c2_new = np.zeros(N+1)
        c4_new = np.zeros(N+1)
        for m in range(min(4, N+1)):
            fac = one - w[m]*eh_s
            term2 = np.zeros(N+1); term2[m] = c2s[m]
            term4 = np.zeros(N+1); term4[m] = c4s[m]
            c2_new += series_mul(term2, fac, N)
            c4_new += series_mul(term4, fac, N)
        c2s, c4s = c2_new, c4_new

    # Derivatives of phi and dot{phi}
    def deriv(a):
        d = np.zeros(N+1)
        for k in range(1, N+1):
            d[k-1] = k * a[k]
        return d

    dphi = deriv(g)
    d2phi = deriv(dphi)
    d3phi = deriv(d2phi)
    dgd = deriv(gd)
    d2gd = deriv(dgd)

    def r_times(a):
        out = np.zeros(N+1)
        out[1:] = a[:-1]
        return out

    # Spin-2 trace
    l2 = np.zeros(N+1)
    l2[0] = 6.0*(1.0 + mu_h)
    if N >= 1:
        l2[1] = (6.0*alpha + 1.0)*(1.0 + delta_split)
    num2 = series_mul(c1s, dgd - 2.0*r_times(d2phi), N) + series_mul(c2s, dphi, N)
    den2 = series_mul(dphi, l2, N)
    t2 = series_div(num2, den2, N)

    # Spin-0 trace
    l0 = np.zeros(N+1)
    l0[0] = 3.0*(1.0 + mu_s)
    if N >= 1:
        l0[1] = (3.0*beta - 1.0)*(1.0 + delta_split)
    num0 = series_mul(c3s, d2gd - 2.0*r_times(d3phi), N) + series_mul(c4s, d2phi, N)
    den0 = series_mul(d2phi, l0, N) + dphi
    t0 = series_div(num0, den0, N)

    # Spin-1 ghost trace
    l1 = np.zeros(N+1)
    l1[0] = 4.0
    if N >= 1:
        l1[1] = (4.0*gamma - 1.0)*(1.0 + delta_split)
    t1 = series_div(c5s, l1, N)

    rhs = -4.0*g + 2.0*r_times(dphi) + (1.0/(32.0*np.pi**2))*(t2 + t0 - t1)
    return rhs

def solve_taylor_fp(alpha, beta, gamma, N, g_init, subtract_s4=True,
                    eta0=0.0, c_eta=0.0, mu_h=0.0, mu_s=0.0, delta_split=0.0):
    """Solve for the N-th order Taylor fixed point g_0..g_N."""
    def res(g):
        return taylor_beta_vector(g, alpha, beta, gamma, N,
                                  subtract_s4=subtract_s4, eta0=eta0, c_eta=c_eta,
                                  mu_h=mu_h, mu_s=mu_s, delta_split=delta_split)
    sol = opt.root(res, g_init, method='hybr', tol=1e-13, options={'maxfev': 5000})
    res_norm = np.max(np.abs(res(sol.x)))
    if not sol.success or res_norm > 1e-8:
        sol2 = opt.root(res, sol.x, method='lm', tol=1e-13, options={'maxfev': 5000})
        r2 = np.max(np.abs(res(sol2.x)))
        if r2 < res_norm:
            sol = sol2
            res_norm = r2
    return sol.x, res_norm, sol.success

def compute_critical_exponents(g_star, alpha, beta, gamma, N, subtract_s4=True,
                               eta0=0.0, c_eta=0.0, mu_h=0.0, mu_s=0.0, delta_split=0.0):
    """Compute stability matrix eigenvalues theta_i = -eig(d beta / d g) including the
    exact dot{phi} terms on the LHS of eq. (5):
       (I - A) dot{g} = J g_pert   =>   dot{g} = (I - A)^{-1} J g_pert.
    Critical exponents are theta = -eig(M) where M = (I - A)^{-1} J."""
    eps = 1e-7
    dim = N + 1
    J = np.zeros((dim, dim))
    A = np.zeros((dim, dim))
    b0 = taylor_beta_vector(g_star, alpha, beta, gamma, N, subtract_s4=subtract_s4,
                            eta0=eta0, c_eta=c_eta, mu_h=mu_h, mu_s=mu_s, delta_split=delta_split)
    for j in range(dim):
        dg = np.zeros(dim); dg[j] = eps
        bp = taylor_beta_vector(g_star + dg, alpha, beta, gamma, N, subtract_s4=subtract_s4,
                                eta0=eta0, c_eta=c_eta, mu_h=mu_h, mu_s=mu_s, delta_split=delta_split)
        bm = taylor_beta_vector(g_star - dg, alpha, beta, gamma, N, subtract_s4=subtract_s4,
                                eta0=eta0, c_eta=c_eta, mu_h=mu_h, mu_s=mu_s, delta_split=delta_split)
        J[:, j] = (bp - bm) / (2.0*eps)

        dgd = np.zeros(dim); dgd[j] = eps
        ap = taylor_beta_vector(g_star, alpha, beta, gamma, N, subtract_s4=subtract_s4,
                                eta0=eta0, c_eta=c_eta, mu_h=mu_h, mu_s=mu_s, delta_split=delta_split,
                                gd=dgd)
        am = taylor_beta_vector(g_star, alpha, beta, gamma, N, subtract_s4=subtract_s4,
                                eta0=eta0, c_eta=c_eta, mu_h=mu_h, mu_s=mu_s, delta_split=delta_split,
                                gd=-dgd)
        A[:, j] = (ap - am) / (2.0*eps)

    M = np.linalg.solve(np.eye(dim) - A, J)
    eigs = -np.linalg.eigvals(M)
    # Sort by decreasing real part
    idx = np.argsort(-eigs.real)
    return eigs[idx]

def extract_pade_and_gamma3(g):
    """Extract Pade [1/1] parameters of (phi - g0 - g1*r)/(g2*r^2) = (1 + a1*r)/(1 + cp*r)
    and all standard cubic curvature ratios:
      - cp = -g4 / g3
      - a1 = g3 / g2 + cp
      - pole r_p = -1 / cp = g3 / g4
      - gamma3_g3g1 = g3 / g1  (matches Wave 11 [+1.42, +7.96]e-3 range check)
      - gamma3_g3g2 = g3 / g2  (raw R^3 / R^2 ratio)
      - gamma3_starob = g1 * g3 / g2^2 (dimensionless Starobinsky R^3/(6M^2)^2 coeff)
    """
    g0, g1, g2, g3, g4 = g[0], g[1], g[2], g[3], g[4]
    if abs(g3) < 1e-18:
        cp, a1, r_p = np.nan, np.nan, np.nan
    else:
        cp = -g4 / g3
        a1 = (g3 / g2) + cp
        r_p = g3 / g4
    return {
        'g3_over_g1': g3 / g1,
        'g3_over_g2': g3 / g2,
        'g1g3_over_g2sq': g1 * g3 / (g2**2),
        'a1': a1,
        'cp': cp,
        'r_p': r_p,
        'g3_sign': '+' if g3 > 0 else '-'
    }

# ==============================================================================
# 3. Run Analysis
# ==============================================================================

print("=" * 90)
print("PART 1: BASELINE S^4 OPV(2015) EQ. (5) VERIFICATION (N=8 and N=10)")
print("=" * 90)

schemes = {
    'Type-I (0,0,0)': (0.0, 0.0, 0.0),
    'Type-II (-1/6,1/3,1/4)': (-1.0/6.0, 1.0/3.0, 0.25),
    'Exact-Quad-1': (-0.593, -0.0735, -0.177),
}

g_init_I = np.array([0.00482, -0.00463, 0.00131, -1.86e-5, -5.02e-6, -9.11e-7, -2.00e-7, -4.23e-8, -9.51e-9, 0.0, 0.0])
g_init_II = np.array([0.00426, -0.00702, 0.00280, -2.60e-4, -1.31e-5, -7.06e-7, 5.47e-8, 1.43e-9, 8.31e-10, 0.0, 0.0])

baseline_sols = {}
for name, (a, b, ga) in schemes.items():
    g0_vec = g_init_II.copy() if 'II' in name else g_init_I.copy()
    g_star, rnorm, ok = solve_taylor_fp(a, b, ga, 10, g0_vec, subtract_s4=True)
    theta = compute_critical_exponents(g_star, a, b, ga, 10, subtract_s4=True)
    nrel = int(np.sum(theta.real > 0))
    pinfo = extract_pade_and_gamma3(g_star)
    baseline_sols[name] = (g_star, theta, pinfo)
    print(f"\n[{name}] S^4 (subtracted) N=10 | ok={ok} | res={rnorm:.2e} | #rel={nrel}")
    print(f"  g0..g5  = {g_star[:6]}")
    print(f"  g6..g10 = {g_star[6:]}")
    print(f"  theta_0..5 = {[round(t.real, 3) if abs(t.imag)<1e-6 else complex(round(t.real,3), round(t.imag,3)) for t in theta[:6]]}")
    print(f"  Pade [1/1]: a1={pinfo['a1']:+.5f}, cp={pinfo['cp']:+.5f}, r_p={pinfo['r_p']:+.5f}")
    print(f"  Ratios: g3/g1={pinfo['g3_over_g1']:+.4e}, g3/g2={pinfo['g3_over_g2']:+.4e}, g1*g3/g2^2={pinfo['g1g3_over_g2sq']:+.4e}")

print("\n" + "=" * 90)
print("PART 2: H^4 HYPERBOLIC BACKGROUND (r in [-20, 0]) SINGULARITIES, TAYLOR, SHOOTING & COLLOCATION")
print("=" * 90)

print("\n--- 2A. Exact Fixed Singularities on r in [-20, +10] ---")
for sname, (a, b, ga) in schemes.items():
    for sub_label, sub in [("S^4 (subtracted)", True), ("H^4 (unsubtracted)", False)]:
        c1, c2, c3, c4, c5 = opv_poly_coeffs(a, b, ga, subtract_s4=sub)
        r_c3 = np.roots(c3[::-1])
        r_c3_real = np.sort(r_c3[np.abs(r_c3.imag) < 1e-10].real)
        poles = []
        if abs(6*a + 1) > 1e-12:
            poles.append(f"spin-2:{-6/(6*a+1):.4f}")
        if abs(3*b - 1) > 1e-12:
            poles.append(f"spin-0:{-3/(3*b-1):.4f}")
        if abs(4*ga - 1) > 1e-12:
            poles.append(f"spin-1:{-4/(4*ga-1):.4f}")
        neg_obs = [x for x in r_c3_real if -20 <= x < 0]
        print(f"  {sname:22s} | {sub_label:18s} | c3 roots={np.round(r_c3_real, 4)} | neg_c3={np.round(neg_obs, 4)} | den poles={poles}")

print("\n--- 2B. H^4 (unsubtracted) N=10 Taylor Fixed Points at r=0 ---")
h4_sols = {}
for name, (a, b, ga) in schemes.items():
    g0_vec = baseline_sols[name][0].copy()
    g_star, rnorm, ok = solve_taylor_fp(a, b, ga, 10, g0_vec, subtract_s4=False)
    theta = compute_critical_exponents(g_star, a, b, ga, 10, subtract_s4=False)
    nrel = int(np.sum(theta.real > 0))
    pinfo = extract_pade_and_gamma3(g_star)
    h4_sols[name] = (g_star, theta, pinfo)
    print(f"\n[{name}] H^4 (unsubtracted) N=10 | ok={ok} | res={rnorm:.2e} | #rel={nrel}")
    print(f"  g0..g5  = {g_star[:6]}")
    print(f"  g6..g10 = {g_star[6:]}")
    print(f"  theta_0..5 = {[round(t.real, 3) if abs(t.imag)<1e-6 else complex(round(t.real,3), round(t.imag,3)) for t in theta[:6]]}")
    print(f"  Pade [1/1]: a1={pinfo['a1']:+.5f}, cp={pinfo['cp']:+.5f}, r_p={pinfo['r_p']:+.5f}")
    print(f"  Ratios: g3/g1={pinfo['g3_over_g1']:+.4e}, g3/g2={pinfo['g3_over_g2']:+.4e}, g1*g3/g2^2={pinfo['g1g3_over_g2sq']:+.4e}")

print("\n--- 2C. Shooting Integration on r in [-20, 0] from r = -r_eps ---")
def shoot_negative_r(alpha, beta, gamma, g_star, subtract_s4=True, r_start=-0.02, r_end=-20.0, dg2_shift=0.0):
    def eval_poly_and_derivs(g, r):
        phi = sum(g[k]*r**k for k in range(len(g)))
        d1 = sum(k*g[k]*r**(k-1) for k in range(1, len(g)))
        d2 = sum(k*(k-1)*g[k]*r**(k-2) for k in range(2, len(g)))
        return phi, d1, d2

    g_use = g_star.copy()
    g_use[2] += dg2_shift
    y0 = list(eval_poly_and_derivs(g_use, r_start))

    c1, c2, c3, c4, c5 = opv_poly_coeffs(alpha, beta, gamma, subtract_s4=subtract_s4)

    def ode(r, y):
        phi, d1, d2 = y
        d3 = opv_d3phi(r, phi, d1, d2, alpha, beta, gamma, subtract_s4=subtract_s4)
        if not np.isfinite(d3):
            return [d1, d2, 0.0]
        return [d1, d2, float(np.clip(d3, -1e10, 1e10))]

    def stop_sing(r, y):
        phi, d1, d2 = y
        den0 = d2 * (3.0 + (3.0*beta - 1.0)*r) + d1
        c3v = poly_eval(c3, r)
        den2 = d1 * (6.0 + (6.0*alpha + 1.0)*r)
        return min(abs(den0), abs(c3v), abs(den2)) - 1e-3

    stop_sing.terminal = True

    try:
        sol = solve_ivp(ode, (r_start, r_end), y0, method='RK45',
                        rtol=1e-9, atol=1e-11, max_step=0.02, events=stop_sing)
    except Exception as e:
        return r_start, y0[0], np.nan, f"EXC:{str(e)[:25]}", None
    r_last = sol.t[-1]
    phi_last = sol.y[0, -1]
    d1_last = sol.y[1, -1]
    d2_last = sol.y[2, -1]
    A_eff = phi_last / (r_last**2) if abs(r_last) > 0.1 else np.nan
    # Identify what stopped the integration
    c3_last = poly_eval(c3, r_last)
    den0_last = d2_last * (3.0 + (3.0*beta - 1.0)*r_last) + d1_last
    den2_last = d1_last * (6.0 + (6.0*alpha + 1.0)*r_last)
    reason = "REACHED r=-20" if r_last <= -19.99 else (
        f"c3=0 (Type-I)" if abs(c3_last) < 1e-2 else (
        f"D0=0 (Type-II movable)" if abs(den0_last) < 1e-2 else (
        f"D2=0 (spin-2 pole)" if abs(den2_last) < 1e-2 else sol.message[:35])))
    return r_last, phi_last, A_eff, reason, sol

for sname, (a, b, ga) in [('Type-I (0,0,0)', (0.0,0.0,0.0)), ('Type-II (-1/6,1/3,1/4)', (-1/6,1/3,0.25))]:
    for sub_label, sub, gdict in [("S^4-sub", True, baseline_sols), ("H^4-unsub", False, h4_sols)]:
        g_s = gdict[sname][0]
        r_last, phi_last, A_eff, reason, sol = shoot_negative_r(a, b, ga, g_s, subtract_s4=sub, r_start=-0.02, r_end=-20.0)
        print(f"  {sname:22s} | {sub_label:9s} | r_stop={r_last:8.4f} | phi={phi_last:+.4e} | phi/r^2={A_eff:+.4e} | {reason}")

print("\n--- 2D. Test Shooting PAST the c3=0 root (r_start = -1.0 -> -20.0) with asymptotic match ---")
# Check if starting at r = -20 with phi(r) = A_inf * r^2 (backward shooting toward r=0) hits a singularity
for sname, (a, b, ga) in [('Type-I (0,0,0)', (0.0,0.0,0.0)), ('Type-II (-1/6,1/3,1/4)', (-1/6,1/3,0.25))]:
    for sub_label, sub in [("S^4-sub", True), ("H^4-unsub", False)]:
        for A_inf in [0.001, 0.002, 0.003]:
            # asymptotic expansion at r = -20: phi = A*r^2, d1 = 2*A*r, d2 = 2*A
            r0 = -20.0
            y0 = [A_inf*r0**2, 2*A_inf*r0, 2*A_inf]
            c1, c2, c3, c4, c5 = opv_poly_coeffs(a, b, ga, subtract_s4=sub)
            def ode(r, y):
                phi, d1, d2 = y
                d3 = opv_d3phi(r, phi, d1, d2, a, b, ga, subtract_s4=sub)
                if not np.isfinite(d3):
                    return [d1, d2, 0.0]
                return [d1, d2, float(np.clip(d3, -1e10, 1e10))]
            def stop_sing(r, y):
                phi, d1, d2 = y
                den0 = d2 * (3.0 + (3.0*b - 1.0)*r) + d1
                c3v = poly_eval(c3, r)
                den2 = d1 * (6.0 + (6.0*a + 1.0)*r)
                return min(abs(den0), abs(c3v), abs(den2)) - 1e-3
            stop_sing.terminal = True
            sol = solve_ivp(ode, (r0, -0.05), y0, method='RK45', rtol=1e-9, atol=1e-11, max_step=0.02, events=stop_sing)
            r_last = sol.t[-1]
            c3_l = poly_eval(c3, r_last)
            d0_l = sol.y[2,-1]*(3.0+(3.0*b-1.0)*r_last)+sol.y[1,-1]
            d2_l = sol.y[1,-1]*(6.0+(6.0*a+1.0)*r_last)
            if r_last >= -0.06:
                why = "REACHED r=-0.05"
            elif abs(c3_l) < 1e-2:
                why = "c3=0"
            elif abs(d0_l) < 1e-2:
                why = "D0=0 (movable)"
            elif abs(d2_l) < 1e-2:
                why = "D2=0 (spin-2)"
            else:
                why = "blowup/stiff"
            if A_inf == 0.002:
                print(f"  BACK {sname:22s} | {sub_label:9s} | A_inf={A_inf} | r_stop={r_last:7.4f} | {why} | phi(stop)={sol.y[0,-1]:+.4e}")

print("\n--- 2E. Chebyshev Spectral Collocation on r in [-20, 0] ---")
def cheb_diff_matrix(M):
    """Chebyshev Gauss-Lobatto nodes on [-1, 1] and differentiation matrix D."""
    j = np.arange(M+1)
    x = np.cos(np.pi * j / M)
    c = np.ones(M+1); c[0] = 2.0; c[M] = 2.0
    c = c * ((-1.0)**j)
    X = np.tile(x, (M+1, 1))
    dX = X - X.T
    D = (c[:, None] / c[None, :]) / (dX + np.eye(M+1))
    D = D - np.diag(np.sum(D, axis=1))
    return x, D

def solve_chebyshev_h4(alpha, beta, gamma, subtract_s4, M, phi_init_coeffs, r_min=-20.0, r_max=0.0):
    """Solve OPV(2015) FDE on [r_min, r_max] using Chebyshev collocation."""
    x, D = cheb_diff_matrix(M)
    # Map x in [-1, 1] -> r in [r_min, r_max]
    r = 0.5*(r_max - r_min)*x + 0.5*(r_max + r_min)
    scale = 2.0 / (r_max - r_min)
    D1 = scale * D
    D2 = D1 @ D1
    D3 = D2 @ D1

    # Initial guess from quadratic approximation g0 + g1*r + g2*r^2
    g0, g1, g2 = phi_init_coeffs[0], phi_init_coeffs[1], phi_init_coeffs[2]
    phi0 = g0 + g1*r + g2*r**2

    def residual(phi):
        d1 = D1 @ phi
        d2 = D2 @ phi
        d3 = D3 @ phi
        res = np.zeros(M+1)
        for i in range(M+1):
            ri = r[i]
            if abs(ri) < 1e-12:
                # Regularity at r=0: taylor beta_0 = 0
                res[i] = taylor_beta_vector(np.array([phi[i], d1[i], d2[i]/2, d3[i]/6]),
                                            alpha, beta, gamma, 3, subtract_s4=subtract_s4)[0]
            else:
                res[i] = opv_fpe_rhs(ri, phi[i], d1[i], d2[i], d3[i], alpha, beta, gamma,
                                     subtract_s4=subtract_s4)
        return res

    sol = opt.root(residual, phi0, method='hybr', tol=1e-10, options={'maxfev': 8000})
    rvec = residual(sol.x)
    max_res = np.max(np.abs(rvec))
    rms_res = np.sqrt(np.mean(rvec**2))
    # Fit polynomial near r=0 to compare (only meaningful if smooth)
    A_inf = sol.x[-1] / (r_min**2) if r[0] > r[-1] else sol.x[0] / (r_min**2)
    return r, sol.x, max_res, rms_res, sol.success, A_inf

for sname, (a, b, ga) in [('Type-I (0,0,0)', (0.0,0.0,0.0)), ('Type-II (-1/6,1/3,1/4)', (-1/6,1/3,0.25))]:
    for sub_label, sub, gdict in [("S^4-sub", True, baseline_sols), ("H^4-unsub", False, h4_sols)]:
        g_s = gdict[sname][0]
        r_c, phi_c, maxr, rmsr, ok, A_inf = solve_chebyshev_h4(a, b, ga, sub, M=24, phi_init_coeffs=g_s, r_min=-20.0, r_max=0.0)
        # Check if solution has sign-change / pole in D0
        x, D = cheb_diff_matrix(24)
        sc = 2.0/20.0
        d1_c = sc * (D @ phi_c)
        d2_c = (sc**2) * (D @ (D @ phi_c))
        D0_c = d2_c*(3.0+(3.0*b-1.0)*r_c) + d1_c
        D0_min = np.min(np.abs(D0_c))
        D0_sign_change = (np.min(D0_c) * np.max(D0_c) < 0)
        print(f"  CHEB M=24 | {sname:22s} | {sub_label:9s} | ok={ok} | max_res={maxr:.2e} | rms_res={rmsr:.2e} | phi(-20)/400={A_inf:+.4e} | D0_sign_chg={D0_sign_change} | min|D0|={D0_min:.2e}")

print("\n--- 2F. Large-|r| Asymptotic Balance Check (r -> -infty) ---")
for sname, (a, b, ga) in [('Type-I (0,0,0)', (0.0,0.0,0.0)), ('Type-II (-1/6,1/3,1/4)', (-1/6,1/3,0.25))]:
    for sub_label, sub in [("S^4-sub", True), ("H^4-unsub", False)]:
        c1, c2, c3, c4, c5 = opv_poly_coeffs(a, b, ga, subtract_s4=sub)
        # For phi(r) = A * r^2:
        #   -4*phi + 2*r*dphi = 0 (exact cancellation of O(r^2) classical term!)
        #   At large r, quantum RHS behaves as O(r^2) if c3[3] != 0 or c1[3] != 0:
        #   spin-2: (-2*r*(c1_3*r^3)*(2A) + (c2_3*r^3)*(2A*r)) / ((2A*r)*((6a+1)*r)) = (c2_3 - 2*c1_3)/(6a+1) * r^2
        #   spin-0: (-2*r*(c3_3*r^3)*0 + (c4_2*r^2)*(2A)) / (2A*((3b-1)*r + 2A*r)) = c4_2/(3b-1+1) * r
        #   Notice c2_3 - 2*c1_3 == 0 IDENTICALLY! Check:
        s2_bal = c2[3] - 2.0*c1[3]
        s0_bal = c3[3]
        s1_bal = c5[2] / (4.0*ga - 1.0) if abs(4*ga - 1.0) > 1e-12 else np.inf
        print(f"  {sname:22s} | {sub_label:9s} | c2_3-2c1_3={s2_bal:+.2e} | c3_3={s0_bal:+.5f} | c4_2={c4[2]:+.5f} | c5_2={c5[2]:+.5f}")

# ==============================================================================
# PART 3: BI-METRIC / FLUCTUATION-FIELD ANOMALOUS DIMENSION EXTENSION
# ==============================================================================
print("\n" + "=" * 90)
print("PART 3: BI-METRIC / FLUCTUATION-FIELD ANOMALOUS DIMENSION eta_h(r) = eta_0 / (1 + c_eta r^2)")
print("=" * 90)

eta0_grid = [-1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5]
print("\n--- 3A. Sign-Flip Phase Diagram Table (c_eta = 0.0, N = 10) ---")
header = f"{'Scheme':24s} | {'eta_0':>5s} | {'#rel':>4s} | {'g0*1e3':>7s} | {'g1*1e3':>7s} | {'g2*1e3':>7s} | {'g3*1e5':>8s} | {'g3/g1':>10s} | {'g3/g2':>10s} | {'a1':>8s} | {'cp':>8s} | {'sign':>4s} | {'res':>8s}"
print(header)
print("-" * len(header))

phase_results = []
for sname, sub, (a, b, ga), g_base in [
    ('S4 Type-I',   True,  (0.0, 0.0, 0.0),      baseline_sols['Type-I (0,0,0)'][0]),
    ('S4 Type-II',  True,  (-1/6, 1/3, 0.25),    baseline_sols['Type-II (-1/6,1/3,1/4)'][0]),
    ('H4 Type-I',   False, (0.0, 0.0, 0.0),      h4_sols['Type-I (0,0,0)'][0]),
    ('H4 Type-II',  False, (-1/6, 1/3, 0.25),    h4_sols['Type-II (-1/6,1/3,1/4)'][0]),
]:
    # Continue outward from eta_0 = 0 in both directions for robust convergence
    sol_map = {}
    for direction in [-1, 1]:
        g_cur = g_base.copy()
        etas = [e for e in eta0_grid if (e <= 0 if direction == -1 else e >= 0)]
        if direction == -1:
            etas = sorted(etas, reverse=True)
        else:
            etas = sorted(etas)
        for eta0 in etas:
            g_s, rnorm, ok = solve_taylor_fp(a, b, ga, 10, g_cur, subtract_s4=sub, eta0=eta0, c_eta=0.0)
            if ok and rnorm < 1e-7:
                g_cur = g_s.copy()
            theta = compute_critical_exponents(g_s, a, b, ga, 10, subtract_s4=sub, eta0=eta0, c_eta=0.0)
            nrel = int(np.sum(theta.real > 0))
            pi = extract_pade_and_gamma3(g_s)
            sol_map[eta0] = (g_s, nrel, pi, rnorm, ok)

    for eta0 in eta0_grid:
        g_s, nrel, pi, rnorm, ok = sol_map[eta0]
        # Sign of g3/g1 (positive in S4 Type-I/II)
        sgn = "+" if pi['g3_over_g1'] > 0 else "-"
        phase_results.append((sname, eta0, nrel, pi['g3_over_g1'], pi['g3_over_g2'], pi['g1g3_over_g2sq'], pi['a1'], pi['cp'], sgn, rnorm))
        print(f"{sname:24s} | {eta0:+5.2f} | {nrel:4d} | {g_s[0]*1e3:+7.3f} | {g_s[1]*1e3:+7.3f} | {g_s[2]*1e3:+7.3f} | {g_s[3]*1e5:+8.3f} | {pi['g3_over_g1']:+10.3e} | {pi['g3_over_g2']:+10.3e} | {pi['a1']:+8.3f} | {pi['cp']:+8.3f} | {sgn:>4s} | {rnorm:.1e}")
    print("-" * len(header))

print("\n--- 3B. Momentum/Curvature-Dependent c_eta Scan (eta_0 = -1.0, N = 10) ---")
for sname, sub, (a, b, ga), g_base in [
    ('S4 Type-I',   True,  (0.0, 0.0, 0.0),      baseline_sols['Type-I (0,0,0)'][0]),
    ('S4 Type-II',  True,  (-1/6, 1/3, 0.25),    baseline_sols['Type-II (-1/6,1/3,1/4)'][0]),
    ('H4 Type-I',   False, (0.0, 0.0, 0.0),      h4_sols['Type-I (0,0,0)'][0]),
    ('H4 Type-II',  False, (-1/6, 1/3, 0.25),    h4_sols['Type-II (-1/6,1/3,1/4)'][0]),
]:
    g_cur = g_base.copy()
    for c_eta in [0.0, 0.1, 0.5, 1.0]:
        g_s, rnorm, ok = solve_taylor_fp(a, b, ga, 10, g_cur, subtract_s4=sub, eta0=-1.0, c_eta=c_eta)
        if ok and rnorm < 1e-7:
            g_cur = g_s.copy()
        theta = compute_critical_exponents(g_s, a, b, ga, 10, subtract_s4=sub, eta0=-1.0, c_eta=c_eta)
        nrel = int(np.sum(theta.real > 0))
        pi = extract_pade_and_gamma3(g_s)
        print(f"  {sname:12s} | eta0=-1.0 | c_eta={c_eta:3.1f} | #rel={nrel} | g3={g_s[3]:+.3e} | g3/g1={pi['g3_over_g1']:+.3e} | g3/g2={pi['g3_over_g2']:+.3e} | a1={pi['a1']:+.3f} | cp={pi['cp']:+.3f} | res={rnorm:.1e}")

print("\n--- 3C. Bi-Metric Split-Symmetry Denominator Scan (mu_h in [-0.5, +0.4], eta_0 = -1.0, S4 Type-I & II, N = 10) ---")
for sname, sub, (a, b, ga), g_base in [
    ('S4 Type-I',   True,  (0.0, 0.0, 0.0),      baseline_sols['Type-I (0,0,0)'][0]),
    ('S4 Type-II',  True,  (-1/6, 1/3, 0.25),    baseline_sols['Type-II (-1/6,1/3,1/4)'][0]),
]:
    for mu_h in [-0.5, -0.3, -0.1, 0.0, 0.2, 0.4]:
        g_s, rnorm, ok = solve_taylor_fp(a, b, ga, 10, g_base, subtract_s4=sub, eta0=-1.0, c_eta=0.1, mu_h=mu_h)
        theta = compute_critical_exponents(g_s, a, b, ga, 10, subtract_s4=sub, eta0=-1.0, c_eta=0.1, mu_h=mu_h)
        nrel = int(np.sum(theta.real > 0))
        pi = extract_pade_and_gamma3(g_s)
        print(f"  {sname:12s} | mu_h={mu_h:+4.1f} | #rel={nrel} | g0={g_s[0]:+.4f} | g1={g_s[1]:+.4f} | g2={g_s[2]:+.4f} | g3={g_s[3]:+.3e} | g3/g1={pi['g3_over_g1']:+.3e} | g3/g2={pi['g3_over_g2']:+.3e} | res={rnorm:.1e}")

print("\n--- 3D. Split-Symmetry Curvature Scaling (delta_split in [-0.4, +0.4], eta_0 = -1.0, S4 Type-I, N = 10) ---")
for d_sp in [-0.4, -0.2, 0.0, 0.2, 0.4]:
    g_s, rnorm, ok = solve_taylor_fp(0.0, 0.0, 0.0, 10, baseline_sols['Type-I (0,0,0)'][0],
                                     subtract_s4=True, eta0=-1.0, c_eta=0.1, delta_split=d_sp)
    theta = compute_critical_exponents(g_s, 0.0, 0.0, 0.0, 10, subtract_s4=True,
                                       eta0=-1.0, c_eta=0.1, delta_split=d_sp)
    nrel = int(np.sum(theta.real > 0))
    pi = extract_pade_and_gamma3(g_s)
    print(f"  S4 Type-I | d_split={d_sp:+4.1f} | #rel={nrel} | g3={g_s[3]:+.3e} | g3/g1={pi['g3_over_g1']:+.3e} | g3/g2={pi['g3_over_g2']:+.3e} | g1g3/g2^2={pi['g1g3_over_g2sq']:+.3e} | res={rnorm:.1e}")

print("\n--- 3E. Summary: Search for ANY sign flip of g3/g1 (or g3/g2) across ALL tested points ---")
flips = [x for x in phase_results if x[8] == '-']
print(f"Total (scheme, eta_0) grid points tested: {len(phase_results)}")
print(f"Points where g3/g1 < 0 (i.e. g3 > 0):     {len(flips)}")
for f in flips:
    print(f"  FLIP: {f[0]} | eta_0={f[1]:+.2f} | #rel={f[2]} | g3/g1={f[3]:+.3e} | g3/g2={f[4]:+.3e} | g1g3/g2^2={f[5]:+.3e}")
