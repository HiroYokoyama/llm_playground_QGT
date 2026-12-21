import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

# =============================================================================
# Metric Definitions: Hayward, Double-Root F5_DR, Triple-Root F5_PF
# =============================================================================
class MetricSpec:
    def __init__(self, name, M, ell=1.0):
        self.name = name
        self.M = M
        self.ell = ell
        self.r_minus, self.r_plus = self._find_horizons()
        self.kappa_minus = -0.5 * self.df(self.r_minus)

    def m0(self, r):
        M, l = self.M, self.ell
        if self.name == "Hayward":
            return M * r**3 / (r**3 + 2.0*M*l**2)
        elif self.name == "F5_DR":
            c2 = 10.0*M*l**2 - 8.0*l**3
            c1 = 11.0*l**4 - 12.0*M*l**3
            c0 = 4.0*M*l**4 - 4.0*l**5
            return M * r**5 / (r**5 + c2*r**2 + c1*r + c0)
        elif self.name == "F5_PF":
            c2 = 12.0*M*l**2 - 10.0*l**3
            c1 = 15.0*l**4 - 16.0*M*l**3
            c0 = 6.0*M*l**4 - 6.0*l**5
            return M * r**5 / (r**5 + c2*r**2 + c1*r + c0)
        raise ValueError(self.name)

    def m0_derivs(self, r):
        # Exact rational derivatives via central differences? No, exact analytical!
        M, l = self.M, self.ell
        if self.name == "Hayward":
            D = r**3 + 2.0*M*l**2
            dD = 3.0*r**2
            d2D = 6.0*r
            num = M * r**3
            dnum = 3.0*M*r**2
            d2num = 6.0*M*r
        else:
            if self.name == "F5_DR":
                c2, c1, c0 = 10.0*M*l**2 - 8.0*l**3, 11.0*l**4 - 12.0*M*l**3, 4.0*M*l**4 - 4.0*l**5
            else:
                c2, c1, c0 = 12.0*M*l**2 - 10.0*l**3, 15.0*l**4 - 16.0*M*l**3, 6.0*M*l**4 - 6.0*l**5
            D = r**5 + c2*r**2 + c1*r + c0
            dD = 5.0*r**4 + 2.0*c2*r + c1
            d2D = 20.0*r**3 + 2.0*c2
            num = M * r**5
            dnum = 5.0*M*r**4
            d2num = 20.0*M*r**3
        m = num / D
        dm = (dnum*D - num*dD) / (D*D)
        # m'' = (d2num - 2*dm*dD - m*d2D) / D
        d2m = (d2num - 2.0*dm*dD - m*d2D) / D
        return m, dm, d2m

    def f(self, r):
        return 1.0 - 2.0 * self.m0(r) / r

    def df(self, r):
        m, dm, _ = self.m0_derivs(r)
        return -2.0 * dm / r + 2.0 * m / (r*r)

    def _find_horizons(self):
        M, l = self.M, self.ell
        if self.name == "F5_PF":
            disc = (2.0*M - 3.0*l)**2 - 4.0*(6.0*l**2 - 6.0*M*l)
            rp = 0.5*((2.0*M - 3.0*l) + np.sqrt(disc))
            return l, rp
        elif self.name == "F5_DR":
            # Scan (l + eps, 2.5*M) for r_+
            rs = np.linspace(l + 1e-4, 2.2*M, 2000)
            fs = np.array([self.f(x) for x in rs])
            idx = np.where(fs > 0)[0][0]
            rp = brentq(self.f, rs[idx-1], rs[idx], xtol=1e-13)
            return l, rp
        else:  # Hayward
            # r^3 - 2Mr^2 + 2Ml^2 = 0
            roots = np.roots([1.0, -2.0*M, 0.0, 2.0*M*l**2])
            pos = sorted([x.real for x in roots if abs(x.imag) < 1e-10 and x.real > 0])
            return pos[0], pos[1]

# =============================================================================
# 2D Double-Null Nonlinear Einstein - Massless-Scalar Solver (Interior)
# Coordinates: u in [0, u_max], v in [0, v_max]
# In interior (r_- < r < r_+):
#   ds^2 = -Omega^2 du dv + r^2 dOmega^2,  Omega^2 = -f(r) > 0
#   dr = (f/2)(du + dv)  =>  r_{,u} < 0, r_{,v} < 0
# Equations:
#   r_{,uv} = -(r_{,u} r_{,v})/r - (Omega^2 / (4r)) * (1 - 2 m0'(r))
#   (ln Omega)_{,uv} = (r_{,u} r_{,v})/r^2 + (Omega^2 / (4r^2)) * (1 - 2 m0'(r) + r m0''(r)) - phi_{,u} phi_{,v}
#   phi_{,uv} = -(r_{,u}/r) phi_{,v} - (r_{,v}/r) phi_{,u}
# Wait: in standard double-null convention with 4*pi*G = 1, the scalar factor is 1.0 in front of phi_u*phi_v.
# =============================================================================
def solve_interior_double_null(metric: MetricSpec, A_phi=0.01, N=200, dv_max_mult=1.0):
    M = metric.M
    rm, rp = metric.r_minus, metric.r_plus
    # Choose initial background radius r0 strictly inside the interior
    r0 = rm + 0.65 * (rp - rm)

    # Choose domain size in (u, v) using tortoise coordinate scale
    # Integrate dr/dv = f(r)/2 from r0 to rm + delta_target
    u_max = 12.0 * M
    v_max = 20.0 * M * dv_max_mult
    du = u_max / (N - 1)
    dv = v_max / (N - 1)
    u = np.linspace(0.0, u_max, N)
    v = np.linspace(0.0, v_max, N)

    # Background radial profile along constant-u and constant-v: dr/d(u+v) = f(r)/2
    def bg_ode(s, y):
        r_val = max(y[0], rm + 1e-12)
        return [0.5 * metric.f(r_val)]

    s_max = u_max + v_max
    sol_bg = solve_ivp(bg_ode, [0.0, s_max], [r0], max_step=0.05*M, rtol=1e-10, atol=1e-12)

    def r_bg(s):
        return float(np.interp(s, sol_bg.t, sol_bg.y[0]))

    # Allocate 2D arrays (only store what we need, or full N x N for N <= 400 -> 1.28 MB each!)
    r = np.zeros((N, N), dtype=np.float64)
    w = np.zeros((N, N), dtype=np.float64)  # w = ln(Omega)
    phi = np.zeros((N, N), dtype=np.float64)

    # Initial scalar pulses (compact C^1 sin^2 pulses):
    # Ingoing pulse on u=0, v in [0.05*v_max, 0.25*v_max]
    # Outgoing pulse on v=0, u in [0.05*u_max, 0.25*u_max]
    v1, v2 = 0.05 * v_max, 0.25 * v_max
    u1, u2 = 0.05 * u_max, 0.25 * u_max
    for j in range(N):
        if v1 < v[j] < v2:
            phi[0, j] = A_phi * np.sin(np.pi * (v[j] - v1) / (v2 - v1))**2
    for i in range(N):
        if u1 < u[i] < u2:
            phi[i, 0] = A_phi * np.sin(np.pi * (u[i] - u1) / (u2 - u1))**2

    # Integrate exact Raychaudhuri constraint along u=0 (holding Omega = sqrt(-f(r_bg)) as gauge choice)
    # Wait: gauge choice Omega(0, v) = sqrt(-f(r_bg(v))) => r_{,vv} - 2*w_{,v}*r_{,v} = -r*(phi_{,v})^2
    # Equivalently d/dv (r_{,v} / Omega^2) = -(r / Omega^2) * (phi_{,v})^2
    r[0, 0] = r0
    w[0, 0] = 0.5 * np.log(max(-metric.f(r0), 1e-30))

    # Along u=0:
    rv_over_O2 = -0.5  # since dr/dv = f/2 = -Omega^2/2 in background
    for j in range(1, N):
        rb_prev = r_bg(v[j-1])
        rb_curr = r_bg(v[j])
        O2_prev = max(-metric.f(rb_prev), 1e-30)
        O2_curr = max(-metric.f(rb_curr), 1e-30)
        w[0, j] = 0.5 * np.log(O2_curr)
        dphi_dv = (phi[0, j] - phi[0, j-1]) / dv
        O2_mid = 0.5 * (O2_prev + O2_curr)
        r_est = max(r[0, j-1], rm * 0.1)
        rv_over_O2_new = rv_over_O2 - (r_est / O2_mid) * (dphi_dv**2) * dv
        rv_mid = 0.5 * (rv_over_O2 + rv_over_O2_new) * O2_mid
        r[0, j] = max(r[0, j-1] + rv_mid * dv, 1e-6)
        rv_over_O2 = rv_over_O2_new

    # Along v=0:
    ru_over_O2 = -0.5
    for i in range(1, N):
        rb_prev = r_bg(u[i-1])
        rb_curr = r_bg(u[i])
        O2_prev = max(-metric.f(rb_prev), 1e-30)
        O2_curr = max(-metric.f(rb_curr), 1e-30)
        w[i, 0] = 0.5 * np.log(O2_curr)
        dphi_du = (phi[i, 0] - phi[i-1, 0]) / du
        O2_mid = 0.5 * (O2_prev + O2_curr)
        r_est = max(r[i-1, 0], rm * 0.1)
        ru_over_O2_new = ru_over_O2 - (r_est / O2_mid) * (dphi_du**2) * du
        ru_mid = 0.5 * (ru_over_O2 + ru_over_O2_new) * O2_mid
        r[i, 0] = max(r[i-1, 0] + ru_mid * du, 1e-6)
        ru_over_O2 = ru_over_O2_new

    # 2nd-order Predictor-Corrector Diamond Integration (Burko-Ori scheme)
    dudv = du * dv
    m_max = 0.0
    K_max = 0.0
    r_min_reached = r0
    blown_up = False
    # Track m(u_probe, v) along u_probe = 0.8 * u_max for kappa_eff measurement
    i_probe = int(0.8 * (N - 1))
    v_probe = []
    m_probe = []
    r_probe = []

    for i in range(1, N):
        if blown_up:
            break
        for j in range(1, N):
            rS, rW, rE = r[i-1, j-1], r[i-1, j], r[i, j-1]
            wS, wW, wE = w[i-1, j-1], w[i-1, j], w[i, j-1]
            pS, pW, pE = phi[i-1, j-1], phi[i-1, j], phi[i, j-1]

            if rS <= 1e-4 or rW <= 1e-4 or rE <= 1e-4 or wS > 40.0 or wS < -40.0:
                blown_up = True
                break

            # Predictor (using values at S, E, W)
            # Derivatives at midpoint estimated from differences along sides:
            ru_c = (rE - rS) / du
            rv_c = (rW - rS) / dv
            pu_c = (pE - pS) / du
            pv_c = (pW - pS) / dv
            r_c = 0.5 * (rE + rW)
            w_c = 0.5 * (wE + wW)
            O2_c = np.exp(min(2.0 * w_c, 80.0))

            m0_v, dm0_v, d2m0_v = metric.m0_derivs(r_c)
            rhs_r = -(ru_c * rv_c) / r_c - (O2_c / (4.0 * r_c)) * (1.0 - 2.0 * dm0_v)
            rhs_w = (ru_c * rv_c) / (r_c * r_c) + (O2_c / (4.0 * r_c * r_c)) * (1.0 - 2.0 * dm0_v + r_c * d2m0_v) - pu_c * pv_c
            rhs_p = -(ru_c * pv_c + rv_c * pu_c) / r_c

            rN = rE + rW - rS + dudv * rhs_r
            wN = wE + wW - wS + dudv * rhs_w
            pN = pE + pW - pS + dudv * rhs_p

            # Corrector (2 iterations for 2nd-order diamond accuracy)
            for _ in range(1):
                if rN <= 1e-5 or not np.isfinite(rN) or not np.isfinite(wN) or abs(wN) > 45.0:
                    blown_up = True
                    break
                r_c = 0.25 * (rN + rE + rW + rS)
                w_c = 0.25 * (wN + wE + wW + wS)
                ru_c = 0.5 * ((rN - rW) + (rE - rS)) / du
                rv_c = 0.5 * ((rN - rE) + (rW - rS)) / dv
                pu_c = 0.5 * ((pN - pW) + (pE - pS)) / du
                pv_c = 0.5 * ((pN - pE) + (pW - pS)) / dv
                O2_c = np.exp(min(2.0 * w_c, 80.0))

                m0_v, dm0_v, d2m0_v = metric.m0_derivs(r_c)
                rhs_r = -(ru_c * rv_c) / r_c - (O2_c / (4.0 * r_c)) * (1.0 - 2.0 * dm0_v)
                rhs_w = (ru_c * rv_c) / (r_c * r_c) + (O2_c / (4.0 * r_c * r_c)) * (1.0 - 2.0 * dm0_v + r_c * d2m0_v) - pu_c * pv_c
                rhs_p = -(ru_c * pv_c + rv_c * pu_c) / r_c

                rN = rE + rW - rS + dudv * rhs_r
                wN = wE + wW - wS + dudv * rhs_w
                pN = pE + pW - pS + dudv * rhs_p

            if blown_up or not np.isfinite(rN) or rN <= 1e-5:
                blown_up = True
                break

            r[i, j] = rN
            w[i, j] = wN
            phi[i, j] = pN

            # Compute Misner-Sharp mass and curvature proxy at center of diamond
            O2_m = np.exp(min(2.0 * w_c, 80.0))
            m_val = 0.5 * r_c * (1.0 + 4.0 * ru_c * rv_c / O2_m)
            if np.isfinite(m_val):
                if m_val > m_max:
                    m_max = m_val
                K_val = 48.0 * (m_val**2) / (r_c**6)
                if K_val > K_max:
                    K_max = K_val
            if r_c < r_min_reached:
                r_min_reached = r_c
            if i == i_probe and v[j] >= 0.3 * v_max:
                v_probe.append(v[j])
                m_probe.append(max(m_val, 1e-12))
                r_probe.append(r_c)

    # Fit effective exponential growth rate kappa_eff = d ln(m/M) / dv on the late-v window
    kappa_eff = np.nan
    if len(v_probe) >= 10:
        vp = np.array(v_probe)
        mp = np.array(m_probe)
        # Use upper half of valid probe window where m is growing
        mask = (vp >= vp[0] + 0.4 * (vp[-1] - vp[0])) & (mp > 0) & np.isfinite(mp)
        if np.sum(mask) >= 5:
            slope, _ = np.polyfit(vp[mask], np.log(mp[mask] / M), 1)
            kappa_eff = slope

    return {
        "m_max_over_M": m_max / M,
        "K_max": K_max,
        "r_min_over_rm": r_min_reached / rm,
        "kappa_eff": kappa_eff,
        "kappa_eff_over_km": (kappa_eff / metric.kappa_minus) if metric.kappa_minus > 1e-12 else np.nan,
        "blown_up": blown_up,
        "r_minus": rm,
        "r_plus": rp,
        "kappa_minus": metric.kappa_minus,
    }

if __name__ == "__main__":
    print("=== 1. Metric Inner Horizon Properties ===")
    for name in ["Hayward", "F5_DR", "F5_PF"]:
        for M in [1.5, 2.5, 5.0]:
            ms = MetricSpec(name, M, 1.0)
            print(f"{name:8s} M/l={M:3.1f}: r_-={ms.r_minus:.5f}, r_+={ms.r_plus:.5f}, kappa_-={ms.kappa_minus:.6f}")

    print("\n=== 2. 2D Double-Null Interior Scalar Perturbation Stability Scan ===")
    print(f"{'Metric':>8s} {'M/l':>4s} {'A_phi':>5s} {'N':>4s} {'m_max/M':>12s} {'K_max':>12s} {'r_min/r_-':>10s} {'kappa_eff':>11s} {'blowup':>7s}")
    results = {}
    for name in ["Hayward", "F5_DR", "F5_PF"]:
        for M in [1.5, 2.5, 5.0]:
            ms = MetricSpec(name, M, 1.0)
            for A in [0.01, 0.05]:
                for N in [200, 400]:
                    res = solve_interior_double_null(ms, A_phi=A, N=N, dv_max_mult=1.0)
                    results[(name, M, A, N)] = res
                    print(f"{name:>8s} {M:4.1f} {A:5.2f} {N:4d} {res['m_max_over_M']:12.4e} {res['K_max']:12.4e} {res['r_min_over_rm']:10.5f} {res['kappa_eff']:11.4e} {str(res['blown_up']):>7s}")

    print("\n=== 3. Convergence Check (N=200 vs N=400, relative diff in m_max/M) ===")
    for name in ["Hayward", "F5_DR", "F5_PF"]:
        for M in [1.5, 2.5, 5.0]:
            for A in [0.01, 0.05]:
                r200 = results[(name, M, A, 200)]
                r400 = results[(name, M, A, 400)]
                rel = abs(r400['m_max_over_M'] - r200['m_max_over_M']) / max(r400['m_max_over_M'], 1e-12)
                print(f"{name:>8s} M={M:3.1f} A={A:4.2f}: m200={r200['m_max_over_M']:.4e}, m400={r400['m_max_over_M']:.4e}, rel_diff={rel*100:.2f}%")
