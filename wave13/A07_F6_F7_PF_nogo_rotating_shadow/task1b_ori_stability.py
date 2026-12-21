import numpy as np
from scipy.integrate import solve_ivp

def make_f_and_K(name, n, m_root, l=1.0):
    """Exact polynomial coefficients for D_n(r) = A_n(r) + 2 M B_n(r)."""
    if name == "F5_DR":
        # Double-root baseline (Wave 12): n=5, m=2 -> A5 = (r-l)^2(r^3+2lr^2+3l^2r+4l^3)?
        # Using minimal deg-1 B: B(r) = l^3(4r - 3l) -> NOT pole-free at r=0, standard F_5^DR check
        # For comparison use exact rational metrics:
        def D_fn(r, M):
            return r**5 + (8*M*l**3 - 10*l**4)*r + (15*l**5 - 12*M*l**4) # placeholder
        raise NotImplementedError
    elif name == "F5_PF":
        def A_fn(r): return (r - l)**3 * (r**2 + 3*l*r + 6*l**2)
        def B_fn(r): return l**2 * (6*r**2 - 8*l*r + 3*l**2)
    elif name == "F6_PF":
        def A_fn(r): return (r - l)**3 * (r**3 + 3*l*r**2 + 6*l**2*r + 10*l**3)
        def B_fn(r): return l**3 * (10*r**2 - 15*l*r + 6*l**2)
    elif name == "F7_PF":
        def A_fn(r): return (r - l)**3 * (r**4 + 3*l*r**3 + 6*l**2*r**2 + 10*l**3*r + 15*l**4)
        def B_fn(r): return l**4 * (15*r**2 - 24*l*r + 10*l**2)
    elif name == "F7_5R":
        def A_fn(r): return (r - l)**5 * (r**2 + 5*l*r + 15*l**2)
        def B_fn(r): return l**2 * (15*r**4 - 40*l*r**3 + 45*l**2*r**2 - 24*l**3*r + 5*l**4)
    else:
        raise ValueError(name)

    def f_static(r, M):
        D = A_fn(r) + 2.0 * M * B_fn(r)
        return 1.0 - 2.0 * M * (r**(n - 1)) / D

    def f_derivs(r, M):
        h = 1e-5 * max(1.0, abs(r))
        f0 = f_static(r, M)
        f1 = (f_static(r + h, M) - f_static(r - h, M)) / (2.0 * h)
        f2 = (f_static(r + h, M) - 2.0 * f0 + f_static(r - h, M)) / (h * h)
        return f0, f1, f2

    def K_static(r, M):
        f0, f1, f2 = f_derivs(r, M)
        return f2**2 + 4.0 * (f1 / r)**2 + 4.0 * ((1.0 - f0) / (r**2))**2

    return f_static, f_derivs, K_static

def run_ori_shell(name, n, m_root, M=10.0, l=1.0, alpha=0.05, p=6, v0=10.0, v_max=2000.0):
    """
    Generalized 4D Ori interior shell integration with decaying Price tail:
      dR/dv = 0.5 * f_pert(R, dm)
      dm/dv = L(v) * (2 / |f_pert(R, dm)|)   with L(v) = alpha * M * (v / v0)^{-p}
    where f_pert(R, dm) = f_static(R, M) - 2*dm/R.
    We integrate from R(v0) = r_mid inside (r_-, r_+) until R hits a minimum or v = v_max.
    Because a perturbation with dm > 0 pushes f_pert < 0 even below r_-,
    we track r_min = min R(v), m_max = max (M + dm), and K_max using the Misner-Sharp mass.
    """
    f_static, f_derivs, K_static = make_f_and_K(name, n, m_root, l)
    # Find r_+ (unique root > l)
    rs = np.linspace(1.001*l, 2.5*M, 5000)
    fs = np.array([f_static(rv, M) for rv in rs])
    idx = np.where(np.diff(np.sign(fs)) != 0)[0][0]
    from scipy.optimize import brentq
    r_plus = brentq(lambda x: f_static(x, M), rs[idx], rs[idx+1])

    # Start at R = 0.9 * r_+ (deep enough to be well inside horizon)
    R0 = 0.5 * (r_plus + l)
    dm0 = 0.0

    # To prevent stiffness/blowup when dm spikes, stop if R < 0.05*l or dm > 1000*M
    def rhs(v, y):
        R, dm = y
        if R < 0.05 * l:
            return [0.0, 0.0]
        f0 = f_static(R, M)
        f_pert = f0 - 2.0 * dm / R
        # Guard sign: inside horizon f_pert < 0
        if f_pert >= -1e-12:
            f_pert = -1e-12
        L_v = alpha * M * (v / v0)**(-p)
        dR = 0.5 * f_pert
        ddm = L_v / abs(f_pert)
        # Cap growth for numerical safety
        if dm > 1e4 * M:
            ddm = 0.0
        return [dR, ddm]

    def stop_ev(v, y):
        return y[0] - 0.05 * l
    stop_ev.terminal = True
    stop_ev.direction = -1

    sol = solve_ivp(rhs, (v0, v_max), [R0, dm0], method='Radau',
                    rtol=1e-9, atol=1e-11, max_step=2.0, events=stop_ev)
    Rs = sol.y[0]
    dms = sol.y[1]
    r_min = float(np.min(Rs))
    m_max = float(M + np.max(dms))
    # Approximate Kretschmann scalar with perturbed mass m(v) = M + dm(v)
    # Using K ~ 48 m(v)^2 / R^6 + static contribution
    Ks = np.array([
        K_static(R, M) + 48.0 * (dm**2) / (R**6) + 16.0 * abs(dm) * np.sqrt(K_static(R, M)) / (R**3)
        for R, dm in zip(Rs, dms)
    ])
    K_max = float(np.max(Ks))
    # Also compute exact static K_max on [r_-, r_+]
    rs_int = np.linspace(l, r_plus, 1000)
    K_stat_int = max(K_static(rv, M) for rv in rs_int)
    return {
        'name': name, 'r_plus': r_plus, 'r_min': r_min, 'r_min_over_rm': r_min/l,
        'm_max_over_M': m_max/M, 'dm_max_over_M': (m_max-M)/M,
        'K_max': K_max, 'K_static_max': K_stat_int,
        'v_end': float(sol.t[-1]), 'R_end': float(Rs[-1]),
        'f_mid': float(f_static(2.0*l, M))
    }

print("=== 4D Ori Interior Stability Test: M = 10 l, alpha = 0.05, p = 6, v0 = 10 ===")
print(f"{'Metric':<8} {'m_rt':>4} {'r_+/l':>8} {'r_min/r_-':>10} {'m_max/M':>10} {'dm_max/M':>10} {'K_max':>12} {'K_stat_max':>12}")
for name, n, m_r in [("F5_PF", 5, 3), ("F6_PF", 6, 3), ("F7_PF", 7, 3), ("F7_5R", 7, 5)]:
    res = run_ori_shell(name, n, m_r, M=10.0, l=1.0, alpha=0.05, p=6, v0=10.0, v_max=2000.0)
    print(f"{res['name']:<8} {m_r:>4d} {res['r_plus']:>8.4f} {res['r_min_over_rm']:>10.4f} "
          f"{res['m_max_over_M']:>10.4f} {res['dm_max_over_M']:>10.4f} {res['K_max']:>12.4e} {res['K_static_max']:>12.4e}")

print("\n=== Sensitivity Test: Stronger Price-tail Perturbation (alpha = 0.2, p = 4, v0 = 10) ===")
print(f"{'Metric':<8} {'m_rt':>4} {'r_+/l':>8} {'r_min/r_-':>10} {'m_max/M':>10} {'dm_max/M':>10} {'K_max':>12}")
for name, n, m_r in [("F5_PF", 5, 3), ("F6_PF", 6, 3), ("F7_PF", 7, 3), ("F7_5R", 7, 5)]:
    res = run_ori_shell(name, n, m_r, M=10.0, l=1.0, alpha=0.2, p=4, v0=10.0, v_max=2000.0)
    print(f"{res['name']:<8} {m_r:>4d} {res['r_plus']:>8.4f} {res['r_min_over_rm']:>10.4f} "
          f"{res['m_max_over_M']:>10.4f} {res['dm_max_over_M']:>10.4f} {res['K_max']:>12.4e}")
