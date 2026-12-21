import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def make_poly_funcs(name, l=1.0):
    if name == "F5_PF":
        n, m_rt = 5, 3
        A_fn = lambda r: (r - l)**3 * (r**2 + 3*l*r + 6*l**2)
        B_fn = lambda r: l**2 * (6*r**2 - 8*l*r + 3*l**2)
    elif name == "F6_PF":
        n, m_rt = 6, 3
        A_fn = lambda r: (r - l)**3 * (r**3 + 3*l*r**2 + 6*l**2*r + 10*l**3)
        B_fn = lambda r: l**3 * (10*r**2 - 15*l*r + 6*l**2)
    elif name == "F7_PF":
        n, m_rt = 7, 3
        A_fn = lambda r: (r - l)**3 * (r**4 + 3*l*r**3 + 6*l**2*r**2 + 10*l**3*r + 15*l**4)
        B_fn = lambda r: l**4 * (15*r**2 - 24*l*r + 10*l**2)
    elif name == "F7_5R":
        n, m_rt = 7, 5
        A_fn = lambda r: (r - l)**5 * (r**2 + 5*l*r + 15*l**2)
        B_fn = lambda r: l**2 * (15*r**4 - 40*l*r**3 + 45*l**2*r**2 - 24*l**3*r + 5*l**4)
    else:
        raise ValueError(name)
    return n, m_rt, A_fn, B_fn

def exact_K(f_fn, r, M):
    h = 1e-5 * max(1.0, abs(r))
    f0 = f_fn(r, M)
    f1 = (f_fn(r + h, M) - f_fn(r - h, M)) / (2.0 * h)
    f2 = (f_fn(r + h, M) - 2.0 * f0 + f_fn(r - h, M)) / (h * h)
    return f2**2 + 4.0 * (f1 / r)**2 + 4.0 * ((1.0 - f0) / (r**2))**2

def run_regular_ori(name, M=10.0, l=1.0, alpha=0.5, p=6, v0=10.0, v_max=5000.0):
    """
    Regularized 4D Ori interior perturbation test:
      f_reg(R, dm) = f_static(R, M) - 2 * dm * R^{n-1} / D_n(R, M)
    This keeps the core regular at R -> 0 (K(0) = 0) while allowing dm > 0 to push R
    past r_- = l (unlike substituting m(v) into D_n which pins r_- = l identically).
    We track:
      - r_min / r_-  (penetration below r_- = l)
      - m_max / M    (peak Misner-Sharp mass ratio)
      - K_max        (peak Kretschmann scalar evaluated on the perturbed profile)
      - K_static_max (peak static Kretschmann scalar inside [0, r_+])
    """
    n, m_rt, A_fn, B_fn = make_poly_funcs(name, l)
    def D_fn(r, m): return A_fn(r) + 2.0 * m * B_fn(r)
    def f_stat(r, m): return 1.0 - 2.0 * m * (r**(n - 1)) / D_fn(r, m)
    def f_reg(r, dm): return f_stat(r, M) - 2.0 * dm * (r**(n - 1)) / D_fn(r, M)

    # Outer horizon r_+
    rs = np.linspace(1.001*l, 2.5*M, 5000)
    fs = np.array([f_stat(rv, M) for rv in rs])
    idx = np.where(np.diff(np.sign(fs)) != 0)[0][0]
    r_plus = brentq(lambda x: f_stat(x, M), rs[idx], rs[idx+1])

    # Static Kretschmann max on [0.01 l, r_+]
    rs_k = np.linspace(0.01*l, r_plus, 2000)
    K_stat_max = float(max(exact_K(f_stat, rv, M) for rv in rs_k))

    # Start just inside r_+ with outgoing shell moving toward r_-
    R0 = 0.5 * (r_plus + l)
    dm0 = 0.0

    def rhs(v, y):
        R, dm = y
        if R < 0.01 * l:
            return [0.0, 0.0]
        fp = f_reg(R, dm)
        L_v = alpha * M * (v / v0)**(-p)
        dR = 0.5 * fp
        # In the regular core, once fp > 0 the ray bounces outward; cap |fp| denominator
        denom = max(abs(fp), 1e-6)
        ddm = L_v / denom
        return [dR, ddm]

    def stop_ev(v, y):
        # Stop if R drops below 0.02*l
        return y[0] - 0.02 * l
    stop_ev.terminal = True
    stop_ev.direction = -1

    sol = solve_ivp(rhs, (v0, v_max), [R0, dm0], method='Radau',
                    rtol=1e-9, atol=1e-11, max_step=1.0, events=stop_ev)
    Rs = sol.y[0]
    dms = sol.y[1]
    r_min = float(np.min(Rs))
    m_max = float(M + np.max(dms))
    # Compute exact K at each point for f_reg(r, dm_i)
    Ks = [exact_K(lambda r, m=dm_i: f_reg(r, m), R_i, M) for R_i, dm_i in zip(Rs, dms)]
    K_max = float(np.max(Ks))
    # Also report static K evaluated at r_min
    return {
        'name': name, 'n': n, 'm_rt': m_rt, 'r_plus': r_plus,
        'r_min_over_rm': r_min / l, 'm_max_over_M': m_max / M,
        'K_max': K_max, 'K_stat_max': K_stat_max,
        'R_end': float(Rs[-1]), 'v_end': float(sol.t[-1]),
        'bounce': float(Rs[-1]) > r_min * 1.001
    }

for alpha, p in [(0.1, 6), (0.5, 6), (1.0, 4)]:
    print(f"\n=== Regularized 4D Ori Test (M=10 l, alpha={alpha}, p={p}, v_max=5000) ===")
    print(f"{'Metric':<8} {'n':>2} {'m':>2} {'r_+/l':>8} {'r_min/r_-':>10} {'m_max/M':>10} {'K_max':>12} {'K_stat_max':>12} {'bounce':>7}")
    for name in ["F5_PF", "F6_PF", "F7_PF", "F7_5R"]:
        res = run_regular_ori(name, M=10.0, l=1.0, alpha=alpha, p=p, v0=10.0, v_max=5000.0)
        print(f"{res['name']:<8} {res['n']:>2d} {res['m_rt']:>2d} {res['r_plus']:>8.4f} "
              f"{res['r_min_over_rm']:>10.4f} {res['m_max_over_M']:>10.4f} {res['K_max']:>12.4e} "
              f"{res['K_stat_max']:>12.4e} {str(res['bounce']):>7}")
