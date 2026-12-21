import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import json

# Planck 2018 + LiteBIRD targets
NS_MIN, NS_MAX = 0.9649 - 0.0042, 0.9649 + 0.0042  # [0.9607, 0.9691]
R_MAX_PLANCK = 0.036
R_MIN_LB_1 = 0.001   # LiteBIRD 1-sigma sensitivity / baseline detectability
R_MIN_LB_3 = 0.003   # LiteBIRD ~3-sigma detection threshold
A_S_OBS = 2.10e-9
N_E_TARGET = 55.0

# ---------------------------------------------------------------------------
# Model definitions in dimensionless x = R / M_St^2, f_tilde(x) = f(R) / M_St^2
# ---------------------------------------------------------------------------

def make_pade21(cp):
    """f(x) = x + x^2 / (6 (1 + cp * x))
    Algebraically identical to Padé [1/1] in f(R)/R: x*(1 + (cp + 1/6)*x)/(1 + cp*x).
    """
    def f(x):
        return x + x**2 / (6.0 * (1.0 + cp * x))
    def fp(x):
        return 1.0 + x * (2.0 + cp * x) / (6.0 * (1.0 + cp * x)**2)
    def fpp(x):
        return 1.0 / (3.0 * (1.0 + cp * x)**3)
    def fppp(x):
        return -cp / (1.0 + cp * x)**4
    def gamma3():
        return fppp(0.0) / 6.0  # = -cp / 6
    def x_pole():
        return -1.0 / cp if cp != 0 else np.inf
    return {"name": f"Pade21(cp={cp:.4e})", "f": f, "fp": fp, "fpp": fpp, "fppp": fppp,
            "gamma3": gamma3(), "x_pole": x_pole()}

def make_pade31_coeff11(a1, cp):
    """Padé [1/1] for the R^2 coefficient:
    f(x) = x + (x^2 / 6) * (1 + a1 * x) / (1 + cp * x)
    Note: Taylor series gives gamma_3^eff = (a1 - cp) / 6.
    """
    d = a1 - cp
    def f(x):
        return x + (x**2 / 6.0) * (1.0 + a1 * x) / (1.0 + cp * x)
    def fp(x):
        # d/dx [x^2(1+a1 x)/(6(1+cp x))]
        num = (2*x + 3*a1*x**2)*(1 + cp*x) - cp*(x**2 + a1*x**3)
        return 1.0 + num / (6.0 * (1.0 + cp * x)**2)
    def fpp(x):
        # Second derivative of x^2(1+a1 x)/(6(1+cp x))
        # Using partial fractions: (1+a1 x)/(1+cp x) = a1/cp + (1 - a1/cp)/(1 + cp x)
        if cp == 0:
            return 1.0/3.0 + a1 * x
        return (a1 / (3.0 * cp)) + (1.0 - a1 / cp) / (3.0 * (1.0 + cp * x)**3)
    def fppp(x):
        if cp == 0:
            return a1
        return (d) / (1.0 + cp * x)**4
    return {"name": f"Pade11Coeff(a1={a1:.3e},cp={cp:.3e})", "f": f, "fp": fp, "fpp": fpp, "fppp": fppp,
            "gamma3": d / 6.0, "x_pole": -1.0/cp if cp != 0 else np.inf}

def make_log_rg(alpha_log, mu_tilde=1.0):
    """f(x) = x + (x^2 / 6) * [1 + alpha_log * ln(1 + x / mu_tilde^2)]"""
    m2 = mu_tilde**2
    def f(x):
        return x + (x**2 / 6.0) * (1.0 + alpha_log * np.log1p(x / m2))
    def fp(x):
        L = np.log1p(x / m2)
        return 1.0 + (x / 3.0) * (1.0 + alpha_log * L) + (alpha_log * x**2) / (6.0 * (m2 + x))
    def fpp(x):
        L = np.log1p(x / m2)
        return (1.0 / 3.0) * (1.0 + alpha_log * L) + (alpha_log * x * (4.0*m2 + 3.0*x)) / (6.0 * (m2 + x)**2)
    def fppp(x):
        return alpha_log * (6.0*m2**2 + 6.0*m2*x + 2.0*x**2) / (6.0 * (m2 + x)**3)
    return {"name": f"LogRG(a={alpha_log:.4e},mu={mu_tilde})", "f": f, "fp": fp, "fpp": fpp, "fppp": fppp,
            "gamma3": alpha_log / (6.0 * m2)}

def make_poly3(gamma3):
    """Wave 9 reference: f(x) = x + x^2/6 + gamma3 * x^3"""
    def f(x):
        return x + x**2 / 6.0 + gamma3 * x**3
    def fp(x):
        return 1.0 + x / 3.0 + 3.0 * gamma3 * x**2
    def fpp(x):
        return 1.0 / 3.0 + 6.0 * gamma3 * x
    def fppp(x):
        return 6.0 * gamma3
    return {"name": f"Poly3(g3={gamma3:.4e})", "f": f, "fp": fp, "fpp": fpp, "fppp": fppp,
            "gamma3": gamma3}

# ---------------------------------------------------------------------------
# Einstein frame functions (in units where M_Pl = 1, V normalized by M_St^2)
# ---------------------------------------------------------------------------

def ef_funcs(m):
    f, fp, fpp = m["f"], m["fp"], m["fpp"]
    def phi(x):
        return np.sqrt(1.5) * np.log(fp(x))
    def dphi_dx(x):
        return np.sqrt(1.5) * fpp(x) / fp(x)
    def V(x):
        return (x * fp(x) - f(x)) / (2.0 * fp(x)**2)
    def Vp(x):
        # dV/dphi
        return (2.0 * f(x) - x * fp(x)) / (np.sqrt(6.0) * fp(x)**2)
    def Vpp(x):
        # d^2V/dphi^2
        fx, fpx, fppx = f(x), fp(x), fpp(x)
        return (fpx**2 + x * fpx * fppx - 4.0 * fx * fppx) / (3.0 * fpx**2 * fppx)
    def eps_V(x):
        vx, vpx = V(x), Vp(x)
        if vx <= 0:
            return np.nan
        return 0.5 * (vpx / vx)**2
    def eta_V(x):
        vx, vppx = V(x), Vpp(x)
        if vx <= 0:
            return np.nan
        return vppx / vx
    def dN_dx(x):
        # dN/dx = (V / V_phi) * (dphi/dx)
        return (V(x) / Vp(x)) * dphi_dx(x)
    return phi, dphi_dx, V, Vp, Vpp, eps_V, eta_V, dN_dx

# Verify analytical derivatives vs finite differences
def verify_derivatives():
    models = [make_pade21(0.01), make_log_rg(0.01, 1.0), make_log_rg(-0.005, 1.0), make_pade31_coeff11(0.02, 0.01)]
    x0 = 5.0
    h = 1e-6
    for m in models:
        phi, dphi_dx, V, Vp, Vpp, _, _, _ = ef_funcs(m)
        fp_fd = (m["f"](x0+h) - m["f"](x0-h)) / (2*h)
        fpp_fd = (m["fp"](x0+h) - m["fp"](x0-h)) / (2*h)
        fppp_fd = (m["fpp"](x0+h) - m["fpp"](x0-h)) / (2*h)
        vp_fd = (V(x0+h) - V(x0-h)) / (phi(x0+h) - phi(x0-h))
        vpp_fd = (Vp(x0+h) - Vp(x0-h)) / (phi(x0+h) - phi(x0-h))
        assert np.isclose(m["fp"](x0), fp_fd, rtol=1e-7), f"fp mismatch {m['name']}"
        assert np.isclose(m["fpp"](x0), fpp_fd, rtol=1e-6), f"fpp mismatch {m['name']}"
        assert np.isclose(m["fppp"](x0), fppp_fd, rtol=1e-5), f"fppp mismatch {m['name']}"
        assert np.isclose(Vp(x0), vp_fd, rtol=1e-6), f"Vp mismatch {m['name']}"
        assert np.isclose(Vpp(x0), vpp_fd, rtol=1e-5), f"Vpp mismatch {m['name']}"
    print("Derivative verification PASSED for all models (rtol <= 1e-5).")

# ---------------------------------------------------------------------------
# Ghost/tachyon check on [0, x_max]
# ---------------------------------------------------------------------------
def check_stability(m, x_max=20.0, n_pts=4000):
    xs = np.linspace(0.0, x_max, n_pts)
    fps = m["fp"](xs)
    fpps = m["fpp"](xs)
    min_fp = float(np.min(fps))
    min_fpp = float(np.min(fpps))
    # Find first zero of f'' or f' if negative
    x_ghost = None
    if min_fpp <= 0:
        idx = np.where(fpps <= 0)[0][0]
        x_ghost = float(xs[idx])
    x_tach = None
    if min_fp <= 0:
        idx = np.where(fps <= 0)[0][0]
        x_tach = float(xs[idx])
    return {
        "stable_0_20": (min_fp > 0 and min_fpp > 0),
        "min_fp": min_fp,
        "min_fpp": min_fpp,
        "x_ghost_fpp0": x_ghost,
        "x_tach_fp0": x_tach,
    }

# ---------------------------------------------------------------------------
# Slow-roll solver for N_e = 55
# ---------------------------------------------------------------------------
def solve_slow_roll(m, N_target=N_E_TARGET, x_search_max=5000.0):
    stab = check_stability(m, 20.0)
    phi, dphi_dx, V, Vp, Vpp, eps_V, eta_V, dN_dx = ef_funcs(m)

    # Find safe upper bound where f' > 0, f'' > 0, V > 0
    x_grid = np.geomspace(1e-3, x_search_max, 5000)
    valid = (m["fp"](x_grid) > 0) & (m["fpp"](x_grid) > 0) & (V(x_grid) > 0)
    # Keep only contiguous valid region from 0
    bad_idx = np.where(~valid)[0]
    x_valid_max = float(x_grid[bad_idx[0] - 1]) if len(bad_idx) > 0 else x_search_max

    # Check if there is a hilltop where Vp changes sign from + to -
    xs_hill = np.geomspace(0.5, min(x_valid_max, x_search_max), 4000)
    vps = Vp(xs_hill)
    hill_idx = np.where(vps <= 0)[0]
    x_hill = float(xs_hill[hill_idx[0]]) if len(hill_idx) > 0 else None
    if x_hill is not None:
        # Refine hilltop
        try:
            x_hill = brentq(Vp, xs_hill[hill_idx[0]-1], xs_hill[hill_idx[0]])
        except Exception:
            pass
        x_valid_max = min(x_valid_max, x_hill * 0.999999)

    # Find x_end where eps_V(x) = 1
    xs_end = np.geomspace(0.05, min(x_valid_max, 50.0), 1000)
    eps_vals = np.array([eps_V(x) for x in xs_end])
    # Inflation ends as x decreases from plateau (eps_V crosses 1 from below)
    # Find first index from the right? Better: find crossing where eps_V goes from >1 to <1 as x increases
    below = np.where(eps_vals < 1.0)[0]
    if len(below) == 0:
        return {"ok": False, "reason": "no_slow_roll_region", "stab": stab, "x_hill": x_hill}
    i0 = below[0]
    if i0 == 0:
        return {"ok": False, "reason": "eps_lt_1_at_0", "stab": stab}
    x_end = brentq(lambda x: eps_V(x) - 1.0, xs_end[i0-1], xs_end[i0])

    # Integrate N(x) upward from x_end
    if x_valid_max <= x_end * 1.001:
        return {"ok": False, "reason": "valid_max_below_end", "stab": stab, "x_end": x_end}

    # Build cumulative N using ODE dN/dx = dN_dx(x)
    def ode(x, y):
        return [dN_dx(x)]

    def event_N(x, y):
        return y[0] - N_target
    event_N.terminal = True
    event_N.direction = 1

    # Split at log-spaced grid to avoid missing small features
    x_max_int = min(x_valid_max, x_search_max)
    sol = solve_ivp(ode, [x_end, x_max_int], [0.0], method="RK45",
                    events=event_N, rtol=1e-9, atol=1e-11, max_step=max(0.1, x_max_int/2000.0))

    if len(sol.t_events[0]) == 0:
        return {
            "ok": False,
            "reason": f"N_max={sol.y[0, -1]:.2f} < {N_target}",
            "stab": stab,
            "x_end": x_end,
            "x_hill": x_hill,
            "N_max": float(sol.y[0, -1]),
        }

    x_star = float(sol.t_events[0][0])
    e_star = float(eps_V(x_star))
    et_star = float(eta_V(x_star))
    n_s = 1.0 - 6.0 * e_star + 2.0 * et_star
    r = 16.0 * e_star
    V_star = float(V(x_star))
    # A_s = V_star * (M_St^2) / (24 pi^2 eps_V)  (with M_Pl = 1)
    M_St_over_Mpl = np.sqrt(A_S_OBS * 24.0 * np.pi**2 * e_star / V_star)

    return {
        "ok": True,
        "stab": stab,
        "gamma3_eff": float(m["gamma3"]),
        "x_end": float(x_end),
        "x_star": float(x_star),
        "x_hill": float(x_hill) if x_hill is not None else None,
        "phi_end": float(phi(x_end)),
        "phi_star": float(phi(x_star)),
        "eps_V": e_star,
        "eta_V": et_star,
        "n_s": float(n_s),
        "r": float(r),
        "M_St_Mpl": float(M_St_over_Mpl),
        "V_star_norm": V_star,
        "planck_ok": (NS_MIN <= n_s <= NS_MAX) and (r < R_MAX_PLANCK),
        "litebird_001": (r >= R_MIN_LB_1),
        "litebird_003": (r >= R_MIN_LB_3),
    }

# ---------------------------------------------------------------------------
# Exact Klein-Gordon solver in e-fold time N (integrated in x(N) and phi'(N))
# ---------------------------------------------------------------------------
def solve_exact_kg(m, sr_res, N_target=N_E_TARGET):
    if not sr_res["ok"]:
        return None
    phi, dphi_dx, V, Vp, Vpp, eps_V, eta_V, dN_dx = ef_funcs(m)
    x_star_sr = sr_res["x_star"]
    # Start slightly before slow-roll horizon exit (e.g. N_buffer = 5 e-folds earlier) on SR attractor
    # Actually, start at x_init with phi_N = -Vp/V, wait until N_end - N_target to read observables.
    x_init = x_star_sr * 1.15
    if sr_res["x_hill"] is not None:
        x_init = min(x_init, sr_res["x_hill"] * 0.995)
    # Check x_init valid
    if m["fp"](x_init) <= 0 or m["fpp"](x_init) <= 0 or V(x_init) <= 0:
        x_init = x_star_sr * 1.02

    y0_phi_N = -Vp(x_init) / V(x_init)

    # State: y = [x, phi_N] where phi_N = dphi/dN
    def kg_ode(N, y):
        x, pN = y
        if x <= 1e-8 or m["fp"](x) <= 0 or m["fpp"](x) <= 0:
            return [0.0, 0.0]
        eps_H = 0.5 * pN**2
        dpdx = dphi_dx(x)
        x_N = pN / dpdx
        pN_N = -(3.0 - eps_H) * (pN + Vp(x) / V(x))
        return [x_N, pN_N]

    def event_end(N, y):
        return 0.5 * y[1]**2 - 1.0
    event_end.terminal = True
    event_end.direction = 1

    sol = solve_ivp(kg_ode, [0.0, 120.0], [x_init, y0_phi_N], method="RK45",
                    events=event_end, rtol=1e-9, atol=1e-11, max_step=0.05)

    if len(sol.t_events[0]) == 0:
        return None
    N_end = float(sol.t_events[0][0])
    N_star = N_end - N_target
    if N_star < 0.0:
        return None

    # Interpolate solution at N_star and compute eps_H, eta_H = d ln(eps_H) / dN
    sol_dense = solve_ivp(kg_ode, [0.0, N_end], [x_init, y0_phi_N], method="RK45",
                          dense_output=True, rtol=1e-10, atol=1e-12)
    x_s, pN_s = sol_dense.sol(N_star)
    eps_H = 0.5 * pN_s**2
    # d(eps_H)/dN = pN * dpN/dN
    dpN_dN = -(3.0 - eps_H) * (pN_s + Vp(x_s) / V(x_s))
    eta_H = (pN_s * dpN_dN) / eps_H  # = d ln(eps_H) / dN = 2 * eps_H' / (2 eps_H)
    n_s_kg = 1.0 - 2.0 * eps_H - eta_H
    r_kg = 16.0 * eps_H
    V_s = V(x_s)
    H2_V = 1.0 / (3.0 - eps_H)  # H^2 / (V M_St^2)
    A_s_pref = (H2_V * V_s) / (8.0 * np.pi**2 * eps_H)
    M_St_kg = np.sqrt(A_S_OBS / A_s_pref)
    return {
        "N_end": N_end,
        "N_star": N_star,
        "x_star_kg": float(x_s),
        "eps_H": float(eps_H),
        "eta_H": float(eta_H),
        "n_s_kg": float(n_s_kg),
        "r_kg": float(r_kg),
        "M_St_Mpl_kg": float(M_St_kg),
    }

# ---------------------------------------------------------------------------
# Run main analysis
# ---------------------------------------------------------------------------
def main():
    verify_derivatives()
    print("=" * 95)
    print("WAVE 10 AGENT 2: NON-POLYNOMIAL f(R) RESUMMATION ANALYSIS (N_e = 55)")
    print("=" * 95)

    # 1. Baseline Starobinsky & Wave 9 Poly3
    print("\n--- 0. BASELINES (Starobinsky & Wave 9 Polynomial R+R^2+R^3) ---")
    staro = make_pade21(0.0)
    sr_staro = solve_slow_roll(staro)
    kg_staro = solve_exact_kg(staro, sr_staro)
    print(f"Starobinsky (exact): x*={sr_staro['x_star']:.3f}, n_s(SR)={sr_staro['n_s']:.6f}, r(SR)={sr_staro['r']:.6f}, "
          f"M_St/Mpl={sr_staro['M_St_Mpl']:.4e} | n_s(KG)={kg_staro['n_s_kg']:.6f}, r(KG)={kg_staro['r_kg']:.6f}")

    for g3 in [-2.81e-2, -1.90e-2, -1.0e-3, -3.075e-6, 0.0, 3.075e-6, 1.0e-4]:
        p3 = make_poly3(g3)
        res = solve_slow_roll(p3)
        st = res["stab"]
        xg = f"{st['x_ghost_fpp0']:.3f}" if st["x_ghost_fpp0"] is not None else "None"
        if res["ok"]:
            print(f"Poly3 g3={g3:+.3e}: stable[0,20]={st['stable_0_20']}, x_ghost={xg:>6s}, "
                  f"x*={res['x_star']:.3f}, n_s={res['n_s']:.5f}, r={res['r']:.5f}, Planck={res['planck_ok']}")
        else:
            print(f"Poly3 g3={g3:+.3e}: stable[0,20]={st['stable_0_20']}, x_ghost={xg:>6s}, "
                  f"FAIL ({res['reason']})")

    # 2. Padé [2/1] in f(R) (= Padé [1/1] in f(R)/R): f(x) = x + x^2 / (6(1 + c_p x))
    print("\n--- 1. PADE [2/1] f(x) = x + x^2 / (6 (1 + c_p x)) ---")
    cp_list = [
        -1e-3, -1e-4, 0.0, 1e-6, 1e-5, 1.845e-5, 1e-4, 5e-4, 1e-3, 2e-3, 3e-3,
        4e-3, 5e-3, 7e-3, 1e-2, 2e-2, 5e-2, 0.1686
    ]
    print(f"{'c_p':>10s} | {'gamma3_eff':>11s} | {'stab[0,20]':>10s} | {'x*':>8s} | {'n_s (SR)':>9s} | {'r (SR)':>9s} | {'n_s (KG)':>9s} | {'r (KG)':>9s} | {'M_St/Mpl':>9s} | {'Planck':>6s}")
    print("-" * 112)
    for cp in cp_list:
        m = make_pade21(cp)
        sr = solve_slow_roll(m)
        if sr["ok"]:
            kg = solve_exact_kg(m, sr)
            ns_kg = f"{kg['n_s_kg']:.5f}" if kg else "N/A"
            r_kg = f"{kg['r_kg']:.5f}" if kg else "N/A"
            print(f"{cp:10.3e} | {sr['gamma3_eff']:+11.3e} | {str(sr['stab']['stable_0_20']):>10s} | {sr['x_star']:8.2f} | "
                  f"{sr['n_s']:9.5f} | {sr['r']:9.5f} | {ns_kg:>9s} | {r_kg:>9s} | {sr['M_St_Mpl']:9.3e} | {str(sr['planck_ok']):>6s}")
        else:
            st = sr["stab"]
            print(f"{cp:10.3e} | {m['gamma3']:+11.3e} | {str(st['stable_0_20']):>10s} | {'FAIL':>8s} | {sr['reason']}")

    # Fine scan for exact Planck upper bound on c_p > 0
    cp_scan = np.geomspace(1e-5, 2e-2, 200)
    cp_planck_ok = []
    for cp in cp_scan:
        sr = solve_slow_roll(make_pade21(cp))
        if sr["ok"] and sr["planck_ok"] and sr["stab"]["stable_0_20"]:
            cp_planck_ok.append((cp, sr["n_s"], sr["r"], sr["gamma3_eff"]))
    if cp_planck_ok:
        # Also bisect exact upper bound where n_s = NS_MAX
        cp_lo, cp_hi = cp_planck_ok[-1][0], cp_planck_ok[-1][0] * 1.5
        cp_ns_max = brentq(lambda c: solve_slow_roll(make_pade21(c))["n_s"] - NS_MAX, cp_lo, min(cp_hi, 2e-2))
        sr_edge = solve_slow_roll(make_pade21(cp_ns_max))
        print(f"\nExact Padé [2/1] Planck n_s upper edge (n_s = {NS_MAX:.4f}): c_p = {cp_ns_max:.6e}, "
              f"gamma3_eff = {sr_edge['gamma3_eff']:.6e}, r = {sr_edge['r']:.6f}, x* = {sr_edge['x_star']:.2f}")

    # 3. Padé [1/1] for the R^2 coefficient: f(x) = x + (x^2/6)*(1 + a1*x)/(1 + cp*x)
    # Specifically test matching gamma3_FRG = -2.81e-2 (so a1 - cp = -0.1686), and small variations
    print("\n--- 2. PADE [1/1] ON R^2 COEFFICIENT: f(x) = x + (x^2/6)*(1 + a1*x)/(1 + c_p*x) ---")
    print("Note: a1 = 0 reduces to Padé [2/1] above. Testing representative (a1, c_p) pairs:")
    pairs = [
        (0.0, 0.1686),
        (1e-3, 1e-3 + 1.845e-5),
        (1e-2, 1e-2 + 1.845e-5),
        (0.1, 0.1 + 1.845e-5),
        (1e-2, 1e-2 + 1e-3),
        (0.1, 0.1 + 1e-2),
        (0.1, 0.1 + 0.1686),
        (0.01, 0.0),
    ]
    print(f"{'a1':>9s} | {'c_p':>9s} | {'gamma3_eff':>11s} | {'stab[0,20]':>10s} | {'x*':>8s} | {'n_s (SR)':>9s} | {'r (SR)':>9s} | {'Planck':>6s}")
    print("-" * 92)
    for a1, cp in pairs:
        m = make_pade31_coeff11(a1, cp)
        sr = solve_slow_roll(m)
        if sr["ok"]:
            print(f"{a1:9.3e} | {cp:9.3e} | {sr['gamma3_eff']:+11.3e} | {str(sr['stab']['stable_0_20']):>10s} | "
                  f"{sr['x_star']:8.2f} | {sr['n_s']:9.5f} | {sr['r']:9.5f} | {str(sr['planck_ok']):>6s}")
        else:
            print(f"{a1:9.3e} | {cp:9.3e} | {m['gamma3']:+11.3e} | {str(sr['stab']['stable_0_20']):>10s} | FAIL ({sr['reason']})")

    # 4. Logarithmic RG-improved Starobinsky: f(x) = x + (x^2/6)[1 + alpha_log ln(1 + x/mu_tilde^2)]
    for mu_t in [1.0, 0.1, 10.0]:
        print(f"\n--- 3. LOG RG-IMPROVED STAROBINSKY (mu/M_St = {mu_t}) ---")
        a_list = [-1e-2, -5e-3, -2e-3, -1e-3, -5e-4, -1e-4, 0.0, 1e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2]
        print(f"{'alpha_log':>10s} | {'gamma3_eff':>11s} | {'stab[0,20]':>10s} | {'x*':>8s} | {'x_hill':>8s} | {'n_s (SR)':>9s} | {'r (SR)':>9s} | {'n_s (KG)':>9s} | {'r (KG)':>9s} | {'Planck':>6s}")
        print("-" * 116)
        for a in a_list:
            m = make_log_rg(a, mu_t)
            sr = solve_slow_roll(m)
            if sr["ok"]:
                kg = solve_exact_kg(m, sr) if mu_t == 1.0 and abs(a) in [0.0, 1e-3, 2e-3, 5e-3, 1e-2, -1e-4, -5e-4] else None
                ns_kg = f"{kg['n_s_kg']:.5f}" if kg else "-"
                r_kg = f"{kg['r_kg']:.5f}" if kg else "-"
                xh = f"{sr['x_hill']:.1f}" if sr['x_hill'] is not None else "None"
                print(f"{a:10.3e} | {sr['gamma3_eff']:+11.3e} | {str(sr['stab']['stable_0_20']):>10s} | "
                      f"{sr['x_star']:8.2f} | {xh:>8s} | {sr['n_s']:9.5f} | {sr['r']:9.5f} | {ns_kg:>9s} | {r_kg:>9s} | {str(sr['planck_ok']):>6s}")
            else:
                st = sr["stab"]
                xg = f"{st['x_ghost_fpp0']:.2f}" if st['x_ghost_fpp0'] else "None"
                print(f"{a:10.3e} | {m['gamma3']:+11.3e} | {str(st['stable_0_20']):>10s} | {'FAIL':>8s} | xg={xg} | {sr['reason']}")

    # Exact Planck bounds for LogRG at mu_tilde = 1.0
    print("\n--- 4. EXACT PLANCK + STABILITY + LITEBIRD BOUNDS FOR LOG RG (mu/M_St = 1.0) ---")
    def ns_diff_log(a, target, mu_t=1.0):
        res = solve_slow_roll(make_log_rg(a, mu_t))
        if not res["ok"]:
            return np.nan
        return res["n_s"] - target

    # Upper bound on alpha_log (positive side: n_s drops to NS_MIN)
    a_pos_min = brentq(lambda a: ns_diff_log(a, NS_MIN, 1.0), 0.0, 2e-2)
    sr_pos_min = solve_slow_roll(make_log_rg(a_pos_min, 1.0))
    print(f"Positive alpha_log edge (n_s = {NS_MIN:.4f}): alpha_log = {a_pos_min:+.6e}, "
          f"gamma3_eff = {sr_pos_min['gamma3_eff']:+.6e}, r = {sr_pos_min['r']:.6f}, x* = {sr_pos_min['x_star']:.2f}")

    # Negative bound on alpha_log (negative side: n_s rises to NS_MAX)
    a_neg_max = brentq(lambda a: ns_diff_log(a, NS_MAX, 1.0), -1e-2, -2e-3)
    sr_neg_max = solve_slow_roll(make_log_rg(a_neg_max, 1.0))
    print(f"Negative alpha_log edge (n_s = {NS_MAX:.4f}): alpha_log = {a_neg_max:+.6e}, "
          f"gamma3_eff = {sr_neg_max['gamma3_eff']:+.6e}, r = {sr_neg_max['r']:.6f}, x* = {sr_neg_max['x_star']:.2f}, "
          f"M_St/Mpl = {sr_neg_max['M_St_Mpl']:.4e}, stable[0,20]={sr_neg_max['stab']['stable_0_20']}")

    # Exact negative bound for ghost-freedom on [0, 20]
    a_ghost_20 = brentq(lambda a: make_log_rg(a, 1.0)["fpp"](20.0), -0.5, 0.0)
    print(f"Ghost wall f''(20) = 0 (mu/M_St = 1.0): alpha_log = {a_ghost_20:+.6e}, gamma3_eff = {a_ghost_20/6.0:+.6e}")

    # Also find exact bounds for mu/M_St = 0.1 and 10.0
    for mu_t in [0.1, 10.0]:
        a_pos_edge = brentq(lambda a: ns_diff_log(a, NS_MIN, mu_t), 0.0, 0.05)
        sr_pe = solve_slow_roll(make_log_rg(a_pos_edge, mu_t))
        a_neg_edge = brentq(lambda a: ns_diff_log(a, NS_MAX, mu_t), -1.5e-2, -2e-3)
        sr_ne = solve_slow_roll(make_log_rg(a_neg_edge, mu_t))
        a_g20 = brentq(lambda a: make_log_rg(a, mu_t)["fpp"](20.0), -0.5, 0.0)
        print(f"mu/M_St={mu_t}: Planck alpha_log in [{a_neg_edge:+.4e}, {a_pos_edge:+.4e}], "
              f"gamma3_eff in [{a_neg_edge/(6*mu_t**2):+.4e}, {a_pos_edge/(6*mu_t**2):+.4e}] "
              f"(r in [{sr_pe['r']:.5f}, {sr_ne['r']:.5f}]), ghost wall f''(20)=0 at alpha_log={a_g20:+.4e}")

    # Exact Padé [2/1] bounds (both positive and negative c_p)
    cp_pos_ns_max = brentq(lambda c: solve_slow_roll(make_pade21(c))["n_s"] - NS_MAX, 0.0, 5e-5)
    sr_cp_pos = solve_slow_roll(make_pade21(cp_pos_ns_max))
    cp_neg_ns_min = brentq(lambda c: solve_slow_roll(make_pade21(c))["n_s"] - NS_MIN, -5e-5, 0.0)
    sr_cp_neg = solve_slow_roll(make_pade21(cp_neg_ns_min))
    print(f"\nExact Padé [2/1] Planck n_s bounds (N_e=55, SR):")
    print(f"  Lower c_p edge (n_s = {NS_MIN:.4f}): c_p = {cp_neg_ns_min:+.6e}, gamma3_eff = {sr_cp_neg['gamma3_eff']:+.6e}, "
          f"r = {sr_cp_neg['r']:.6f}, x* = {sr_cp_neg['x_star']:.2f}, M_St/Mpl = {sr_cp_neg['M_St_Mpl']:.4e}, stable[0,20]={sr_cp_neg['stab']['stable_0_20']}")
    print(f"  Upper c_p edge (n_s = {NS_MAX:.4f}): c_p = {cp_pos_ns_max:+.6e}, gamma3_eff = {sr_cp_pos['gamma3_eff']:+.6e}, "
          f"r = {sr_cp_pos['r']:.6f}, x* = {sr_cp_pos['x_star']:.2f}, M_St/Mpl = {sr_cp_pos['M_St_Mpl']:.4e}, stable[0,20]={sr_cp_pos['stab']['stable_0_20']}")
    print(f"  Padé [2/1] pole at x=20: c_p = -0.0500 (for ALL c_p >= 0, f'(x) > 1 and f''(x) > 0 for all x >= 0).")

    # KG verification for Padé [1/1]-coeff matching Wave 9 gamma3_FRG = -2.81e-2
    m_p11_w9 = make_pade31_coeff11(0.1, 0.1 + 0.1686)
    sr_w9 = solve_slow_roll(m_p11_w9)
    kg_w9 = solve_exact_kg(m_p11_w9, sr_w9)
    m_eff_ratio = np.sqrt((0.1 + 0.1686) / 0.1)
    print(f"\nPadé [1/1]-coeff (a1=0.1, c_p=0.2686, gamma3_eff=-2.81e-2) KG check:")
    print(f"  SR: x*={sr_w9['x_star']:.2f}, n_s={sr_w9['n_s']:.6f}, r={sr_w9['r']:.6f}, M_St/Mpl={sr_w9['M_St_Mpl']:.4e}")
    print(f"  KG: x*={kg_w9['x_star_kg']:.2f}, n_s={kg_w9['n_s_kg']:.6f}, r={kg_w9['r_kg']:.6f}, M_St/Mpl={kg_w9['M_St_Mpl_kg']:.4e}")
    print(f"  Effective UV Starobinsky mass M_eff = M_St * sqrt(c_p/a1) = {m_eff_ratio:.4f} * M_St = {m_eff_ratio*sr_w9['M_St_Mpl']:.4e} M_Pl")

if __name__ == "__main__":
    main()
