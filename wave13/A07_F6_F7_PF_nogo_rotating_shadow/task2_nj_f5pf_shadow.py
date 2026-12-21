import numpy as np
from scipy.optimize import brentq

# =========================================================================
# Rotating Newman-Janis (Azreg-Ainou) extension of F_5^PF(r)  (M = 1 units)
# =========================================================================
def D5_pf(r, l):
    return (r**5
            + (12.0 * l**2 - 10.0 * l**3) * r**2
            + (15.0 * l**4 - 16.0 * l**3) * r
            + (6.0 * l**4 - 6.0 * l**5))

def dD5_pf(r, l):
    return (5.0 * r**4
            + 2.0 * (12.0 * l**2 - 10.0 * l**3) * r
            + (15.0 * l**4 - 16.0 * l**3))

def M_eff(r, l):
    return (r**5) / D5_pf(r, l)

def Delta_fn(r, a, l):
    return r**2 + a**2 - 2.0 * (r**6) / D5_pf(r, l)

def dDelta_fn(r, a, l):
    D = D5_pf(r, l)
    dD = dD5_pf(r, l)
    return 2.0 * r - 2.0 * (6.0 * r**5 * D - r**6 * dD) / (D**2)

def find_outer_horizon(a, l):
    """Return largest positive real root of Delta(r, a, l) = 0, or None if no horizon."""
    rs = np.linspace(max(1e-4, 0.99 * l), 2.5, 4000)
    ds = Delta_fn(rs, a, l)
    # Check minimum of Delta on [l, 2.5]
    if np.min(ds) > 0:
        return None
    # Find rightmost sign change
    idx = np.where(np.diff(np.sign(ds)) != 0)[0]
    if len(idx) == 0:
        return None
    i = idx[-1]
    return float(brentq(lambda x: Delta_fn(x, a, l), rs[i], rs[i+1]))

def find_a_max(l):
    """
    Exact extremal spin bound a_max(l/M) where Delta(r) = 0 and Delta'(r) = 0 simultaneously.
    Equivalently: a^2 = 2 r^6 / D5(r) - r^2 = -r^2 f_5^PF(r), maximized over r in [l, r_+(0, l)]!
    """
    if l <= 0.0:
        return 1.0, 1.0
    if l >= 0.8:
        return 0.0, l
    # Maximize g(r) = -r^2 * f_5^PF(r) = 2*r^6/D5(r) - r^2 for r >= l
    rs = np.linspace(l, 2.0, 20000)
    g = 2.0 * rs**6 / D5_pf(rs, l) - rs**2
    idx = int(np.argmax(g))
    # Refine around idx with golden-section / scipy minimize_scalar
    from scipy.optimize import minimize_scalar
    r_lo = rs[max(0, idx - 5)]
    r_hi = rs[min(len(rs) - 1, idx + 5)]
    opt = minimize_scalar(lambda x: -(2.0 * x**6 / D5_pf(x, l) - x**2),
                          bounds=(r_lo, r_hi), method='bounded', options={'xatol': 1e-12})
    a2_max = -float(opt.fun)
    r_ext = float(opt.x)
    return (np.sqrt(max(0.0, a2_max)), r_ext)

def compute_shadow(a, l, inc_deg):
    """
    Exact parametric shadow contour (x_sh, y_sh) in observer celestial coordinates.
    Returns dict with D_x, D_y, D_avg=sqrt(D_x*D_y), D_area, Delta_C, r_p_min, r_p_max, or None if invalid.
    """
    inc = np.deg2rad(inc_deg)
    sin_i = np.sin(inc)
    cos_i = np.cos(inc)
    cot_i = cos_i / sin_i

    if a < 1e-10:
        # Static spherically symmetric: photon sphere solves r f'(r) = 2 f(r) <=> r Delta' = 4 Delta
        r_h = find_outer_horizon(0.0, l)
        if r_h is None:
            return None
        def ps_eq(r):
            return r * dDelta_fn(r, 0.0, l) - 4.0 * Delta_fn(r, 0.0, l)
        rs = np.linspace(r_h * 1.001, 5.0, 4000)
        vals = ps_eq(rs)
        idx = np.where(np.diff(np.sign(vals)) != 0)[0]
        if len(idx) == 0:
            return None
        rp = float(brentq(ps_eq, rs[idx[-1]], rs[idx[-1]+1]))
        R_sh = float(rp / np.sqrt(Delta_fn(rp, 0.0, l) / rp**2))
        return {
            'D_x': 2.0 * R_sh, 'D_y': 2.0 * R_sh,
            'D_avg': 2.0 * R_sh, 'D_area': 2.0 * R_sh,
            'Delta_C': 0.0, 'oblateness': 0.0,
            'r_p_min': rp, 'r_p_max': rp
        }

    r_h = find_outer_horizon(a, l)
    if r_h is None:
        return None

    # Sample photon orbit radii r_p above r_h and find where y^2(r_p) >= 0
    def xi_eta_y2(r):
        D = Delta_fn(r, a, l)
        dD = dDelta_fn(r, a, l)
        if abs(dD) < 1e-15:
            return np.nan, np.nan, -1.0
        xi = ((r**2 + a**2) * dD - 4.0 * r * D) / (a * dD)
        eta = (r**2 * (16.0 * a**2 * D - (r * dD - 4.0 * D)**2)) / (a**2 * dD**2)
        y2 = eta + a**2 * cos_i**2 - (xi * cot_i)**2
        return xi, eta, y2

    rs = np.linspace(r_h * 1.0001, 5.0, 12000)
    y2s = np.array([xi_eta_y2(rv)[2] for rv in rs])
    valid_mask = y2s >= 0.0
    if not np.any(valid_mask):
        return None
    # Take the contiguous valid interval
    i_start = int(np.argmax(valid_mask))
    i_end = len(valid_mask) - 1 - int(np.argmax(valid_mask[::-1]))
    # Refine boundaries with brentq
    if i_start > 0:
        r_lo = float(brentq(lambda r: xi_eta_y2(r)[2], rs[i_start - 1], rs[i_start]))
    else:
        r_lo = float(rs[i_start])
    if i_end < len(rs) - 1:
        r_hi = float(brentq(lambda r: xi_eta_y2(r)[2], rs[i_end], rs[i_end + 1]))
    else:
        r_hi = float(rs[i_end])

    # Fine grid on [r_lo, r_hi] using cosine clustering for sharp endpoints
    u = np.linspace(0.0, np.pi, 1000)
    rp_grid = 0.5 * (r_lo + r_hi) - 0.5 * (r_hi - r_lo) * np.cos(u)
    xs = []
    ys = []
    for rv in rp_grid:
        xi, eta, y2 = xi_eta_y2(rv)
        xs.append(-xi / sin_i)
        ys.append(np.sqrt(max(0.0, y2)))
    xs = np.array(xs)
    ys = np.array(ys)

    D_x = float(np.max(xs) - np.min(xs))
    D_y = float(2.0 * np.max(ys))
    D_avg = float(np.sqrt(D_x * D_y))

    # Area of closed symmetric contour: A = 2 * int_{x_min}^{x_max} y dx
    order = np.argsort(xs)
    area = float(2.0 * np.trapezoid(ys[order], xs[order]))
    D_area = float(2.0 * np.sqrt(max(0.0, area) / np.pi))

    # Circularity Delta C (RMS deviation from mean radius around centroid (x_c, 0))
    x_c = 0.5 * (float(np.min(xs)) + float(np.max(xs)))
    R_upper = np.sqrt((xs - x_c)**2 + ys**2)
    phi_upper = np.arctan2(ys, xs - x_c)
    # Sort by phi from 0 to pi
    pord = np.argsort(phi_upper)
    phi_u = phi_upper[pord]
    R_u = R_upper[pord]
    R_bar = float(np.trapezoid(R_u, phi_u) / np.pi)
    var_R = float(np.trapezoid((R_u - R_bar)**2, phi_u) / np.pi)
    Delta_C = float(2.0 * np.sqrt(max(0.0, var_R)) / R_bar)
    oblateness = float(abs(1.0 - D_x / D_y))

    return {
        'D_x': D_x, 'D_y': D_y, 'D_avg': D_avg, 'D_area': D_area,
        'Delta_C': Delta_C, 'oblateness': oblateness,
        'r_p_min': r_lo, 'r_p_max': r_hi, 'x_c': x_c
    }

# 1. Exact extremal spin curve a_max(l/M)
print("=== 1. Exact Extremal Spin Bound a_max(l/M) for Rotating NJ F_5^PF ===")
print(f"{'l/M':>8} {'a_max/M':>10} {'r_ext/M':>10}")
l_scan = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8]
a_max_map = {}
for lv in l_scan:
    am, rext = find_a_max(lv)
    a_max_map[lv] = am
    print(f"{lv:>8.2f} {am:>10.6f} {rext:>10.6f}")

# 2. Kerr reference shadow table
D_Schw = 6.0 * np.sqrt(3.0)
print(f"\nSchwarzschild exact D_Schw/M = 6*sqrt(3) = {D_Schw:.6f}")
spins = [0.0, 0.5, 0.7, 0.9, 0.99]
kerr_ref = {}
for inc_deg, tag in [(17, "M87*"), (50, "SgrA*")]:
    print(f"\n=== 2. Kerr Reference (l/M = 0) at i = {inc_deg} deg ({tag}) ===")
    print(f"{'a/M':>6} {'D_x/M':>9} {'D_y/M':>9} {'D_avg/M':>9} {'D_area/M':>9} {'Delta_C':>9} {'d_Schw%':>9}")
    for av in spins:
        sh = compute_shadow(av, 0.0, inc_deg)
        kerr_ref[(av, inc_deg)] = sh
        d_sw = 100.0 * (sh['D_avg'] / D_Schw - 1.0)
        print(f"{av:>6.2f} {sh['D_x']:>9.5f} {sh['D_y']:>9.5f} {sh['D_avg']:>9.5f} "
              f"{sh['D_area']:>9.5f} {sh['Delta_C']:>9.5f} {d_sw:>+9.3f}")

# 3. Rotating NJ F_5^PF Shadow Table across (a/M, l/M)
ls_table = [0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]
for inc_deg, tag in [(17, "M87*"), (50, "SgrA*")]:
    print(f"\n=== 3. Rotating NJ F_5^PF Shadow at i = {inc_deg} deg ({tag}) ===")
    print(f"{'a/M':>5} {'l/M':>5} {'D_x/M':>8} {'D_y/M':>8} {'D_avg/M':>8} {'d_Kerr%':>9} {'d_Schw%':>9} {'Delta_C':>8} {'EHT_status':<20}")
    for av in spins:
        D_kerr = kerr_ref[(av, inc_deg)]['D_avg']
        for lv in ls_table:
            if av > a_max_map.get(lv, find_a_max(lv)[0]) + 1e-12:
                continue
            sh = compute_shadow(av, lv, inc_deg)
            if sh is None:
                continue
            d_kerr = 100.0 * (sh['D_avg'] / D_kerr - 1.0)
            d_schw = 100.0 * (sh['D_avg'] / D_Schw - 1.0)
            # Check EHT 1-sigma bounds
            if inc_deg == 17:
                ok = (abs(d_schw) <= 17.0) and (sh['Delta_C'] <= 0.10)
                status = "OK(M87*)" if ok else "EXCL(M87*)"
            else:
                ok_keck = (-14.0 <= d_schw <= 5.0)
                ok_vlti = (-17.0 <= d_schw <= 1.0)
                if ok_keck and ok_vlti:
                    status = "OK(Keck+VLTI)"
                elif ok_keck:
                    status = "OK(Keck only)"
                elif ok_vlti:
                    status = "OK(VLTI only)"
                else:
                    status = "EXCL(SgrA*)"
            print(f"{av:>5.2f} {lv:>5.2f} {sh['D_x']:>8.4f} {sh['D_y']:>8.4f} {sh['D_avg']:>8.4f} "
                  f"{d_kerr:>+9.3f} {d_schw:>+9.3f} {sh['Delta_C']:>8.5f} {status:<20}")

# 4. Exact boundary l_bound/M where delta_Schw hits -14% (Keck) and -17% (VLTI/M87*) for each spin
print("\n=== 4. Exact EHT Allowed Upper Bound l_max/M vs Spin a/M ===")
print(f"{'a/M':>5} {'a<=a_max->l_h':>14} {'SgrA_Keck(-14%)':>16} {'SgrA_VLTI(-17%)':>16} {'M87*(-17%)':>12}")
for av in spins:
    # Horizon limit l_h where a_max(l_h) = av
    if av == 0.0:
        l_h = 0.8000
    else:
        l_h = float(brentq(lambda x: find_a_max(x)[0] - av, 0.0, 0.7999))
    def find_l_thresh(inc_deg, thresh_pct):
        def fn(lv):
            sh = compute_shadow(av, lv, inc_deg)
            if sh is None:
                return -100.0 - thresh_pct
            return 100.0 * (sh['D_avg'] / D_Schw - 1.0) - thresh_pct
        v0 = fn(0.0)
        v1 = fn(l_h * 0.9999)
        if v1 >= 0:
            return f">{l_h:.4f}(hor)"
        if v0 <= 0:
            return "0.0000"
        return f"{brentq(fn, 0.0, l_h * 0.9999):.4f}"
    lk = find_l_thresh(50, -14.0)
    lv_t = find_l_thresh(50, -17.0)
    lm = find_l_thresh(17, -17.0)
    print(f"{av:>5.2f} {l_h:>14.4f} {lk:>16} {lv_t:>16} {lm:>12}")
