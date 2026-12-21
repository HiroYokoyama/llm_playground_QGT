"""
Wave 17 Agent 2 — Script 3:
Full AP Fakeon, Pole/KL Sum Rule (>=15 digits), 1-Loop Perturbativity P_raw(Lambda),
and CEMZ Eikonal T_total(b), alpha_total(b) Audit for the best m >= 1 UV-vanishing
continuous 4D causal-set kernel.

First zooms in on m=1, a4 in [-0.05, -0.001] to find the minimum N_neg(rho_cut),
then runs the complete high-precision audit on `m=1, a4=-0.01` (and compares key
metrics against minimal `m=2` and Wave 16 `Gauss-tau K=5 c4=+0.2`).
"""

import mpmath as mp
import numpy as np
import scipy.special as sp
from scipy import integrate

mp.mp.dps = 40


def build_I_repr(k_max):
    e = {1: ({}, mp.mpf(1))}
    for n in range(1, k_max + 2):
        p_prev, c_prev = e[n]
        p_new = {pw: -val / n for pw, val in p_prev.items()}
        p_new[-n] = p_new.get(-n, mp.mpf(0)) + mp.mpf(1) / n
        e[n + 1] = (p_new, -c_prev / n)
    I_repr = {}
    for k in range(k_max + 1):
        p_tot, q_tot = {}, {}
        for j in range(k + 1):
            mult = mp.binomial(k, j) * (mp.mpf(-1) ** (k - j))
            p_e, c_e = e[k + 2 - j]
            for pw, val in p_e.items():
                p_tot[pw + (k - j)] = p_tot.get(pw + (k - j), mp.mpf(0)) + mult * val
            q_tot[k - j] = q_tot.get(k - j, mp.mpf(0)) + mult * c_e
        I_repr[k] = (p_tot, q_tot)
    return I_repr


def solve_coeffs(m, a4=None):
    s_list = [mp.mpf('0.5'), mp.mpf('1.0'), mp.mpf('1.5')]
    A = mp.matrix(3, 3)
    b = mp.matrix(3, 1)
    for i, s in enumerate(s_list):
        rhs = mp.gamma(2 * s + m)
        if a4 is not None:
            rhs += mp.mpf(a4) * mp.gamma(2 * s + m + 4)
        b[i] = -rhs
        for j in range(3):
            A[i, j] = mp.gamma(2 * s + m + j + 1)
    a123 = mp.lu_solve(A, b)
    tail = [mp.mpf(1), a123[0], a123[1], a123[2]]
    if a4 is not None:
        tail.append(mp.mpf(a4))
    return [mp.mpf(0)] * m + tail


def build_PQ(coeffs, I_repr):
    c0 = -mp.mpf(4) * sum(
        c * mp.gamma(2 + k) * mp.digamma(2 + k) for k, c in enumerate(coeffs) if c != 0
    ) / 32
    slope = mp.mpf(4) * sum(
        c * mp.gamma(3 + k) * mp.digamma(3 + k) for k, c in enumerate(coeffs) if c != 0
    ) / 256
    P = {0: c0 / slope}
    Q = {}
    for k, c in enumerate(coeffs):
        if c == 0:
            continue
        wt = c * mp.factorial(k + 1) / (8 * slope)
        pk, qk = I_repr[k]
        for pw, val in pk.items():
            P[pw] = P.get(pw, mp.mpf(0)) + wt * val
        for pw, val in qk.items():
            Q[pw] = Q.get(pw, mp.mpf(0)) + wt * val
    P = {pw: val for pw, val in P.items() if abs(val) > mp.mpf('1e-30')}
    Q = {pw: val for pw, val in Q.items() if abs(val) > mp.mpf('1e-30')}
    return P, Q, c0, slope


def eval_poly(poly, w):
    return sum(val * (w ** pw) for pw, val in poly.items())


def eval_poly_deriv(poly, w):
    return sum(pw * val * (w ** (pw - 1)) for pw, val in poly.items() if pw != 0)


def eval_F_mp(z, P, Q):
    z = mp.mpc(z)
    if z == 0:
        return mp.mpc(0)
    w = z / 4
    return eval_poly(P, w) + eval_poly(Q, w) * mp.exp(w) * mp.expint(1, w)


def eval_F_prime_mp(z, P, Q):
    z = mp.mpc(z)
    w = z / 4
    pp = eval_poly_deriv(P, w)
    qw = eval_poly(Q, w)
    qp = eval_poly_deriv(Q, w)
    return (pp - qw / w + (qp + qw) * mp.exp(w) * mp.expint(1, w)) / 4


def ReIm_tl_mp(s, P, Q):
    s = mp.mpf(s)
    if s == 0:
        return mp.mpf(0), mp.mpf(0)
    x = s / 4
    w = -x
    px = eval_poly(P, w).real
    qx = eval_poly(Q, w).real
    ex = mp.exp(-x)
    return px - qx * ex * mp.ei(x), -mp.pi * qx * ex


def rho_cut_mp(s, P, Q):
    reF, imF = ReIm_tl_mp(s, P, Q)
    return imF / (mp.pi * (reF**2 + imF**2))


def find_tl_roots(Q, s_max=200.0):
    # Find positive real roots x of Q(-x) = 0 -> s = 4*x
    deg = max(Q.keys())
    min_p = min(Q.keys())
    # Build polynomial in x = -w, factor out x^min_p
    c_list = [float(Q.get(p, 0)) * ((-1.0) ** p) for p in range(deg, min_p - 1, -1)]
    raw_roots = np.roots(c_list)
    real_pos = sorted([r.real for r in raw_roots if abs(r.imag) < 1e-6 and r.real > 1e-6 and 4 * r.real < s_max])
    # Polish in mpmath
    polished = []
    for xr in real_pos:
        xs = mp.findroot(lambda x: eval_poly(Q, -x), mp.mpf(xr), tol=mp.mpf('1e-35'))
        if abs(xs.imag) < mp.mpf('1e-30') and xs.real > 0:
            s_val = 4 * xs.real
            if not any(abs(s_val - r0) < mp.mpf('1e-10') for r0 in polished):
                polished.append(s_val)
    return sorted(polished)


I_repr = build_I_repr(7)

# 1. Zoom in on m=1, a4 in [-0.05, -0.002]
print("=" * 92)
print("1. ZOOM SCAN: m=1, f(tau) = exp(-tau^2) tau^2 (1 + a1 t^2 + a2 t^4 + a3 t^6 + a4 t^8)")
print("=" * 92)
print(f"{'a4':>10} | {'F_inf':>12} | {'G_inf':>12} | {'N_neg(rho)':>12} | {'I_cut':>12}")
print("-" * 68)
for a4_str in ['-0.05', '-0.03', '-0.02', '-0.01', '-0.005', '-0.002']:
    coeffs = solve_coeffs(1, a4=a4_str)
    P, Q, c0, slope = build_PQ(coeffs, I_repr)
    F_inf = float(c0 / slope)
    roots = find_tl_roots(Q)
    edges = [mp.mpf(0), mp.mpf('1'), mp.mpf('3')] + roots + [mp.mpf('40'), mp.mpf('100'), mp.mpf('250')]
    edges = sorted(set(edges))
    I_pos, I_neg = mp.mpf(0), mp.mpf(0)
    for a, b in zip(edges[:-1], edges[1:]):
        seg = mp.quad(lambda s: rho_cut_mp(s, P, Q), [a, b])
        if seg >= 0:
            I_pos += seg
        else:
            I_neg += (-seg)
    n_neg = float(I_neg / (I_pos + I_neg))
    print(f"{a4_str:>10} | {F_inf:+12.6f} | {1/F_inf:+12.6f} | {n_neg:12.6f} | {float(I_pos - I_neg):+12.5f}")

# 2. Full high-precision audit of selected best m>=1 kernel:
#    `m=1, a4=-0.01` (lowest N_neg(rho_cut) with moderate, well-conditioned pole!)
#    AND exact comparison with minimal `m=2` (F_inf = 1, G_inf = 1).
def run_full_audit(name, m, a4):
    print("\n" + "=" * 92)
    print(f"FULL WAVE 17 AUDIT: {name}")
    print("=" * 92)
    coeffs = solve_coeffs(m, a4=a4)
    P, Q, c0, slope = build_PQ(coeffs, I_repr)
    F_inf = c0 / slope
    G_inf = 1 / F_inf

    print("Exact kernel coefficients (c_k for tau^(2k) * exp(-tau^2)):")
    for k, c in enumerate(coeffs):
        if c != 0:
            print(f"  c_{k} = {mp.nstr(c, 18)}")
    print(f"  F_inf = lim_|z|->inf F(z) = {mp.nstr(F_inf, 20)}")
    print(f"  G_inf = lim_|z|->inf G(z) = {mp.nstr(G_inf, 20)}")
    print(f"  F'(0) check = {mp.nstr(eval_F_prime_mp(mp.mpf('1e-22'), P, Q).real, 20)}")

    # Timelike cut roots
    s_roots = find_tl_roots(Q)
    print(f"  Timelike cut Im F = 0 roots (s > 0): {[float(r) for r in s_roots]}")

    # Build fast numpy evaluator
    p_items = [(pw, float(val)) for pw, val in P.items()]
    q_items = [(pw, float(val)) for pw, val in Q.items()]

    def F_np(z_arr):
        w = z_arr / 4.0
        pv = sum(val * (w ** pw) for pw, val in p_items)
        qv = sum(val * (w ** pw) for pw, val in q_items)
        out = np.empty_like(w, dtype=np.complex128)
        ml = np.abs(w) < 60.0
        if np.any(ml):
            out[ml] = pv[ml] + qv[ml] * np.exp(w[ml]) * sp.exp1(w[ml])
        for idx in np.where(~ml)[0]:
            out[idx] = complex(eval_F_mp(z_arr[idx], P, Q))
        return out

    # Dense grid scan in UHP |z| <= 200
    rs = np.geomspace(0.02, 200.0, 180)
    alphas = np.linspace(0.002, 0.999, 180)
    R, A = np.meshgrid(rs, alphas)
    Z = R * np.exp(1j * np.pi * A)
    absF = np.abs(F_np(Z.ravel())).reshape(Z.shape)
    guesses = []
    for i in range(1, len(alphas) - 1):
        for j in range(1, len(rs) - 1):
            v = absF[i, j]
            if v == np.min(absF[i-1:i+2, j-1:j+2]) and v < 1.0:
                guesses.append((float(rs[j]), float(alphas[i])))

    poles = []
    for r0, al0 in guesses:
        z0 = r0 * mp.expj(mp.pi * al0)
        zs = mp.findroot(lambda z: eval_F_mp(z, P, Q), z0, tol=mp.mpf('1e-35'), maxsteps=80)
        if abs(eval_F_mp(zs, P, Q)) < mp.mpf('1e-28') and zs.imag > 0 and abs(zs) <= 200:
            if not any(abs(zs - p) < mp.mpf('1e-10') for p in poles):
                poles.append(zs)

    # Winding number check in [0.01, 200]
    def darg(vals):
        return float(np.sum(np.angle(vals[1:] / vals[:-1])))

    seg1 = np.geomspace(0.01, 200.0, 200).astype(complex)
    seg2 = 200.0 * np.exp(1j * np.linspace(0.0, np.pi, 500))
    s_cut = np.geomspace(200.0, 0.01, 1000)
    f_cut = np.array([complex(*ReIm_tl_mp(s, P, Q)) for s in s_cut], dtype=np.complex128)
    seg4 = 0.01 * np.exp(1j * np.linspace(np.pi, 0.0, 200))
    winding = (darg(F_np(seg1)) + darg(F_np(seg2)) + darg(f_cut) + darg(F_np(seg4))) / (2 * np.pi)
    print(f"  Argument Principle winding (UHP, |z| in [0.01, 200]): N_zeros = {winding:+.8f}")
    print(f"  Polished UHP poles found: {len(poles)}")

    sum_2ReR = mp.mpf(0)
    sum_2ReR_over_z = mp.mpf(0)
    pole_data = []
    for p in poles:
        fp = eval_F_prime_mp(p, P, Q)
        Rp = 1 / fp
        sum_2ReR += 2 * Rp.real
        sum_2ReR_over_z += 2 * (Rp / p).real
        pole_data.append((p, Rp))
        print(f"    zeta     = {mp.nstr(p.real, 22)} + i {mp.nstr(p.imag, 22)}")
        print(f"    |zeta|   = {mp.nstr(abs(p), 22)},  m_LW = sqrt(|zeta|) = {mp.nstr(mp.sqrt(abs(p)), 18)}")
        print(f"    alpha/pi = {mp.nstr(mp.arg(p)/mp.pi, 20)}")
        print(f"    R        = {mp.nstr(Rp.real, 22)} + i {mp.nstr(Rp.imag, 22)}")
        print(f"    2 Re(R)  = {mp.nstr(2 * Rp.real, 22)}")

    # High-precision KL sum rule closure
    edges = sorted(set([mp.mpf(0), mp.mpf('0.5'), mp.mpf('1.5'), mp.mpf('4')] + s_roots +
                       [mp.mpf('30'), mp.mpf('60'), mp.mpf('110'), mp.mpf('200'), mp.mpf('360')]))
    I_cut, I_pos, I_neg, I_m1 = mp.mpf(0), mp.mpf(0), mp.mpf(0), mp.mpf(0)
    for a, b in zip(edges[:-1], edges[1:]):
        seg = mp.quad(lambda s: rho_cut_mp(s, P, Q), [a, b])
        I_cut += seg
        if seg >= 0:
            I_pos += seg
        else:
            I_neg += (-seg)
        I_m1 += mp.quad(lambda s: rho_cut_mp(s, P, Q) / s if s > 0 else 0, [a, b])

    kl_res = 1 + sum_2ReR + I_cut
    eps_z = mp.mpf('1e-14')
    lhs_z0 = (1 / eval_F_mp(eps_z, P, Q) - 1 / eps_z).real
    rhs_z0 = G_inf - sum_2ReR_over_z + I_m1
    print(f"\n  KL Sum Rule Closure (rho_cut(360) = {mp.nstr(rho_cut_mp(360, P, Q), 4)}):")
    print(f"    1 + sum 2Re(R) + I_cut = {mp.nstr(kl_res, 10)}")
    print(f"    I_pos = {mp.nstr(I_pos, 16)}, I_neg = {mp.nstr(I_neg, 16)}")
    print(f"    N_neg(rho_cut) EXACT   = {mp.nstr(I_neg / (I_pos + I_neg), 12)}")
    print(f"    O(z^0) sum rule resid  = {mp.nstr(lhs_z0 - rhs_z0, 8)}")

    # 1-Loop Perturbativity P_raw(Lambda) calibrated vs Wave 13 M=3 (1.4712)
    z_LW = float(abs(poles[0]))
    m_LW = np.sqrt(z_LW)
    I_m3_ref = integrate.quad(lambda z: (z / (z * (1.0 + (z / z_LW)**3)))**2, 0.0, 1e4)[0]
    print(f"\n  1-Loop Perturbativity P_raw(Lambda) (calibrated vs Wave 13 M=3 = 1.4712; M=6 = 0.0797):")
    print(f"    {'Lambda/m_LW':>11} | {'z_max':>10} | {'I_2p/I_EH':>11} | {'I_2p/I_M3':>11} | {'P_raw_scaled':>13}")
    for r_lam in [1.0, 2.0, 5.0, 10.0, 20.0]:
        zm = (r_lam * m_LW) ** 2
        i2 = integrate.quad(lambda z: (z / float(eval_F_mp(z, P, Q).real))**2, 0.0, zm, limit=200)[0]
        p_sc = 1.4712 * (i2 / I_m3_ref)
        print(f"    {r_lam:11.1f} | {zm:10.1f} | {i2/zm:11.4f} | {i2/I_m3_ref:11.4f} | {p_sc:13.4f}")

    # CEMZ Eikonal T_total(b) & alpha_total(b) on b in [0.02, 5.0]
    b_IR = 10.0
    b_grid = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    # Gauss-Legendre quadrature on exact cut intervals
    q_edges = [0.0, 0.05, 0.3, 1.0, 3.0] + [float(r) for r in s_roots] + [40.0, 80.0, 160.0]
    q_edges = sorted(set(q_edges))
    pts, wts = np.polynomial.legendre.leggauss(48)
    s_all, w_all = [], []
    for e0, e1 in zip(q_edges[:-1], q_edges[1:]):
        s_all.append(0.5 * (e0 + e1) + 0.5 * (e1 - e0) * pts)
        w_all.append(0.5 * (e1 - e0) * wts)
    s_q = np.concatenate(s_all)
    w_q = np.concatenate(w_all)
    rho_q = np.array([float(rho_cut_mp(s, P, Q)) for s in s_q])
    sqrt_s_q = np.sqrt(s_q)
    print(f"\n  CEMZ Eikonal Check: quad I_cut = {np.sum(rho_q * w_q):.10f} vs exact {float(I_cut):.10f}")
    print(f"    {'b':>6} | {'T_GR(b)':>10} | {'T_LW(b)':>10} | {'T_poles':>10} | {'T_cut':>10} | {'T_total':>10} | {'a_poles':>10} | {'a_total':>10}")
    print("    " + "-" * 94)
    rows = []
    for b in b_grid:
        T_gr = np.log(b_IR / b) / (2 * np.pi)
        T_lw = sum((complex(Rp) * sp.kv(0, complex(mp.sqrt(-p)) * b)).real / np.pi for p, Rp in pole_data)
        T_poles = T_gr + T_lw
        T_cut = np.sum(rho_q * sp.kv(0, sqrt_s_q * b) * w_q) / (2 * np.pi)
        T_tot = T_poles + T_cut
        a_gr = 1.0 / (2 * np.pi * b)
        a_lw = sum((complex(Rp) * complex(mp.sqrt(-p)) * sp.kv(1, complex(mp.sqrt(-p)) * b)).real / np.pi for p, Rp in pole_data)
        a_poles = a_gr + a_lw
        a_cut = np.sum(sqrt_s_q * rho_q * sp.kv(1, sqrt_s_q * b) * w_q) / (2 * np.pi)
        a_tot = a_poles + a_cut
        rows.append((b, T_poles, T_tot, a_poles, a_tot))
        print(f"    {b:6.2f} | {T_gr:+10.5f} | {T_lw:+10.5f} | {T_poles:+10.5f} | {T_cut:+10.5f} | {T_tot:+10.5f} | {a_poles:+10.5f} | {a_tot:+10.5f}")

    # Direct Hankel cross-check of alpha_total at b = 0.2 and b = 1.0
    for b_chk, idx in [(0.2, 3), (1.0, 7)]:
        def integ(q):
            g_sub = float((1 / eval_F_mp(q**2, P, Q)).real - G_inf)
            return (q**2 / (2 * np.pi)) * sp.j1(q * b_chk) * g_sub
        a_dir, _ = integrate.quad(integ, 0.0, 120.0, limit=300, epsabs=1e-7, epsrel=1e-6)
        print(f"    Hankel cross-check alpha_total(b={b_chk:.1f}): KL={rows[idx][4]:+.6f}, Direct={a_dir:+.6f}, diff={rows[idx][4]-a_dir:+.2e}")

    print(f"  Causality summary: min T_poles={min(r[1] for r in rows):+.5f}, min T_total={min(r[2] for r in rows):+.5f}, min a_poles={min(r[3] for r in rows):+.5f}, min a_total={min(r[4] for r in rows):+.5f}")


run_full_audit("Minimal m=2: exp(-tau^2) * tau^4 * P_3(tau^2)", m=2, a4=None)
run_full_audit("Best m=1 (a4=-0.01): exp(-tau^2) * tau^2 * (1 + a1 t^2 + a2 t^4 + a3 t^6 - 0.01 t^8)", m=1, a4='-0.01')
