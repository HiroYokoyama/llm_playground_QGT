import numpy as np
import mpmath as mp
from scipy import integrate, special, optimize

mp.mp.dps = 35

def solve_PM_half_int(M):
    s_list = [mp.mpf(k) / 2 for k in range(-1, M - 1)]
    A = mp.matrix(M + 1, M + 1)
    b = mp.matrix(M + 1, 1)
    for row, s in enumerate(s_list):
        for n in range(M + 1):
            A[row, n] = mp.gamma(n + s + 1)
        b[row] = 0
    for n in range(M + 1):
        A[M, n] = 3 * mp.gamma(n + 1) * mp.digamma(n + 1)
    b[M] = 1
    a = mp.lu_solve(A, b)
    a_list = [a[n] for n in range(M + 1)]
    ell_half = sum(a_list[n] * mp.gamma(n + mp.mpf('1.5')) * mp.digamma(n + mp.mpf('1.5')) for n in range(M + 1))
    C_M = -4 * mp.sqrt(mp.pi) / (3 * mp.sqrt(6) * ell_half)
    return [float(x) for x in a_list], float(C_M)

def make_quad_nodes(n_per_seg=80):
    edges = [0.0, 0.2, 0.6, 1.5, 3.0, 5.5]
    ts, ws = [], []
    xg, wg = np.polynomial.legendre.leggauss(n_per_seg)
    for a, b in zip(edges[:-1], edges[1:]):
        ts.append(0.5 * (b - a) * xg + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * wg)
    return np.concatenate(ts), np.concatenate(ws)

TAUS, WTS = make_quad_nodes(80)
US = (np.pi / 24.0) * TAUS**4
EXP_NEG_U = np.exp(-US)

def g_cut_vec(sigma, a_float, C_float):
    sqs = np.sqrt(sigma)
    p = np.zeros_like(TAUS)
    for c in reversed(a_float):
        p = p * US + c
    w = TAUS**2 * p * EXP_NEG_U
    val_re = np.dot(WTS, special.y1(sqs * TAUS) * w)
    val_im = np.dot(WTS, special.j1(sqs * TAUS) * w)
    fac = 2.0 * np.pi**2 / sqs
    return C_float * (1.0 - fac * val_re), C_float * (-fac * val_im)

def rho_vec(sigma, a_float, C_float):
    gr, gi = g_cut_vec(sigma, a_float, C_float)
    return (1.0 / np.pi) * gi / (gr**2 + gi**2)

def g_real_vec(z, a_float, C_float):
    sqz = np.sqrt(z)
    p = np.zeros_like(TAUS)
    for c in reversed(a_float):
        p = p * US + c
    val = np.dot(WTS, TAUS**2 * special.kv(1, sqz * TAUS) * p * EXP_NEG_U)
    return C_float * (1.0 - (4.0 * np.pi / sqz) * val)

# Exact poles & residues from wave12_part2_np.py
poles = {
    3: [(-0.8953618613, 3.2805225865, 5.06618096)],
    4: [(-0.3511888698, 1.9374992436, 5.72783584)],
    5: [(-0.1756374635, 1.4683159123, 6.31112173), (-0.4776916496, 1.5481400256, 9.07949239)],
    6: [(-0.0897757252, 1.2235170090, 6.83941885), (-0.3212180336, 1.2620254753, 9.62497783)],
}

print("=== SUM RULE VERIFICATION FOR M = 3, 4, 5, 6 ===")
for M in [3, 4, 5, 6]:
    a_f, C_f = solve_PM_half_int(M)
    # Integrate rho_M using composite Gauss-Legendre for speed & smoothness
    edges = [0.0, 1.0, 5.0, 15.0, 30.0, 50.0, 80.0, 120.0, 180.0, 260.0, 400.0]
    xg, wg = np.polynomial.legendre.leggauss(64)
    I_cut = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        ss = 0.5 * (b - a) * xg + 0.5 * (b + a)
        ww = 0.5 * (b - a) * wg
        rs = np.array([rho_vec(s, a_f, C_f) for s in ss])
        I_cut += float(np.dot(ww, rs))
    pole_sum = 1.0 + sum(2.0 * r[0] for r in poles[M])
    # IR matching scale where g_M(k^2)/k^2 = 0.90 (10% deviation from local) and 0.50 (50% deviation)
    k_10 = optimize.brentq(lambda k: g_real_vec(k*k, a_f, C_f)/(k*k) - 0.90, 0.05, 3.0)
    k_50 = optimize.brentq(lambda k: g_real_vec(k*k, a_f, C_f)/(k*k) - 0.50, 0.05, 5.0)
    k_lw = poles[M][0][2]
    print(f"M={M}: 1+sum(2Re R)={pole_sum:+.8f}  I_cut={I_cut:+.8f}  SUM={pole_sum+I_cut:+.2e}  |  k_10%={k_10:.4f}  k_50%={k_50:.4f}  k_LW/k_50%={k_lw/k_50:.3f}")
    # Check if rho_M changes sign on (0, 100)
    s_test = np.linspace(0.1, 100, 200)
    r_test = np.array([rho_vec(s, a_f, C_f) for s in s_test])
    n_sign = int(np.sum(r_test[:-1] * r_test[1:] < 0))
    print(f"      rho_M(0.1)={r_test[0]:+.5f}, min(rho_M)={r_test.min():+.5f} at s={s_test[np.argmin(r_test)]:.1f}, sign changes on (0.1,100): {n_sign}")
