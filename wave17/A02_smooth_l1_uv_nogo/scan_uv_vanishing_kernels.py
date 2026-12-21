"""
Wave 17 Agent 2 — Script 2:
Systematic scan of UV-vanishing (tau -> 0) continuous 4D causal-set kernels:
  f_{m,J}(tau) = exp(-tau^2) * tau^(2m) * sum_{j=0}^J a_j tau^(2j)
with M(1/2) = M(1) = M(3/2) = 0 and F'(0) = 1.

Uses the exact Schwinger/Tricomi closed form:
  F(z) = (1/slope) * [ c0 + (1/(2z)) * sum_{k=m}^{m+J} c_k (k+1)! k! U(k+1, 0, z/4) ]
and the exact timelike cut formula (z = -s + i0+, w = -x + i0+, x = s/4 > 0):
  U(k+1, 0, w) = R_k(w) + C_k(w) * exp(w) * E_1(w)
computed automatically by recurrence in exact mpmath arithmetic!
"""

import mpmath as mp
import numpy as np

mp.mp.dps = 35


def build_U_poly_coeffs(k_max):
    """
    Express f_k(w) = (k+1)! * k! * U(k+1, 0, w) / (8*w) as:
      f_k(w) = P_k(w) + Q_k(w) * exp(w) * E_1(w)
    Actually simpler: compute the exact polynomials P(w), Q(w) for
      U(k+1, 0, w) = A_k(w) + B_k(w) * exp(w) * E_1(w)
    Wait: recall
      I_k(w) = int_0^inf e^{-t} t^k / (t + w)^(k+2) dt = (k! / w) * U(k+1, 0, w).
    We want J_k(z) = (Gamma(k+2) / 8) * I_k(w) = ((k+1)!/8) * I_k(w).
    Let's compute I_k(w) directly via exact rational recurrence!
    For n >= 1:
      e_n(w) = int_0^inf e^{-t} / (t + w)^n dt
      e_1(w) = exp(w) * E_1(w)
      e_{n+1}(w) = (1/n) * [ 1/w^n - e_n(w) ]  (by integration by parts!).
    Then expand t^k = ((t+w) - w)^k = sum_{j=0}^k C(k, j) (-w)^{k-j} (t+w)^j:
      I_k(w) = sum_{j=0}^k C(k, j) (-w)^{k-j} e_{k+2-j}(w) !
    Check: for k=0, I_0(w) = e_2(w) = 1/w - exp(w)*E_1(w).
    Multiply by (k+1)!/8: J_0(z) = (1/8)(1/w - exp(w)E_1(w)) = (1/(2z))(1 - w exp(w)E_1(w)).
    Match? k=0 in hyperu formula: 1/(2z) * 1! * 0! * U(1,0,w).
    Since U(1,0,w) = 1 - w e^w E_1(w), EXACT MATCH!
    """
    # Represent each e_n(w) as (poly_inv_w, coeff_of_expE1) where poly_inv_w is a dict {power_of_w: coeff}
    # For n = 1: ({}, 1)
    # For n+1: (1/n) * ({-n: 1} - e_n)
    e = {}
    e[1] = ({}, mp.mpf(1))
    max_n = k_max + 2
    for n in range(1, max_n):
        p_prev, c_prev = e[n]
        p_new = {pw: -val / n for pw, val in p_prev.items()}
        p_new[-n] = p_new.get(-n, mp.mpf(0)) + mp.mpf(1) / n
        e[n + 1] = (p_new, -c_prev / n)

    I_repr = {}
    for k in range(k_max + 1):
        p_tot = {}
        q_tot = {}
        for j in range(k + 1):
            mult = mp.binomial(k, j) * (mp.mpf(-1) ** (k - j))
            p_e, c_e = e[k + 2 - j]
            for pw, val in p_e.items():
                p_tot[pw + (k - j)] = p_tot.get(pw + (k - j), mp.mpf(0)) + mult * val
            q_tot[k - j] = q_tot.get(k - j, mp.mpf(0)) + mult * c_e
        I_repr[k] = (p_tot, q_tot)
    return I_repr


def build_F_poly(coeffs, I_repr):
    """
    Return exact polynomial dicts (P, Q) such that
      F(z) = P(w) + Q(w) * exp(w) * E_1(w),   w = z / 4.
    All negative powers of w in P cancel identically when M(1/2)=M(1)=M(3/2)=0!
    """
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
    return P, Q, c0, slope


def eval_PQ_poly(poly_dict, w):
    res = mp.mpc(0)
    for pw, val in poly_dict.items():
        if abs(val) > mp.mpf('1e-30'):
            res += val * (w ** pw)
    return res


def eval_F_exact(z, P, Q):
    z = mp.mpc(z)
    if z == 0:
        return mp.mpc(0)
    w = z / 4
    return eval_PQ_poly(P, w) + eval_PQ_poly(Q, w) * mp.exp(w) * mp.expint(1, w)


def eval_ReIm_timelike(s, P, Q):
    s = mp.mpf(s)
    if s == 0:
        return mp.mpf(0), mp.mpf(0)
    x = s / 4
    w = -x
    px = eval_PQ_poly(P, w).real
    qx = eval_PQ_poly(Q, w).real
    ex = mp.exp(-x)
    reF = px - qx * ex * mp.ei(x)
    imF = -mp.pi * qx * ex
    return reF, imF


def eval_rho_cut(s, P, Q):
    reF, imF = eval_ReIm_timelike(s, P, Q)
    denom = reF**2 + imF**2
    if denom == 0:
        return mp.mpf(0)
    return imF / (mp.pi * denom)


def solve_coeffs_with_a4(m, a4=None):
    s_list = [mp.mpf('0.5'), mp.mpf('1.0'), mp.mpf('1.5')]
    A = mp.matrix(3, 3)
    b = mp.matrix(3, 1)
    for i, s in enumerate(s_list):
        rhs = mp.gamma(2*s + m)
        if a4 is not None:
            rhs += mp.mpf(a4) * mp.gamma(2*s + m + 4)
        b[i] = -rhs
        for j in range(3):
            A[i, j] = mp.gamma(2*s + m + j + 1)
    a123 = mp.lu_solve(A, b)
    tail = [mp.mpf(1), a123[0], a123[1], a123[2]]
    if a4 is not None:
        tail.append(mp.mpf(a4))
    return [mp.mpf(0)] * m + tail


def compute_Nneg_fast(P, Q, x_max=80.0, n_pts=400):
    # Integrate rho_cut(s) and |rho_cut(s)| on s = 4x, x in [0, x_max] using composite Simpson/log-linear grid
    xs = np.concatenate([
        np.geomspace(1e-4, 0.5, 80),
        np.linspace(0.5, 12.0, 200)[1:],
        np.linspace(12.0, x_max, 120)[1:],
    ])
    ss = 4.0 * xs
    # Vectorize polynomial evaluation in float64
    p_items = [(pw, float(val)) for pw, val in P.items() if abs(val) > mp.mpf('1e-25') and pw >= 0]
    q_items = [(pw, float(val)) for pw, val in Q.items() if abs(val) > mp.mpf('1e-25') and pw >= 0]
    import scipy.special as sp
    w = -xs
    px = np.zeros_like(xs)
    for pw, val in p_items:
        px += val * (w ** pw)
    qx = np.zeros_like(xs)
    for pw, val in q_items:
        qx += val * (w ** pw)
    ex = np.exp(-xs)
    reF = px - qx * ex * sp.expi(xs)
    imF = -np.pi * qx * ex
    rho = imF / (np.pi * (reF**2 + imF**2))
    # Trapezoid rule
    I_pos = np.trapz(np.maximum(rho, 0.0), ss)
    I_neg = np.trapz(np.maximum(-rho, 0.0), ss)
    I_tot = I_pos + I_neg
    I_net = I_pos - I_neg
    N_neg_rho = I_neg / I_tot if I_tot > 0 else np.nan
    I_im_pos = np.trapz(np.maximum(imF, 0.0), ss)
    I_im_neg = np.trapz(np.maximum(-imF, 0.0), ss)
    N_neg_im = I_im_neg / (I_im_pos + I_im_neg) if (I_im_pos + I_im_neg) > 0 else np.nan
    return N_neg_rho, N_neg_im, I_net, I_pos, I_neg


def count_uhp_poles_fast(P, Q, r_in=0.02, r_out=200.0):
    import scipy.special as sp
    p_items = [(pw, float(val)) for pw, val in P.items() if abs(val) > mp.mpf('1e-25') and pw >= 0]
    q_items = [(pw, float(val)) for pw, val in Q.items() if abs(val) > mp.mpf('1e-25') and pw >= 0]

    def eval_np(z_arr):
        w = z_arr / 4.0
        pv = np.zeros_like(w, dtype=np.complex128)
        for pw, val in p_items:
            pv += val * (w ** pw)
        qv = np.zeros_like(w, dtype=np.complex128)
        for pw, val in q_items:
            qv += val * (w ** pw)
        # Safe exp(w)*E1(w) for moderate |w|
        out = np.empty_like(w, dtype=np.complex128)
        mask = np.abs(w) < 60.0
        out[mask] = pv[mask] + qv[mask] * np.exp(w[mask]) * sp.exp1(w[mask])
        for i in np.where(~mask)[0]:
            out[i] = complex(eval_F_exact(z_arr[i], P, Q))
        return out

    def darg(vals):
        return float(np.sum(np.angle(vals[1:] / vals[:-1])))

    seg1 = np.geomspace(r_in, r_out, 150).astype(complex)
    seg2 = r_out * np.exp(1j * np.linspace(0.0, np.pi, 300))
    s_cut = np.geomspace(r_out, r_in, 500)
    x_cut = s_cut / 4.0
    w_cut = -x_cut
    px = sum(val * (w_cut ** pw) for pw, val in p_items)
    qx = sum(val * (w_cut ** pw) for pw, val in q_items)
    ex = np.exp(-x_cut)
    f_cut = (px - qx * ex * sp.expi(x_cut)) + 1j * (-np.pi * qx * ex)
    seg4 = r_in * np.exp(1j * np.linspace(np.pi, 0.0, 150))
    w_num = (darg(eval_np(seg1)) + darg(eval_np(seg2)) + darg(f_cut) + darg(eval_np(seg4))) / (2 * np.pi)
    return w_num


I_repr = build_U_poly_coeffs(10)

print("=" * 98)
print("SCAN 1: MINIMAL UV-VANISHING KERNELS f_m(tau) = exp(-tau^2) tau^(2m) P_3(tau^2)")
print("=" * 98)
print(f"{'m':>2} | {'F_inf=4/(m+2)':>13} | {'G_inf=(m+2)/4':>13} | {'N_neg(rho)':>11} | {'N_neg(ImF)':>11} | {'I_cut':>10} | {'N_UHP_poles':>11}")
print("-" * 98)

for m in range(6):
    coeffs = solve_coeffs_with_a4(m, a4=None)
    P, Q, c0, slope = build_F_poly(coeffs, I_repr)
    F_inf = float(c0 / slope)
    # Cross-check P, Q vs hyperu at z = 2.0
    fc = eval_F_exact(2.0, P, Q)
    fu = (sum(c * mp.factorial(k+1) * mp.factorial(k) * mp.hyperu(k+1, 0, mp.mpf('0.5'))
              for k, c in enumerate(coeffs) if c != 0) / 4 + c0) / slope
    assert abs(fc - fu) < mp.mpf('1e-25'), f"Mismatch at m={m}: {abs(fc-fu)}"
    n_rho, n_im, I_net, I_pos, I_neg = compute_Nneg_fast(P, Q, x_max=100.0)
    n_poles = count_uhp_poles_fast(P, Q, r_in=0.02, r_out=200.0)
    print(f"{m:2d} | {F_inf:13.6f} | {1/F_inf:13.6f} | {n_rho:11.6f} | {n_im:11.6f} | {I_net:+10.5f} | {n_poles:+11.4f}")

print("\n" + "=" * 98)
print("SCAN 2: 1-PARAMETER FAMILY f_{m,5}(tau) = exp(-tau^2) tau^(2m) (1 + a1 t^2 + a2 t^4 + a3 t^6 + a4 t^8)")
print("=" * 98)
print(f"{'m':>2} | {'a4':>8} | {'F_inf':>11} | {'G_inf':>11} | {'N_neg(rho)':>11} | {'N_neg(ImF)':>11} | {'I_cut':>10} | {'N_UHP':>8}")
print("-" * 98)

best_overall = None
for m in [1, 2, 3]:
    for a4 in [-0.5, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.5]:
        coeffs = solve_coeffs_with_a4(m, a4=a4)
        P, Q, c0, slope = build_F_poly(coeffs, I_repr)
        if abs(slope) < mp.mpf('1e-8'):
            continue
        F_inf = float(c0 / slope)
        n_rho, n_im, I_net, I_pos, I_neg = compute_Nneg_fast(P, Q, x_max=100.0)
        n_poles = count_uhp_poles_fast(P, Q, r_in=0.02, r_out=200.0)
        print(f"{m:2d} | {a4:+8.2f} | {F_inf:+11.5f} | {1/F_inf:+11.5f} | {n_rho:11.6f} | {n_im:11.6f} | {I_net:+10.5f} | {n_poles:+8.3f}")
        if F_inf > 0 and (best_overall is None or n_rho < best_overall[0]):
            best_overall = (n_rho, m, a4, F_inf, n_im, n_poles)

if best_overall:
    print(f"\nLowest N_neg(rho_cut) among scanned m>=1 kernels with F_inf > 0:")
    print(f"  m={best_overall[1]}, a4={best_overall[2]:+.2f}: N_neg(rho)={best_overall[0]:.6f}, N_neg(ImF)={best_overall[4]:.6f}, F_inf={best_overall[3]:.6f}, N_UHP={best_overall[5]:+.3f}")
