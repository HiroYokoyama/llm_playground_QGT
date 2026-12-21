import numpy as np
from fractions import Fraction
from scipy.optimize import root

# Exact FLNR (2014/2016) arXiv:1410.4815v2 Appendix A equations (96)-(114)
c = 1.0 / (24.0 * np.pi)

# Polynomials in R (index i is coeff of R^i)
PcV   = np.array([-144.0, -24.0, 607.0/15.0, 0.0, 0.0])
PcS   = np.array([-36.0,  -12.0, 511.0/30.0, 0.0, 0.0])
P0T1  = np.array([240.0,  -90.0, -1.0/3.0,   311.0/756.0, 0.0])
P0T2  = np.array([-60.0,   30.0,  1.0/6.0,  -311.0/756.0, 0.0])
P0S1  = np.array([48.0,    18.0,  29.0/15.0, 37.0/756.0,  0.0])
P0S2  = np.array([216.0,  -12.0, -121.0/5.0, -29.0/10.0, -37.0/756.0])
P0S3  = np.array([-54.0,   0.0,   91.0/10.0, 29.0/15.0,  181.0/1680.0])
P1T   = np.array([30.0,   -15.0, -1.0/12.0,  311.0/1512.0, 0.0])
P1S   = np.array([6.0,     3.0,   29.0/60.0, 37.0/1512.0,  0.0])
P2S   = np.array([27.0,    0.0,  -91.0/20.0, -29.0/30.0, -181.0/3360.0])

DcV = np.array([4.0, -1.0, 0.0, 0.0])
DcS = np.array([3.0, -1.0, 0.0, 0.0])

def poly_mul_trunc(a, b, order):
    out = np.zeros(order + 1, dtype=float)
    na = min(len(a), order + 1)
    nb = min(len(b), order + 1)
    for i in range(na):
        ai = a[i]
        if ai == 0.0:
            continue
        for j in range(min(nb, order + 1 - i)):
            out[i + j] += ai * b[j]
    return out

def poly_div_trunc(num, den, order):
    """Exact Taylor series of num(R) / den(R) up to R^order."""
    out = np.zeros(order + 1, dtype=float)
    d0 = den[0]
    for n in range(order + 1):
        s = num[n] if n < len(num) else 0.0
        for k in range(1, min(n + 1, len(den))):
            s -= den[k] * out[n - k]
        out[n] = s / d0
    return out

def poly_deriv(p, order):
    out = np.zeros(order + 1, dtype=float)
    for n in range(min(len(p) - 1, order + 1)):
        out[n] = (n + 1) * p[n + 1]
    return out

def compute_U_and_V(lam, N=4):
    """
    Given lam = [lambda_0, lambda_1, ..., lambda_{N-1}] (with lambda_k = 0 for k >= N),
    return U (length N) and V (shape N x N) such that:
        beta = U + V @ beta  =>  (I - V) beta = U
    From eq. (96)-(97):
        dt f - 2 R f' + 4 f = I0[f] + I1[f] * dt f' + I2[f] * dt f''
    So:
        dt f = (2 R f' - 4 f + I0[f]) + I1[f] * dt f' + I2[f] * dt f''
    """
    order = N - 1
    # f has coefficients up to order+3 (0 beyond N-1)
    f = np.zeros(order + 4, dtype=float)
    f[:N] = lam
    fp = poly_deriv(f, order + 2)
    fpp = poly_deriv(fp, order + 1)
    fppp = poly_deriv(fpp, order)

    # Denominators:
    # DT = 3 f - (R - 3) f' = 3 f + 3 f' - R f'
    DT = np.zeros(order + 1, dtype=float)
    for i in range(order + 1):
        DT[i] = 3.0 * f[i] + 3.0 * fp[i] - (fp[i - 1] if i > 0 else 0.0)

    # DS = 2 f + (3 - 2 R) f' + (9 - 6 R + R^2) f''
    DS = np.zeros(order + 1, dtype=float)
    for i in range(order + 1):
        DS[i] = (2.0 * f[i]
                 + 3.0 * fp[i] - 2.0 * (fp[i - 1] if i > 0 else 0.0)
                 + 9.0 * fpp[i] - 6.0 * (fpp[i - 1] if i > 0 else 0.0) + (fpp[i - 2] if i > 1 else 0.0))

    # Numerators of I0:
    # R * f''
    R_fpp = np.zeros(order + 1, dtype=float)
    R_fpp[1:] = fpp[:order]
    # R * f'''
    R_fppp = np.zeros(order + 1, dtype=float)
    R_fppp[1:] = fppp[:order]

    N0T = poly_mul_trunc(P0T1, fp, order) + poly_mul_trunc(P0T2, R_fpp, order)
    N0S = (poly_mul_trunc(P0S1, fp, order)
           + poly_mul_trunc(P0S2, fpp, order)
           + poly_mul_trunc(P0S3, R_fppp, order))

    I0 = c * (poly_div_trunc(PcV, DcV, order)
              + poly_div_trunc(PcS, DcS, order)
              + poly_div_trunc(N0T, DT, order)
              + poly_div_trunc(N0S, DS, order))

    I1 = c * (poly_div_trunc(P1T, DT, order) + poly_div_trunc(P1S, DS, order))
    I2 = c * poly_div_trunc(P2S, DS, order)

    # U_n = (2n - 4) * lam_n + I0_n
    U = np.array([(2 * n - 4) * lam[n] + I0[n] for n in range(N)], dtype=float)

    # V_{n, j}: coeff of beta_j in (I1 * dt f' + I2 * dt f'')_n
    # dt f' = sum_{j=1}^{N-1} j * beta_j * R^{j-1}
    # dt f'' = sum_{j=2}^{N-1} j*(j-1) * beta_j * R^{j-2}
    V = np.zeros((N, N), dtype=float)
    for n in range(N):
        for j in range(1, N):
            idx1 = n - (j - 1)
            if 0 <= idx1 < len(I1):
                V[n, j] += j * I1[idx1]
            if j >= 2:
                idx2 = n - (j - 2)
                if 0 <= idx2 < len(I2):
                    V[n, j] += j * (j - 1) * I2[idx2]
    return U, V

def beta_func(lam):
    U, V = compute_U_and_V(lam, N=len(lam))
    return np.linalg.solve(np.eye(len(lam)) - V, U)

def stability_matrix_and_exponents(lam_star, eps=1e-8):
    N = len(lam_star)
    U0, V0 = compute_U_and_V(lam_star, N=N)
    dU = np.zeros((N, N))
    for j in range(N):
        e = np.zeros(N); e[j] = eps
        Up, _ = compute_U_and_V(lam_star + e, N=N)
        Um, _ = compute_U_and_V(lam_star - e, N=N)
        dU[:, j] = (Up - Um) / (2.0 * eps)
    M = np.linalg.solve(np.eye(N) - V0, dU)
    eigvals = np.linalg.eigvals(M)
    # theta_n = -vartheta_n
    theta = -eigvals
    # sort by descending Re(theta)
    idx = np.argsort(-np.real(theta))
    return M, theta[idx]

# Check N=4 fixed point
g_guess = 1.0152
lam_guess = 0.13227
lam0_g = 2.0 * lam_guess / g_guess
lam1_g = -1.0 / g_guess
lam2_g = 0.03528
lam3_g = -0.4867
x0 = np.array([lam0_g, lam1_g, lam2_g, lam3_g])

sol = root(lambda x: compute_U_and_V(x, N=4)[0], x0, tol=1e-14)
fp = sol.x
g_star = -1.0 / fp[1]
l_star = -fp[0] / (2.0 * fp[1])
print("=== N=4 (R+R^2+R^3) Fixed Point Verification ===")
print(f"success = {sol.success}, max|U| = {np.max(np.abs(sol.fun)):.3e}")
print(f"lambda_0* = {fp[0]:.8f}")
print(f"lambda_1* = {fp[1]:.8f}")
print(f"lambda_2* = {fp[2]:.8f}")
print(f"lambda_3* = {fp[3]:.8f}")
print(f"g_*       = {g_star:.6f}  (FLNR Table 1: 1.0152)")
print(f"lambda_*  = {l_star:.6f}  (FLNR Table 1: 0.13227)")
print(f"10*lam_2* = {10*fp[2]:.6f}  (FLNR Table 1: 0.3528)")
print(f"lam_3*    = {fp[3]:.6f}  (Wave 5: -0.4867)")

M, theta = stability_matrix_and_exponents(fp)
print("\n=== Critical Exponents theta = -eig(M) ===")
for i, th in enumerate(theta):
    print(f"theta_{i} = {th.real:+.6f} {th.imag:+.6f}i")
print("FLNR Table 1 (N=4): theta' = +2.7108, theta'' = 2.2747, theta_2 = +2.0684, theta_3 = -4.2313")
print("det(I - V*) =", np.linalg.det(np.eye(4) - compute_U_and_V(fp, N=4)[1]))
