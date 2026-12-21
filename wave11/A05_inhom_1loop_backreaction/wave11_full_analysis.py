import numpy as np
from scipy.integrate import solve_ivp

# ============================================================
# Helper functions (exact off-shell WKB + Gel'fand-Yaglom)
# ============================================================

def wkb_exact_offshell(N, q0, q1=10.0, H=1.0):
    a = H**2 * N**2
    b = q1 - q0 - a
    c = q0
    qddot = 2.0 * a
    alpha = -(b**2 - 4.0 * a * c) / (4.0 * N**2)

    pts = [0.0]
    p = min(0.01, max(1e-7, abs(c / b)))
    while p < 0.5:
        pts.append(p)
        p *= 4.0
    pts.append(1.0)
    xg, wg = np.polynomial.legendre.leggauss(64)

    T = I1 = I2 = I3 = 0.0 + 0.0j
    for i in range(len(pts) - 1):
        t0, t1 = pts[i], pts[i+1]
        t = 0.5 * (t1 - t0) * xg + 0.5 * (t1 + t0)
        w = 0.5 * (t1 - t0) * wg
        q = a * t**2 + b * t + c
        qdot = 2.0 * a * t + b
        deta = N / q
        U = 2.0 * H**2 * q
        U_p = (q / N) * (2.0 * H**2 * qdot)
        U_pp = (2.0 * H**2 * q / N**2) * (qdot**2 + q * qddot)
        T  += np.sum(w * deta)
        I1 += np.sum(w * (0.5 * U) * deta)
        I2 += np.sum(w * (-0.25 * U_p) * deta)
        I3 += np.sum(w * (0.125 * (U_pp - U**2)) * deta)

    U0 = 2.0 * H**2 * q0
    U0_pp = (2.0 * H**2 * q0 / N**2) * (b**2 + q0 * qddot)
    S1_0 = 0.5 * U0
    S3_0 = 0.125 * (U0_pp - U0**2)
    sgn = 1.0 if T.imag < 0 else -1.0
    return {
        'T': T, 'I1': I1, 'I2': I2, 'I3': I3,
        'S1_0': S1_0, 'S3_0': S3_0,
        'alpha': alpha, 'sgn': sgn,
        'q0': q0, 'q1': q1,
    }

def ln_wkb_sub(ell, wk):
    omega = np.sqrt(ell * (ell + 2.0) + wk['alpha'])
    iw = wk['sgn'] * 1j * omega
    phase = iw * wk['T'] + wk['I1'] / iw + wk['I2'] / iw**2 + wk['I3'] / iw**3
    wronsk = 2.0 * (iw + wk['S1_0'] / iw + wk['S3_0'] / iw**3)
    return phase - np.log(wronsk) + 0.5 * np.log(wk['q1'] / wk['q0'])

def solve_u_and_up(ell, N, q0, q1=10.0, H=1.0, rtol=1e-12, atol=1e-14):
    """Returns (ln u(1), u'(1)/u(1))."""
    k2 = ell * (ell + 2.0)
    N2 = N**2
    a = H**2 * N2
    b = q1 - q0 - a
    qddot = 2.0 * a

    pts = [0.0]
    p = min(0.05, max(1e-6, abs(q0 / b)))
    while p < 0.5:
        pts.append(p)
        p *= 3.0
    n_rem = max(8, int(ell / 6))
    for t_val in np.linspace(pts[-1], 1.0, n_rem + 1)[1:]:
        pts.append(float(t_val))

    y = np.array([0.0 + 0.0j, N / q0], dtype=np.complex128)
    log_scale = 0.0 + 0.0j

    def rhs(t, state):
        u, up = state
        qt = a * t**2 + b * t + q0
        return [up, -(N2 * k2 / qt**2 - qddot / qt) * u]

    for i in range(len(pts) - 1):
        sol = solve_ivp(rhs, (pts[i], pts[i+1]), y, method='DOP853', rtol=rtol, atol=atol)
        y = sol.y[:, -1]
        norm = max(abs(y[0]), abs(y[1]))
        if norm > 1e8 or (norm < 1e-8 and norm > 0):
            y = y / norm
            log_scale += np.log(norm)

    return log_scale + np.log(y[0]), y[1] / y[0]

def wrap_pi(z):
    return z.real + 1j * ((z.imag + np.pi) % (2.0 * np.pi) - np.pi)

def gamma_1mode(N, q0, q1=10.0, L_max=50):
    wk = wkb_exact_offshell(N, q0, q1, 1.0)
    total = 0.0 + 0.0j
    for l in range(2, L_max + 1):
        ln_u, _ = solve_u_and_up(l, N, q0, q1, 1.0)
        diff = wrap_pi(ln_u - ln_wkb_sub(l, wk))
        total += 0.5 * (2 * l + 1) * diff
    return total

# ============================================================
# 1. Compute 1-Loop Derivatives at (N2, q0) = (3-i, q0_ref)
# ============================================================
N2 = 3.0 - 1.0j
q1 = 10.0
q0_ref = 0.01
eps_N = 1e-4
eps_q = 1e-4

print("=== 1. Regularized 1-Loop Derivatives (1 mode, deg 2l+1) ===")
for L_max in [50, 75]:
    G0 = gamma_1mode(N2, q0_ref, q1, L_max)
    # Central finite differences
    GpN = gamma_1mode(N2 + eps_N, q0_ref, q1, L_max)
    GmN = gamma_1mode(N2 - eps_N, q0_ref, q1, L_max)
    dG_dN = (GpN - GmN) / (2.0 * eps_N)

    Gpq = gamma_1mode(N2, q0_ref + eps_q, q1, L_max)
    Gmq = gamma_1mode(N2, q0_ref - eps_q, q1, L_max)
    dG_dq0 = (Gpq - Gmq) / (2.0 * eps_q)

    print(f"\nL_max = {L_max}, q0 = {q0_ref}:")
    print(f"  Gamma^(1)    = {G0.real:+.10f}{G0.imag:+.10f}i")
    print(f"  dG^(1)/dN    = {dG_dN.real:+.10f}{dG_dN.imag:+.10f}i")
    print(f"  dG^(1)/dq0   = {dG_dq0.real:+.10f}{dG_dq0.imag:+.10f}i")
    if L_max == 75:
        dG_dN_use = dG_dN
        dG_dq0_use = dG_dq0
        G0_use = G0

# Total for 3 inhomogeneous modes (2 tensor polarizations + 1 scalar zeta)
n_dof = 3.0
dGamma_dN = n_dof * dG_dN_use
dGamma_dq0 = n_dof * dG_dq0_use
Gamma_tot = n_dof * G0_use

print(f"\nTotal 1-loop (n_dof = 3: h_+, h_x, zeta) at L_max = 75:")
print(f"  Gamma_1loop   = {Gamma_tot.real:+.8f}{Gamma_tot.imag:+.8f}i")
print(f"  dGamma/dN     = {dGamma_dN.real:+.8f}{dGamma_dN.imag:+.8f}i")
print(f"  dGamma/dq0    = {dGamma_dq0.real:+.8f}{dGamma_dq0.imag:+.8f}i")

# ============================================================
# 2. Saddle-Point Backreaction Across Starobinsky UV Window
# ============================================================
H_inf = 6.116e-6  # reduced M_Pl = 1
inv_H2 = 1.0 / H_inf**2

# Tree-level Hessian of S_0(N, q0, q1) at (N2, 0, q1) (H=1 dimensionless):
# S_0 = 2*pi^2 [ -3(q1-q0)^2/(4N) + N^3/4 - 3N(q0+q1)/2 + 3N ]
# d2S0/dN2 = 2*pi^2 [ -3(q1-q0)^2/(2N^3) + 3N/2 ]
# d2S0/dNdq0 = 2*pi^2 [ -3(q1-q0)/(2N^2) - 3/2 ]
# d2S0/dq0^2 = 2*pi^2 [ -3/(2N) ]
S0_NN = 2 * np.pi**2 * (-3 * q1**2 / (2 * N2**3) + 1.5 * N2)
S0_Nq = 2 * np.pi**2 * (-3 * q1 / (2 * N2**2) - 1.5)
S0_qq = 2 * np.pi**2 * (-3 / (2 * N2))

print("\n=== 2. Tree-Level Hessian (Dimensionless, H=1) ===")
print(f"  i*S0_NN = {1j*S0_NN:.6f}")
print(f"  i*S0_Nq = {1j*S0_Nq:.6f}")
print(f"  i*S0_qq = {1j*S0_qq:.6f}")
print(f"  H_inf^2 = {H_inf**2:.6e},  1/H_inf^2 = {inv_H2:.6e}")

# Note: Exponent is F(N, q0) = i * S_tree/H^2 - q0^2/(2*H^4*sigma^2) + 6*pi^2*q0/H^2 + i*Gamma_1loop
# Wait: Gamma_1loop = (1/2) sum (2l+1) ln det(O_l) enters as -Gamma_1loop in the exponent (exp(-Gamma_1loop)).
# Regardless of phase (we check both -Gamma_1loop and -i*Gamma_1loop magnitudes, and solve for -Gamma_1loop
# which is standard Euclidean/effective-action sign: S_eff = S_tree + i*Gamma_1loop => i*S_eff = i*S_tree - Gamma_1loop).
sigmas = [1e-1, 1e0, 1e2, 1e4, 1e6, 1e8, 1e9, 1e10]

print("\n=== 3. Backreaction Table Across Starobinsky UV Window [1e-1, 1e10] M_Pl^-2 ===")
print(f"{'sigma (M_Pl^-2)':>15} | {'|dN2/N2|':>11} | {'Re(dN2/N2)':>12} | {'Im(dN2/N2)':>12} | {'|dq0| (dimless)':>15} | {'|dq0| (M_Pl^-2)':>15}")
print("-" * 92)

results = []
for sig in sigmas:
    sig_tilde = H_inf**2 * sig
    F_NN = 1j * inv_H2 * S0_NN
    F_Nq = 1j * inv_H2 * S0_Nq
    F_qq = 1j * inv_H2 * S0_qq - 1.0 / sig_tilde**2

    H_mat = np.array([[F_NN, F_Nq], [F_Nq, F_qq]], dtype=np.complex128)
    rhs_vec = np.array([dGamma_dN, dGamma_dq0], dtype=np.complex128)  # solving H * delta = +dGamma (for exp(F - Gamma))
    delta = np.linalg.solve(H_mat, rhs_vec)
    dN_t, dq0_t = delta
    rel_dN = dN_t / N2
    results.append((sig, dN_t, dq0_t, rel_dN))
    print(f"{sig:15.2e} | {abs(rel_dN):11.4e} | {rel_dN.real:+12.4e} | {rel_dN.imag:+12.4e} | {abs(dq0_t):15.4e} | {abs(dq0_t)*inv_H2:15.4e}")

# ============================================================
# 3. Shift in Tensor-Mode Suppression Re(i S_pert^(2))
# ============================================================
print("\n=== 4. Shift in Tensor-Mode Suppression Re(i S_pert^(2)) (per |h_{l,1}|^2 / H_inf^2) ===")
# On-shell quadratic action for unit boundary amplitude h_{l,1} = 1:
# i S_pert,l^(2) = (i/2) * (q1^2 / N) * (h'_l(1) / h_l(1))
# Since u_l = q * h_l => h'/h = u'/u - q'/q
def pert_suppression(ell, N, q0, q1=10.0):
    _, up_over_u = solve_u_and_up(ell, N, q0, q1, 1.0)
    a = N**2
    b = q1 - q0 - a
    qdot1 = 2.0 * a + b
    hdot_over_h = up_over_u - qdot1 / q1
    return (0.5j * (q1**2 / N) * hdot_over_h).real

_, dN_max, dq0_max, _ = results[-1]  # worst case at sigma = 1e10
print(f"Using worst-case backreaction at sigma = 1e10: dN2 = {dN_max:.3e}, dq0 = {dq0_max:.3e}")
print(f"{'l':>4} | {'Re(i S_pert) tree':>18} | {'Delta Re(i S_pert)':>18} | {'|Delta / tree|':>14}")
print("-" * 64)
for l in [2, 10, 50]:
    s_tree = pert_suppression(l, N2, q0_ref, q1)
    s_back = pert_suppression(l, N2 + dN_max, q0_ref + dq0_max, q1)
    ds = s_back - s_tree
    print(f"{l:4d} | {s_tree:+18.8f} | {ds:+18.6e} | {abs(ds/s_tree):14.4e}")

# ============================================================
# 4. Picard-Lefschetz Homology / Saddle Action Barrier Check
# ============================================================
def S0_dimless(N, q0=0.0, q1=10.0):
    return 2 * np.pi**2 * (
        -3 * (q1 - q0)**2 / (4 * N) + N**3 / 4 - 3 * N * (q0 + q1) / 2 + 3 * N
    )

Re_iS_N2 = (1j * S0_dimless(N2, 0.0, q1)).real * inv_H2
# Compare to the competing saddle N3 = 3 + i (unstable/Euclidean-like) and real axis
N3 = 3.0 + 1.0j
Re_iS_N3 = (1j * S0_dimless(N3, 0.0, q1)).real * inv_H2
Re_Gamma = Gamma_tot.real
print("\n=== 5. Picard-Lefschetz Stokes Homology Stability ===")
print(f"  Re(i S_tree(N2))          = {Re_iS_N2:+.6e}")
print(f"  Re(i S_tree(N3))          = {Re_iS_N3:+.6e}")
print(f"  Barrier |Re(i(S2 - S3))|  = {abs(Re_iS_N2 - Re_iS_N3):.6e}")
print(f"  |Re(Gamma_1loop)|         = {abs(Re_Gamma):.6f}")
print(f"  |Gamma_1loop / Barrier|   = {abs(Re_Gamma) / abs(Re_iS_N2 - Re_iS_N3):.4e}")
print(f"  |delta N2 / (N2 - N3)|    = {abs(dN_max) / abs(N2 - N3):.4e}")
