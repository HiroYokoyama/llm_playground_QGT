import numpy as np
from scipy.integrate import solve_ivp

# ============================================================
# 1. Exact Analytical Conformal Time & Exact Off-Shell WKB
# ============================================================

def exact_conformal_T(N, q0, q1=10.0, H=1.0):
    """
    Exact integral T = int_0^1 N / q(t) dt for q(t) = a t^2 + b t + c,
    using Gauss-Legendre on split intervals near t=0 if q0 is small.
    """
    a = H**2 * N**2
    b = q1 - q0 - a
    c = q0
    # Split [0, 1] logarithmically near 0 so it's exact even for q0 = 1e-6
    pts = [0.0]
    p = min(0.01, max(1e-7, abs(c / b)))
    while p < 0.5:
        pts.append(p)
        p *= 4.0
    pts.append(1.0)
    xg, wg = np.polynomial.legendre.leggauss(64)
    total = 0.0 + 0.0j
    for i in range(len(pts) - 1):
        t0, t1 = pts[i], pts[i+1]
        t = 0.5 * (t1 - t0) * xg + 0.5 * (t1 + t0)
        w = 0.5 * (t1 - t0) * wg
        qt = a * t**2 + b * t + c
        total += np.sum(w * N / qt)
    return total

def wkb_exact_offshell(N, q0, q1=10.0, H=1.0):
    """
    Exact off-shell WKB expansion of v'' + (omega^2 - U(eta)) v = 0
    where v = u / sqrt(q), d(eta) = (N/q) dt, and
        U_full(eta) = (q * qddot) / (2 * N^2) - qdot^2 / (4 * N^2)
                    = 2 * H^2 * q - alpha
    with alpha = (b^2 - 4*a*c) / (4*N^2) = const.
    Note: k^2 - U_full = [ell*(ell+2) + alpha] - 2*H^2*q = omega^2 - U(eta),
    where U(eta) = 2*H^2*q(eta) is exact for ALL (N, q0, q1)!
    """
    a = H**2 * N**2
    b = q1 - q0 - a
    c = q0
    qddot = 2.0 * a
    alpha = -(b**2 - 4.0 * a * c) / (4.0 * N**2)

    # Integrate S1, S2, S3 over eta using split Gauss-Legendre
    pts = [0.0]
    p = min(0.01, max(1e-7, abs(c / b)))
    while p < 0.5:
        pts.append(p)
        p *= 4.0
    pts.append(1.0)
    xg, wg = np.polynomial.legendre.leggauss(64)

    T = 0.0 + 0.0j
    I1 = 0.0 + 0.0j
    I2 = 0.0 + 0.0j
    I3 = 0.0 + 0.0j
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

        S1 = U / 2.0
        S2 = -U_p / 4.0
        S3 = (U_pp - U**2) / 8.0

        T  += np.sum(w * deta)
        I1 += np.sum(w * S1 * deta)
        I2 += np.sum(w * S2 * deta)
        I3 += np.sum(w * S3 * deta)

    # Boundary values at t = 0
    U0 = 2.0 * H**2 * q0
    U0_p = (q0 / N) * (2.0 * H**2 * b)
    U0_pp = (2.0 * H**2 * q0 / N**2) * (b**2 + q0 * qddot)
    S1_0 = U0 / 2.0
    S3_0 = (U0_pp - U0**2) / 8.0

    # Sign convention: dominant exponential is Re(i*omega*T) > 0
    sgn = 1.0 if T.imag < 0 else -1.0
    return {
        'T': T, 'I1': I1, 'I2': I2, 'I3': I3,
        'S1_0': S1_0, 'S3_0': S3_0,
        'alpha': alpha, 'sgn': sgn,
        'q0': q0, 'q1': q1,
    }

def ln_wkb_sub(ell, wk):
    """Exact off-shell WKB log-determinant to O(1/omega^3)."""
    omega = np.sqrt(ell * (ell + 2.0) + wk['alpha'])
    iw = wk['sgn'] * 1j * omega
    phase = iw * wk['T'] + wk['I1'] / iw + wk['I2'] / iw**2 + wk['I3'] / iw**3
    wronsk = 2.0 * (iw + wk['S1_0'] / iw + wk['S3_0'] / iw**3)
    return phase - np.log(wronsk) + 0.5 * np.log(wk['q1'] / wk['q0'])

def solve_ln_u(ell, N, q0, q1=10.0, H=1.0, rtol=1e-12, atol=1e-14):
    """Exact Gel'fand-Yaglom ODE integration for u_ell(1) with rescaling."""
    k2 = ell * (ell + 2.0)
    N2 = N**2
    a = H**2 * N2
    b = q1 - q0 - a
    qddot = 2.0 * a

    # Split intervals logarithmically near t=0 if q0 is small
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
        if not sol.success:
            raise RuntimeError(f"ODE failed at ell={ell}, seg={i}: {sol.message}")
        y = sol.y[:, -1]
        norm = max(abs(y[0]), abs(y[1]))
        if norm > 1e8 or (norm < 1e-8 and norm > 0):
            y = y / norm
            log_scale += np.log(norm)

    return log_scale + np.log(y[0])

def wrap_pi(z):
    return z.real + 1j * ((z.imag + np.pi) % (2.0 * np.pi) - np.pi)

def gamma_1loop_ren(N, q0, q1=10.0, H=1.0, L_max=100, deg_mode='prompt'):
    """
    Regularized 1-loop effective action for ONE massless minimally coupled mode.
    deg_mode='prompt': degeneracy (2*ell + 1)
    deg_mode='S3':     degeneracy (ell^2 - 1) per tensor polarization on S^3
    """
    wk = wkb_exact_offshell(N, q0, q1, H)
    total = 0.0 + 0.0j
    partials = {}
    for l in range(2, L_max + 1):
        ln_u = solve_ln_u(l, N, q0, q1, H)
        ln_sub = ln_wkb_sub(l, wk)
        diff = wrap_pi(ln_u - ln_sub)
        deg = (2 * l + 1) if deg_mode == 'prompt' else (l**2 - 1)
        total += 0.5 * deg * diff
        if l in (25, 50, 75, 100):
            partials[l] = total
    return total, partials, wk

# ============================================================
# 2. Verify O(1/omega^4) Residual & Rapid Convergence!
# ============================================================
N2 = 3.0 - 1.0j
print("=== 1. Exact Off-Shell WKB-Riccati Subtraction Check (N2 = 3-i, q0 = 0.1) ===")
wk = wkb_exact_offshell(N2, 0.1)
print(f"alpha = {wk['alpha']:.8f}  (exact on-shell de Sitter has alpha = 1)")
print(f"T     = {wk['T']:.8f}")
print("\n  l |       ln_u (exact)         |  diff = ln_u - ln_wkb_O(w^-3)   | |diff|*(l+1)^4")
print("-" * 86)
for l in [2, 5, 10, 20, 40, 50, 75, 100]:
    ln_u = solve_ln_u(l, N2, 0.1)
    diff = wrap_pi(ln_u - ln_wkb_sub(l, wk))
    print(f"{l:3d} | {ln_u.real:+11.5f}{ln_u.imag:+11.5f}i | {diff.real:+12.4e}{diff.imag:+12.4e}i | {abs(diff)*(l+1)**4:.4f}")

print("\n=== 2. Convergence of Regularized 1-Loop Sum (1 mode, prompt deg 2l+1) ===")
for q0_t in [0.1, 0.01, 0.001]:
    tot, parts, wk_t = gamma_1loop_ren(N2, q0_t, L_max=100, deg_mode='prompt')
    print(f"\nq0 = {q0_t} (alpha = {wk_t['alpha'].real:+.6f}{wk_t['alpha'].imag:+.6f}i):")
    for L in [25, 50, 75, 100]:
        print(f"  L_max={L:3d}: Gamma_1loop^(1) = {parts[L].real:+14.10f}{parts[L].imag:+14.10f}i")
    print(f"  |Delta(50->100)| = {abs(parts[100] - parts[50]):.4e}")
    print(f"  |Delta(75->100)| = {abs(parts[100] - parts[75]):.4e}")

print("\n=== 3. Cross-check S^3 TT Tensor Degeneracy (l^2 - 1) per pol at q0 = 0.1 ===")
tot_s3, parts_s3, _ = gamma_1loop_ren(N2, 0.1, L_max=100, deg_mode='S3')
for L in [25, 50, 75, 100]:
    print(f"  L_max={L:3d}: Gamma_1loop^(1,S3) = {parts_s3[L].real:+14.10f}{parts_s3[L].imag:+14.10f}i")
print(f"  |Delta(50->100)| = {abs(parts_s3[100] - parts_s3[50]):.4e}")
print(f"  |Delta(75->100)| = {abs(parts_s3[100] - parts_s3[75]):.4e}")
