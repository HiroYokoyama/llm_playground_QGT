import numpy as np
from scipy.integrate import solve_ivp

# ============================================================
# 1. Exact WKB-Riccati Expansion + Gel'fand-Yaglom ODE Solver
# ============================================================

def wkb_terms(N, q0, q1=10.0, H=1.0, n_quad=256):
    """
    Compute exact WKB coefficients for u'' + [N^2*ell*(ell+2)/q^2 - 2*H^2*N^2/q] u = 0
    in conformal time d(eta) = (N/q) dt, where v = u/sqrt(q) satisfies:
        v'' + (omega^2 - U(eta)) v = 0,  omega = ell + 1,  U(eta) = 2*H^2*q(eta).
    Returns dict of integrals I_k = int S_k d(eta) and boundary values S_k(0).
    """
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    t = 0.5 * (xg + 1.0)
    w = 0.5 * wg

    a = H**2 * N**2
    b = q1 - q0 - a
    c = q0
    q = a * t**2 + b * t + c
    qdot = 2 * a * t + b
    qddot = 2 * a

    deta_dt = N / q
    U = 2 * H**2 * q
    U_p = (q / N) * (2 * H**2 * qdot)           # dU/deta
    U_pp = (2 * H**2 * q / N**2) * (qdot**2 + q * qddot)  # d^2U/deta^2

    # Riccati coefficients: S = i*omega + S1/(i*omega) + S2/(i*omega)^2 + S3/(i*omega)^3
    S1 = U / 2.0
    S2 = -U_p / 4.0
    S3 = (U_pp - U**2) / 8.0

    # Integrals over eta in [0, T]
    T = np.sum(w * deta_dt)
    I1 = np.sum(w * S1 * deta_dt)
    I2 = np.sum(w * S2 * deta_dt)
    I3 = np.sum(w * S3 * deta_dt)

    # Boundary values at t = 0
    U0 = 2 * H**2 * q0
    qdot0 = b
    U0_p = (q0 / N) * (2 * H**2 * qdot0)
    U0_pp = (2 * H**2 * q0 / N**2) * (qdot0**2 + q0 * qddot)
    S1_0 = U0 / 2.0
    S3_0 = (U0_pp - U0**2) / 8.0

    return {
        'T': T, 'I1': I1, 'I2': I2, 'I3': I3,
        'S1_0': S1_0, 'S3_0': S3_0,
        'q0': q0, 'q1': q1,
    }

def ln_wkb_sub(ell, wk):
    """
    WKB asymptotic log-determinant up to O(1/omega^3).
    Note: Subtracting this makes (2*ell+1) * [ln_u - ln_wkb] = O(1/ell^3) -> super fast convergence!
    """
    omega = ell + 1.0
    iw = 1j * omega
    # Dominant branch: Re(i*omega*T) > 0 since Im(T) < 0 on N2 = 3 - i
    phase = iw * wk['T'] + wk['I1'] / iw + wk['I2'] / iw**2 + wk['I3'] / iw**3
    wronsk = 2.0 * (iw + wk['S1_0'] / iw + wk['S3_0'] / iw**3)
    return phase - np.log(wronsk) + 0.5 * np.log(wk['q1'] / wk['q0'])

def solve_ln_u(ell, N, q0, q1=10.0, H=1.0, rtol=1e-12, atol=1e-14):
    """Exact Gel'fand-Yaglom ODE integration for u_ell(1) with rescaling."""
    k2 = ell * (ell + 2)
    N2 = N**2
    a = H**2 * N2
    b = q1 - q0 - a
    qddot = 2.0 * a

    # Adaptive chunking scales slightly with ell for high accuracy
    n_steps = max(16, int(ell / 4))
    ts = np.linspace(0.0, 1.0, n_steps + 1)
    y = np.array([0.0 + 0.0j, N / q0], dtype=np.complex128)
    log_scale = 0.0 + 0.0j

    def rhs(t, state):
        u, up = state
        qt = a * t**2 + b * t + q0
        return [up, -(N2 * k2 / qt**2 - qddot / qt) * u]

    for i in range(n_steps):
        sol = solve_ivp(rhs, (ts[i], ts[i+1]), y, method='DOP853', rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"ODE failed at ell={ell}, step={i}: {sol.message}")
        y = sol.y[:, -1]
        norm = max(abs(y[0]), abs(y[1]))
        if norm > 1e8 or (norm < 1e-8 and norm > 0):
            y = y / norm
            log_scale += np.log(norm)

    return log_scale + np.log(y[0])

def wrap_pi(z):
    """Wrap imaginary part of complex difference to (-pi, pi]."""
    return z.real + 1j * ((z.imag + np.pi) % (2.0 * np.pi) - np.pi)

def gamma_1loop_ren(N, q0, q1=10.0, H=1.0, L_max=100, deg_mode='prompt'):
    """
    Compute regularized 1-loop effective action for a SINGLE massless minimally coupled
    mode (multiply by 2 for 2 tensor polarizations, +1 for scalar zeta = 3 total).
    deg_mode='prompt': degeneracy (2*ell + 1) as stated in task.
    deg_mode='S3':     degeneracy (ell + 1)^2 - 1 for S^3 TT tensor harmonics (per polarization).
    """
    wk = wkb_terms(N, q0, q1, H)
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
# 2. Verify WKB Subtraction Convergence at N2 = 3 - i
# ============================================================
N2 = 3.0 - 1.0j
q0_ref = 0.1
wk_ref = wkb_terms(N2, q0_ref)
print("=== WKB-Riccati Subtraction Check at N2 = 3-i, q0 = 0.1, q1 = 10 ===")
print(f"T  = {wk_ref['T']:.8f}")
print(f"I1 = {wk_ref['I1']:.8f}")
print(f"I2 = {wk_ref['I2']:.8f}")
print(f"I3 = {wk_ref['I3']:.8f}")
print("\n  l |      ln_u (exact)          |  diff = ln_u - ln_wkb_O(w^-3)    | |diff| * (l+1)^4")
print("-" * 86)
for l in [2, 5, 10, 20, 40, 50, 75, 100]:
    ln_u = solve_ln_u(l, N2, q0_ref)
    ln_sub = ln_wkb_sub(l, wk_ref)
    diff = wrap_pi(ln_u - ln_sub)
    print(f"{l:3d} | {ln_u.real:+11.5f}{ln_u.imag:+11.5f}i | {diff.real:+12.4e}{diff.imag:+12.4e}i | {abs(diff)*(l+1)**4:.4f}")

# Check convergence of regularized sum as L_max = 25, 50, 75, 100
print("\n=== Regularized 1-Loop Sum Convergence (1 mode, prompt degeneracy 2l+1) ===")
for q0_t in [0.1, 0.01]:
    tot, parts, _ = gamma_1loop_ren(N2, q0_t, L_max=100, deg_mode='prompt')
    print(f"\nq0 = {q0_t}:")
    for L in [25, 50, 75, 100]:
        print(f"  L_max={L:3d}: Gamma_1loop^(1) = {parts[L].real:+14.10f}{parts[L].imag:+14.10f}i")
    print(f"  |Delta(50->100)| = {abs(parts[100] - parts[50]):.4e}")
    print(f"  |Delta(75->100)| = {abs(parts[100] - parts[75]):.4e}")

# Cross-check S^3 TT degeneracy (l^2-1)
tot_s3, parts_s3, _ = gamma_1loop_ren(N2, q0_ref, L_max=100, deg_mode='S3')
print(f"\nCross-check S^3 tensor degeneracy (l^2 - 1) per polarization at q0 = {q0_ref}:")
for L in [25, 50, 75, 100]:
    print(f"  L_max={L:3d}: Gamma_1loop^(1,S3) = {parts_s3[L].real:+14.10f}{parts_s3[L].imag:+14.10f}i")
print(f"  |Delta(50->100)| = {abs(parts_s3[100] - parts_s3[50]):.4e}")
print(f"  |Delta(75->100)| = {abs(parts_s3[100] - parts_s3[75]):.4e}")
