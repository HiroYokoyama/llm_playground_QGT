"""Verify Kretschmann scalar K and benchmark runtime for Wave 16 Agent 1."""
import time
import numpy as np


def riemann_kretschmann(metric_fn, x0, eps=1e-5):
    """Compute Kretschmann scalar K = R_{abcd} R^{abcd} numerically via 4D finite differences."""
    def gamma(x):
        g = metric_fn(x)
        ginv = np.linalg.inv(g)
        dg = np.zeros((4, 4, 4))  # dg[s, m, n] = d_s g_{mn}
        for s in range(4):
            dx = np.zeros(4)
            dx[s] = eps
            dg[s] = (metric_fn(x + dx) - metric_fn(x - dx)) / (2 * eps)
        # Gamma^a_{mn} = 1/2 g^{al} (d_m g_{nl} + d_n g_{ml} - d_l g_{mn})
        gam = 0.5 * np.einsum('al,mnl->amn', ginv, dg + np.transpose(dg, (1, 0, 2)) - np.transpose(dg, (2, 0, 1)))
        return gam

    g0 = metric_fn(x0)
    ginv0 = np.linalg.inv(g0)
    gam0 = gamma(x0)
    dgam = np.zeros((4, 4, 4, 4))  # dgam[s, a, m, n] = d_s Gamma^a_{mn}
    for s in range(4):
        dx = np.zeros(4)
        dx[s] = eps
        dgam[s] = (gamma(x0 + dx) - gamma(x0 - dx)) / (2 * eps)

    # R^a_{bmn} = d_m Gamma^a_{nb} - d_n Gamma^a_{mb} + Gamma^a_{ml} Gamma^l_{nb} - Gamma^a_{nl} Gamma^l_{mb}
    # dgam[m, a, n, b] -> transpose (1, 3, 0, 2) gives [a, b, m, n]
    R_up = (
        np.transpose(dgam, (1, 3, 0, 2))
        - np.transpose(dgam, (1, 2, 0, 3))
        + np.einsum('aml,lnb->abmn', gam0, gam0)
        - np.einsum('anl,lmb->abmn', gam0, gam0)
    )
    R_down = np.einsum('ac,cbmn->abmn', g0, R_up)
    R_all_up = np.einsum('ap,bq,mr,ns,pqrs->abmn', ginv0, ginv0, ginv0, ginv0, R_down)
    K = np.einsum('abmn,abmn->', R_down, R_all_up)
    Ric = np.einsum('aman->mn', R_up)
    return float(K), float(np.max(np.abs(Ric)))


def schw_metric(M):
    def g(x):
        _, X, Y, Z = x
        r = np.sqrt(X*X + Y*Y + Z*Z)
        u = M / (2.0 * r)
        a = (1.0 - u) / (1.0 + u)
        psi = 1.0 + u
        return np.diag([-a*a, psi**4, psi**4, psi**4])
    return g


def kasner_metric(x):
    t = x[0]
    return np.diag([-1.0, t**(-2.0/3.0), t**(4.0/3.0), t**(4.0/3.0)])


print("=== 1. Verify Kretschmann Scalar & Vacuum Condition (R_ab = 0) ===")
r0 = 1.0
for mr in [0.05, 0.10, 0.15, 0.20]:
    M = mr * r0
    K_num, ric_err = riemann_kretschmann(schw_metric(M), np.array([0.0, r0, 0.0, 0.0]), eps=1e-4)
    r_areal = r0 * (1.0 + M / (2.0 * r0))**2
    K_exact = 48.0 * M**2 / r_areal**6
    print(f"Schwarzschild M/r0={mr:.2f}: K_num={K_num:.6f}, K_exact={K_exact:.6f}, rel_err={abs(K_num-K_exact)/K_exact:.2e}, max|Ric|={ric_err:.2e}, sqrt(K)={np.sqrt(K_exact):.4f}")

tc = 0.60
K_kas, ric_kas = riemann_kretschmann(kasner_metric, np.array([tc, 0.0, 0.0, 0.0]), eps=1e-4)
K_kas_exact = 64.0 / (27.0 * tc**4)
print(f"Kasner t_c={tc:.2f}:       K_num={K_kas:.6f}, K_exact={K_kas_exact:.6f}, rel_err={abs(K_kas-K_kas_exact)/K_kas_exact:.2e}, max|Ric|={ric_kas:.2e}, sqrt(K)={np.sqrt(K_kas_exact):.4f}")

print("\n=== 2. Check Diamond Bounds for Schwarzschild (tau=1.0, r0=1.0) ===")
for mr in [0.05, 0.10, 0.15, 0.20]:
    M = mr * r0
    u0 = M / (2.0 * r0)
    a0 = (1.0 - u0) / (1.0 + u0)
    T = 0.5 / a0
    n0 = (1.0 + u0)**3 / (1.0 - u0)
    dX = T / n0
    r_min = r0 - dX
    r_max = r0 + dX
    r_h = M / 2.0
    print(f"M/r0={mr:.2f}: T={T:.4f}, dX_approx={dX:.4f}, r_min={r_min:.4f}, r_max={r_max:.4f}, horizon r_h={r_h:.4f}, margin={r_min/r_h:.1f}x")
