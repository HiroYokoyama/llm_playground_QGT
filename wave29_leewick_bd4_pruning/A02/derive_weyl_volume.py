import numpy as np
from fractions import Fraction

def build_riemann_electric_weyl(lam):
    R = np.zeros((4, 4, 4, 4))
    E = np.diag(lam)
    for i in range(3):
        for j in range(3):
            R[0, i+1, 0, j+1] = E[i, j]
            R[i+1, 0, j+1, 0] = E[i, j]
            R[0, i+1, j+1, 0] = -E[i, j]
            R[i+1, 0, 0, j+1] = -E[i, j]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    R[i+1, j+1, k+1, l+1] = ((i==k)*E[j,l] - (i==l)*E[j,k]
                                             - (j==k)*E[i,l] + (j==l)*E[i,k])
    return R

def build_riemann_magnetic_weyl(B):
    R = np.zeros((4, 4, 4, 4))
    eps = np.zeros((3, 3, 3))
    eps[0,1,2] = eps[1,2,0] = eps[2,0,1] = 1.0
    eps[0,2,1] = eps[2,1,0] = eps[1,0,2] = -1.0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                val = sum(eps[j, k, l] * B[i, l] for l in range(3))
                R[0, i+1, j+1, k+1] = val
                R[i+1, 0, j+1, k+1] = -val
                R[0, i+1, k+1, j+1] = -val
                R[i+1, 0, k+1, j+1] = val
                R[j+1, k+1, 0, i+1] = val
                R[k+1, j+1, 0, i+1] = -val
                R[j+1, k+1, i+1, 0] = -val
                R[k+1, j+1, i+1, 0] = val
    return R

def build_riemann_dS4(H=1.0):
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    R = np.zeros((4, 4, 4, 4))
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    R[a, b, c, d] = H**2 * (eta[a, c]*eta[b, d] - eta[a, d]*eta[b, c])
    return R

def build_riemann_ESU(a=1.0):
    R = np.zeros((4, 4, 4, 4))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    R[i+1, j+1, k+1, l+1] = (1.0/a**2) * ((i==k)*(j==l) - (i==l)*(j==k))
    return R

def check_riemann(R, name):
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    Ric = np.einsum('ac,abcd->bd', eta, R)
    R_sc = float(np.einsum('bd,bd->', eta, Ric))
    K = float(np.einsum('abcd,ae,bf,cg,dh,efgh->', R, eta, eta, eta, eta, R))
    Ric2 = float(np.einsum('ab,ac,bd,cd->', Ric, eta, eta, Ric))
    C2 = K - 2*Ric2 + R_sc**2 / 3.0
    print(f"[{name}] R={R_sc:.3f}, R_00={Ric[0,0]:.3f}, Ric^2={Ric2:.3f}, K={K:.3f}, C^2={C2:.3f}")
    return Ric, R_sc, K, C2

def compute_diamond_volume_rnc_O2_vec(R, tau=1.0, n_theta=16, n_phi=32, n_t=20):
    """Fully vectorized exact RNC O(eps^2) causal diamond volume."""
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    M1 = -(1.0/3.0) * R
    # h2_{mn}(z) = (2/45) R_{malb} eta^{lp} R_{pcnd} z^a z^b z^c z^d
    # Notice for vector v: h2_{mn}(z) v^m v^n = (2/45) eta^{lp} [R_{malb} v^m z^a z^b] [R_{pcnd} z^c v^n z^d]
    # Let Q_l(z, v) = R_{malb} v^m z^a z^b => h2(z,v) = (2/45) eta^{lp} Q_l(z,v) Q_p(z,v)!
    # WAY faster (no 6-index tensor)!
    dh1 = M1 + np.transpose(M1, (0, 3, 2, 1))
    G1 = 0.5 * np.einsum('mp,pabd->mdab', eta,
                         dh1 + np.transpose(dh1, (0, 2, 1, 3)) - np.transpose(dh1, (1, 0, 2, 3)))

    # Symmetrized trace tensors for sqrt(-g):
    # h1_{mn}(x) = M1_{manb} x^a x^b
    # h2_{mn}(x) = (2/45) eta^{lp} Q_{ml}(x) Q_{np}(x) where Q_{ml}(x) = R_{malb} x^a x^b
    def sqrt_g_batch(X):
        # X: (N, 4)
        h1 = np.einsum('manb,Na,Nb->Nmn', M1, X, X)  # (N, 4, 4)
        Q = np.einsum('malb,Na,Nb->Nml', R, X, X)    # (N, 4, 4)
        # h2_{mn} = (2/45) Q_{ml} eta^{ll} Q_{nl} (since eta is diagonal)
        h2 = (2.0/45.0) * np.einsum('Nml,l,Nnl->Nmn', Q, np.diag(eta), Q)
        # A1 = eta * h1, A2 = eta * h2
        ed = np.diag(eta)
        A1 = h1 * ed[None, :, None]
        A2 = h2 * ed[None, :, None]
        trA1 = np.einsum('Nmm->N', A1)
        trA2 = np.einsum('Nmm->N', A2)
        trA1sq = np.einsum('Nmn,Nnm->N', A1, A1)
        g1 = 0.5 * trA1
        g2 = 0.5 * trA2 - 0.25 * trA1sq + 0.125 * trA1 * trA1
        return g1, g2

    def world_func_batch(y, X):
        # y: (4,), X: (N, 4)
        v = X - y[None, :]  # (N, 4)
        s1 = np.einsum('manb,a,b,Nm,Nn->N', M1, y, y, v, v)
        # z1'(s) = A*(0.5 - s) + B*(1/6 - 0.5*s^2)
        A = np.einsum('mdab,d,Na,Nb->Nm', G1, y, v, v)
        B = np.einsum('mdab,Nd,Na,Nb->Nm', G1, v, v, v)
        gl_s = np.array([0.5 - 0.5*np.sqrt(3.0/5.0), 0.5, 0.5 + 0.5*np.sqrt(3.0/5.0)])
        gl_w = np.array([5.0/18.0, 8.0/18.0, 5.0/18.0])
        ed = np.diag(eta)
        s2 = np.zeros(X.shape[0])
        for s, w in zip(gl_s, gl_w):
            z = y[None, :] + s * v
            Q_v = np.einsum('malb,Nm,Na,Nb->Nl', R, v, z, z)
            h2_vv = (2.0/45.0) * np.einsum('Nl,l,Nl->N', Q_v, ed, Q_v)
            z1p = A * (0.5 - s) + B * (1.0/6.0 - 0.5*s*s)
            z1p2 = np.einsum('Nm,m,Nm->N', z1p, ed, z1p)
            s2 += w * (h2_vv - z1p2)
        return s1, s2

    T = 0.5 * tau
    gl_u, gl_wu = np.polynomial.legendre.leggauss(n_t)
    t_pos = 0.5 * T * (gl_u + 1.0)
    wt_pos = 0.5 * T * gl_wu
    gl_mu, gl_wmu = np.polynomial.legendre.leggauss(n_theta)
    phis = np.linspace(0.0, 2.0*np.pi, n_phi, endpoint=False)
    w_phi = 2.0 * np.pi / n_phi
    gl_r, gl_wr = np.polynomial.legendre.leggauss(4)

    # Build angular grid (N_ang, 4)
    MU, PHI = np.meshgrid(gl_mu, phis, indexing='ij')
    WMU, _ = np.meshgrid(gl_wmu, phis, indexing='ij')
    ST = np.sqrt(np.maximum(0.0, 1.0 - MU*MU))
    n_grid = np.stack([np.zeros_like(MU), ST*np.cos(PHI), ST*np.sin(PHI), MU], axis=-1).reshape(-1, 4)
    w_ang = (WMU * w_phi).reshape(-1)

    V0 = V1 = V2 = 0.0
    for sign in (+1.0, -1.0):
        y = np.array([sign * T, 0.0, 0.0, 0.0])
        for t_abs, wt in zip(t_pos, wt_pos):
            t = sign * t_abs
            r0 = T - t_abs
            base = np.array([t, 0.0, 0.0, 0.0])[None, :]
            X0 = base + r0 * n_grid
            s1_0, s2_0 = world_func_batch(y, X0)
            eps_r = 1e-4 * T
            s1_p, _ = world_func_batch(y, base + (r0 + eps_r) * n_grid)
            s1_m, _ = world_func_batch(y, base + (r0 - eps_r) * n_grid)
            ds1_dr = (s1_p - s1_m) / (2.0 * eps_r)
            r1 = -s1_0 / (2.0 * r0)
            r2 = -(s2_0 + r1 * ds1_dr + r1 * r1) / (2.0 * r0)

            g1_0, _ = sqrt_g_batch(X0)
            I_g1 = np.zeros(n_grid.shape[0])
            I_g2 = np.zeros(n_grid.shape[0])
            for ur, wr in zip(gl_r, gl_wr):
                rr = 0.5 * r0 * (ur + 1.0)
                wrr = 0.5 * r0 * wr
                g1r, g2r = sqrt_g_batch(base + rr * n_grid)
                I_g1 += wrr * rr * rr * g1r
                I_g2 += wrr * rr * rr * g2r

            F0 = r0**3 / 3.0
            F1 = r0**2 * r1 + I_g1
            F2 = r0**2 * r2 + r0 * r1**2 + r0**2 * r1 * g1_0 + I_g2

            w_tot = wt * w_ang
            V0 += np.sum(w_tot * F0)
            V1 += np.sum(w_tot * F1)
            V2 += np.sum(w_tot * F2)

    return V0, V1 / V0, V2 / V0

if __name__ == "__main__":
    print("=== Curvature Tensors ===")
    check_riemann(build_riemann_dS4(1.0), "dS4")
    check_riemann(build_riemann_ESU(1.0), "ESU")
    check_riemann(build_riemann_electric_weyl([1., -1., 0.]), "E(1,-1,0)")
    check_riemann(build_riemann_magnetic_weyl(np.diag([1., -1., 0.])), "B(1,-1,0)")

    print("\n=== Benchmark vs Exact Analytic Solutions ===")
    V0_dS, c1_dS, c2_dS = compute_diamond_volume_rnc_O2_vec(build_riemann_dS4(1.0))
    print(f"dS4: c1={c1_dS:+.12f} (exact -1/6 = {-1/6:+.12f}, err={abs(c1_dS+1/6):.2e})")
    print(f"     c2={c2_dS:+.12f} (exact 11/480 = {11/480:+.12f}, err={abs(c2_dS-11/480):.2e})")

    V0_ESU, c1_ESU, c2_ESU = compute_diamond_volume_rnc_O2_vec(build_riemann_ESU(1.0))
    print(f"ESU: c1={c1_ESU:+.12f} (exact -1/30 = {-1/30:+.12f}, err={abs(c1_ESU+1/30):.2e})")
    print(f"     c2={c2_ESU:+.12f} (exact 1/1680 = {1/1680:+.12f}, err={abs(c2_ESU-1/1680):.2e})")

    print("\n=== EXACT O(tau^4) Electric & Magnetic Weyl^2 Terms in 4D Causal Diamond Volume ===")
    for label, lam in [("E(1,-1,0)", [1., -1., 0.]),
                       ("E(1,1,-2)", [1., 1., -2.]),
                       ("E(2,1,-3)", [2., 1., -3.])]:
        R_mat = build_riemann_electric_weyl(lam)
        E2 = sum(x*x for x in lam)
        _, c1, c2 = compute_diamond_volume_rnc_O2_vec(R_mat)
        rat = Fraction(c2 / E2).limit_denominator(1000000)
        print(f"{label:12s}: E^2={E2:4.1f}, c1={c1:+.2e}, c2/E^2={c2/E2:+.14f}  ≈ {rat}")

    for label, B_mat in [("B_xy=1", np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]])),
                         ("B(1,-1,0)", np.diag([1.,-1.,0.])),
                         ("B(1,1,-2)", np.diag([1.,1.,-2.]))]:
        R_mat = build_riemann_magnetic_weyl(B_mat)
        B2 = float(np.sum(B_mat * B_mat))
        _, c1, c2 = compute_diamond_volume_rnc_O2_vec(R_mat)
        rat = Fraction(c2 / B2).limit_denominator(1000000)
        print(f"{label:12s}: B^2={B2:4.1f}, c1={c1:+.2e}, c2/B^2={c2/B2:+.14f}  ≈ {rat}")
