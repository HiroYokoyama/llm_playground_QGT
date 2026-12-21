"""
Wave 8 Agent 1: Dynamical Causal Set d'Alembertian B_rho Spectral Dimension Bridge Verifier.

Part 1: Exact continuum-averaged 4D smeared Benincasa-Dowker-Sorkin d'Alembertian
        dispersion function F_BD(k^2 * l_eps^2) in momentum space, IR/UV limits,
        and dynamical spectral dimension d_S^BD(sigma) (plus EMS/cutoff analysis).

Part 2: Explicit discrete retarded Benincasa-Dowker d'Alembertian matrix B_eps
        on a 2D Minkowski causal diamond (N=800, l_eps=0.20) and a 4D Minkowski
        causal diamond (N=1500, l_eps=0.35).
        Computes H_eps = B_eps^dagger B_eps (and symmetrized B_sym = 0.5*(B_eps + B_eps^T))
        spectra and extracts d_S^disc(sigma) = -2 d ln Tr(exp(-sigma sqrt(H_eps))) / d ln sigma.
"""

import numpy as np
from scipy import integrate, special, linalg

# ==============================================================================
# PART 1: Continuum-Averaged 4D Non-Local BD d'Alembertian in Momentum Space
# ==============================================================================

# 4D Benincasa-Dowker-Sorkin coefficients
A0_4D = -4.0 / np.sqrt(6.0)
C_4D = np.array([1.0, -9.0, 16.0, -8.0])  # c0, c1, c2, c3
VOL_CONST_4D = np.pi / 24.0  # V_4(tau) = (pi/24) * tau^4


def f4_kernel(xi):
    """4D Benincasa-Dowker layer-summed kernel tilde{f}_4(xi)."""
    return (1.0 - 9.0 * xi + 8.0 * xi**2 - (4.0 / 3.0) * xi**3) * np.exp(-xi)


def verify_ir_moments():
    """Verify exact moment cancellations for the 4D BD kernel."""
    # Integral of xi^{-1/2} f4(xi) -> order k^{-2}
    I_m12, _ = integrate.quad(lambda xi: xi**(-0.5) * f4_kernel(xi), 0, np.inf, limit=200)
    # Integral of f4(xi) -> order k^0 log(k)
    I_0, _ = integrate.quad(lambda xi: f4_kernel(xi), 0, np.inf, limit=200)
    # Integral of ln(xi) f4(xi) -> order k^0 constant
    I_ln, _ = integrate.quad(lambda xi: np.log(xi) * f4_kernel(xi), 0, np.inf, limit=200)
    # Order k^2 term: from K_1(a) ~ a^3/16 * (ln(a/2) + gamma - 5/4)
    # Coefficient of k^2 in (4*pi/k) * int tau^2 K_1(k*tau) f4(xi) dtau
    # tau^5 dtau = (1/4) (24/pi)^{3/2} l_eps^6 xi^{1/2} dxi
    # (4*pi / 16) * (1/4) * (24/pi)^{3/2} * (1/4) * int xi^{1/2} ln(xi) f4(xi) dxi
    I_p12_ln, _ = integrate.quad(lambda xi: xi**0.5 * np.log(xi) * f4_kernel(xi), 0, np.inf, limit=200)
    I_p12, _ = integrate.quad(lambda xi: xi**0.5 * f4_kernel(xi), 0, np.inf, limit=200)
    coeff_k2 = (
        (4.0 * np.pi / 16.0)
        * (0.25 * (24.0 / np.pi)**1.5)
        * (0.25 * I_p12_ln + (np.log(0.5) + np.euler_gamma - 1.25 + 0.25 * np.log(24.0 / np.pi)) * I_p12)
    )
    pref = 4.0 / np.sqrt(6.0)
    return {
        "I_m12": I_m12,
        "I_0": I_0,
        "I_ln": I_ln,
        "I_p12": I_p12,
        "I_p12_ln": I_p12_ln,
        "pref_times_I_ln_over_4": 3.0 * I_ln,  # should be +1.0
        "pref_times_coeff_k2": pref * coeff_k2,  # should be +1.0 or -1.0
    }


def F_BD_4D_exact(kl):
    """
    Exact Euclideanized (spacelike p^2 = k^2 > 0) 4D Benincasa-Dowker-Sorkin
    dispersion function in units of l_eps = 1:
        F_BD(k^2) = (4/sqrt(6)) * [ 1 - (4*pi/k) * int_0^inf tau^2 K_1(k*tau) f4(pi*tau^4/24) dtau ]
    So that as k -> 0, F_BD(k^2) -> k^2 (verified below!).
    """
    if kl == 0.0:
        return 0.0
    # Use change of variable u = (pi/24)^{1/4} * tau so xi = u^4
    alpha = (24.0 / np.pi)**0.25  # tau = alpha * u
    ka = kl * alpha

    # To avoid numerical cancellation at very small kl, split or use high-precision quad
    # For kl < 0.08, subtract the exact 1/(ka*u) and (ka*u)/2*(ln(ka*u/2)+gamma-1/2) terms
    def integrand(u):
        xi = u**4
        a = ka * u
        if a < 1e-6:
            return 0.0
        # K_1(a) decays exponentially for large a
        val = u**2 * special.k1(a) * f4_kernel(xi)
        if kl < 0.15:
            # Subtract terms whose exact integrals are 0 and 1
            sub = (1.0 / a + 0.5 * a * (0.25 * np.log(xi))) * f4_kernel(xi) * u**2
            # Wait: subtract the full IR divergent/constant parts cleanly:
            ln_term = np.log(0.5 * ka) + np.euler_gamma - 0.5
            sub = u**2 * (1.0 / a + 0.5 * a * (ln_term + np.log(u))) * f4_kernel(xi)
            return val - sub
        return val

    # Integral limit: exp(-u^4) < 1e-16 for u > 2.5; also K_1(ka*u) decays for ka*u > 35
    u_max = min(2.6, max(2.6, 35.0 / max(ka, 1e-12)))
    if kl >= 0.15:
        u_max = min(2.6, 40.0 / ka)
        # Ensure we capture oscillatory/peaked region near u ~ 1/ka
        pts = [p for p in [1.0 / ka, 0.5, 1.0, 1.5, 2.0] if 0 < p < u_max]
        res, err = integrate.quad(integrand, 0.0, u_max, points=pts, epsabs=1e-14, epsrel=1e-12, limit=400)
        integral_val = (4.0 * np.pi / kl) * (alpha**3) * res
    else:
        # Exact value of the subtracted integral:
        # (4*pi/kl) * alpha^3 * int u^2 [1/(ka*u) + 0.5*ka*u*(ln_term + ln u)] f4(u^4) du
        # = 0 + 0 + 1.0 (analytically!)
        res, err = integrate.quad(integrand, 0.0, 2.6, points=[0.5, 1.0, 1.5, 2.0], epsabs=1e-15, epsrel=1e-13, limit=400)
        integral_val = 1.0 + (4.0 * np.pi / kl) * (alpha**3) * res

    pref = 4.0 / np.sqrt(6.0)
    return pref * (1.0 - integral_val)


def main():
    print("=" * 72)
    print("PART 1: EXACT 4D BENINCASA-DOWKER-SORKIN MOMENTUM-SPACE OPERATOR")
    print("=" * 72)

    moments = verify_ir_moments()
    print("\n--- Exact IR Moment Cancellations ---")
    for k, v in moments.items():
        print(f"  {k:28s} = {v:+.12e}")

    # Evaluate F_BD(k^2 * l_eps^2) across 5 decades in kl
    k_vals = np.array([
        0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0,
        1.5, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0
    ])
    F_vals = np.array([F_BD_4D_exact(k) for k in k_vals])
    plateau = 4.0 / np.sqrt(6.0)

    print("\n--- Dispersion Function F_BD(k^2 * l_eps^2) in units l_eps = 1 ---")
    print(f"  Exact UV plateau |a_0| = 4/sqrt(6) = {plateau:.8f}")
    print(f"  {'kl':>8s}  {'F_BD':>14s}  {'F_BD / k^2':>12s}  {'F_BD / |a0|':>12s}")
    for k, f in zip(k_vals, F_vals):
        print(f"  {k:8.4f}  {f:+14.8f}  {f / k**2:+12.6f}  {f / plateau:+12.6f}")

    # Dense grid for heat-kernel spectral dimension integral
    k_grid = np.geomspace(1e-3, 120.0, 600)
    F_grid = np.array([F_BD_4D_exact(k) for k in k_grid])
    # Extrapolate plateau for k > 120 if needed
    # Compute F_BD vs UV asymptotics: check power-law decay of (plateau - F_BD)
    tail_idx = k_grid >= 20.0
    # Fit |F_BD - plateau| ~ A * k^{-p}
    diff = plateau - F_grid[tail_idx]
    mask_pos = np.abs(diff) > 1e-12
    slope, intercept = np.polyfit(np.log(k_grid[tail_idx][mask_pos]), np.log(np.abs(diff[mask_pos])), 1)
    print(f"\n--- UV Asymptotic Fit (k*l_eps >= 20) ---")
    print(f"  F_BD(k) - 4/sqrt(6) ~ {np.sign(diff[-1]) * np.exp(intercept):.4e} * k^({slope:.4f})")
    print(f"  Max F_BD = {F_grid.max():.6f} at k*l_eps = {k_grid[np.argmax(F_grid)]:.4f}")
    print(f"  Min F_BD = {F_grid.min():.6f} at k*l_eps = {k_grid[np.argmin(F_grid)]:.4f}")
    print(f"  Any negative F_BD (instability/tachyonic modes)? {(F_grid < -1e-12).any()}")

    # Compute heat-kernel trace P_Lambda(sigma) = int_0^Lambda k^3 exp(-sigma * F_BD(k^2)) dk
    # for several UV cutoffs Lambda * l_eps = 10, 30, 100
    print("\n--- Dynamical Spectral Dimension d_S^BD(sigma) with UV Cutoff Lambda ---")
    sigma_grid = np.geomspace(1e-2, 1e3, 250)
    log_s = np.log(sigma_grid)

    for lam in [10.0, 30.0, 100.0]:
        m = k_grid <= lam
        kg = k_grid[m]
        fg = F_grid[m]
        # Trapezoidal integration in log(k): dk = k d(ln k)
        lk = np.log(kg)
        P = np.array([np.trapezoid(kg**4 * np.exp(-s * fg), lk) for s in sigma_grid])
        dS = -2.0 * np.gradient(np.log(P), log_s)
        print(f"\n  Cutoff Lambda * l_eps = {lam:.0f}:")
        print(f"    {'sigma/l_eps^2':>14s}  {'P(sigma)':>14s}  {'d_S^BD(sigma)':>14s}")
        for s_target in [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 500.0]:
            idx = np.argmin(np.abs(sigma_grid - s_target))
            print(f"    {sigma_grid[idx]:14.4f}  {P[idx]:14.6e}  {dS[idx]:14.4f}")
        print(f"    Peak d_S = {dS.max():.4f} at sigma/l_eps^2 = {sigma_grid[np.argmax(dS)]:.4f}")
        print(f"    UV (sigma=0.01) d_S = {dS[0]:.4f}; IR (sigma=500) d_S = {dS[np.argmin(np.abs(sigma_grid-500))]:.4f}")

    # Also test the Belenchia-Benincasa-Marciano-Modesto (2016) / Carlip-EMS
    # "modified heat kernel" using k^2 + c * k^4 * l^2 vs F_BD(k^2) + beta * k^4 * l^2
    # Wait: compute the standard 4D UV-regulated propagator / EMS effective dimension
    # using d_S^eff(k) = 4 / (1 + d ln F_BD / d ln(k^2))?
    # Note: for a dispersion F(k^2) ~ k^{2*gamma}, P(sigma) ~ sigma^{-d/(2*gamma)} => d_S = d / gamma!
    dlnF_dlnk2 = np.gradient(np.log(np.maximum(F_grid, 1e-30)), np.log(k_grid**2))
    dS_local_scaling = 4.0 / np.where(dlnF_dlnk2 > 1e-6, dlnF_dlnk2, np.nan)
    print("\n--- Local Scaling Dimension d_S^loc(k) = 4 / (d ln F_BD / d ln k^2) ---")
    print(f"  {'kl':>8s}  {'F_BD':>12s}  {'gamma=dlnF/dlnk2':>18s}  {'d_S^loc=4/gamma':>16s}")
    for kt in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0]:
        idx = np.argmin(np.abs(k_grid - kt))
        print(f"  {k_grid[idx]:8.4f}  {F_grid[idx]:12.6f}  {dlnF_dlnk2[idx]:18.6f}  {dS_local_scaling[idx]:16.4f}")

    # ==============================================================================
    # PART 2: Discrete Matrix Verification on 2D and 4D Minkowski Causal Diamonds
    # ==============================================================================
    print("\n" + "=" * 72)
    print("PART 2: DISCRETE RETARDED B_eps MATRIX SPECTRAL DIMENSION")
    print("=" * 72)

    rng = np.random.default_rng(42)

    def sample_minkowski_diamond(dim, N, L=1.0):
        """
        Poisson-like uniform sampling of N events inside a d-dimensional Minkowski
        causal diamond [-L/2, L/2] in null coordinates:
        t = (u+v)/2, r_vec uniform in spatial sphere of radius L/2 - |t|.
        Volume of d-dim causal diamond of height T=L:
          d=2: V = L^2 / 2
          d=4: V = pi * L^4 / 24
        """
        pts = []
        if dim == 2:
            u = rng.uniform(0.0, L / np.sqrt(2.0), size=N)
            v = rng.uniform(0.0, L / np.sqrt(2.0), size=N)
            t = (u + v) / np.sqrt(2.0)
            x = (u - v) / np.sqrt(2.0)
            pts = np.column_stack([t, x])
            vol = 0.5 * L**2
        elif dim == 4:
            # Rejection sample inside |t| + r <= L/2
            collected = []
            while len(collected) < N:
                batch = max(4 * N, 10000)
                t_b = rng.uniform(-L / 2.0, L / 2.0, size=batch)
                x_b = rng.uniform(-L / 2.0, L / 2.0, size=(batch, 3))
                r_b = np.linalg.norm(x_b, axis=1)
                ok = (np.abs(t_b) + r_b) <= (L / 2.0)
                if np.any(ok):
                    collected.append(np.column_stack([t_b[ok], x_b[ok]]))
                if sum(len(c) for c in collected) >= N:
                    break
            pts = np.vstack(collected)[:N]
            vol = (np.pi / 24.0) * L**4
        else:
            raise ValueError("dim must be 2 or 4")

        # Sort by time coordinate so causal matrix is strictly lower triangular
        order = np.argsort(pts[:, 0])
        pts = pts[order]
        rho = N / vol
        return pts, vol, rho

    def build_bd_matrix(pts, dim, rho, l_eps):
        """
        Construct the discrete smeared retarded Benincasa-Dowker operator B_eps.
        Uses exact Sorkin/Benincasa-Dowker coefficients and smearing parameter
        eps = (l / l_eps)^d = 1 / (rho * l_eps^d).
        """
        N = len(pts)
        dt = pts[:, 0:1] - pts[:, 0:1].T  # dt[i, j] = t_i - t_j
        if dim == 2:
            dx = pts[:, 1:2] - pts[:, 1:2].T
            dr2 = dx**2
        else:
            dr2 = np.zeros((N, N), dtype=np.float64)
            for c in range(1, dim):
                dc = pts[:, c:c+1] - pts[:, c:c+1].T
                dr2 += dc**2
        tau2 = dt**2 - dr2
        # Causal matrix C[i, j] = 1 iff y_j strictly precedes y_i (t_i > t_j and tau^2 > 0)
        C = (dt > 0.0) & (tau2 > 0.0)
        # Number of elements strictly between j and i: n(i, j) = (C @ C)[i, j]
        # Compute in float32/float64 for speed
        C_f = C.astype(np.float64)
        n_between = (C_f @ C_f)  # exact integer counts since N <= 1500

        # Smearing parameter eps = (l / l_eps)^d
        l_disc = rho**(-1.0 / dim)
        eps = min(1.0, (l_disc / l_eps)**dim)
        one_minus_eps = 1.0 - eps

        if dim == 2:
            # Sorkin 2D smeared kernel f_2(n, eps) = (1-eps)^n * [1 - 2*eps*n/(1-eps) + eps^2*n*(n-1)/(2*(1-eps)^2)]
            # Note: B_eps = (2 * eps / l^2) * [ -phi(x) + 2 * eps * sum_{y < x} f_2(n, eps) phi(y) ]
            # Wait: at eps=1, l_eps=l_disc, f_2(0)=1, f_2(1)=-2, f_2(2)=1, prefactor 2/l^2 * (-phi + 2*(N0 - 2*N1 + N2))
            if eps >= 1.0 - 1e-12:
                W = np.zeros((N, N), dtype=np.float64)
                W[C & (n_between == 0)] = 1.0
                W[C & (n_between == 1)] = -2.0
                W[C & (n_between == 2)] = 1.0
                B = (2.0 / l_disc**2) * (-np.eye(N) + 2.0 * W)
            else:
                q = eps / one_minus_eps
                # Avoid overflow in (1-eps)^n using mask
                W = np.zeros((N, N), dtype=np.float64)
                idx = np.where(C)
                n_v = n_between[idx]
                poly = 1.0 - 2.0 * q * n_v + 0.5 * (q**2) * n_v * (n_v - 1.0)
                W[idx] = (one_minus_eps**n_v) * poly
                # Standard Sorkin smeared prefactor: 2*eps/l^2 * [-phi + 2*eps * sum W phi]
                B = (2.0 * eps / l_disc**2) * (-np.eye(N) + 2.0 * eps * W)
        elif dim == 4:
            # 4D smeared Benincasa-Dowker-Glaser kernel:
            # c0=1, c1=-9, c2=16, c3=-8
            # f_4(n, eps) = (1-eps)^n * sum_{k=0}^3 c_k * C(n, k) * (eps/(1-eps))^k
            # Prefactor: (4 * sqrt(eps) / (sqrt(6) * l^2)) * [-phi + eps * sum W phi]
            if eps >= 1.0 - 1e-12:
                W = np.zeros((N, N), dtype=np.float64)
                W[C & (n_between == 0)] = 1.0
                W[C & (n_between == 1)] = -9.0
                W[C & (n_between == 2)] = 16.0
                W[C & (n_between == 3)] = -8.0
                B = (4.0 / (np.sqrt(6.0) * l_disc**2)) * (-np.eye(N) + W)
            else:
                q = eps / one_minus_eps
                W = np.zeros((N, N), dtype=np.float64)
                idx = np.where(C)
                n_v = n_between[idx]
                poly = (
                    1.0
                    - 9.0 * q * n_v
                    + 8.0 * (q**2) * n_v * (n_v - 1.0)
                    - (4.0 / 3.0) * (q**3) * n_v * (n_v - 1.0) * (n_v - 2.0)
                )
                W[idx] = (one_minus_eps**n_v) * poly
                B = (4.0 * np.sqrt(eps) / (np.sqrt(6.0) * l_disc**2)) * (-np.eye(N) + eps * W)

        return B, eps, l_disc, C

    def spectral_dim_from_eigs(eigs, sigma_grid):
        """d_S(sigma) = -2 d ln Tr(exp(-sigma * eigs)) / d ln sigma"""
        # Shift-stable log-sum-exp
        P_log = np.array([
            special.logsumexp(-s * eigs) for s in sigma_grid
        ])
        dS = -2.0 * np.gradient(P_log, np.log(sigma_grid))
        return P_log, dS

    for dim, N, l_eps in [(2, 800, 0.20), (4, 1500, 0.35)]:
        print(f"\n--- {dim}D Minkowski Causal Diamond: N = {N}, l_eps = {l_eps:.2f} ---")
        pts, vol, rho = sample_minkowski_diamond(dim, N, L=1.0)
        B, eps, l_disc, C = build_bd_matrix(pts, dim, rho, l_eps)
        n_rel = int(C.sum())
        print(f"  Diamond volume V = {vol:.6f}, density rho = {rho:.2f}, l_disc = {l_disc:.5f}")
        print(f"  Smearing eps = (l_disc/l_eps)^{dim} = {eps:.6f}, causal relations = {n_rel} (density={n_rel/(N*(N-1)/2):.4f})")
        # Diagnostic: check B applied to constant field on bulk (latest 20% of events)
        const_res = B @ np.ones(N)
        bulk_mask = np.arange(N) >= int(0.8 * N)
        print(f"  Mean |B*1| (all) = {np.mean(np.abs(const_res)):.4f}, (top 20% time) = {np.mean(np.abs(const_res[bulk_mask])):.4f}, mean(B*1) top 20% = {np.mean(const_res[bulk_mask]):.4f}")

        # Singular values of B_eps = sqrt(eigenvalues of H_eps = B_eps^dagger B_eps)
        sv = linalg.svdvals(B)
        # Also symmetrized Hermitian operator B_sym = 0.5 * (B + B^T)
        B_sym = 0.5 * (B + B.T)
        evals_sym = linalg.eigvalsh(B_sym)

        print(f"  sqrt(H_eps) = svd(B_eps): min={sv.min():.6e}, median={np.median(sv):.4f}, max={sv.max():.4f}, cond={sv.max()/max(sv.min(),1e-15):.2e}")
        print(f"  B_sym eigvals:            min={evals_sym.min():.4f}, max={evals_sym.max():.4f}, frac<0={(evals_sym < 0).mean():.4f}")

        # Compute spectral dimension from Tr(exp(-sigma * sqrt(H_eps)))
        # Scale sigma relative to 1 / sv_median so we see full UV -> IR sweep
        s_min = 1e-3 / sv.max()
        s_max = 1e2 / max(sv.min(), sv.max() * 1e-4)
        sigma_grid = np.geomspace(s_min, s_max, 250)
        _, dS_sv = spectral_dim_from_eigs(sv, sigma_grid)

        # Also in terms of dimensionless sigma_norm = sigma / l_eps^2
        s_norm = sigma_grid / (l_eps**2)

        # Also from Tr(exp(-sigma * |evals_sym|))
        _, dS_sym = spectral_dim_from_eigs(np.abs(evals_sym), sigma_grid)

        # Also from H_eps = B^T B directly: Tr(exp(-sigma * H_eps))
        s2_grid = np.geomspace(1e-3 / (sv.max()**2), 1e2 / max(sv.min()**2, sv.max()**2 * 1e-8), 250)
        _, dS_H = spectral_dim_from_eigs(sv**2, s2_grid)

        print(f"\n  Spectral dimension from Tr(exp(-sigma * sqrt(H_eps))):")
        print(f"    {'sigma':>12s}  {'sigma/l_eps^2':>14s}  {'d_S(sqrt H)':>12s}  {'d_S(|B_sym|)':>12s}")
        sample_idxs = np.linspace(0, len(sigma_grid) - 1, 14, dtype=int)
        for idx in sample_idxs:
            print(f"    {sigma_grid[idx]:12.5e}  {s_norm[idx]:14.5e}  {dS_sv[idx]:12.4f}  {dS_sym[idx]:12.4f}")
        print(f"    Peak d_S(sqrt H) = {dS_sv.max():.4f} at sigma = {sigma_grid[np.argmax(dS_sv)]:.5e} (sigma/l_eps^2 = {s_norm[np.argmax(dS_sv)]:.5e})")
        print(f"    Peak d_S(|B_sym|) = {dS_sym.max():.4f} at sigma = {sigma_grid[np.argmax(dS_sym)]:.5e}")
        print(f"    Peak d_S(H_eps = B^T B) = {dS_H.max():.4f} at sigma = {s2_grid[np.argmax(dS_H)]:.5e}")


if __name__ == "__main__":
    main()
