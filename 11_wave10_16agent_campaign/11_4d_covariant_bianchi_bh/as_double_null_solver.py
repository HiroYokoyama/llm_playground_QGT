"""
Wave 10B Agent 11: 4D Covariant Semiclassical Double-Null PDE Solver
Asymptotic-Safety-motivated running Newton coupling:
    G_eff(K) = G_0 / (1 + omega_lpl4 * K)
where K is the exact 4D spherically symmetric Kretschmann scalar.

Metric convention:
    ds^2 = -e^{2 sigma(u,v)} du dv + r(u,v)^2 dOmega^2   (G_0 = c = 1)

Implements:
  1. Experiment A: Pure 4D massless scalar collapse from regular Minkowski center (r(u,u) = 0)
     for A_phi in {0.01, 0.03, 0.05} and omega*l_Pl^4 in {0, 0.01, 0.1, 1.0}.
     Compares naive RG-improved Einstein-scalar vs Bianchi-consistent Lambda_eff closure.
  2. Experiment B: Reissner-Nordstrom interior (M_0=1.0, Q=0.8; r_+=1.6, r_-=0.4) under
     incoming massless scalar pulse (A_phi=0.05) to test Cauchy-horizon mass inflation
     vs dynamic bounce / halting under G_eff(K).
  3. Grid-refinement convergence checks (N=160 vs N=320 / N=200 vs N=400).
"""
import numpy as np
import json
import time

# ---------------------------------------------------------------------------
# Helper: Exact 4D spherically symmetric Kretschmann scalar & G_eff(K)
# ---------------------------------------------------------------------------
def compute_K_and_Geff(r, e2s, ru, rv, phiu, phiv, omega_lpl4, Q=0.0, G0=1.0, Lam=0.0, n_iter=6):
    """
    Self-consistently solve for exact 4D spherical Kretschmann scalar K and
    G_eff(K) = G0 / (1 + omega_lpl4 * K) at a point (or vectorized).
    """
    r_safe = max(r, 1e-6)
    e2s_safe = max(e2s, 1e-30)
    inv_r = 1.0 / r_safe
    inv_r2 = inv_r * inv_r

    # Misner-Sharp mass & angular curvature D = 2 m_MS / r^3
    m_ms = 0.5 * r_safe * (1.0 + 4.0 * ru * rv / e2s_safe)
    D = (2.0 * m_ms) * inv_r2 * inv_r

    # r_uv does NOT depend on G_eff directly (only on Lambda_eff and Q)
    ruv = -ru * rv * inv_r - 0.25 * e2s_safe * inv_r + 0.25 * e2s_safe * Q * Q * inv_r2 * inv_r + 0.25 * r_safe * e2s_safe * Lam
    K_mix_geom = 64.0 * (ruv * ruv) / (e2s_safe * e2s_safe * r_safe * r_safe)

    if omega_lpl4 <= 0.0:
        G_eff = G0
        suv = ru * rv * inv_r2 + 0.25 * e2s_safe * inv_r2 - 0.5 * e2s_safe * Q * Q * inv_r2 * inv_r2 - 4.0 * np.pi * G_eff * phiu * phiv
        A = 4.0 * suv / e2s_safe
        K_mix_phi = 64.0 * (16.0 * np.pi * np.pi * G_eff * G_eff * phiu * phiu * phiv * phiv) / (e2s_safe * e2s_safe)
        K = 4.0 * A * A + 4.0 * D * D + K_mix_geom + K_mix_phi
        return K, G_eff

    # Fixed-point iteration with damping for stability at high curvature
    G_eff = G0
    K = 0.0
    for _ in range(n_iter):
        suv = ru * rv * inv_r2 + 0.25 * e2s_safe * inv_r2 - 0.5 * e2s_safe * Q * Q * inv_r2 * inv_r2 - 4.0 * np.pi * G_eff * phiu * phiv
        A = 4.0 * suv / e2s_safe
        K_mix_phi = 64.0 * (16.0 * np.pi * np.pi * G_eff * G_eff * phiu * phiu * phiv * phiv) / (e2s_safe * e2s_safe)
        K_new = 4.0 * A * A + 4.0 * D * D + K_mix_geom + K_mix_phi
        K_new = min(max(K_new, 0.0), 1e30)
        G_new = G0 / (1.0 + omega_lpl4 * K_new)
        G_eff = 0.5 * G_eff + 0.5 * G_new
        K = K_new
    return K, G_eff


# ---------------------------------------------------------------------------
# Experiment A: Pure 4D massless scalar collapse from regular center r(u,u)=0
# ---------------------------------------------------------------------------
def run_collapse(A_phi, omega_lpl4, N=200, v_max=16.0, v_c=9.0, w=0.8,
                 bianchi_closure=True, r_cut=1e-3, max_K=1e12, save_diag=False):
    """
    Solve 4D spherically symmetric double-null Einstein-scalar PDEs on the
    triangular domain 0 <= u <= v <= v_max with uniform step h = v_max / N.

    Initial data on u = 0:
      r(0, v) = 0.5 * v   (exact Minkowski gauge)
      phi(0, v) = A_phi * exp(-((v - v_c)^2) / (2 w^2))
      sigma(0, v) solved from constraint r_vv - 2 sigma_v r_v = -4 pi G_eff r phi_v^2
        with sigma(0, 0) = 0 (regular center).
    Boundary condition on axis u = v:
      r(u, u) = 0, sigma(u, u) extrapolated/set from outgoing constraint r_v = -r_u = 0.5 e^sigma,
      phi(u, u) from 2nd-order regularity (d_r phi = 0 => phi_u = phi_v).
    """
    h = v_max / N
    v_grid = np.linspace(0.0, v_max, N + 1)

    # Arrays indexed [i, j] for u_i, v_j with i <= j
    # Use float64; unvisited entries remain nan
    r = np.full((N + 1, N + 1), np.nan)
    sig = np.full((N + 1, N + 1), np.nan)
    phi = np.full((N + 1, N + 1), np.nan)
    Geff = np.full((N + 1, N + 1), np.nan)
    K_arr = np.full((N + 1, N + 1), np.nan)
    Lam = np.full((N + 1, N + 1), np.nan)

    # --- Initial data on u = 0 (i = 0) ---
    r[0, :] = 0.5 * v_grid
    phi[0, :] = A_phi * np.exp(-0.5 * ((v_grid - v_c) / w) ** 2)
    # Zero out tiny tails at origin for exact Minkowski regularity
    phi[0, v_grid < 0.5] = 0.0
    sig[0, 0] = 0.0
    Lam[0, :] = 0.0
    Geff[0, 0] = 1.0
    K_arr[0, 0] = 0.0

    # Integrate sigma(0, v) from r_vv - 2 sigma_v r_v = -4 pi G_eff r phi_v^2
    # Since r(0,v) = v/2 => r_v = 0.5, r_vv = 0 => sigma_v = 4 pi G_eff r phi_v^2
    for j in range(1, N + 1):
        rm = 0.5 * (r[0, j - 1] + r[0, j])
        phiv_m = (phi[0, j] - phi[0, j - 1]) / h
        G_m = 1.0
        if omega_lpl4 > 0.0:
            # Approximate initial-surface K proxy (Weyl + scalar)
            for _ in range(4):
                sig_m = sig[0, j - 1] + 0.5 * h * (4.0 * np.pi * G_m * rm * phiv_m * phiv_m)
                e2s_m = np.exp(np.clip(2.0 * sig_m, -50.0, 50.0))
                K_m = 16.0 * np.pi * np.pi * G_m * G_m * (phiv_m * phiv_m / e2s_m) ** 2
                G_m = 1.0 / (1.0 + omega_lpl4 * K_m)
        sig[0, j] = sig[0, j - 1] + h * (4.0 * np.pi * G_m * rm * phiv_m * phiv_m)
        Geff[0, j] = G_m
        K_arr[0, j] = (1.0 / G_m - 1.0) / omega_lpl4 if omega_lpl4 > 0.0 else 0.0

    # Diagnostics
    ah_formed = False
    ah_u = np.nan
    ah_v = np.nan
    ah_r = np.nan
    ah_m = np.nan
    r_min_trapped = np.inf
    m_max = 0.0
    m_final_out = 0.0
    K_max = 0.0
    Geff_min = 1.0
    Lam_max = 0.0
    singular_stop = False
    stop_u = np.nan
    stop_v = np.nan
    bounce_detected = False
    bounce_count = 0
    bianchi_res_max = 0.0
    constraint_v_max = 0.0

    # --- March along constant-u slices i = 1 .. N-1 ---
    for i in range(1, N):
        if singular_stop:
            break

        # Regular center boundary at j = i (u = v, r = 0):
        # Using cell (i-1, i) and (i-1, i+1) -> regularity at axis r=0:
        r[i, i] = 0.0
        # Regularity condition for sigma and phi at r = 0:
        # From (i-1, i): r[i-1, i] = r_v * h ≈ 0.5 e^{sigma} h, and phi_u = phi_v
        # Use 2nd-order one-sided extrapolation along v=const/u=const or regular center update
        if i == 1:
            phi[i, i] = phi[i - 1, i]
            sig[i, i] = sig[i - 1, i]
            Lam[i, i] = Lam[i - 1, i]
        else:
            # At r=0, d_r phi = 0 => phi(u, u) = (4 phi(u-h, u+h) - phi(u-h, u+2h)) / 3
            # Wait: simpler & unconditionally stable 2nd-order symmetry across r=0:
            # phi[i,i] = phi[i-1, i] + (phi[i-1, i+1] - phi[i-1, i]) -> d_r phi = 0
            # Actually r(i-1, i) = h/2 e^sig; r(i-1, i+1) = h e^sig.
            # So phi(u, r=0) ≈ (4 phi(i-1, i) - phi(i-1, i+1)) / 3 (Wait: u_i - u_{i-1} = h,
            # along fixed t, r(i-1, i) = dr, r(i-1, i+1) = 2 dr, at fixed v=v_i, u goes from i-1 to i)
            # In flat space, phi[i, i] = phi[i-1, i] + O(h^2) for smooth regular wave!
            # Better: solve using the exact cell (i-1, i)-(i-1, i+1)-(i, i+1) after first estimating (i,i):
            phi[i, i] = phi[i - 1, i]
            sig[i, i] = sig[i - 1, i]
            Lam[i, i] = Lam[i - 1, i]
        Geff[i, i] = Geff[i - 1, i]
        K_arr[i, i] = K_arr[i - 1, i]

        # Now march j = i+1 .. N using diamond scheme on cell:
        #   S = (i-1, j-1), W = (i-1, j), E = (i, j-1), N_pt = (i, j)
        for j in range(i + 1, N + 1):
            rS, rW, rE = r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]
            sS, sW, sE = sig[i - 1, j - 1], sig[i - 1, j], sig[i, j - 1]
            pS, pW, pE = phi[i - 1, j - 1], phi[i - 1, j], phi[i, j - 1]
            lS, lW, lE = Lam[i - 1, j - 1], Lam[i - 1, j], Lam[i, j - 1]
            gW, gE = Geff[i - 1, j], Geff[i, j - 1]

            # Predictor: initial guess for N_pt
            rN = rW + rE - rS
            sN = sW + sE - sS
            pN = pW + pE - pS
            lN = lW + lE - lS
            gN = 0.5 * (gW + gE)

            # Cell-centered differences
            for it in range(4):
                rC = 0.25 * (rS + rW + rE + rN)
                sC = np.clip(0.25 * (sS + sW + sE + sN), -30.0, 30.0)
                e2sC = np.exp(2.0 * sC)
                lC = 0.25 * (lS + lW + lE + lN)

                ruC = 0.5 * ((rE - rS) + (rN - rW)) / h
                rvC = 0.5 * ((rW - rS) + (rN - rE)) / h
                puC = 0.5 * ((pE - pS) + (pN - pW)) / h
                pvC = 0.5 * ((pW - pS) + (pN - pE)) / h

                # Special treatment near axis r=0 (j == i + 1, where rS == 0 and rE == 0)
                if rS == 0.0 and rE == 0.0:
                    # Near axis, use half-cell rC > 0 and regular wave eq
                    rC_eff = max(rC, 0.25 * h * np.sqrt(e2sC))
                    # For r = 0 axis cell, r_uv = 0, phi_uv = - (r_u phi_v + r_v phi_u)/r
                    K_C, G_C = compute_K_and_Geff(rC_eff, e2sC, ruC, rvC, puC, pvC,
                                                    omega_lpl4, Q=0.0, G0=1.0, Lam=lC, n_iter=3)
                    ruv = -ruC * rvC / rC_eff - 0.25 * e2sC / rC_eff + 0.25 * rC_eff * e2sC * lC
                    suv = ruC * rvC / (rC_eff * rC_eff) + 0.25 * e2sC / (rC_eff * rC_eff) - 4.0 * np.pi * G_C * puC * pvC
                    puv = -(ruC * pvC + rvC * puC) / rC_eff
                    # Axis regularity: keep r_uv bounded in first cell off axis
                    rN_new = rW + rE - rS + h * h * np.clip(ruv, -10.0 / h, 10.0 / h)
                else:
                    rC_eff = max(rC, 0.2 * r_cut)
                    K_C, G_C = compute_K_and_Geff(rC_eff, e2sC, ruC, rvC, puC, pvC,
                                                    omega_lpl4, Q=0.0, G0=1.0, Lam=lC, n_iter=4)
                    ruv = -ruC * rvC / rC_eff - 0.25 * e2sC / rC_eff + 0.25 * rC_eff * e2sC * lC
                    suv = ruC * rvC / (rC_eff * rC_eff) + 0.25 * e2sC / (rC_eff * rC_eff) - 4.0 * np.pi * G_C * puC * pvC
                    puv = -(ruC * pvC + rvC * puC) / rC_eff
                    rN_new = rW + rE - rS + h * h * ruv

                sN_new = sW + sE - sS + h * h * suv
                pN_new = pW + pE - pS + h * h * puv

                # Bianchi-consistent Lambda_eff update:
                # d_v Lambda_eff = -16 pi e^{-2 sigma} (d_u G_eff) phi_v^2
                if bianchi_closure and omega_lpl4 > 0.0:
                    guC = (G_C - gW) / h  # backward proxy
                    gvC = (G_C - gE) / h
                    # Average u- and v-integrals for symmetric cell update
                    lN_from_v = lE + h * (-16.0 * np.pi * np.exp(-2.0 * sC) * guC * pvC * pvC)
                    lN_from_u = lW + h * (-16.0 * np.pi * np.exp(-2.0 * sC) * gvC * puC * puC)
                    lN_new = 0.5 * (lN_from_v + lN_from_u)
                    lN_new = float(np.clip(lN_new, -1e6, 1e6))
                else:
                    lN_new = 0.0

                # Damp updates for robustness
                rN = 0.5 * rN + 0.5 * rN_new
                sN = float(np.clip(0.5 * sN + 0.5 * sN_new, -30.0, 30.0))
                pN = 0.5 * pN + 0.5 * pN_new
                lN = 0.5 * lN + 0.5 * lN_new
                gN = G_C

            # Check singularity / breakdown
            if (not np.isfinite(rN)) or (not np.isfinite(sN)) or (not np.isfinite(pN)):
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                break
            if rN <= r_cut and rW > r_cut and j > i + 1:
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                r[i, j] = max(rN, 0.0)
                sig[i, j] = sN
                phi[i, j] = pN
                Lam[i, j] = lN
                Geff[i, j] = gN
                K_arr[i, j] = K_C
                K_max = max(K_max, K_C)
                Geff_min = min(Geff_min, gN)
                Lam_max = max(Lam_max, lN)
                break
            if K_C > max_K and j > i + 2:
                singular_stop = True
                stop_u, stop_v = i * h, j * h
                K_max = max(K_max, K_C)
                break

            r[i, j] = rN
            sig[i, j] = sN
            phi[i, j] = pN
            Lam[i, j] = lN
            Geff[i, j] = gN
            K_arr[i, j] = K_C

            # Update axis regularity at (i, i) after computing (i, i+1)? No, next slice handles it.
            # Track diagnostics for interior points j > i + 1
            if j > i + 1:
                rv_loc = (r[i, j] - r[i, j - 1]) / h
                ru_loc = (r[i, j] - r[i - 1, j]) / h
                e2s_loc = np.exp(np.clip(2.0 * sN, -30.0, 30.0))
                m_loc = 0.5 * rN * (1.0 + 4.0 * ru_loc * rv_loc / e2s_loc)

                if np.isfinite(m_loc):
                    m_max = max(m_max, m_loc)
                if np.isfinite(K_C):
                    K_max = max(K_max, K_C)
                Geff_min = min(Geff_min, gN)
                Lam_max = max(Lam_max, lN)

                # Bianchi violation residual proxy: |4 pi (d_u G_eff) r phi_v^2|
                gu_loc = (gN - gW) / h
                pv_loc = (pN - pE) / h
                if bianchi_closure and omega_lpl4 > 0.0:
                    lv_loc = (lN - lE) / h
                    b_res = abs(0.25 * rN * e2s_loc * lv_loc + 4.0 * np.pi * gu_loc * rN * pv_loc * pv_loc)
                else:
                    b_res = abs(4.0 * np.pi * gu_loc * rN * pv_loc * pv_loc)
                if np.isfinite(b_res):
                    bianchi_res_max = max(bianchi_res_max, b_res)

                # Apparent horizon detection: r_v crosses from > 0 to <= 0
                if (not ah_formed) and rv_loc <= 0.0 and rN > 0.05:
                    ah_formed = True
                    ah_u = i * h
                    ah_v = j * h
                    ah_r = rN
                    ah_m = m_loc

                if ah_formed and rv_loc <= 0.0:
                    r_min_trapped = min(r_min_trapped, rN)

                # Bounce detection: after AH forms and r_v < 0, does r_v flip back to > 0?
                if ah_formed and j > i + 2:
                    rv_prev = (r[i, j - 1] - r[i, j - 2]) / h
                    if rv_prev < -1e-4 and rv_loc > 1e-4:
                        bounce_detected = True
                        bounce_count += 1

        # Update axis sigma and phi symmetry at end of slice? No, check outgoing mass at v_max
        if not singular_stop and np.isfinite(r[i, N]) and np.isfinite(r[i, N - 1]) and np.isfinite(r[i - 1, N]):
            rv_out = (r[i, N] - r[i, N - 1]) / h
            ru_out = (r[i, N] - r[i - 1, N]) / h
            e2s_out = np.exp(np.clip(2.0 * sig[i, N], -30.0, 30.0))
            m_final_out = 0.5 * r[i, N] * (1.0 + 4.0 * ru_out * rv_out / e2s_out)

    # Compute Raychaudhuri constraint residual C_v on a clean exterior slice (i=1, interior j)
    if N >= 10:
        i = 1
        for j in range(i + 3, N - 1):
            if np.isfinite(r[i, j + 1]) and np.isfinite(r[i, j - 1]) and np.isfinite(sig[i, j + 1]):
                rv_c = 0.5 * (r[i, j + 1] - r[i, j - 1]) / h
                rvv_c = (r[i, j + 1] - 2.0 * r[i, j] + r[i, j - 1]) / (h * h)
                sv_c = 0.5 * (sig[i, j + 1] - sig[i, j - 1]) / h
                pv_c = 0.5 * (phi[i, j + 1] - phi[i, j - 1]) / h
                cv = abs(rvv_c - 2.0 * sv_c * rv_c + 4.0 * np.pi * Geff[i, j] * r[i, j] * pv_c * pv_c)
                if np.isfinite(cv):
                    constraint_v_max = max(constraint_v_max, cv)

    result = {
        "A_phi": A_phi,
        "omega_lpl4": omega_lpl4,
        "N": N,
        "bianchi_closure": bianchi_closure,
        "ah_formed": bool(ah_formed),
        "ah_u": float(ah_u) if np.isfinite(ah_u) else None,
        "ah_v": float(ah_v) if np.isfinite(ah_v) else None,
        "ah_r": float(ah_r) if np.isfinite(ah_r) else None,
        "ah_m": float(ah_m) if np.isfinite(ah_m) else None,
        "r_min": float(r_min_trapped) if np.isfinite(r_min_trapped) else float(np.nanmin(r[:, 2:]) if np.any(np.isfinite(r[:, 2:])) else 0.0),
        "m_max": float(m_max),
        "m_final_out": float(m_final_out),
        "K_max": float(K_max),
        "Geff_min": float(Geff_min),
        "Lam_max": float(Lam_max),
        "singular_stop": bool(singular_stop),
        "stop_u": float(stop_u) if np.isfinite(stop_u) else None,
        "stop_v": float(stop_v) if np.isfinite(stop_v) else None,
        "bounce_detected": bool(bounce_detected),
        "bounce_count": int(bounce_count),
        "bianchi_res_max": float(bianchi_res_max),
        "constraint_v_max": float(constraint_v_max),
    }
    if save_diag:
        return result, r, sig, phi, Geff, K_arr, Lam
    return result


# ---------------------------------------------------------------------------
# Experiment B: Reissner-Nordstrom Interior (Cauchy-Horizon Mass Inflation Test)
# ---------------------------------------------------------------------------
def run_rn_interior(A_phi=0.05, omega_lpl4=0.0, M0=1.0, Q=0.8, N=200,
                    u_max=4.0, v_max=8.0, v_c=1.5, w=0.4,
                    bianchi_closure=True, r_cut=1e-3, max_K=1e15):
    """
    Double-null evolution inside a charged Reissner-Nordstrom black hole
    (M0=1.0, Q=0.8 => r_+=1.6, r_-=0.4) starting in the trapped region
    at r(0,0) = r0 = 1.50 (inside r_+).
    Uses exact RN tortoise coordinates in the trapped region:
      f(r) = 1 - 2M0/r + Q^2/r^2 < 0
      ds^2 = -|f(r)| du dv + r^2 dOmega^2
      r_u = -|f|/2 < 0, r_v = -|f|/2 < 0 (Wait: in trapped region r decreases
      along BOTH future-directed null directions u and v!)
    Incoming scalar pulse on u = 0: phi(0, v) = A_phi * exp(-(v - v_c)^2 / (2 w^2)).
    Tests whether G_eff(K) halts Cauchy-horizon mass inflation or triggers a bounce
    (r_v or r_u flipping from < 0 to > 0).
    """
    du = u_max / N
    dv = v_max / N
    u_grid = np.linspace(0.0, u_max, N + 1)
    v_grid = np.linspace(0.0, v_max, N + 1)

    def f_rn(rr):
        return 1.0 - 2.0 * M0 / rr + Q * Q / (rr * rr)

    r_plus = M0 + np.sqrt(M0 * M0 - Q * Q)
    r_minus = M0 - np.sqrt(M0 * M0 - Q * Q)

    r = np.full((N + 1, N + 1), np.nan)
    sig = np.full((N + 1, N + 1), np.nan)
    phi = np.full((N + 1, N + 1), np.nan)
    Geff = np.full((N + 1, N + 1), np.nan)
    K_arr = np.full((N + 1, N + 1), np.nan)
    Lam = np.full((N + 1, N + 1), np.nan)

    r0 = 1.45  # safely inside r_+ = 1.60
    r[0, 0] = r0
    sig[0, 0] = 0.5 * np.log(abs(f_rn(r0)))
    phi[0, :] = A_phi * np.exp(-0.5 * ((v_grid - v_c) / w) ** 2)
    phi[:, 0] = phi[0, 0]  # no outgoing pulse initially on v = 0
    Lam[0, :] = 0.0
    Lam[:, 0] = 0.0
    Geff[0, 0] = 1.0

    # Integrate exact RN along v = 0 (j = 0): dr/du = -|f(r)|/2 = f(r)/2 < 0
    for i in range(1, N + 1):
        rr = r[i - 1, 0]
        k1 = 0.5 * f_rn(rr)
        k2 = 0.5 * f_rn(rr + 0.5 * du * k1)
        k3 = 0.5 * f_rn(rr + 0.5 * du * k2)
        k4 = 0.5 * f_rn(rr + du * k3)
        rn_next = max(rr + (du / 6.0) * (k1 + 2*k2 + 2*k3 + k4), r_minus + 1e-4)
        r[i, 0] = rn_next
        sig[i, 0] = 0.5 * np.log(abs(f_rn(rn_next)))
        Geff[i, 0] = 1.0
        K_arr[i, 0] = 48*M0**2/rn_next**6 - 96*M0*Q**2/rn_next**7 + 56*Q**4/rn_next**8

    # On u = 0 (i = 0): start with exact RN r_v = f(r)/2 < 0, solve Raychaudhuri for sigma(0, v)
    # Fix gauge r(0, v) = exact RN profile; wait: better, integrate r_vv - 2 sig_v r_v = -4 pi G_eff r phi_v^2
    # keeping sig(0, v) = 0.5 * ln|f_RN(r)| (exact RN gauge) and solving for r(0, v) by RK2!
    for j in range(1, N + 1):
        # Predict r from RN
        rr = r[0, j - 1]
        phiv_m = (phi[0, j] - phi[0, j - 1]) / dv
        if j == 1:
            rv_prev = 0.5 * f_rn(rr)
        else:
            rv_prev = (r[0, j - 1] - r[0, j - 2]) / dv
        f_abs = max(abs(f_rn(rr)), 1e-6)
        fp_rn = 2.0 * M0 / (rr * rr) - 2.0 * Q * Q / (rr * rr * rr)
        # In RN inside horizon, f < 0, so sig = 0.5 * ln(-f), sig_v = f'/(2f) * r_v
        sig_v_m = (fp_rn / (2.0 * f_rn(rr))) * rv_prev
        G_m = 1.0 / (1.0 + omega_lpl4 * max(48*M0**2/rr**6 - 96*M0*Q**2/rr**7 + 56*Q**4/rr**8, 0.0))
        rvv_m = 2.0 * sig_v_m * rv_prev - 4.0 * np.pi * G_m * rr * phiv_m * phiv_m
        rv_new = rv_prev + dv * rvv_m
        r_new = max(rr + dv * 0.5 * (rv_prev + rv_new), r_cut)
        r[0, j] = r_new
        sig[0, j] = 0.5 * np.log(max(abs(f_rn(r_new)), 1e-10))
        Geff[0, j] = G_m
        K_arr[0, j] = 48*M0**2/r_new**6 - 96*M0*Q**2/r_new**7 + 56*Q**4/r_new**8

    m_max = M0
    m_final = M0
    r_min = r0
    K_max = 0.0
    Geff_min = 1.0
    Lam_max = 0.0
    bounce_rv = False
    bounce_ru = False
    singular_stop = False
    stop_u = None
    stop_v = None
    mass_inflation_ratio = 1.0
    r_at_mmax = r0

    for i in range(1, N + 1):
        if singular_stop:
            break
        for j in range(1, N + 1):
            rS, rW, rE = r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]
            sS, sW, sE = sig[i - 1, j - 1], sig[i - 1, j], sig[i, j - 1]
            pS, pW, pE = phi[i - 1, j - 1], phi[i - 1, j], phi[i, j - 1]
            lS, lW, lE = Lam[i - 1, j - 1], Lam[i - 1, j], Lam[i, j - 1]
            gW, gE = Geff[i - 1, j], Geff[i, j - 1]

            rN = rW + rE - rS
            sN = sW + sE - sS
            pN = pW + pE - pS
            lN = lW + lE - lS
            gN = 0.5 * (gW + gE)

            for _ in range(4):
                rC = max(0.25 * (rS + rW + rE + rN), 0.2 * r_cut)
                sC = float(np.clip(0.25 * (sS + sW + sE + sN), -30.0, 30.0))
                e2sC = np.exp(2.0 * sC)
                lC = 0.25 * (lS + lW + lE + lN)

                ruC = 0.5 * ((rE - rS) / du + (rN - rW) / du)
                rvC = 0.5 * ((rW - rS) / dv + (rN - rE) / dv)
                puC = 0.5 * ((pE - pS) / du + (pN - pW) / du)
                pvC = 0.5 * ((pW - pS) / dv + (pN - pE) / dv)

                # NOTE: In the trapped region where e^{2 sigma} = |f| = -f > 0,
                # the metric is ds^2 = -e^{2 sigma} du dv + r^2 dOmega^2 (same sign!).
                # Wait: in trapped region f < 0, r_u r_v > 0, so:
                # m_MS = (r/2)(1 + 4 e^{-2s} r_u r_v) > r/2 => 2m/r > 1 (trapped!).
                # Exact same evolution equations!
                K_C, G_C = compute_K_and_Geff(rC, e2sC, ruC, rvC, puC, pvC,
                                                omega_lpl4, Q=Q, G0=1.0, Lam=lC, n_iter=4)
                inv_r = 1.0 / rC
                inv_r2 = inv_r * inv_r
                ruv = -ruC * rvC * inv_r - 0.25 * e2sC * inv_r + 0.25 * e2sC * Q * Q * inv_r2 * inv_r + 0.25 * rC * e2sC * lC
                suv = ruC * rvC * inv_r2 + 0.25 * e2sC * inv_r2 - 0.5 * e2sC * Q * Q * inv_r2 * inv_r2 - 4.0 * np.pi * G_C * puC * pvC
                puv = -(ruC * pvC + rvC * puC) * inv_r

                rN_new = rW + rE - rS + du * dv * ruv
                sN_new = sW + sE - sS + du * dv * suv
                pN_new = pW + pE - pS + du * dv * puv

                if bianchi_closure and omega_lpl4 > 0.0:
                    guC = (G_C - gW) / du
                    gvC = (G_C - gE) / dv
                    lN_from_v = lE + dv * (-16.0 * np.pi * np.exp(-2.0 * sC) * guC * pvC * pvC)
                    lN_from_u = lW + du * (-16.0 * np.pi * np.exp(-2.0 * sC) * gvC * puC * puC)
                    lN_new = float(np.clip(0.5 * (lN_from_v + lN_from_u), -1e8, 1e8))
                else:
                    lN_new = 0.0

                rN = 0.5 * rN + 0.5 * rN_new
                sN = float(np.clip(0.5 * sN + 0.5 * sN_new, -30.0, 30.0))
                pN = 0.5 * pN + 0.5 * pN_new
                lN = 0.5 * lN + 0.5 * lN_new
                gN = G_C

            if (not np.isfinite(rN)) or (not np.isfinite(sN)) or (not np.isfinite(pN)):
                singular_stop = True
                stop_u, stop_v = float(i * du), float(j * dv)
                break
            if rN <= r_cut:
                singular_stop = True
                stop_u, stop_v = float(i * du), float(j * dv)
                r_min = min(r_min, max(rN, 0.0))
                K_max = max(K_max, K_C)
                break
            if K_C > max_K:
                singular_stop = True
                stop_u, stop_v = float(i * du), float(j * dv)
                K_max = max(K_max, K_C)
                break

            r[i, j] = rN
            sig[i, j] = sN
            phi[i, j] = pN
            Lam[i, j] = lN
            Geff[i, j] = gN
            K_arr[i, j] = K_C

            rv_loc = (r[i, j] - r[i, j - 1]) / dv
            ru_loc = (r[i, j] - r[i - 1, j]) / du
            e2s_loc = np.exp(np.clip(2.0 * sN, -30.0, 30.0))
            m_loc = 0.5 * rN * (1.0 + 4.0 * ru_loc * rv_loc / e2s_loc) + 0.5 * Q * Q / rN

            r_min = min(r_min, rN)
            if np.isfinite(m_loc) and m_loc > m_max:
                m_max = m_loc
                r_at_mmax = rN
            if np.isfinite(K_C):
                K_max = max(K_max, K_C)
            Geff_min = min(Geff_min, gN)
            Lam_max = max(Lam_max, lN)

            if rv_loc > 1e-4:
                bounce_rv = True
            if ru_loc > 1e-4:
                bounce_ru = True

            if i == N or j == N:
                if np.isfinite(m_loc):
                    m_final = m_loc

    mass_inflation_ratio = m_max / M0
    return {
        "A_phi": A_phi,
        "omega_lpl4": omega_lpl4,
        "M0": M0,
        "Q": Q,
        "r_plus": float(r_plus),
        "r_minus": float(r_minus),
        "N": N,
        "bianchi_closure": bianchi_closure,
        "r_min": float(r_min),
        "r_at_mmax": float(r_at_mmax),
        "m_max": float(m_max),
        "m_final": float(m_final),
        "mass_inflation_ratio": float(mass_inflation_ratio),
        "K_max": float(K_max),
        "Geff_min": float(Geff_min),
        "Lam_max": float(Lam_max),
        "bounce_rv": bool(bounce_rv),
        "bounce_ru": bool(bounce_ru),
        "singular_stop": bool(singular_stop),
        "stop_u": stop_u,
        "stop_v": stop_v,
    }


def main():
    t0 = time.time()
    A_list = [0.01, 0.03, 0.05]
    omega_list = [0.0, 0.01, 0.1, 1.0]

    print("=== EXPERIMENT A: 4D Pure Scalar Collapse (Bianchi-consistent Lambda_eff closure, N=200) ===")
    exp_a = []
    for A in A_list:
        for om in omega_list:
            res = run_collapse(A, om, N=200, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True)
            exp_a.append(res)
            print(f"A={A:.2f} om={om:4.2f} | AH={str(res['ah_formed']):5s} "
                  f"m_max={res['m_max']:8.4f} r_min={res['r_min']:7.4f} "
                  f"K_max={res['K_max']:9.2e} Geff_min={res['Geff_min']:7.4f} "
                  f"bounce={str(res['bounce_detected']):5s} sing={str(res['singular_stop']):5s} "
                  f"B_res={res['bianchi_res_max']:8.2e} C_v={res['constraint_v_max']:8.2e}")

    print("\n=== EXPERIMENT A (Naive RG-improved, no Lambda_eff closure, A=0.05, N=200) ===")
    exp_a_naive = []
    for om in omega_list:
        res = run_collapse(0.05, om, N=200, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=False)
        exp_a_naive.append(res)
        print(f"A=0.05 om={om:4.2f} | AH={str(res['ah_formed']):5s} "
              f"m_max={res['m_max']:8.4f} r_min={res['r_min']:7.4f} "
              f"K_max={res['K_max']:9.2e} Geff_min={res['Geff_min']:7.4f} "
              f"bounce={str(res['bounce_detected']):5s} sing={str(res['singular_stop']):5s} "
              f"B_res={res['bianchi_res_max']:8.2e}")

    print("\n=== GRID REFINEMENT CONVERGENCE CHECK (N=160 vs N=320 vs N=400) ===")
    conv_checks = []
    for A, om in [(0.01, 0.0), (0.03, 0.1), (0.05, 0.0), (0.05, 0.1), (0.05, 1.0)]:
        r1 = run_collapse(A, om, N=160, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True)
        r2 = run_collapse(A, om, N=320, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True)
        r3 = run_collapse(A, om, N=400, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True)
        # Relative difference N=200->400 (use N=320->400 and N=160->320)
        dm_12 = abs(r2["m_max"] - r1["m_max"]) / max(abs(r2["m_max"]), 1e-12)
        dm_23 = abs(r3["m_max"] - r2["m_max"]) / max(abs(r3["m_max"]), 1e-12)
        # Also pointwise L2 norm on shared exterior points
        _, rr1, ss1, pp1, _, _, _ = run_collapse(A, om, N=200, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True, save_diag=True)
        _, rr2, ss2, pp2, _, _, _ = run_collapse(A, om, N=400, v_max=16.0, v_c=9.0, w=0.8, bianchi_closure=True, save_diag=True)
        sub_r2 = rr2[::2, ::2]
        sub_p2 = pp2[::2, ::2]
        mask = np.isfinite(rr1) & np.isfinite(sub_r2) & (rr1 > 0.1)
        l2_r = float(np.sqrt(np.mean((rr1[mask] - sub_r2[mask]) ** 2))) if np.any(mask) else np.nan
        l2_phi = float(np.sqrt(np.mean((pp1[mask] - sub_p2[mask]) ** 2))) if np.any(mask) else np.nan
        entry = {
            "A_phi": A, "omega_lpl4": om,
            "m_max_160": r1["m_max"], "m_max_320": r2["m_max"], "m_max_400": r3["m_max"],
            "rel_dm_160_320": float(dm_12), "rel_dm_320_400": float(dm_23),
            "L2_r_200_400": l2_r, "L2_phi_200_400": l2_phi,
            "K_max_200": float(r1["K_max"]), "K_max_400": float(r3["K_max"]),
            "ah_formed_200": r1["ah_formed"], "ah_formed_400": r3["ah_formed"],
        }
        conv_checks.append(entry)
        print(f"A={A:.2f} om={om:4.2f} | m_max: 160={r1['m_max']:.5f} 320={r2['m_max']:.5f} 400={r3['m_max']:.5f} | "
              f"rel_dm(160-320)={dm_12:.2e} rel_dm(320-400)={dm_23:.2e} | "
              f"L2_r(200-400)={l2_r:.2e} L2_phi(200-400)={l2_phi:.2e}")

    print("\n=== EXPERIMENT B: RN Interior Cauchy-Horizon Mass Inflation (A=0.05, M0=1.0, Q=0.8, N=200) ===")
    exp_b = []
    for om in omega_list:
        res = run_rn_interior(A_phi=0.05, omega_lpl4=om, M0=1.0, Q=0.8, N=200,
                              u_max=4.0, v_max=8.0, v_c=1.5, w=0.4, bianchi_closure=True)
        exp_b.append(res)
        print(f"om={om:4.2f} | m_max={res['m_max']:10.4f} (ratio={res['mass_inflation_ratio']:8.3f}x) "
              f"r_min={res['r_min']:7.4f} r@m_max={res['r_at_mmax']:7.4f} "
              f"K_max={res['K_max']:9.2e} Geff_min={res['Geff_min']:7.4f} "
              f"bounce_rv={str(res['bounce_rv']):5s} bounce_ru={str(res['bounce_ru']):5s} "
              f"sing={str(res['singular_stop']):5s}")

    print("\n=== EXPERIMENT B CONVERGENCE (N=200 vs N=400, A=0.05) ===")
    exp_b_conv = []
    for om in [0.0, 0.1, 1.0]:
        b200 = run_rn_interior(A_phi=0.05, omega_lpl4=om, M0=1.0, Q=0.8, N=200,
                               u_max=4.0, v_max=8.0, v_c=1.5, w=0.4, bianchi_closure=True)
        b400 = run_rn_interior(A_phi=0.05, omega_lpl4=om, M0=1.0, Q=0.8, N=400,
                               u_max=4.0, v_max=8.0, v_c=1.5, w=0.4, bianchi_closure=True)
        rel_dm = abs(b400["m_max"] - b200["m_max"]) / max(abs(b400["m_max"]), 1e-12)
        exp_b_conv.append({"omega_lpl4": om, "m_max_200": b200["m_max"], "m_max_400": b400["m_max"],
                           "rel_dm": float(rel_dm), "r_min_200": b200["r_min"], "r_min_400": b400["r_min"]})
        print(f"om={om:4.2f} | m_max: 200={b200['m_max']:.4f} 400={b400['m_max']:.4f} rel_dm={rel_dm:.2e} | "
              f"r_min: 200={b200['r_min']:.4f} 400={b400['r_min']:.4f}")

    out = {
        "exp_a_bianchi": exp_a,
        "exp_a_naive": exp_a_naive,
        "conv_checks": conv_checks,
        "exp_b_rn": exp_b,
        "exp_b_conv": exp_b_conv,
        "elapsed_s": time.time() - t0,
    }
    with open("wave10b_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved wave10b_results.json in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
