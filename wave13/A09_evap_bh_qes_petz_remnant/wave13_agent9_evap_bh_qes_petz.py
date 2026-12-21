#!/usr/bin/env python3
"""
Wave 13 Agent 9: Coupled Evaporating BH + Bath Tensor Network
QES Island Page Curve, Exact Petz Recovery Decoding & F_5^PF Remnant Plateau
ICSF-HTN Quantum Gravity Program

Validates:
  1. Exact statevector evaporating BH + radiation bath TN (chi=2: N=10,12,14; chi=3: N=8,9)
     and sharp QES island phase transition min(S_no-island, S_island).
  2. Exact Hayden-Preskill information decoding via Petz recovery map
     (mutual information I(Q:R_t), decoupling trace norm, exact Petz fidelity F_Petz)
     for early (pre-Page) vs late (post-Page) times.
  3. F_5^PF zero-temperature extremal remnant Page curve modification
     (Stefan-Boltzmann evaporation dM/dt = -sigma_SB A T_H^4, discrete remnant TN plateau,
      diary retrieval vs trapping, Bekenstein/species bound check).
"""

import time
import numpy as np
from scipy.linalg import svdvals
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# 1. Core quantum / tensor-network utilities
# ---------------------------------------------------------------------------

def haar_unitary(dim, rng):
    """Exact Haar-random unitary of dimension dim via QR decomposition (Mezzadri)."""
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph[np.newaxis, :]


def apply_two_qudit_gate(psi, i, j, U, n, chi):
    """Apply a (chi^2, chi^2) unitary gate U to qudits (i, j) of an n-qudit statevector."""
    if i == j:
        raise ValueError("Gate qudits must be distinct")
    # Reshape to tensor of shape (chi,)*n
    t = psi.reshape((chi,) * n)
    # Move axes i, j to front
    perm = [i, j] + [k for k in range(n) if k != i and k != j]
    inv_perm = np.argsort(perm)
    t_perm = np.transpose(t, perm).reshape(chi * chi, -1)
    t_new = (U @ t_perm).reshape((chi,) * n)
    return np.transpose(t_new, inv_perm).reshape(-1)


def apply_brickwork_layer(psi, active_qubits, depth, chi, rng):
    """Apply a brickwork circuit of Haar-random 2-qudit gates on active_qubits."""
    n = int(round(np.log(psi.size) / np.log(chi)))
    m = len(active_qubits)
    if m < 2:
        return psi
    for d in range(depth):
        offset = d % 2
        for k in range(offset, m - 1, 2):
            q1, q2 = active_qubits[k], active_qubits[k + 1]
            U = haar_unitary(chi * chi, rng)
            psi = apply_two_qudit_gate(psi, q1, q2, U, n, chi)
    return psi


def entanglement_entropies(psi, n_A, chi):
    """
    Exact von Neumann S_vN and Renyi-2 S_2 across cut A | B where A is first n_A qudits.
    Returns (S_vN_nats, S_2_nats).
    """
    dim_A = chi ** n_A
    dim_B = psi.size // dim_A
    mat = psi.reshape(dim_A, dim_B)
    s = svdvals(mat)
    p = s * s
    p = p[p > 1e-18]
    p = p / np.sum(p)  # guard against tiny floating drift
    s_vn = float(-np.sum(p * np.log(p)))
    s_2 = float(-np.log(np.sum(p * p)))
    return s_vn, s_2


def page_exact_vn(d_a, d_b):
    """Exact Page formula for Haar-random pure state von Neumann entropy (nats)."""
    m = min(d_a, d_b)
    n = max(d_a, d_b)
    if m == 1:
        return 0.0
    # sum_{k=n+1}^{mn} 1/k - (m-1)/(2n)
    k = np.arange(n + 1, m * n + 1, dtype=np.float64)
    return float(np.sum(1.0 / k) - (m - 1.0) / (2.0 * n))


def page_exact_renyi2(d_a, d_b):
    """Exact annealed Renyi-2 entropy -ln(E[Tr(rho_A^2)]) for Haar-random pure state (nats)."""
    if min(d_a, d_b) == 1:
        return 0.0
    return float(-np.log((d_a + d_b) / (d_a * d_b + 1.0)))


# ---------------------------------------------------------------------------
# 2. Part 1: Exact Coupled Evaporating BH + Radiation Bath TN & QES Curve
# ---------------------------------------------------------------------------

def run_evaporation_page_curve(n_tot, chi, d_scr, d_step, n_seeds, seed_base=1000):
    """
    Exact unitary Hawking evaporation model:
    Start with N_tot qudits in pure product state |0>^{N_tot}, apply initial brickwork
    scrambling depth d_scr. At each step t=1..N_tot, apply d_step scrambling layers
    on remaining BH qudits [0..N_tot-t] and emit qudit (N_tot-t) into radiation R_t.
    """
    svn_all = np.zeros((n_seeds, n_tot + 1))
    s2_all = np.zeros((n_seeds, n_tot + 1))
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(seed_base + s_idx * 97 + n_tot * 13 + chi)
        psi = np.zeros(chi ** n_tot, dtype=np.complex128)
        psi[0] = 1.0
        # Initial deep scrambling of the BH
        psi = apply_brickwork_layer(psi, list(range(n_tot)), d_scr, chi, rng)
        svn_all[s_idx, 0] = 0.0
        s2_all[s_idx, 0] = 0.0
        for t in range(1, n_tot + 1):
            n_bh_before = n_tot - t + 1
            if n_bh_before >= 2 and d_step > 0:
                psi = apply_brickwork_layer(psi, list(range(n_bh_before)), d_step, chi, rng)
            n_bh_after = n_tot - t
            svn, s2 = entanglement_entropies(psi, n_bh_after, chi)
            svn_all[s_idx, t] = svn
            s2_all[s_idx, t] = s2

    ln_chi = np.log(chi)
    page_vn = np.array([page_exact_vn(chi ** (n_tot - t), chi ** t) for t in range(n_tot + 1)])
    page_s2 = np.array([page_exact_renyi2(chi ** (n_tot - t), chi ** t) for t in range(n_tot + 1)])
    s_no_isl = np.array([t * ln_chi for t in range(n_tot + 1)])
    s_isl = np.array([(n_tot - t) * ln_chi for t in range(n_tot + 1)])
    s_qes = np.minimum(s_no_isl, s_isl)

    return {
        "n_tot": n_tot,
        "chi": chi,
        "ln_chi": ln_chi,
        "svn_mean": np.mean(svn_all, axis=0),
        "svn_std": np.std(svn_all, axis=0),
        "s2_mean": np.mean(s2_all, axis=0),
        "s2_std": np.std(s2_all, axis=0),
        "page_vn": page_vn,
        "page_s2": page_s2,
        "s_no_isl": s_no_isl,
        "s_isl": s_isl,
        "s_qes": s_qes,
    }


# ---------------------------------------------------------------------------
# 3. Part 2: Exact Hayden-Preskill & Petz Recovery Map Decoding
# ---------------------------------------------------------------------------

def hayden_preskill_metrics(psi_qr_b, d_Q, d_B, d_R, tol=1e-13):
    """
    Compute exact Hayden-Preskill metrics from pure state |Psi>_{Q, B, R}
    reshaped to (d_Q, d_B, d_R):
      - I(Q:R) = S(Q) + S(R) - S(Q R) = S(Q) + S(Q B) - S(B)   [nats]
      - Decoupling trace norm ||rho_{QB} - rho_Q otimes rho_B||_1
      - Exact Petz recovery map entanglement fidelity F_Petz (with sigma = I_D / d_Q)
        via exact Schmidt-space formula:
          F_Petz = (1/d_Q) sum_{a,b} sqrt(lam_a lam_b) Tr_Q(M_{ab} M_{ba}),
          where |Psi> = sum_a sqrt(lam_a) |phi_a>_{QB} |e_a>_R,
          and M_{ab} = Tr_B(|phi_a><phi_b|).
    """
    # rho_{QB}
    mat_qb_r = psi_qr_b.reshape(d_Q * d_B, d_R)
    # Economy SVD gives exact Schmidt decomposition across (QB) | R
    U, s, _ = np.linalg.svd(mat_qb_r, full_matrices=False)
    mask = s > tol
    s = s[mask]
    U = U[:, mask]  # shape (d_Q * d_B, r), columns are |phi_a>_{QB}
    lam = s * s
    lam = lam / np.sum(lam)
    s_norm = np.sqrt(lam)
    r = len(lam)

    # S(R) = S(QB)
    s_qb = float(-np.sum(lam * np.log(lam)))

    # rho_{QB} explicitly for decoupling norm and marginals
    rho_qb = (U * lam[np.newaxis, :]) @ U.conj().T
    rho_qb_4 = rho_qb.reshape(d_Q, d_B, d_Q, d_B)
    rho_q = np.trace(rho_qb_4, axis1=1, axis2=3)
    rho_b = np.trace(rho_qb_4, axis1=0, axis2=2)

    # Entropies of Q and B
    eig_q = np.linalg.eigvalsh(rho_q)
    eig_q = eig_q[eig_q > 1e-18]
    s_q = float(-np.sum(eig_q * np.log(eig_q)))

    eig_b = np.linalg.eigvalsh(rho_b)
    eig_b = eig_b[eig_b > 1e-18]
    s_b = float(-np.sum(eig_b * np.log(eig_b)))

    i_qr = float(s_q + s_qb - s_b)

    # Decoupling trace norm
    diff = rho_qb - np.kron(rho_q, rho_b)
    dec_norm = float(np.sum(svdvals(diff)))

    # Exact Petz recovery map fidelity in Schmidt space:
    # Let Phi[a, q, b] = <q, b | phi_a>, shape (r, d_Q, d_B).
    # Then M_{a, b}[q1, q2] = sum_k Phi[a, q1, k] * conj(Phi[b, q2, k]).
    # Tr_Q(M_{a,b} M_{b,a}) = sum_{q1, q2} M_{a,b}[q1, q2] * M_{b,a}[q2, q1]
    # Note M_{b,a}[q2, q1] = conj(M_{a,b}[q1, q2])! So Tr_Q = ||M_{a,b}||_F^2 !
    Phi = U.T.reshape(r, d_Q, d_B)
    # Vectorized over (a, b) using einsum? For r up to ~128, loop over a or matmul:
    # Wait: M_{ab}[q1, q2] = (Phi[a] @ Phi[b].conj().T)[q1, q2]
    # ||M_{ab}||_F^2 = sum_{q1,q2} |sum_k Phi[a,q1,k] conj(Phi[b,q2,k])|^2
    # = sum_{k1,k2} (Phi[a,:,k1]^* . Phi[a,:,k2]) (Phi[b,:,k1] . Phi[b,:,k2]^*)
    # Let G_a[k1, k2] = (Phi[a].conj().T @ Phi[a])[k1, k2] = Tr_Q(phi_a -> B)!
    # OH! That's just the Gram matrix in B-space!
    # Tr_Q(M_{ab} M_{ba}) = Tr_B(G_a G_b^*) = sum_{k1,k2} G_a[k1,k2] G_b[k2,k1] = <G_a, G_b>_F !
    # Let's double check:
    # sum_{q1,q2} sum_{k1,k2} Phi[a,q1,k1] conj(Phi[b,q2,k1]) conj(Phi[a,q1,k2]) Phi[b,q2,k2]
    # = sum_{k1,k2} (sum_{q1} conj(Phi[a,q1,k2]) Phi[a,q1,k1]) (sum_{q2} conj(Phi[b,q2,k1]) Phi[b,q2,k2])
    # = sum_{k1,k2} G_a[k2,k1] G_b[k1,k2] = Tr(G_a G_b)!
    # Even simpler: form the vector v_a = s_a^(1/2) * vec(G_a)!!
    # Then F_Petz = (1/d_Q) * Tr( (sum_a sqrt(lam_a) G_a)^2 ) !!
    # WAIT: Is that true?! YES! By linearity of trace:
    # sum_{a,b} sqrt(lam_a) sqrt(lam_b) Tr(G_a G_b) = Tr( (sum_a sqrt(lam_a) G_a)^2 ) !
    # That is O(r * d_Q * d_B^2) instead of O(r^2 * d_Q^2 * d_B)!!
    # Also note G_a is Hermitian! So sum_a sqrt(lam_a) G_a is Hermitian, so Tr(H^2) = ||H||_F^2 >= 0!
    H = np.zeros((d_B, d_B), dtype=np.complex128)
    for a in range(r):
        # G_a = Phi[a].T.conj() @ Phi[a]  (shape d_B x d_B)
        Ga = Phi[a].conj().T @ Phi[a]
        H += s_norm[a] * Ga
    f_petz = float(np.real(np.sum(np.abs(H) ** 2)) / d_Q)

    return i_qr, dec_norm, f_petz


def verify_petz_formula():
    """Verify exact Schmidt-space Petz fidelity against explicit full Petz superoperator."""
    rng = np.random.default_rng(42)
    d_Q, d_B, d_R = 2, 3, 4
    psi = rng.normal(size=(d_Q, d_B, d_R)) + 1j * rng.normal(size=(d_Q, d_B, d_R))
    psi /= np.linalg.norm(psi)

    # 1. Fast Schmidt-space formula
    _, _, f_fast = hayden_preskill_metrics(psi, d_Q, d_B, d_R)

    # 2. Explicit Choi-state formula:
    # F_Petz = (1/d_D) Tr[ rho_{QR} (I_Q otimes rho_R^{-1/2}) rho_{QR} (I_Q otimes rho_R^{-1/2}) ]
    psi_qrb = np.transpose(psi, (0, 2, 1)).reshape(d_Q * d_R, d_B)
    rho_qr = psi_qrb @ psi_qrb.conj().T
    rho_r = np.trace(rho_qr.reshape(d_Q, d_R, d_Q, d_R), axis1=0, axis2=2)
    evals, evecs = np.linalg.eigh(rho_r)
    inv_sqrt = np.where(evals > 1e-13, 1.0 / np.sqrt(np.maximum(evals, 1e-13)), 0.0)
    rho_r_inv_sqrt = (evecs * inv_sqrt[np.newaxis, :]) @ evecs.conj().T
    op = np.kron(np.eye(d_Q), rho_r_inv_sqrt)
    M = rho_qr @ op
    f_explicit = float(np.real(np.trace(M @ M)) / d_Q)

    err = abs(f_fast - f_explicit)
    assert err < 1e-12, f"Petz formula mismatch: {f_fast} vs {f_explicit} (err={err})"
    return f_fast, f_explicit, err


def run_hayden_preskill(n_bh, n_old, chi, mode="brickwork", d_scr=6, n_seeds=5, seed_base=5000):
    """
    Throw 1 diary qudit D (max entangled with reference Q) into BH B_0 (n_bh qudits),
    where B_0 is maximally entangled with n_old radiation qudits R_old (if n_old == n_bh,
    late post-Page time; if n_old == 0, early pre-Page pure BH).
    Emit k_rad = 0, 1, ..., n_bh+1 qudits as new radiation R_new.
    """
    n_db = n_bh + 1
    n_total = 1 + n_db + n_old  # Q(1) + [D, B_0](n_bh+1) + R_old(n_old)
    d_Q = chi

    i_all = np.zeros((n_seeds, n_db + 1))
    dec_all = np.zeros((n_seeds, n_db + 1))
    petz_all = np.zeros((n_seeds, n_db + 1))

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(seed_base + s_idx * 131 + n_bh * 17 + n_old * 7 + chi)
        # Build initial state |Phi+>_{QD} |Phi+>_{B_0 R_old} (or |0>^{n_bh} if n_old==0)
        # Ordering of qudits: [Q, D, B_0 (n_bh), R_old (n_old)]
        if n_old == n_bh:
            # |Phi+>_{QD} tensor prod_{j=0}^{n_bh-1} |Phi+>_{B_j, R_j}
            psi = np.zeros((chi,) * n_total, dtype=np.complex128)
            for q in range(chi):
                # iterate over all chi^n_bh basis states of B_0
                for b_int in range(chi ** n_bh):
                    # base-chi digits
                    digits = []
                    tmp = b_int
                    for _ in range(n_bh):
                        digits.append(tmp % chi)
                        tmp //= chi
                    idx = (q, q) + tuple(digits) + tuple(digits)
                    psi[idx] = 1.0
            psi = psi.reshape(-1)
            psi /= np.linalg.norm(psi)
        elif n_old == 0:
            psi = np.zeros((chi,) * n_total, dtype=np.complex128)
            for q in range(chi):
                idx = (q, q) + (0,) * n_bh
                psi[idx] = 1.0
            psi = psi.reshape(-1)
            psi /= np.linalg.norm(psi)
        else:
            raise ValueError("Supported n_old values: 0 or n_bh")

        # Apply scrambling unitary U on D union B_0 = qudits [1, 2, ..., n_bh]
        if mode == "haar":
            U = haar_unitary(chi ** n_db, rng)
            t = psi.reshape(chi, chi ** n_db, chi ** n_old)
            t_new = np.einsum("ab,qbr->qar", U, t)
            psi = t_new.reshape(-1)
        elif mode == "brickwork":
            psi = apply_brickwork_layer(psi, list(range(1, 1 + n_db)), d_scr, chi, rng)
        else:
            raise ValueError(f"Unknown mode {mode}")

        # Emit k_rad qudits from the end of DB_0 into R_new (adjacent to R_old!)
        # Remaining BH: qudits [1 .. n_db - k_rad] (count = n_db - k_rad)
        # Radiation R_t = R_new union R_old: qudits [1 + n_db - k_rad .. n_total - 1]
        for k_rad in range(n_db + 1):
            n_b_rem = n_db - k_rad
            n_r_tot = k_rad + n_old
            d_B = chi ** n_b_rem
            d_R = chi ** n_r_tot
            psi_3 = psi.reshape(d_Q, d_B, d_R)
            i_qr, dec_norm, f_petz = hayden_preskill_metrics(psi_3, d_Q, d_B, d_R)
            i_all[s_idx, k_rad] = i_qr
            dec_all[s_idx, k_rad] = dec_norm
            petz_all[s_idx, k_rad] = f_petz

    return {
        "n_bh": n_bh,
        "n_old": n_old,
        "chi": chi,
        "mode": mode,
        "ln_chi": np.log(chi),
        "k_rad": np.arange(n_db + 1),
        "i_mean": np.mean(i_all, axis=0),
        "i_std": np.std(i_all, axis=0),
        "dec_mean": np.mean(dec_all, axis=0),
        "dec_std": np.std(dec_all, axis=0),
        "petz_mean": np.mean(petz_all, axis=0),
        "petz_std": np.std(petz_all, axis=0),
    }


# ---------------------------------------------------------------------------
# 4. Part 3: F_5^PF Zero-Temperature Remnant Page Curve Modification
# ---------------------------------------------------------------------------

def calibrate_f5pf_temperature(M_crit=1.25, M_max=2.438, T_max=0.010615):
    """
    Calibrate effective pole-free F_5^PF Hawking temperature curve T_H(M) (in units l=1)
    to exact Waves 11-12 Agent 7 benchmarks:
      - T_H(M_crit) = 0 with generic square-root extremal vanishing sqrt(1 - M_crit/M)
      - T_H,max * l = 0.010615 at M = 2.438 l
      - Asymptotically Schwarzschild: T_H(M) -> 1/(8*pi*M) as M -> infinity
    Ansatz:
      T_H(M) = (1 / (8*pi*M)) * sqrt(1 - x) / (1 + a * x^p),  where x = M_crit / M.
    """
    x_max = M_crit / M_max
    T_schw_max = 1.0 / (8.0 * np.pi * M_max)
    ratio_target = T_max / (T_schw_max * np.sqrt(1.0 - x_max))
    # 1 + a * x_max^p = 1 / ratio_target
    def loss(params):
        p = params[0]
        if p <= 0.1 or p > 10.0:
            return 1e9
        a = (1.0 / ratio_target - 1.0) / (x_max ** p)
        if a < 0:
            return 1e9
        # Compute d/dM [T_H(M)] at M = M_max numerically; must be 0
        eps = 1e-6
        def T_fn(M):
            x = M_crit / M
            if x >= 1.0:
                return 0.0
            return (1.0 / (8.0 * np.pi * M)) * np.sqrt(1.0 - x) / (1.0 + a * (x ** p))
        deriv = (T_fn(M_max + eps) - T_fn(M_max - eps)) / (2 * eps)
        return (deriv * 1e4) ** 2

    res = minimize(loss, [1.5], method="Nelder-Mead")
    p_opt = float(res.x[0])
    a_opt = float((1.0 / ratio_target - 1.0) / (x_max ** p_opt))

    def T_H(M):
        M = np.asarray(M, dtype=np.float64)
        x = M_crit / np.maximum(M, M_crit)
        val = np.where(
            M > M_crit,
            (1.0 / (8.0 * np.pi * M)) * np.sqrt(np.maximum(0.0, 1.0 - x)) / (1.0 + a_opt * (x ** p_opt)),
            0.0,
        )
        return val

    # Horizon radius ansatz matching extremal double-root scaling & Schwarzschild asymptotics:
    # r_+(M) = M + sqrt(M^2 - M_crit^2), so r_{+,crit} = M_crit = 1.25 l,
    # and r_+(M) -> 2M as M >> l.
    # Exact Ma-Zhao entropy: S_mod = pi * (r_+^2 - r_{+,crit}^2).
    def r_plus(M):
        M = np.asarray(M, dtype=np.float64)
        return np.where(M > M_crit, M + np.sqrt(np.maximum(0.0, M ** 2 - M_crit ** 2)), M_crit)

    def S_mod(M):
        rp = r_plus(M)
        return np.pi * (rp ** 2 - M_crit ** 2)

    return a_opt, p_opt, T_H, r_plus, S_mod


def run_semiclassical_evaporation(M0=5.0, M_crit=1.25, M_max=2.438, T_max=0.010615):
    """
    Solve dM/dt = -sigma_SB * A(r_+) * T_H(M)^4 with sigma_SB = 1 / (15360 * pi)
    (so for Schwarzschild, t_evap = M0^3 / (3 * (1/15360pi) * 16pi * (1/8pi)^4) = ...).
    We report times normalized to exact Schwarzschild evaporation time t_evap^Schw.
    """
    a_opt, p_opt, T_H_pf, r_plus_pf, S_mod_pf = calibrate_f5pf_temperature(M_crit, M_max, T_max)
    # Standard Schwarzschild greybody-free SB constant (units hbar=c=G=k_B=1, g_eff=1):
    # sigma_SB = pi^2 / 60 (for 1 massless scalar, or 2*pi^2/120).
    # For clean normalization: set C_SB such that Schwarzschild dM/dt = -1 / (3 M^2) => t_evap^Schw = M0^3.
    # Since A_Schw * T_Schw^4 = (16 pi M^2) * (1 / (8 pi M))^4 = 1 / (256 pi^3 M^2),
    # C_SB = (256 * pi^3) / 3 makes t_evap^Schw = M0^3 exactly!
    C_SB = (256.0 * np.pi ** 3) / 3.0
    t_evap_schw = M0 ** 3

    def rhs_pf(t, y):
        M = y[0]
        if M <= M_crit * (1.0 + 1e-12):
            return [0.0]
        rp = float(r_plus_pf(M))
        A = 4.0 * np.pi * rp * rp
        T = float(T_H_pf(M))
        return [-C_SB * A * (T ** 4)]

    # Integrate up to t = 1000 * t_evap_schw (to observe late-time 1/t remnant tail)
    t_end = 1000.0 * t_evap_schw
    t_eval = np.concatenate([
        np.linspace(0.0, 2.0 * t_evap_schw, 400),
        np.geomspace(2.01 * t_evap_schw, t_end, 200),
    ])
    sol = solve_ivp(rhs_pf, [0.0, t_end], [M0], t_eval=t_eval, rtol=1e-9, atol=1e-12, method="Radau")

    # Track radiation entropy production dS_rad/dt = (4/3) * (-dM/dt) / T_H(M)
    # (4/3 factor for relativistic blackbody radiation emitted into bath!)
    M_arr = sol.y[0]
    t_arr = sol.t
    S_mod_arr = S_mod_pf(M_arr)
    S_bh_pf_arr = np.pi * r_plus_pf(M_arr) ** 2
    S_rad_arr = np.zeros_like(t_arr)
    for idx in range(1, len(t_arr)):
        dM = M_arr[idx - 1] - M_arr[idx]
        M_mid = 0.5 * (M_arr[idx - 1] + M_arr[idx])
        T_mid = float(T_H_pf(M_mid))
        if T_mid > 1e-15:
            S_rad_arr[idx] = S_rad_arr[idx - 1] + (4.0 / 3.0) * dM / T_mid
        else:
            S_rad_arr[idx] = S_rad_arr[idx - 1]

    # Exact QES candidates for F_5^PF:
    # S_no-island(t) = S_rad(t)
    # S_island(t)    = S_mod(M(t))   (Ma-Zhao entropy vanishes as M -> M_crit)
    # S_island_area  = pi * r_+(t)^2 (Bekenstein-Hawking area entropy)
    S_qes_mod = np.minimum(S_rad_arr, S_mod_arr)
    S_qes_area = np.minimum(S_rad_arr, S_bh_pf_arr)

    # Find Page transition times
    idx_page_mod = int(np.argmax(S_rad_arr >= S_mod_arr))
    idx_page_area = int(np.argmax(S_rad_arr >= S_bh_pf_arr))
    # Schwarzschild Page time (where (4/3)(S0 - S) = S => S/S0 = 4/7 => M/M0 = sqrt(4/7), t/t_evap = 1 - (4/7)^(3/2))
    t_page_schw_frac = 1.0 - (4.0 / 7.0) ** 1.5
    S0_schw = 4.0 * np.pi * M0 ** 2
    S_page_schw = (4.0 / 7.0) * S0_schw

    # Check late-time scaling exponent of delta_M = M(t) - M_crit
    late_mask = (t_arr >= 50.0 * t_evap_schw) & (t_arr <= 900.0 * t_evap_schw)
    slope, _ = np.polyfit(np.log(t_arr[late_mask]), np.log(M_arr[late_mask] - M_crit), 1)

    return {
        "a_opt": a_opt,
        "p_opt": p_opt,
        "M0": M0,
        "M_crit": M_crit,
        "T_max_check": float(T_H_pf(M_max)),
        "t_evap_schw": t_evap_schw,
        "t_page_schw_frac": t_page_schw_frac,
        "S_page_schw": S_page_schw,
        "S0_schw": S0_schw,
        "S0_pf_mod": float(S_mod_pf(M0)),
        "S_crit_area": float(np.pi * M_crit ** 2),
        "t_norm": t_arr / t_evap_schw,
        "M_arr": M_arr,
        "S_rad": S_rad_arr,
        "S_mod": S_mod_arr,
        "S_bh_pf": S_bh_pf_arr,
        "S_qes_mod": S_qes_mod,
        "S_qes_area": S_qes_area,
        "t_page_mod_frac": float(t_arr[idx_page_mod] / t_evap_schw),
        "S_page_mod": float(S_qes_mod[idx_page_mod]),
        "t_page_area_frac": float(t_arr[idx_page_area] / t_evap_schw),
        "S_page_area": float(S_qes_area[idx_page_area]),
        "late_tail_slope": float(slope),
        "T_H_pf": T_H_pf,
    }


def run_discrete_remnant_model(n_tot, chi, n_rem_list, d_scr=6, d_step=2, n_seeds=4, seed_base=9000):
    """
    Discrete tensor-network remnant model:
    Evaporate from N_tot down to N_rem remaining bulk qudits (halting emission when M -> M_crit).
    Also compute late-time remnant plateau S_rem(N_rem) and exact Hayden-Preskill diary
    retrievable fraction (for a diary thrown in at t=0 [early] vs at t=t_Page [late]).
    """
    ln_chi = np.log(chi)
    # 1. Pure-state BH evaporation halted at N_rem
    results = []
    for n_rem in n_rem_list:
        n_evap = n_tot - n_rem
        s_vn_list, s_2_list = [], []
        # Diary thrown in at t=0 (early pure BH): Q(1) + [D + B_0](n_tot-1) -> emit n_evap qudits
        # Remaining BH has n_rem qudits; radiation has n_evap qudits.
        i_early_list, petz_early_list = [], []
        # Diary thrown in at post-Page time: BH of n_bh_late = max(1, n_rem + k_post) entangled w/ R_old
        # For clean comparison across N_rem, set B_0 of size n_bh_init = n_tot//2 max-entangled with R_old (n_tot//2)
        # Emit until n_rem remain in the zero-T core (if n_rem <= n_tot//2, else 0 emitted after Page).
        i_late_list, petz_late_list = [], []

        for s_idx in range(n_seeds):
            rng = np.random.default_rng(seed_base + s_idx * 71 + n_rem * 19 + n_tot)
            # (a) Entanglement plateau of pure evaporating BH halted at n_rem
            psi = np.zeros(chi ** n_tot, dtype=np.complex128)
            psi[0] = 1.0
            psi = apply_brickwork_layer(psi, list(range(n_tot)), d_scr, chi, rng)
            for t in range(1, n_evap + 1):
                nb = n_tot - t + 1
                if nb >= 2 and d_step > 0:
                    psi = apply_brickwork_layer(psi, list(range(nb)), d_step, chi, rng)
            svn, s2 = entanglement_entropies(psi, n_rem, chi)
            s_vn_list.append(svn)
            s_2_list.append(s2)

            # (b) Early diary (pure BH): total = n_tot qudits (Q=1, D=1, B_0=n_tot-2)
            # Emit n_evap qudits (leaving n_rem - 1? Wait: keep n_rem in BH core, so R has n_tot - 1 - n_rem)
            # Use same total BH+R size = n_tot - 1 (plus Q=1 -> n_tot total statevector qubits)
            n_db_early = n_tot - 1
            n_b_rem_early = min(n_rem, n_db_early)
            n_r_early = n_db_early - n_b_rem_early
            psi_e = np.zeros((chi,) * n_tot, dtype=np.complex128)
            for q in range(chi):
                psi_e[(q, q) + (0,) * (n_tot - 2)] = 1.0
            psi_e = psi_e.reshape(-1) / np.sqrt(chi)
            psi_e = apply_brickwork_layer(psi_e, list(range(1, n_tot)), d_scr, chi, rng)
            i_e, _, p_e = hayden_preskill_metrics(
                psi_e.reshape(chi, chi ** n_b_rem_early, chi ** n_r_early),
                chi, chi ** n_b_rem_early, chi ** n_r_early
            )
            i_early_list.append(i_e / (2.0 * ln_chi))
            petz_early_list.append(p_e)

            # (c) Late (post-Page) diary: BH_0 of size n_bh_post entangled w/ R_old of size n_bh_post
            # Total statevector = Q(1) + [D, BH_0](n_bh_post+1) + R_old(n_bh_post)
            # For N_tot=12 qubits: n_bh_post=5 -> 1+6+5=12 qubits; for N_tot=8 qutrits: n_bh_post=3 -> 8 qutrits.
            n_bh_post = (n_tot - 2) // 2
            n_db_post = n_bh_post + 1
            n_b_rem_post = min(n_rem, n_db_post)
            n_r_new_post = n_db_post - n_b_rem_post
            n_r_tot_post = n_r_new_post + n_bh_post
            psi_l = np.zeros((chi,) * (2 + 2 * n_bh_post), dtype=np.complex128)
            for q in range(chi):
                for b_int in range(chi ** n_bh_post):
                    digits = []
                    tmp = b_int
                    for _ in range(n_bh_post):
                        digits.append(tmp % chi)
                        tmp //= chi
                    psi_l[(q, q) + tuple(digits) + tuple(digits)] = 1.0
            psi_l = psi_l.reshape(-1)
            psi_l /= np.linalg.norm(psi_l)
            psi_l = apply_brickwork_layer(psi_l, list(range(1, 1 + n_db_post)), d_scr, chi, rng)
            i_l, _, p_l = hayden_preskill_metrics(
                psi_l.reshape(chi, chi ** n_b_rem_post, chi ** n_r_tot_post),
                chi, chi ** n_b_rem_post, chi ** n_r_tot_post
            )
            i_late_list.append(i_l / (2.0 * ln_chi))
            petz_late_list.append(p_l)

        results.append({
            "n_rem": n_rem,
            "n_evap": n_evap,
            "s_rem_vn": float(np.mean(s_vn_list)),
            "s_rem_2": float(np.mean(s_2_list)),
            "s_rem_page": page_exact_vn(chi ** n_rem, chi ** n_evap),
            "s_rem_qes": float(min(n_rem, n_evap) * ln_chi),
            "early_info_frac": float(np.mean(i_early_list)),
            "early_petz": float(np.mean(petz_early_list)),
            "late_info_frac": float(np.mean(i_late_list)),
            "late_petz": float(np.mean(petz_late_list)),
            "n_b_rem_early": min(n_rem, n_tot - 1),
            "n_b_rem_post": min(n_rem, (n_tot - 2) // 2 + 1),
        })
    return results


# ---------------------------------------------------------------------------
# 5. Main execution & structured report
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    print("=" * 78)
    print("WAVE 13 AGENT 9: COUPLED EVAPORATING BH + BATH TENSOR NETWORK")
    print("QES Island Page Curve | Exact Petz Recovery | F_5^PF Remnant Plateau")
    print("=" * 78)

    # Unit-test Petz formula
    f_fast, f_exp, err = verify_petz_formula()
    print(f"\n[UNIT TEST] Schmidt-space Petz vs Explicit Choi-Petz:")
    print(f"  f_fast = {f_fast:.15f}, f_explicit = {f_exp:.15f}, |diff| = {err:.2e}  [PASS]")

    # ---- PART 1 ----
    print("\n" + "=" * 78)
    print("PART 1: EXACT COUPLED BH + RADIATION TN & QES ISLAND TRANSITION")
    print("=" * 78)
    configs = [
        (10, 2, 4, 2, 6),
        (12, 2, 6, 2, 5),
        (14, 2, 6, 2, 3),
        (8,  3, 4, 2, 5),
        (9,  3, 4, 2, 3),
    ]
    print(f"\n{'N_tot':>5} {'chi':>3} {'d_scr':>5} {'seeds':>5} {'t_peak':>6} {'t_Page':>6} "
          f"{'S_vN(t_P)/lnX':>13} {'S_Page/lnX':>10} {'Sat%':>7} {'MAE_Page':>9} {'MAE_QES':>9} {'S2_Page%':>9}")
    print("-" * 105)
    p1_results = []
    for n_tot, chi, d_scr, d_step, n_seeds in configs:
        res = run_evaporation_page_curve(n_tot, chi, d_scr, d_step, n_seeds)
        p1_results.append(res)
        ln_x = res["ln_chi"]
        t_page = n_tot // 2
        t_peak = int(np.argmax(res["svn_mean"]))
        sat = 100.0 * res["svn_mean"][t_page] / res["page_vn"][t_page]
        s2_sat = 100.0 * res["s2_mean"][t_page] / res["page_s2"][t_page]
        mae_page = float(np.mean(np.abs(res["svn_mean"] - res["page_vn"])) / ln_x)
        mae_qes = float(np.mean(np.abs(res["svn_mean"] - res["s_qes"])) / ln_x)
        print(f"{n_tot:5d} {chi:3d} {d_scr:5d} {n_seeds:5d} {t_peak:6d} {t_page:6d} "
              f"{res['svn_mean'][t_page]/ln_x:13.4f} {res['page_vn'][t_page]/ln_x:10.4f} "
              f"{sat:6.2f}% {mae_page:9.4f} {mae_qes:9.4f} {s2_sat:8.2f}%")

    # Detailed trajectory for N=14 qubits (chi=2) and N=9 qutrits (chi=3)
    for res in [p1_results[2], p1_results[4]]:
        ln_x = res["ln_chi"]
        print(f"\nDetailed Page Curve: N_tot={res['n_tot']}, chi={res['chi']} (in units of ln({res['chi']})):")
        print(f"{'t':>3} {'N_B':>3} {'S_no-isl':>8} {'S_isl':>8} {'S_QES':>8} {'S_Page':>8} {'S_vN(R)':>9} {'±std':>7} {'S_2(R)':>8} {'QES_phase':>10}")
        for t in range(res["n_tot"] + 1):
            phase = "no-island" if res["s_no_isl"][t] < res["s_isl"][t] else ("Page-pt" if res["s_no_isl"][t] == res["s_isl"][t] else "island")
            print(f"{t:3d} {res['n_tot']-t:3d} {res['s_no_isl'][t]/ln_x:8.3f} {res['s_isl'][t]/ln_x:8.3f} "
                  f"{res['s_qes'][t]/ln_x:8.3f} {res['page_vn'][t]/ln_x:8.3f} "
                  f"{res['svn_mean'][t]/ln_x:9.4f} {res['svn_std'][t]/ln_x:7.4f} "
                  f"{res['s2_mean'][t]/ln_x:8.4f} {phase:>10}")

    # ---- PART 2 ----
    print("\n" + "=" * 78)
    print("PART 2: EXACT HAYDEN-PRESKILL DECODING VIA PETZ RECOVERY MAP")
    print("=" * 78)
    hp_cases = [
        ("Qubit late (post-Page) BW d=6",   4, 4, 2, "brickwork", 6, 5),
        ("Qubit late (post-Page) Haar",       4, 4, 2, "haar",      0, 5),
        ("Qubit late (N_B=5) BW d=6",         5, 5, 2, "brickwork", 6, 3),
        ("Qubit early (pre-Page) BW d=6",     5, 0, 2, "brickwork", 6, 5),
        ("Qutrit late (post-Page) BW d=6",    3, 3, 3, "brickwork", 6, 4),
        ("Qutrit late (post-Page) Haar",      3, 3, 3, "haar",      0, 4),
    ]
    for label, n_bh, n_old, chi, mode, d_scr, n_seeds in hp_cases:
        res = run_hayden_preskill(n_bh, n_old, chi, mode=mode, d_scr=d_scr, n_seeds=n_seeds)
        ln_x = res["ln_chi"]
        print(f"\n{label}  [N_B={n_bh}, N_old={n_old}, chi={chi}, seeds={n_seeds}]")
        print(f"{'k_rad':>5} {'N_B_rem':>7} {'I(Q:R)/lnX':>11} {'I_frac':>8} {'||dec||_1':>10} {'F_Petz':>9} {'±std':>7} {'1/chi^2':>8}")
        for k in res["k_rad"]:
            n_b_rem = n_bh + 1 - k
            i_norm = res["i_mean"][k] / ln_x
            i_frac = i_norm / 2.0
            print(f"{k:5d} {n_b_rem:7d} {i_norm:11.4f} {i_frac:8.4f} "
                  f"{res['dec_mean'][k]:10.5f} {res['petz_mean'][k]:9.5f} {res['petz_std'][k]:7.5f} {1.0/(chi**2):8.4f}")

    # ---- PART 3 ----
    print("\n" + "=" * 78)
    print("PART 3: F_5^PF ZERO-TEMPERATURE REMNANT PAGE CURVE MODIFICATION")
    print("=" * 78)
    sc = run_semiclassical_evaporation(M0=5.0, M_crit=1.25, M_max=2.438, T_max=0.010615)
    print("\n[3a] Semiclassical Stefan-Boltzmann Evaporation (M0 = 5.0 l, M_crit = 1.25 l = 5/4 l):")
    print(f"  Calibrated T_H(M) ansatz: a = {sc['a_opt']:.5f}, p = {sc['p_opt']:.5f}")
    print(f"  Check T_H(M=2.438 l) * l = {sc['T_max_check']:.6f}  (target 0.010615)")
    print(f"  Check T_H(M=1.250 l) * l = {float(sc['T_H_pf'](1.25)):.6f}  (target 0.000000)")
    print(f"  Schwarzschild S0 = {sc['S0_schw']:.2f}, t_Page/t_evap^Schw = {sc['t_page_schw_frac']:.4f}, S_Page = {sc['S_page_schw']:.2f}")
    print(f"  F_5^PF initial Ma-Zhao S_mod(M0) = {sc['S0_pf_mod']:.2f}, extremal core area S_crit = pi*r_c^2 = {sc['S_crit_area']:.4f}")
    print(f"  F_5^PF (Ma-Zhao QES) t_Page/t_evap^Schw = {sc['t_page_mod_frac']:.4f}, S_Page = {sc['S_page_mod']:.2f}")
    print(f"  F_5^PF (Area QES)    t_Page/t_evap^Schw = {sc['t_page_area_frac']:.4f}, S_Page = {sc['S_page_area']:.2f}")
    print(f"  Late-time remnant mass tail (50-900 t_evap^Schw): M(t) - M_crit ~ t^({sc['late_tail_slope']:.4f})  [theory: -1.0000]")

    print(f"\n{'t/t_evap_S':>11} {'M(t)/l':>8} {'M-M_c':>9} {'S_rad':>9} {'S_mod':>9} {'S_BH_PF':>9} {'S_QES_mod':>10} {'S_QES_area':>10}")
    sample_fracs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 10.0, 50.0, 200.0, 1000.0]
    for tf in sample_fracs:
        idx = int(np.argmin(np.abs(sc["t_norm"] - tf)))
        print(f"{sc['t_norm'][idx]:11.3f} {sc['M_arr'][idx]:8.4f} {sc['M_arr'][idx]-sc['M_crit']:9.5f} "
              f"{sc['S_rad'][idx]:9.2f} {sc['S_mod'][idx]:9.2f} {sc['S_bh_pf'][idx]:9.2f} "
              f"{sc['S_qes_mod'][idx]:10.2f} {sc['S_qes_area'][idx]:10.2f}")

    print("\n[3b] Discrete Tensor-Network Remnant Plateau (Halted at M -> M_crit, N_rem bulk qudits trapped):")
    rem_q = run_discrete_remnant_model(n_tot=12, chi=2, n_rem_list=[0, 1, 2, 4, 6, 8], d_scr=6, d_step=2, n_seeds=4)
    print("\n  Qubits (N_tot=12, chi=2, early: Q+11, late post-Page: Q+6+5=12):")
    print(f"  {'N_rem':>5} {'N_evap':>6} {'S_rem/ln2':>9} {'S_2/ln2':>8} {'Page/ln2':>9} {'QES/ln2':>8} "
          f"{'I_early%':>9} {'F_early':>8} {'I_late%':>8} {'F_late':>8}")
    for r in rem_q:
        ln2 = np.log(2)
        print(f"  {r['n_rem']:5d} {r['n_evap']:6d} {r['s_rem_vn']/ln2:9.4f} {r['s_rem_2']/ln2:8.4f} "
              f"{r['s_rem_page']/ln2:9.4f} {r['s_rem_qes']/ln2:8.2f} "
              f"{100*r['early_info_frac']:8.2f}% {r['early_petz']:8.4f} "
              f"{100*r['late_info_frac']:7.2f}% {r['late_petz']:8.4f}")

    rem_t = run_discrete_remnant_model(n_tot=8, chi=3, n_rem_list=[0, 1, 2, 3, 4], d_scr=4, d_step=2, n_seeds=3)
    print("\n  Qutrits (N_tot=8, chi=3, early: Q+7, late post-Page: Q+4+3=8):")
    print(f"  {'N_rem':>5} {'N_evap':>6} {'S_rem/ln3':>9} {'S_2/ln3':>8} {'Page/ln3':>9} {'QES/ln3':>8} "
          f"{'I_early%':>9} {'F_early':>8} {'I_late%':>8} {'F_late':>8}")
    for r in rem_t:
        ln3 = np.log(3)
        print(f"  {r['n_rem']:5d} {r['n_evap']:6d} {r['s_rem_vn']/ln3:9.4f} {r['s_rem_2']/ln3:8.4f} "
              f"{r['s_rem_page']/ln3:9.4f} {r['s_rem_qes']/ln3:8.2f} "
              f"{100*r['early_info_frac']:8.2f}% {r['early_petz']:8.4f} "
              f"{100*r['late_info_frac']:7.2f}% {r['late_petz']:8.4f}")

    # Bekenstein / species bound summary for remnant
    print("\n[3c] Bekenstein / Species Bound Check on Zero-T Remnant:")
    print(f"  F_5^PF extremal horizon entropy S_BH(M_crit) = pi * r_+,crit^2 = {sc['S_crit_area']:.4f} (in units l=1)")
    print(f"  F_5^PF Ma-Zhao entropy S_mod(M_crit) = 0.0000")
    print(f"  For N_rem=4 qubits: S_rem = {4*np.log(2):.4f} nats (<= S_BH = 4.9087, > S_mod = 0)")
    print(f"  For N_rem=8 qubits: S_rem = {8*np.log(2):.4f} nats (> S_BH = 4.9087, > S_mod = 0)  [VIOLATES Bekenstein if S_rem > S_BH(M_crit)]")
    print(f"  Global state |Psi>_{{Rem, R}} remains strictly pure (unitary), S(Rem)=S(R)=S_rem plateau.")

    print(f"\nTotal runtime: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
