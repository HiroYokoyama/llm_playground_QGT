"""
Wave 15 Agent 8: Dynamical Baby-Universe Pinch-Off Tensor Network at chi = 2, 3, 4.

Upgrades Wave 14 Agent 9's static single-tensor Haar model in two ways:
  (a) Exact bond-dimension scaling up to chi = 4 (N_tot = 8, dim = 65,536).
  (b) Dynamical 1D Haar-random brickwork evaporation circuit (depth d = 0..8)
      coupled to explicit registers:
        - B     (pinched-off baby universe, deep interior: sites 0 .. N_baby-1)
        - R_hor (horizon remnant, capped at N_hor_cap: sites N_baby .. N_baby+N_hor-1)
        - R     (escaped Hawking radiation, exterior: sites N_baby+N_hor .. N-1)
      For the Hayden-Preskill protocol, an infalling diary qudit D (maximally
      entangled with an external reference A of dim chi) is injected at site 0
      (deep interior) so that at d = 0 it sits in B and must scramble outward
      through the brickwork light cone to become recoverable in R / R U R_hor.
"""

import json
import math
import time
import numpy as np


def haar_unitary(d, rng):
    """Exact Haar-random unitary matrix in U(d) via Mezzadri QR phase correction."""
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.abs(diag)
    return q * ph[None, :]


def apply_two_site_gate(psi, U, site, chi, n_sites, has_ref=False):
    """
    Apply a (chi^2, chi^2) unitary U to adjacent physical qudits (site, site+1)
    of a state tensor psi of shape ([chi] if has_ref else []) + [chi]*n_sites.
    Uses reshape/transpose for cache-friendly BLAS matmul.
    """
    offset = 1 if has_ref else 0
    left_dim = (chi if has_ref else 1) * (chi ** site)
    right_dim = chi ** (n_sites - site - 2)
    mat = psi.reshape((left_dim, chi * chi, right_dim))
    # Contract U[out, in] with mat[l, in, r] -> out[l, out, r]
    # Reshape to (chi^2, left_dim * right_dim) via transpose or einsum-free matmul
    # Transpose (1, 0, 2) is fast for small dims; use np.tensordot for clarity and speed
    out = np.tensordot(U, mat, axes=([1], [1]))  # (chi^2, left_dim, right_dim)
    out = np.transpose(out, (1, 0, 2))
    return out.reshape(psi.shape)


def apply_brickwork_layer(psi, layer_idx, chi, n_sites, rng, has_ref=False, pbc=False):
    """Apply one brickwork layer of independent Haar-random 2-qudit gates."""
    U_dim = chi * chi
    start = 0 if (layer_idx % 2 == 0) else 1
    out = psi
    for site in range(start, n_sites - 1, 2):
        U = haar_unitary(U_dim, rng)
        out = apply_two_site_gate(out, U, site, chi, n_sites, has_ref=has_ref)
    if pbc and (layer_idx % 2 == 1) and (n_sites % 2 == 0) and n_sites >= 4:
        # Optional wrap-around gate between site n_sites-1 and site 0
        U = haar_unitary(U_dim, rng)
        offset = 1 if has_ref else 0
        perm = list(range(len(out.shape)))
        # Move n_sites-1 and 0 next to each other at the end
        a = offset + n_sites - 1
        b = offset + 0
        rest = [i for i in perm if i not in (a, b)]
        perm_fwd = rest + [a, b]
        tmp = np.transpose(out, perm_fwd)
        d_rest = int(np.prod(tmp.shape[:-2])) if rest else 1
        tmp_mat = tmp.reshape((d_rest, U_dim))
        tmp_out = (tmp_mat @ U.T).reshape(tmp.shape)
        inv_perm = np.argsort(perm_fwd)
        out = np.transpose(tmp_out, inv_perm)
    return out


def vn_entropy_from_sv(s):
    """Exact von Neumann entropy in nats from singular values."""
    p = s * s
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))


def sv_bipartition(psi, keep_axes):
    """Singular values of psi across bipartition (keep_axes | complement)."""
    ndim = psi.ndim
    keep = list(keep_axes)
    if not keep or len(keep) == ndim:
        return np.array([float(np.linalg.norm(psi))])
    trace = [i for i in range(ndim) if i not in keep]
    t = np.transpose(psi, keep + trace)
    d_keep = int(np.prod([psi.shape[i] for i in keep]))
    d_trace = int(np.prod([psi.shape[i] for i in trace]))
    return np.linalg.svd(t.reshape((d_keep, d_trace)), compute_uv=False)


def petz_fidelity_fast(psi_choi, chi, n_bh, keep_bh_axes):
    """
    Exact Hayden-Preskill Petz recovery map entanglement fidelity:
      F_Petz(X) = (1/chi^3) sum_{e,f} | Tr( K_f^dagger rho_X^{-1/2} K_e ) |^2
    psi_choi has shape (chi, chi, ..., chi) with axis 0 = reference A
    and axes 1..n_bh = black hole physical qudits.
    """
    if len(keep_bh_axes) == 0:
        return 1.0 / (chi * chi)
    keep_X = [1 + ax for ax in keep_bh_axes]
    trace_E = [1 + ax for ax in range(n_bh) if ax not in keep_bh_axes]
    d_X = chi ** len(keep_bh_axes)
    d_E = chi ** (n_bh - len(keep_bh_axes))

    if d_E == 1:
        perm = [0] + keep_X
        T = np.transpose(psi_choi, perm).reshape((chi, d_X))
        G = chi * (T @ T.conj().T)
        iso_err = float(np.max(np.abs(G - np.eye(chi))))
        assert iso_err < 1e-10, f"Isometry check failed: {iso_err}"
        return 1.0

    perm = [0] + keep_X + trace_E
    T = np.transpose(psi_choi, perm).reshape((chi, d_X, d_E))
    M = np.transpose(T, (1, 0, 2)).reshape((d_X, chi * d_E))
    _, s, Vh = np.linalg.svd(M, full_matrices=False)
    mask = s > 1e-13
    s_m = s[mask]
    Vh_m = Vh[mask, :]
    r = len(s_m)
    V_3d = Vh_m.reshape((r, chi, d_E))
    A = V_3d.reshape((r * chi, d_E))
    B = np.repeat(np.sqrt(s_m), chi)[:, None] * A
    if d_E <= r * chi:
        G = B.conj().T @ B
    else:
        G = B @ B.conj().T
    return float(np.sum(np.abs(G) ** 2).real / chi)


def run_config(chi, n_tot, n_hor_cap, max_depth=8, n_seeds=3, base_seed=100):
    t0 = time.time()
    n_bh = n_tot - 1
    bek_cap = n_hor_cap * math.log(chi)
    depths = list(range(0, max_depth + 1))

    # --- PART A: Pure-state evaporation entropies (no reference A) ---
    # Register layout: B (0..N_baby-1) | R_hor (N_baby..N_baby+N_hor-1) | R (N_baby+N_hor..n_tot-1)
    S_R = np.zeros((len(depths), n_tot + 1))
    S_hor = np.zeros((len(depths), n_tot + 1))
    S_B = np.zeros((len(depths), n_tot + 1))
    I3_RRB = np.zeros((len(depths), n_tot + 1))
    max_purity_err = 0.0
    max_I3_pure_err = 0.0
    bek_violations = 0
    total_splits = 0

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 1000 * s_idx + chi * 17)
        psi = np.zeros([chi] * n_tot, dtype=np.complex128)
        psi[(0,) * n_tot] = 1.0  # product state |0...0>

        for d in depths:
            if d > 0:
                psi = apply_brickwork_layer(psi, d - 1, chi, n_tot, rng, has_ref=False, pbc=False)
            norm = float(np.vdot(psi, psi).real)
            purity_err = abs(1.0 - norm)
            max_purity_err = max(max_purity_err, purity_err)

            for N_R in range(0, n_tot + 1):
                N_rem = n_tot - N_R
                N_hor = min(N_rem, n_hor_cap)
                N_baby = N_rem - N_hor
                ax_B = list(range(0, N_baby))
                ax_hor = list(range(N_baby, N_baby + N_hor))
                ax_R = list(range(N_baby + N_hor, n_tot))

                sr = vn_entropy_from_sv(sv_bipartition(psi, ax_R))
                sh = vn_entropy_from_sv(sv_bipartition(psi, ax_hor))
                sb = vn_entropy_from_sv(sv_bipartition(psi, ax_B))
                # Pure state identity: S(R R_hor) = S(B), S(R B) = S(R_hor), S(R_hor B) = S(R)
                i_r_hor = sr + sh - sb
                i_r_b = sr + sb - sh
                i_r_horb = 2.0 * sr
                i3 = i_r_hor + i_r_b - i_r_horb
                max_I3_pure_err = max(max_I3_pure_err, abs(i3))

                if sh > bek_cap + 1e-12:
                    bek_violations += 1
                total_splits += 1

                S_R[d, N_R] += sr / n_seeds
                S_hor[d, N_R] += sh / n_seeds
                S_B[d, N_R] += sb / n_seeds
                I3_RRB[d, N_R] += i3 / n_seeds

    # --- PART B: Hayden-Preskill 4-party Choi state (A + B + R_hor + R) ---
    # Diary D at site 0 (deep interior B when N_baby > 0), maximally entangled with reference A (axis 0)
    # Physical BH sites: 0 .. n_bh-1 (tensor axes 1 .. n_bh)
    F_R = np.zeros((len(depths), n_bh + 1))
    F_R_hor = np.zeros((len(depths), n_bh + 1))
    F_R_B = np.zeros((len(depths), n_bh + 1))
    F_all = np.zeros((len(depths), n_bh + 1))
    I_AR = np.zeros((len(depths), n_bh + 1))
    I_Ahor = np.zeros((len(depths), n_bh + 1))
    I_AB = np.zeros((len(depths), n_bh + 1))
    I3_ARH = np.zeros((len(depths), n_bh + 1))  # I_3(A : R : R_hor)
    I3_ARB = np.zeros((len(depths), n_bh + 1))  # I_3(A : R : B)
    max_f_all_err = 0.0
    max_choi_purity_err = 0.0

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 5000 + 1000 * s_idx + chi * 31)
        psi_c = np.zeros([chi] + [chi] * n_bh, dtype=np.complex128)
        for i in range(chi):
            idx = (i, i) + (0,) * (n_bh - 1)
            psi_c[idx] = 1.0 / math.sqrt(chi)

        for d in depths:
            if d > 0:
                psi_c = apply_brickwork_layer(psi_c, d - 1, chi, n_bh, rng, has_ref=True, pbc=False)
            norm = float(np.vdot(psi_c, psi_c).real)
            max_choi_purity_err = max(max_choi_purity_err, abs(1.0 - norm))
            sA = math.log(chi)

            for N_R in range(0, n_bh + 1):
                N_rem = n_bh - N_R
                N_hor = min(N_rem, n_hor_cap)
                N_baby = N_rem - N_hor
                ax_B = list(range(0, N_baby))
                ax_hor = list(range(N_baby, N_baby + N_hor))
                ax_R = list(range(N_baby + N_hor, n_bh))

                # Petz fidelities
                fr = petz_fidelity_fast(psi_c, chi, n_bh, ax_R)
                frh = petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_hor)
                frb = petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_B)
                fall = petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_hor + ax_B)
                max_f_all_err = max(max_f_all_err, abs(fall - 1.0))

                # 4-party entropies for I(A:X) and I_3(A:R:R_hor), I_3(A:R:B)
                t_B = [1 + x for x in ax_B]
                t_H = [1 + x for x in ax_hor]
                t_R = [1 + x for x in ax_R]
                sR = vn_entropy_from_sv(sv_bipartition(psi_c, t_R))
                sH = vn_entropy_from_sv(sv_bipartition(psi_c, t_H))
                sB = vn_entropy_from_sv(sv_bipartition(psi_c, t_B))
                sAR = vn_entropy_from_sv(sv_bipartition(psi_c, [0] + t_R))
                sAH = vn_entropy_from_sv(sv_bipartition(psi_c, [0] + t_H))
                sAB = vn_entropy_from_sv(sv_bipartition(psi_c, [0] + t_B))

                iar = sA + sR - sAR
                iah = sA + sH - sAH
                iab = sA + sB - sAB
                # I_3(A:R:R_hor) = S(A)+S(R)+S(R_hor)+S(B) - S(AR) - S(AH) - S(AB)
                # Note: by purity of A R R_hor B, S(RR_hor) = S(AB) and S(ARR_hor) = S(B).
                i3_arh = sA + sR + sH + sB - sAR - sAH - sAB
                i3_arb = sA + sR + sB + sH - sAR - sAB - sAH  # symmetric by 4-party purity!

                F_R[d, N_R] += fr / n_seeds
                F_R_hor[d, N_R] += frh / n_seeds
                F_R_B[d, N_R] += frb / n_seeds
                F_all[d, N_R] += fall / n_seeds
                I_AR[d, N_R] += iar / n_seeds
                I_Ahor[d, N_R] += iah / n_seeds
                I_AB[d, N_R] += iab / n_seeds
                I3_ARH[d, N_R] += i3_arh / n_seeds
                I3_ARB[d, N_R] += i3_arb / n_seeds

    elapsed = time.time() - t0
    return {
        "chi": chi,
        "n_tot": n_tot,
        "n_bh": n_bh,
        "n_hor_cap": n_hor_cap,
        "bek_cap": bek_cap,
        "max_depth": max_depth,
        "n_seeds": n_seeds,
        "elapsed_s": elapsed,
        "max_purity_err": max_purity_err,
        "max_choi_purity_err": max_choi_purity_err,
        "max_I3_pure_err": max_I3_pure_err,
        "max_f_all_err": max_f_all_err,
        "bek_violations": bek_violations,
        "total_splits": total_splits,
        "S_R": S_R.tolist(),
        "S_hor": S_hor.tolist(),
        "S_B": S_B.tolist(),
        "I3_RRB": I3_RRB.tolist(),
        "F_R": F_R.tolist(),
        "F_R_hor": F_R_hor.tolist(),
        "F_R_B": F_R_B.tolist(),
        "F_all": F_all.tolist(),
        "I_AR": I_AR.tolist(),
        "I_Ahor": I_Ahor.tolist(),
        "I_AB": I_AB.tolist(),
        "I3_ARH": I3_ARH.tolist(),
        "I3_ARB": I3_ARB.tolist(),
    }


def print_summary(res):
    chi = res["chi"]
    n_tot = res["n_tot"]
    n_bh = res["n_bh"]
    n_hor_cap = res["n_hor_cap"]
    bek = res["bek_cap"]
    print("=" * 90)
    print(
        f"chi={chi}, N_tot={n_tot} (dim={chi**n_tot:,}), N_bh={n_bh}, N_hor_cap={n_hor_cap}, "
        f"S_BH(M_crit)={bek:.4f} nats, seeds={res['n_seeds']}, time={res['elapsed_s']:.2f}s"
    )
    print("=" * 90)
    print(
        f"Purity err (pure): {res['max_purity_err']:.2e} | Purity err (Choi): {res['max_choi_purity_err']:.2e} | "
        f"max|I3(R:Rh:B)|: {res['max_I3_pure_err']:.2e} | max|F_all-1|: {res['max_f_all_err']:.2e} | "
        f"Bek violations: {res['bek_violations']}/{res['total_splits']}"
    )

    # 1. Dynamical Page Curve & Entropies at d = 0, 2, 4, 6, 8
    S_R = np.array(res["S_R"])
    S_hor = np.array(res["S_hor"])
    S_B = np.array(res["S_B"])
    print("\n[A] Dynamical Page Curve S(R, t), S(R_hor, t), S(B, t) at selected depths (nats):")
    print(f"{'d':>2} {'N_R':>3} {'N_h':>3} {'N_B':>3} | {'S(R)':>7} {'S(Rh)':>7} {'S(B)':>7} | {'Bek_OK':>6}")
    print("-" * 55)
    for d in [0, 2, 4, 6, 8]:
        for N_R in [0, 1, 2, n_tot // 2, n_tot - 2, n_tot]:
            if N_R > n_tot:
                continue
            N_rem = n_tot - N_R
            N_h = min(N_rem, n_hor_cap)
            N_B = N_rem - N_h
            ok = "PASS" if S_hor[d, N_R] <= bek + 1e-12 else "FAIL"
            print(f"{d:2d} {N_R:3d} {N_h:3d} {N_B:3d} | {S_R[d, N_R]:7.4f} {S_hor[d, N_R]:7.4f} {S_B[d, N_R]:7.4f} | {ok:>6}")

    # 2. Full Page curve at d = 8
    print(f"\n[A2] Full Evaporation Profile at d = 8 (S_BH cap = {bek:.4f} nats):")
    print(f"{'N_R':>3} {'N_h':>3} {'N_B':>3} | {'S(R)':>7} {'S(Rh)':>7} {'S(B)':>7} | {'Page_max':>8}")
    print("-" * 55)
    for N_R in range(0, n_tot + 1):
        N_rem = n_tot - N_R
        N_h = min(N_rem, n_hor_cap)
        N_B = N_rem - N_h
        pmax = min(N_R, N_rem) * math.log(chi)
        print(f"{N_R:3d} {N_h:3d} {N_B:3d} | {S_R[8, N_R]:7.4f} {S_hor[8, N_R]:7.4f} {S_B[8, N_R]:7.4f} | {pmax:8.4f}")

    # 3. Scrambling & Petz Recovery vs depth d at fixed post-Page cut N_R_post
    F_R = np.array(res["F_R"])
    F_Rh = np.array(res["F_R_hor"])
    F_RB = np.array(res["F_R_B"])
    I_AR = np.array(res["I_AR"])
    I_Ah = np.array(res["I_Ahor"])
    I_AB = np.array(res["I_AB"])
    I3_ARH = np.array(res["I3_ARH"])

    # Post-Page cut: N_R = n_bh - n_hor_cap (so N_B = 0, N_hor = n_hor_cap) AND deep post-Page with baby universe (N_R = n_bh // 2 + 1)
    nr_ext = n_bh - n_hor_cap
    nr_bu = max(1, (n_bh - n_hor_cap) - 1)  # has N_B = 1 pinched-off baby universe!
    print(f"\n[B1] Hayden-Preskill Scrambling vs Depth d at N_R={nr_ext} (N_hor={n_hor_cap}, N_B=0, ext=R+Rh=all):")
    print(f"{'d':>2} | {'I(A:R)':>7} {'I(A:Rh)':>7} {'I(A:B)':>7} {'I3(A:R:Rh)':>10} | {'F_Petz(R)':>9} {'F_Petz(R+Rh)':>12} {'F_Petz(all)':>11}")
    print("-" * 80)
    for d in range(res["max_depth"] + 1):
        print(
            f"{d:2d} | {I_AR[d, nr_ext]:7.4f} {I_Ah[d, nr_ext]:7.4f} {I_AB[d, nr_ext]:7.4f} {I3_ARH[d, nr_ext]:10.4f} | "
            f"{F_R[d, nr_ext]:9.5f} {F_Rh[d, nr_ext]:12.5f} {res['F_all'][d][nr_ext]:11.7f}"
        )

    print(f"\n[B2] Baby-Universe Pinch-Off Recovery vs Depth d at N_R={nr_bu} (N_hor={n_hor_cap}, N_B={n_bh - nr_bu - n_hor_cap}):")
    print(f"{'d':>2} | {'I(A:R)':>7} {'I(A:Rh)':>7} {'I(A:B)':>7} {'I3(A:R:Rh)':>10} | {'F(R)':>8} {'F(R+Rh)':>8} {'F(R+B)':>8} {'F(all)':>9}")
    print("-" * 84)
    for d in range(res["max_depth"] + 1):
        print(
            f"{d:2d} | {I_AR[d, nr_bu]:7.4f} {I_Ah[d, nr_bu]:7.4f} {I_AB[d, nr_bu]:7.4f} {I3_ARH[d, nr_bu]:10.4f} | "
            f"{F_R[d, nr_bu]:8.5f} {F_Rh[d, nr_bu]:8.5f} {F_RB[d, nr_bu]:8.5f} {res['F_all'][d][nr_bu]:9.6f}"
        )

    # Scrambling depth d_scr (first depth where F_R >= 0.90 at nr_ext, and I3 < -0.5*ln(chi))
    d_scr_f90 = next((d for d in range(res["max_depth"] + 1) if F_R[d, nr_ext] >= 0.90), None)
    d_scr_f50 = next((d for d in range(res["max_depth"] + 1) if F_R[d, nr_ext] >= 0.50), None)
    d_min_i3 = int(np.argmin(I3_ARH[:, nr_bu]))
    print(
        f"\n  Scrambling markers (nr_ext={nr_ext}, nr_bu={nr_bu}): "
        f"d_scr(F_R>=0.50)={d_scr_f50}, d_scr(F_R>=0.90)={d_scr_f90}, "
        f"min I3(A:R:Rh)={I3_ARH[d_min_i3, nr_bu]:.4f} at d={d_min_i3}"
    )


def main():
    configs = [
        dict(chi=2, n_tot=12, n_hor_cap=3, max_depth=8, n_seeds=5, base_seed=42),
        dict(chi=3, n_tot=8, n_hor_cap=2, max_depth=8, n_seeds=5, base_seed=137),
        dict(chi=4, n_tot=8, n_hor_cap=2, max_depth=8, n_seeds=3, base_seed=271),
    ]
    all_res = {}
    for cfg in configs:
        res = run_config(**cfg)
        print_summary(res)
        all_res[f"chi{cfg['chi']}"] = res

    out_path = "/working_dir/c_00a7b6269f1c5ea8/wave15_agent8_results.json"
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
