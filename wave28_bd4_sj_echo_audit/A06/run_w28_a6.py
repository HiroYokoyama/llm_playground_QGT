"""
Wave 28 Track A6 (ICSF-HTN): Large-N 4D Sorkin-Johnston Vacuum MMI & Holographic Entropy Cone.

Generates 4D Minkowski causal diamonds (|t| + r <= L, L = 1.0, V_4 = 2*pi/3) at
N = 1500 and N = 2000 across multiple seeds, constructs the exact massless scalar
Pauli-Jordan matrix i*Delta = i*(L - L^T) and Sorkin-Johnston (SJ) Wightman function
W_SJ = pos(i*Delta) using scipy.linalg.eigh, and computes:
  1. Tripartite information I_3(A:B:C), Strong Subadditivity (SSA), Mutual Information
     for:
     - 3 genuinely disjoint 4D causal sub-diamonds (large belt: R_c=0.55, h=0.44)
     - 3 genuinely disjoint central causal sub-diamonds (inner belt: R_c=0.48, h=0.39)
     - 3 genuinely disjoint boundary-adjacent regions (outer azimuthal wedges)
     across UV truncation fractions f = lam_min/lam_max in {0.00, 0.005, 0.01, 0.02}.
  2. Area-law exponent gamma (S ~ h^gamma, where gamma=2 is 4D area law, gamma=4 is volume law)
     and coarse-grained effective bond dimension chi_eff^CG = exp(dS / d(A/l_p^2)).
"""

import json
import csv
import time
import math
import os
import numpy as np
from scipy import linalg


def sprinkle_4d_diamond(n: int, L: float = 1.0, seed: int = 0) -> np.ndarray:
    """Exact uniform sprinkling in 4D Minkowski causal diamond |t| + r <= L."""
    rng = np.random.default_rng(seed)
    # pdf(t) proportional to (L - |t|)^3 on [-L, L]
    # Half-CDF: P(t > 0) = 0.5; for s = L - |t| in [0, L], pdf(s) = 4 s^3 / L^4 => s = L * u^(1/4)
    signs = rng.choice([-1.0, 1.0], size=n)
    s = L * (rng.random(n) ** 0.25)
    t = signs * (L - s)
    # For fixed t, r is uniform in 3-ball of radius s => r = s * u^(1/3)
    r = s * (rng.random(n) ** (1.0 / 3.0))
    # Uniform direction on S^2
    cos_theta = rng.uniform(-1.0, 1.0, size=n)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    x = r * sin_theta * np.cos(phi)
    y = r * sin_theta * np.sin(phi)
    z = r * cos_theta
    pts = np.column_stack([t, x, y, z])
    # Sort by coordinate time t so causal matrix is strictly upper triangular
    order = np.argsort(pts[:, 0])
    return pts[order]


def build_causal_and_link_matrices(pts: np.ndarray):
    """Build causal matrix C and Hasse/link matrix L for 4D Minkowski points sorted by t."""
    n = pts.shape[0]
    t = pts[:, 0]
    xyz = pts[:, 1:]
    # Vectorized pairwise Minkowski interval (chunked to keep memory low)
    C = np.zeros((n, n), dtype=np.float32)
    dt = t[None, :] - t[:, None]  # dt[i, j] = t_j - t_i
    # Spatial squared distance: ||x_i||^2 + ||x_j||^2 - 2 x_i . x_j
    r2 = np.sum(xyz * xyz, axis=1)
    dx2 = r2[:, None] + r2[None, :] - 2.0 * (xyz @ xyz.T)
    mask = (dt > 0.0) & (dt * dt > dx2)
    C[mask] = 1.0
    # L[i, j] = 1 iff C[i, j] == 1 and (C @ C)[i, j] == 0
    # Use float32 BLAS gemm (exact integer counts up to 2^24 = 16M, far above N=2000)
    C2 = C @ C
    L = ((C > 0.5) & (C2 < 0.5)).astype(np.float64)
    return C, L


def compute_sj_eigensystem(L: np.ndarray):
    """Compute exact eigendecomposition of Hermitian i*Delta = i*(L - L^T)."""
    # Note: overall positive constant alpha = (1/(2*pi))*sqrt(rho/6) cancels in
    # truncation fraction and Sorkin entropy GEP, so we work with unscaled i*(L - L^T)
    # and report alpha separately.
    delta_real = L - L.T  # real skew-symmetric
    H = 1j * delta_real   # Hermitian, eigenvalues come in +-mu pairs
    evals, evecs = linalg.eigh(H)
    return evals, evecs


def construct_truncated_sj(evals: np.ndarray, evecs: np.ndarray, frac: float):
    """
    Construct consistently truncated SJ Wightman function W^(f) and Pauli-Jordan Delta^(f)
    by keeping eigenmodes of i*Delta with |mu_k| > max(frac, 1e-10) * mu_max.
    Returns (R, D, info) where W^(f) = R + (i/2)*D, R real symmetric PSD, D real skew-symmetric.
    """
    mu_max = float(np.max(np.abs(evals)))
    thresh = max(frac, 1e-10) * mu_max
    pos_mask = evals > thresh
    mu_pos = evals[pos_mask]
    U_pos = evecs[:, pos_mask]
    # W = U_pos @ diag(mu_pos) @ U_pos^H
    UW = U_pos * mu_pos[None, :]
    W = UW @ U_pos.conj().T
    # W = R + (i/2)*D => R = Re(W), D = 2*Im(W)
    # Symmetrize / skew-symmetrize to remove 1e-16 roundoff
    R = 0.5 * (W.real + W.real.T)
    D = W.imag - W.imag.T  # since 2 * 0.5*(W.imag - W.imag.T) = W.imag - W.imag.T
    # Check: for exact W = U_+ D_+ U_+^H where i*Delta has +-mu pairs,
    # W - W^T = i*Delta^(f), so Re(W - W^T) = 0 and 2i Im(W) = i*Delta^(f) => D = Delta^(f)
    info = {
        "frac": frac,
        "mu_max": mu_max,
        "thresh": thresh,
        "n_pos_modes": int(np.sum(pos_mask)),
        "total_modes": int(len(evals)),
    }
    return R, D, info


def sorkin_entropy(R: np.ndarray, D: np.ndarray, idx: np.ndarray, eig_tol: float = 1e-10) -> tuple:
    """
    Compute exact Sorkin (2012) entanglement entropy S(A) for subregion indices idx.
    Solves the Hermitian generalized eigenvalue problem on the positive range of R_A:
        R_A v = nu * (i*D_A) v   <=>   K w = (1/nu) w
    where K = D_R^{-1/2} V^T (i*D_A) V D_R^{-1/2} is Hermitian with eigenvalues in [-2, 2].
    Positive symplectic eigenvalues nu_k = 1 / |alpha_k| >= 1/2 give:
        S = sum_k [ (nu_k + 0.5) ln(nu_k + 0.5) - (nu_k - 0.5) ln(nu_k - 0.5) ].
    """
    m = len(idx)
    if m == 0:
        return 0.0, {"m": 0, "rank_R": 0, "n_pairs": 0, "min_nu": None, "max_nu": None}

    R_A = R[np.ix_(idx, idx)]
    D_A = D[np.ix_(idx, idx)]

    # Project onto positive eigenspace of R_A
    r_evals, r_evecs = linalg.eigh(R_A)
    r_max = float(np.max(r_evals)) if m > 0 else 0.0
    if r_max <= 0.0:
        return 0.0, {"m": m, "rank_R": 0, "n_pairs": 0, "min_nu": None, "max_nu": None}

    keep = r_evals > eig_tol * r_max
    rank_R = int(np.sum(keep))
    if rank_R == 0:
        return 0.0, {"m": m, "rank_R": 0, "n_pairs": 0, "min_nu": None, "max_nu": None}

    inv_sqrt = 1.0 / np.sqrt(r_evals[keep])
    V_s = r_evecs[:, keep] * inv_sqrt[None, :]
    K_real_skew = V_s.T @ D_A @ V_s
    # Ensure exact skew-symmetry
    K_real_skew = 0.5 * (K_real_skew - K_real_skew.T)
    K = 1j * K_real_skew
    alpha = linalg.eigvalsh(K)

    # Take strictly positive eigenvalues (they come in +-alpha pairs)
    pos_alpha = alpha[alpha > eig_tol]
    if len(pos_alpha) == 0:
        return 0.0, {"m": m, "rank_R": rank_R, "n_pairs": 0, "min_nu": None, "max_nu": None}

    # Clip alpha <= 2.0 to handle 1e-15 roundoff above 2.0 for pure vacuum modes
    pos_alpha_clipped = np.minimum(pos_alpha, 2.0)
    nu = 1.0 / pos_alpha_clipped
    # S(nu) = (nu + 0.5)*ln(nu + 0.5) - (nu - 0.5)*ln(nu - 0.5)
    p = nu + 0.5
    q = np.maximum(nu - 0.5, 0.0)
    s_terms = p * np.log(p) - np.where(q > 0.0, q * np.log(np.maximum(q, 1e-300)), 0.0)
    S = float(np.sum(s_terms))
    diag = {
        "m": m,
        "rank_R": rank_R,
        "n_pairs": int(len(pos_alpha)),
        "min_nu": float(np.min(nu)),
        "max_nu": float(np.max(nu)),
        "max_alpha_raw": float(np.max(pos_alpha)),
    }
    return S, diag


def partition_subdiamonds(pts: np.ndarray, R_c: float, h: float):
    """3 genuinely disjoint equal-time 4D causal sub-diamonds at radius R_c, half-height h."""
    assert R_c + h <= 1.0 + 1e-12, "Sub-diamond exceeds parent diamond"
    assert math.sqrt(3.0) * R_c > 2.0 * h, "Sub-diamonds are NOT guaranteed causally disjoint!"
    t = pts[:, 0]
    xyz = pts[:, 1:]
    regions = []
    for k in range(3):
        theta = 2.0 * math.pi * k / 3.0
        center = np.array([R_c * math.cos(theta), R_c * math.sin(theta), 0.0])
        r_rel = np.linalg.norm(xyz - center[None, :], axis=1)
        idx = np.where((np.abs(t) + r_rel) <= h)[0]
        regions.append(idx)
    return regions


def partition_boundary_wedges(pts: np.ndarray, r_min: float = 0.62, t_half: float = 0.14, half_angle_deg: float = 42.0):
    """
    3 genuinely disjoint boundary-adjacent regions near the equator (|t| <= t_half, r >= r_min).
    With 3 sectors centered at 0, 120, 240 deg and half-width 42 deg, minimum angular gap is 36 deg.
    Minimum spatial chord distance at r_min=0.62 is 2 * 0.62 * sin(18 deg) = 0.3832 > 2 * t_half = 0.28.
    So all 3 boundary wedges are strictly causally disjoint!
    """
    t = pts[:, 0]
    x, y, z = pts[:, 1], pts[:, 2], pts[:, 3]
    r = np.sqrt(x * x + y * y + z * z)
    r_xy = np.sqrt(x * x + y * y)
    phi = np.arctan2(y, x)  # [-pi, pi]
    half_ang = math.radians(half_angle_deg)
    min_chord = 2.0 * r_min * math.sin(math.radians(60.0 - half_angle_deg))
    assert min_chord > 2.0 * t_half, f"Wedges not causally disjoint: chord={min_chord:.3f} <= 2*t_half={2*t_half:.3f}"
    regions = []
    for k in range(3):
        theta_c = 2.0 * math.pi * k / 3.0
        # Normalize angular difference to [-pi, pi]
        dphi = np.arctan2(np.sin(phi - theta_c), np.cos(phi - theta_c))
        # Restrict polar angle slightly so minimum 3D distance >= min_chord
        # Since r_xy <= r, require r_xy >= r_min_xy = 0.50 (2*0.50*sin(18 deg) = 0.309 > 0.28)
        idx = np.where((np.abs(t) <= t_half) & (r >= r_min) & (r_xy >= 0.50) & (np.abs(dphi) <= half_ang))[0]
        regions.append(idx)
    return regions


def check_disjointness(C: np.ndarray, regs: list):
    """Verify regions are set-disjoint and causally disjoint (spacelike separated)."""
    sets = [set(r.tolist()) for r in regs]
    set_overlap = len(sets[0] & sets[1]) + len(sets[1] & sets[2]) + len(sets[0] & sets[2])
    causal_pairs = 0
    for i in range(3):
        for j in range(i + 1, 3):
            if len(regs[i]) > 0 and len(regs[j]) > 0:
                c_ij = np.sum(C[np.ix_(regs[i], regs[j])])
                c_ji = np.sum(C[np.ix_(regs[j], regs[i])])
                causal_pairs += int(round(c_ij + c_ji))
    return set_overlap, causal_pairs


def compute_tripartite(R, D, regs):
    """Compute S(A), S(B), S(C), S(AB), S(BC), S(AC), S(ABC), MI, SSA, I_3."""
    A, B, C_reg = regs
    AB = np.sort(np.concatenate([A, B]))
    BC = np.sort(np.concatenate([B, C_reg]))
    AC = np.sort(np.concatenate([A, C_reg]))
    ABC = np.sort(np.concatenate([A, B, C_reg]))

    SA, _ = sorkin_entropy(R, D, A)
    SB, _ = sorkin_entropy(R, D, B)
    SC, _ = sorkin_entropy(R, D, C_reg)
    SAB, _ = sorkin_entropy(R, D, AB)
    SBC, _ = sorkin_entropy(R, D, BC)
    SAC, _ = sorkin_entropy(R, D, AC)
    SABC, _ = sorkin_entropy(R, D, ABC)

    I_AB = SA + SB - SAB
    I_BC = SB + SC - SBC
    I_AC = SA + SC - SAC
    SSA_B = SAB + SBC - SB - SABC
    SSA_A = SAB + SAC - SA - SABC
    SSA_C = SAC + SBC - SC - SABC
    I3 = SA + SB + SC - SAB - SBC - SAC + SABC
    # Check identity: I3 = I(A:B) + I(A:C) - I(A:BC)
    I_A_BC = SA + SBC - SABC
    return {
        "sizes": [int(len(A)), int(len(B)), int(len(C_reg))],
        "SA": SA, "SB": SB, "SC": SC,
        "SAB": SAB, "SBC": SBC, "SAC": SAC,
        "SABC": SABC,
        "I_AB": I_AB, "I_BC": I_BC, "I_AC": I_AC, "I_A_BC": I_A_BC,
        "SSA_A": SSA_A, "SSA_B": SSA_B, "SSA_C": SSA_C,
        "SSA_min": min(SSA_A, SSA_B, SSA_C),
        "I3": I3,
        "MMI_pass": bool(I3 <= 1e-10),
        "SSA_pass": bool(min(SSA_A, SSA_B, SSA_C) >= -1e-10),
    }


def compute_area_law(pts: np.ndarray, R: np.ndarray, D: np.ndarray, N: int, radii=(0.35, 0.42, 0.48, 0.54, 0.60, 0.66, 0.72)):
    """Compute S(h) for concentric 4D sub-diamonds of half-height h centered at origin."""
    V4 = 2.0 * math.pi / 3.0
    rho = N / V4
    lp = rho ** (-0.25)
    t = pts[:, 0]
    r = np.linalg.norm(pts[:, 1:], axis=1)

    rows = []
    for h in radii:
        idx = np.where(np.abs(t) + r <= h)[0]
        S, _ = sorkin_entropy(R, D, idx)
        area_phys = 4.0 * math.pi * h * h
        area_planck = area_phys / (lp * lp)
        chi_local = math.exp(S / area_planck) if (area_planck > 0 and S > 0) else 1.0
        rows.append({
            "h": float(h),
            "n_elem": int(len(idx)),
            "area_phys": float(area_phys),
            "area_planck": float(area_planck),
            "S": float(S),
            "S_over_A_planck": float(S / area_planck) if area_planck > 0 else 0.0,
            "chi_eff_local": float(chi_local),
        })

    # Log-log fit: ln S = c + gamma * ln h  (gamma=2 => 4D area law, gamma=4 => 4D volume law)
    valid = [row for row in rows if row["S"] > 1e-8]
    if len(valid) >= 3:
        log_h = np.log([row["h"] for row in valid])
        log_S = np.log([row["S"] for row in valid])
        slope, intercept = np.polyfit(log_h, log_S, 1)
        pred = slope * log_h + intercept
        ss_res = float(np.sum((log_S - pred) ** 2))
        ss_tot = float(np.sum((log_S - np.mean(log_S)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        # Linear fit: S = s_area * area_planck + b
        a_arr = np.array([row["area_planck"] for row in valid])
        s_arr = np.array([row["S"] for row in valid])
        s_area, b_area = np.polyfit(a_arr, s_arr, 1)
        chi_fit = float(math.exp(max(min(s_area, 50.0), -50.0)))
    else:
        slope, intercept, r2, s_area, b_area, chi_fit = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

    return {
        "rho": float(rho),
        "lp": float(lp),
        "gamma": float(slope),
        "gamma_r2": float(r2),
        "alpha_vs_area": float(slope / 2.0),
        "beta_vs_vol": float(slope / 4.0),
        "s_area_slope": float(s_area),
        "b_area_intercept": float(b_area),
        "chi_eff_CG_slope": chi_fit,
        "chi_eff_CG_median": float(np.median([row["chi_eff_local"] for row in valid])) if valid else 1.0,
        "points": rows,
    }


def main():
    t0_all = time.time()
    configs = [
        {"N": 1500, "seeds": [101, 102, 103, 104, 105]},
        {"N": 2000, "seeds": [201, 202, 203]},
    ]
    fracs = [0.00, 0.005, 0.01, 0.02]

    all_results = []
    csv_rows = []
    area_csv_rows = []

    for cfg in configs:
        N = cfg["N"]
        for seed in cfg["seeds"]:
            t_start = time.time()
            pts = sprinkle_4d_diamond(N, L=1.0, seed=seed)
            C, L = build_causal_and_link_matrices(pts)
            n_causal = int(np.sum(C))
            n_links = int(np.sum(L))
            t_cl = time.time() - t_start

            t_eig0 = time.time()
            evals, evecs = compute_sj_eigensystem(L)
            t_eig = time.time() - t_eig0

            # Partition regions (all strictly causally disjoint)
            reg_defs = {
                "subdiamond_large": partition_subdiamonds(pts, R_c=0.55, h=0.44),
                "subdiamond_inner": partition_subdiamonds(pts, R_c=0.48, h=0.39),
                "boundary_wedges": partition_boundary_wedges(pts, r_min=0.62, t_half=0.14, half_angle_deg=42.0),
            }
            disjoint_checks = {}
            for rname, regs in reg_defs.items():
                set_ov, causal_ov = check_disjointness(C, regs)
                disjoint_checks[rname] = {
                    "sizes": [int(len(r)) for r in regs],
                    "set_overlap": set_ov,
                    "causal_pairs": causal_ov,
                }
                assert set_ov == 0 and causal_ov == 0, f"Disjointness FAILED for {rname}: {set_ov}, {causal_ov}"

            seed_res = {
                "N": N,
                "seed": seed,
                "n_causal_pairs": n_causal,
                "n_links": n_links,
                "time_causal_link_s": round(t_cl, 3),
                "time_eigh_s": round(t_eig, 3),
                "disjoint_checks": disjoint_checks,
                "cutoffs": {},
            }

            full_idx = np.arange(N)
            print(f"\n=== N={N}, seed={seed} | links={n_links} | causal_t={t_cl:.2f}s | eigh_t={t_eig:.2f}s ===")
            for rname, chk in disjoint_checks.items():
                print(f"  {rname}: sizes={chk['sizes']}, set_ov={chk['set_overlap']}, causal_ov={chk['causal_pairs']}")

            for f in fracs:
                R, D, sj_info = construct_truncated_sj(evals, evecs, f)
                # Unit test: full diamond pure state entropy ~ 0 (run once on seed 101, f=0.00)
                if N == 1500 and seed == 101 and f == 0.0:
                    S_full, _ = sorkin_entropy(R, D, full_idx)
                    s_full_str = f"{S_full:.2e}"
                else:
                    S_full = None
                    s_full_str = "skip"
                reg_out = {}
                for rname, regs in reg_defs.items():
                    tri = compute_tripartite(R, D, regs)
                    reg_out[rname] = tri
                    csv_rows.append({
                        "N": N, "seed": seed, "frac": f, "region": rname,
                        "n_pos_modes": sj_info["n_pos_modes"],
                        "S_full": S_full if S_full is not None else "",
                        "nA": tri["sizes"][0], "nB": tri["sizes"][1], "nC": tri["sizes"][2],
                        "SA": tri["SA"], "SB": tri["SB"], "SC": tri["SC"],
                        "SAB": tri["SAB"], "SBC": tri["SBC"], "SAC": tri["SAC"],
                        "SABC": tri["SABC"],
                        "I_AB": tri["I_AB"], "I_BC": tri["I_BC"], "I_AC": tri["I_AC"],
                        "SSA_min": tri["SSA_min"],
                        "I3": tri["I3"],
                        "MMI_pass": int(tri["MMI_pass"]),
                        "SSA_pass": int(tri["SSA_pass"]),
                    })

                area = compute_area_law(pts, R, D, N)
                area_csv_rows.append({
                    "N": N, "seed": seed, "frac": f,
                    "n_pos_modes": sj_info["n_pos_modes"],
                    "rho": area["rho"], "lp": area["lp"],
                    "gamma": area["gamma"], "gamma_r2": area["gamma_r2"],
                    "alpha_vs_area": area["alpha_vs_area"],
                    "beta_vs_vol": area["beta_vs_vol"],
                    "s_area_slope": area["s_area_slope"],
                    "chi_eff_CG_slope": area["chi_eff_CG_slope"],
                    "chi_eff_CG_median": area["chi_eff_CG_median"],
                })

                seed_res["cutoffs"][str(f)] = {
                    "sj_info": sj_info,
                    "S_full": float(S_full) if S_full is not None else None,
                    "regions": reg_out,
                    "area_law": area,
                }
                sd = reg_out["subdiamond_large"]
                si = reg_out["subdiamond_inner"]
                bw = reg_out["boundary_wedges"]
                print(
                    f"  f={f:5.3f} | modes={sj_info['n_pos_modes']:4d} | S_full={s_full_str} | "
                    f"I3(large)={sd['I3']:+.5f} ({'P' if sd['MMI_pass'] else 'F'}) | "
                    f"I3(inner)={si['I3']:+.5f} ({'P' if si['MMI_pass'] else 'F'}) | "
                    f"I3(wedge)={bw['I3']:+.5f} ({'P' if bw['MMI_pass'] else 'F'}) | "
                    f"gamma={area['gamma']:.3f} chi={area['chi_eff_CG_slope']:.3f}",
                    flush=True
                )

            all_results.append(seed_res)

    # Save JSON and CSVs
    with open("w28_a6_results.json", "w") as fp:
        json.dump(all_results, fp, indent=2)

    with open("w28_a6_mmi_summary.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    with open("w28_a6_area_law.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(area_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(area_csv_rows)

    print(f"\nDone in {time.time() - t0_all:.1f}s. Saved w28_a6_results.json, w28_a6_mmi_summary.csv, w28_a6_area_law.csv")


if __name__ == "__main__":
    main()
