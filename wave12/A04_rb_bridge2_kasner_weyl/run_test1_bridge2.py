"""
Wave 12 Agent 4 — Test 1: Rao-Blackwellized Past-Buffered Bridge 2
High-power BDG Ricci-squared estimator using:
  - Past-buffered core region (eliminating past-boundary bias)
  - Rao-Blackwellized ThinSplit: average of R_hat^(A_k) * R_hat^(B_k)
    over K = 15 independent 50/50 Poisson partitions per sprinkling
  - N_exp = 3500, M = 25 independent realizations per geometry
  - Geometries: 4D Minkowski (R=0), 4D dS_4 (H=1, R=12), 4D Vacuum Kasner (R=0)
  - Fast float32 BLAS C @ C_core
"""
import time
import json
import numpy as np
from scipy import stats


def build_causal_mink_f32(t, x, y, z):
    """Exact 4D Minkowski causal matrix (float32, chunked to avoid cache thrashing)."""
    N = len(t)
    t32 = t.astype(np.float32)
    x32 = x.astype(np.float32)
    y32 = y.astype(np.float32)
    z32 = z.astype(np.float32)
    C = np.zeros((N, N), dtype=np.float32)
    bs = 500
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        dt = t32[None, :] - t32[i0:i1, None]
        dx = x32[None, :] - x32[i0:i1, None]
        dy = y32[None, :] - y32[i0:i1, None]
        dz = z32[None, :] - z32[i0:i1, None]
        C[i0:i1, :] = (dt > 0.0) & (dt * dt >= dx * dx + dy * dy + dz * dz)
    return C


def build_causal_kasner_f32(t, x, y, z):
    """
    4D Vacuum Kasner (p1=-1/3, p2=p3=2/3) causal matrix using exact
    principal-axis integrated null cone: (dx/Bx)^2 + (dy^2+dz^2)/Byz^2 <= 1.
    """
    N = len(t)
    t32 = t.astype(np.float32)
    x32 = x.astype(np.float32)
    y32 = y.astype(np.float32)
    z32 = z.astype(np.float32)
    t43 = np.power(t32, 4.0 / 3.0)
    t13 = np.power(t32, 1.0 / 3.0)
    C = np.zeros((N, N), dtype=np.float32)
    bs = 500
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        dt = t32[None, :] - t32[i0:i1, None]
        Bx = 0.75 * (t43[None, :] - t43[i0:i1, None])
        Byz = 3.0 * (t13[None, :] - t13[i0:i1, None])
        dx = x32[None, :] - x32[i0:i1, None]
        dy = y32[None, :] - y32[i0:i1, None]
        dz = z32[None, :] - z32[i0:i1, None]
        pos = dt > 0.0
        # Safe division where dt > 0
        Bx_s = np.where(pos, Bx, 1.0)
        Byz_s = np.where(pos, Byz, 1.0)
        lhs = (dx / Bx_s) ** 2 + (dy * dy + dz * dz) / (Byz_s * Byz_s)
        C[i0:i1, :] = pos & (lhs <= 1.0)
    return C


def sample_3ball(r, rng):
    """Uniformly sample 3D points inside balls of radii r (vectorized)."""
    n = len(r)
    u = rng.normal(size=(n, 3))
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    rad = r[:, None] * np.cbrt(rng.uniform(0.0, 1.0, size=(n, 1)))
    return u / norm * rad


def sprinkle_mink_diamond(N_exp, T=2.0, tau_buf_frac=0.45, rng=None):
    """
    Exact 4D Minkowski causal diamond of height T, t in [-T/2, T/2].
    Zero spatial boundary. Past-buffered core: t >= -T/2 + tau_buf_frac*T
    (and proper time from bottom apex >= tau_buf_frac*T).
    """
    N = rng.poisson(N_exp)
    V = (np.pi / 24.0) * (T ** 4)
    rho = N_exp / V
    half = 0.5 * T
    # Density of t in [-half, half] is proportional to r(t)^3 = (half - |t|)^3
    u = rng.uniform(0.0, 1.0, N)
    t = np.empty(N, dtype=np.float64)
    lo = u < 0.5
    t[lo] = -half + half * np.power(2.0 * u[lo], 0.25)
    t[~lo] = half - half * np.power(2.0 * (1.0 - u[~lo]), 0.25)
    t.sort()
    r = half - np.abs(t)
    xyz = sample_3ball(r, rng)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    C = build_causal_mink_f32(t, x, y, z)
    # Past-buffered core: proper time from bottom apex (-half, 0, 0, 0) >= tau_buf
    tau_from_bot = np.sqrt(np.maximum((t + half) ** 2 - (x * x + y * y + z * z), 0.0))
    core = tau_from_bot >= (tau_buf_frac * T)
    return C, core, rho


def sprinkle_ds4_diamond(N_exp, tau_D=2.0, eta_buf_frac=0.45, rng=None):
    """
    Exact 4D de Sitter (H=1, R=12) causal diamond in conformal coordinates
    (eta, x, y, z) with proper-time height tau_D along x=0.
    Metric: ds^2 = (-deta^2 + dx^2 + dy^2 + dz^2) / eta^2, eta < 0.
    Volume element: eta^-4 deta d^3x.
    """
    N = rng.poisson(N_exp)
    eta_lo = -np.exp(0.5 * tau_D)
    eta_hi = -np.exp(-0.5 * tau_D)
    eta_mid = 0.5 * (eta_lo + eta_hi)
    h = 0.5 * (eta_hi - eta_lo)

    # Exact 1D numerical CDF for p(eta) proportional to r(eta)^3 / eta^4
    grid = np.linspace(eta_lo, eta_hi, 4096)
    r_grid = h - np.abs(grid - eta_mid)
    pdf = (r_grid ** 3) / (grid ** 4)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    cdf = np.concatenate([[0.0], cdf])
    V_exact = (4.0 * np.pi / 3.0) * cdf[-1]
    cdf /= cdf[-1]
    rho = N_exp / V_exact

    u = rng.uniform(0.0, 1.0, N)
    eta = np.sort(np.interp(u, cdf, grid))
    r = h - np.abs(eta - eta_mid)
    xyz = sample_3ball(r, rng)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    C = build_causal_mink_f32(eta, x, y, z)
    # Past-buffered core: conformal proper time from bottom apex >= eta_buf_frac * (2h)
    # In dS4 with H=1, proper time between (eta_lo,0) and (eta,r) is:
    # cosh(tau) = 1 + ((eta-eta_lo)^2 - r^2) / (2 * eta * eta_lo)
    ds2_conf = np.maximum((eta - eta_lo) ** 2 - (x * x + y * y + z * z), 0.0)
    cosh_tau = 1.0 + ds2_conf / (2.0 * eta * eta_lo)
    tau_from_bot = np.arccosh(np.maximum(cosh_tau, 1.0))
    core = tau_from_bot >= (eta_buf_frac * tau_D)
    return C, core, rho


def sprinkle_kasner_slab(N_exp, t0=0.4, t1=1.4, L=2.4, t_core=0.95, rng=None):
    """
    4D Vacuum Kasner (p1=-1/3, p2=p3=2/3, R=0) in flat slicing [t0, t1] x [0, L]^3.
    Box size L=2.4 is large enough relative to lightcone radii over [t0, t1]
    that we restrict core elements strictly inside the central spatial cube
    so no core past lightcone reaches any spatial boundary.
    """
    N = rng.poisson(N_exp)
    V = (L ** 3) * 0.5 * (t1 ** 2 - t0 ** 2)
    rho = N_exp / V
    u = rng.uniform(0.0, 1.0, N)
    t = np.sort(np.sqrt(t0 ** 2 + u * (t1 ** 2 - t0 ** 2)))
    x = rng.uniform(0.0, L, N)
    y = rng.uniform(0.0, L, N)
    z = rng.uniform(0.0, L, N)
    C = build_causal_kasner_f32(t, x, y, z)
    # Core: upper time slice [t_core, t1] with comfortable spatial margin
    # For t in [0.4, 1.4], full null radius ~ 1.05; most n<=3 links lie within 0.5
    margin = 0.55
    core = (
        (t >= t_core)
        & (x >= margin) & (x <= L - margin)
        & (y >= margin) & (y <= L - margin)
        & (z >= margin) & (z <= L - margin)
    )
    return C, core, rho


def bdg_R_core(C, core_mask, rho):
    """
    4D Benincasa-Dowker-Glaser (BDG) Ricci scalar estimator on core elements.
    R_hat(x) = (8/sqrt(6)) * sqrt(rho) * [1 - N0 + 9*N1 - 16*N2 + 8*N3]
    """
    if not np.any(core_mask):
        return 0.0
    C_core = C[:, core_mask]
    I_core = C @ C_core  # exact intermediate count n(i, j)
    mask = C_core > 0.5
    N0 = np.sum((I_core == 0.0) & mask, axis=0)
    N1 = np.sum((I_core == 1.0) & mask, axis=0)
    N2 = np.sum((I_core == 2.0) & mask, axis=0)
    N3 = np.sum((I_core == 3.0) & mask, axis=0)
    coeff = (8.0 / np.sqrt(6.0)) * np.sqrt(rho)
    return float(np.mean(coeff * (1.0 - N0 + 9.0 * N1 - 16.0 * N2 + 8.0 * N3)))


def run_geometry(name, sprinkle_fn, M=25, K=15, seed=100):
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    rb_prods = np.empty(M)
    single_prods = np.empty(M)
    R_fulls = np.empty(M)
    R_halves_mean = np.empty(M)
    core_counts = []
    rhos = []

    for m in range(M):
        C, core, rho = sprinkle_fn(rng)
        N = C.shape[0]
        core_counts.append(int(np.sum(core)))
        rhos.append(float(rho))

        # Full-sprinkling R_hat (for reference / bias check)
        R_fulls[m] = bdg_R_core(C, core, rho)

        # Rao-Blackwellized ThinSplit: K independent 50/50 Poisson partitions
        rho_half = 0.5 * rho
        prods_k = np.empty(K)
        rh_k = np.empty(2 * K)
        for k in range(K):
            maskA = rng.random(N) < 0.5
            idxA = np.flatnonzero(maskA)
            idxB = np.flatnonzero(~maskA)
            CA = C[np.ix_(idxA, idxA)]
            CB = C[np.ix_(idxB, idxB)]
            coreA = core[idxA]
            coreB = core[idxB]
            rA = bdg_R_core(CA, coreA, rho_half)
            rB = bdg_R_core(CB, coreB, rho_half)
            prods_k[k] = rA * rB
            rh_k[2 * k] = rA
            rh_k[2 * k + 1] = rB

        single_prods[m] = prods_k[0]
        rb_prods[m] = np.mean(prods_k)
        R_halves_mean[m] = np.mean(rh_k)

        if (m + 1) % 5 == 0 or m == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  [{name}] {m+1:2d}/{M} | elapsed={elapsed:6.1f}s | "
                  f"R_full={R_fulls[m]:+7.2f} | RB(R_A*R_B)={rb_prods[m]:+9.1f} | "
                  f"single={single_prods[m]:+9.1f} | ncore={core_counts[-1]}")

    total_t = time.perf_counter() - t_start
    return {
        "name": name,
        "runtime_s": total_t,
        "mean_ncore": float(np.mean(core_counts)),
        "mean_rho": float(np.mean(rhos)),
        "R_full": R_fulls.tolist(),
        "R_halves_mean": R_halves_mean.tolist(),
        "single_prods": single_prods.tolist(),
        "rb_prods": rb_prods.tolist(),
    }


def main():
    N_exp = 3500
    M = 25
    K = 15
    print(f"=== Test 1: Rao-Blackwellized Past-Buffered Bridge 2 (N_exp={N_exp}, M={M}, K={K}) ===")
    t0 = time.perf_counter()

    res_mink = run_geometry(
        "Minkowski_4D",
        lambda rng: sprinkle_mink_diamond(N_exp, T=2.0, tau_buf_frac=0.45, rng=rng),
        M=M, K=K, seed=1201,
    )
    res_ds4 = run_geometry(
        "dS4_H1_R12",
        lambda rng: sprinkle_ds4_diamond(N_exp, tau_D=2.0, eta_buf_frac=0.45, rng=rng),
        M=M, K=K, seed=1202,
    )
    res_kas = run_geometry(
        "Kasner_4D_R0",
        lambda rng: sprinkle_kasner_slab(N_exp, t0=0.4, t1=1.4, L=2.4, t_core=0.95, rng=rng),
        M=M, K=K, seed=1203,
    )

    total_time = time.perf_counter() - t0
    print(f"\nTotal Test 1 runtime: {total_time:.1f} s\n")

    def summarize(res, target_R2=0.0):
        rb = np.array(res["rb_prods"])
        sg = np.array(res["single_prods"])
        rf = np.array(res["R_full"])
        rh = np.array(res["R_halves_mean"])
        var_sg = np.var(sg, ddof=1)
        var_rb = np.var(rb, ddof=1)
        vr_ratio = var_sg / var_rb if var_rb > 0 else np.nan
        t_rb, p_rb = stats.ttest_1samp(rb, 0.0)
        t_rf, p_rf = stats.ttest_1samp(rf, 0.0)
        return {
            "name": res["name"],
            "runtime_s": res["runtime_s"],
            "mean_ncore": res["mean_ncore"],
            "mean_rho": res["mean_rho"],
            "R_full_mean": float(np.mean(rf)),
            "R_full_se": float(np.std(rf, ddof=1) / np.sqrt(M)),
            "R_full_t0": float(t_rf),
            "R_full_p0": float(p_rf),
            "R_half_mean": float(np.mean(rh)),
            "R_half_se": float(np.std(rh, ddof=1) / np.sqrt(M)),
            "single_mean": float(np.mean(sg)),
            "single_se": float(np.std(sg, ddof=1) / np.sqrt(M)),
            "single_var": float(var_sg),
            "rb_mean": float(np.mean(rb)),
            "rb_se": float(np.std(rb, ddof=1) / np.sqrt(M)),
            "rb_var": float(var_rb),
            "rb_t0": float(t_rb),
            "rb_p0": float(p_rb),
            "var_reduction_ratio": float(vr_ratio),
        }

    s_mink = summarize(res_mink, 0.0)
    s_ds4 = summarize(res_ds4, 144.0)
    s_kas = summarize(res_kas, 0.0)

    def welch(a, b, label):
        a = np.array(a)
        b = np.array(b)
        diff = float(np.mean(a) - np.mean(b))
        se_diff = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
        snr = diff / se_diff if se_diff > 0 else np.nan
        t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
        return {
            "comparison": label,
            "diff": diff,
            "se_diff": se_diff,
            "snr": float(snr),
            "welch_t": float(t_stat),
            "welch_p": float(p_val),
        }

    comps = [
        welch(res_ds4["rb_prods"], res_mink["rb_prods"], "RB: dS4 vs Mink"),
        welch(res_ds4["rb_prods"], res_kas["rb_prods"], "RB: dS4 vs Kasner"),
        welch(res_kas["rb_prods"], res_mink["rb_prods"], "RB: Kasner vs Mink"),
        welch(res_ds4["single_prods"], res_mink["single_prods"], "SingleSplit: dS4 vs Mink"),
        welch(res_ds4["single_prods"], res_kas["single_prods"], "SingleSplit: dS4 vs Kasner"),
        welch(res_ds4["R_full"], res_mink["R_full"], "R_full: dS4 vs Mink"),
        welch(res_ds4["R_full"], res_kas["R_full"], "R_full: dS4 vs Kasner"),
    ]

    print("=== SUMMARY TABLE ===")
    for s in [s_mink, s_ds4, s_kas]:
        print(f"{s['name']:14s} | ncore={s['mean_ncore']:6.1f} | rho={s['mean_rho']:6.1f} | "
              f"R_full={s['R_full_mean']:+7.2f}+/-{s['R_full_se']:5.2f} | "
              f"RB={s['rb_mean']:+9.1f}+/-{s['rb_se']:6.1f} (p0={s['rb_p0']:.4f}) | "
              f"Single={s['single_mean']:+9.1f}+/-{s['single_se']:6.1f} | "
              f"VR={s['var_reduction_ratio']:.2f}x")

    print("\n=== PAIRWISE WELCH SEPARATION TESTS ===")
    for c in comps:
        print(f"{c['comparison']:28s} | diff={c['diff']:+9.2f} +/- {c['se_diff']:6.2f} | "
              f"SNR={c['snr']:+6.2f} | Welch p={c['welch_p']:.6g}")

    out = {
        "params": {"N_exp": N_exp, "M": M, "K": K},
        "total_runtime_s": total_time,
        "summaries": [s_mink, s_ds4, s_kas],
        "comparisons": comps,
        "raw": {"mink": res_mink, "ds4": res_ds4, "kasner": res_kas},
    }
    with open("test1_bridge2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved test1_bridge2_results.json")


if __name__ == "__main__":
    main()
