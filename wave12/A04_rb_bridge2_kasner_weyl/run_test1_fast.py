"""
Wave 12 Agent 4 — Test 1 (Optimized): Rao-Blackwellized Past-Buffered Bridge 2
Runs N_exp = 3500, M = 25 realizations per geometry, K = 15 50/50 Poisson splits.
Evaluates exact raw (eps=1.0) AND Dowker-Glaser smeared (eps=0.50, 0.25, 0.15)
past-buffered BDG core estimators simultaneously via bincount on I_core = C @ C_core.
"""
import time
import json
import numpy as np
from scipy import stats
from scipy.special import comb

EPS_LIST = [1.0, 0.50, 0.25, 0.15]


def make_f4_weights(n_max, eps):
    """Exact 4D Dowker-Glaser (2013) BDG kernel f_4(n; eps)."""
    w = np.zeros(n_max + 1, dtype=np.float64)
    if eps >= 1.0:
        for i, val in enumerate((1.0, -9.0, 16.0, -8.0)):
            if i <= n_max:
                w[i] = val
        return w
    n = np.arange(n_max + 1, dtype=np.float64)
    q = 1.0 - eps
    r = eps / q
    return (q ** n) * (
        1.0
        - 9.0 * r * n
        + 16.0 * (r ** 2) * comb(n, 2)
        - 8.0 * (r ** 3) * comb(n, 3)
    )


def bdg_R_multi_eps(C, core_idx, rho, eps_list=EPS_LIST):
    """
    Compute mean R_hat_eps over core_idx for all eps in eps_list in one BLAS pass.
    R_hat_eps = (8/sqrt(6)) * sqrt(eps * rho) * [1 - eps * sum_n f4(n; eps) * <N_n>]
    """
    ncore = len(core_idx)
    if ncore == 0:
        return np.zeros(len(eps_list), dtype=np.float64)
    C_core = C[:, core_idx]
    I_core = C @ C_core  # float32 BLAS
    # Only past-causal entries count
    vals = I_core[C_core > 0.5].astype(np.int32)
    if vals.size == 0:
        counts = np.zeros(4, dtype=np.float64)
        n_max = 3
    else:
        n_max = max(3, int(vals.max()))
        counts = np.bincount(vals, minlength=n_max + 1).astype(np.float64) / ncore
    out = np.empty(len(eps_list), dtype=np.float64)
    base = (8.0 / np.sqrt(6.0)) * np.sqrt(rho)
    for j, eps in enumerate(eps_list):
        w = make_f4_weights(n_max, eps)
        out[j] = base * np.sqrt(eps) * (1.0 - eps * np.dot(w, counts))
    return out


def build_causal_mink_f32(t, x, y, z):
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
        pos = (dt > 0.0) & (Bx > 0.0) & (Byz > 0.0)
        Bx_s = np.where(pos, Bx, 1.0)
        Byz_s = np.where(pos, Byz, 1.0)
        lhs = (dx / Bx_s) ** 2 + (dy * dy + dz * dz) / (Byz_s * Byz_s)
        C[i0:i1, :] = pos & (lhs <= 1.0)
    return C


def sample_3ball(r, rng):
    n = len(r)
    u = rng.normal(size=(n, 3))
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    rad = r[:, None] * np.cbrt(rng.uniform(0.0, 1.0, size=(n, 1)))
    return u / norm * rad


def sprinkle_mink_diamond(N_exp, T=2.0, tau_buf_frac=0.45, rng=None):
    N = rng.poisson(N_exp)
    V = (np.pi / 24.0) * (T ** 4)
    rho = N_exp / V
    half = 0.5 * T
    u = rng.uniform(0.0, 1.0, N)
    t = np.where(u < 0.5, -half + half * np.power(2.0 * u, 0.25),
                 half - half * np.power(2.0 * (1.0 - u), 0.25))
    t.sort()
    r = half - np.abs(t)
    xyz = sample_3ball(r, rng)
    C = build_causal_mink_f32(t, xyz[:, 0], xyz[:, 1], xyz[:, 2])
    tau_bot = np.sqrt(np.maximum((t + half) ** 2 - np.sum(xyz * xyz, axis=1), 0.0))
    core = tau_bot >= (tau_buf_frac * T)
    return C, core, rho


def sprinkle_ds4_diamond(N_exp, tau_D=2.0, eta_buf_frac=0.45, rng=None):
    N = rng.poisson(N_exp)
    eta_lo = -np.exp(0.5 * tau_D)
    eta_hi = -np.exp(-0.5 * tau_D)
    eta_mid = 0.5 * (eta_lo + eta_hi)
    h = 0.5 * (eta_hi - eta_lo)
    grid = np.linspace(eta_lo, eta_hi, 4096)
    pdf = ((h - np.abs(grid - eta_mid)) ** 3) / (grid ** 4)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))])
    V = (4.0 * np.pi / 3.0) * cdf[-1]
    cdf /= cdf[-1]
    rho = N_exp / V
    eta = np.sort(np.interp(rng.uniform(0.0, 1.0, N), cdf, grid))
    r = h - np.abs(eta - eta_mid)
    xyz = sample_3ball(r, rng)
    C = build_causal_mink_f32(eta, xyz[:, 0], xyz[:, 1], xyz[:, 2])
    ds2 = np.maximum((eta - eta_lo) ** 2 - np.sum(xyz * xyz, axis=1), 0.0)
    tau_bot = np.arccosh(np.maximum(1.0 + ds2 / (2.0 * eta * eta_lo), 1.0))
    core = tau_bot >= (eta_buf_frac * tau_D)
    return C, core, rho


def sprinkle_kasner_slab(N_exp, t0=0.4, t1=1.4, L=2.4, t_core=0.95, rng=None):
    N = rng.poisson(N_exp)
    V = (L ** 3) * 0.5 * (t1 ** 2 - t0 ** 2)
    rho = N_exp / V
    u = rng.uniform(0.0, 1.0, N)
    t = np.sort(np.sqrt(t0 ** 2 + u * (t1 ** 2 - t0 ** 2)))
    x = rng.uniform(0.0, L, N)
    y = rng.uniform(0.0, L, N)
    z = rng.uniform(0.0, L, N)
    C = build_causal_kasner_f32(t, x, y, z)
    margin = 0.55
    core = (
        (t >= t_core)
        & (x >= margin) & (x <= L - margin)
        & (y >= margin) & (y <= L - margin)
        & (z >= margin) & (z <= L - margin)
    )
    return C, core, rho


def run_geometry(name, sprinkle_fn, M=25, K=15, seed=100):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    ne = len(EPS_LIST)
    R_full = np.empty((M, ne))
    rb_prods = np.empty((M, ne))
    single_prods = np.empty((M, ne))
    R_half_mean = np.empty((M, ne))
    ncores = []
    rhos = []

    for m in range(M):
        C, core, rho = sprinkle_fn(rng)
        N = C.shape[0]
        core_full_idx = np.flatnonzero(core)
        ncores.append(int(len(core_full_idx)))
        rhos.append(float(rho))

        R_full[m] = bdg_R_multi_eps(C, core_full_idx, rho)
        rho_half = 0.5 * rho

        prods_k = np.empty((K, ne))
        rh_k = np.empty((2 * K, ne))
        for k in range(K):
            maskA = rng.random(N) < 0.5
            idxA = np.flatnonzero(maskA)
            idxB = np.flatnonzero(~maskA)
            coreA_loc = np.flatnonzero(core[idxA])
            coreB_loc = np.flatnonzero(core[idxB])
            rA = bdg_R_multi_eps(C[np.ix_(idxA, idxA)], coreA_loc, rho_half)
            rB = bdg_R_multi_eps(C[np.ix_(idxB, idxB)], coreB_loc, rho_half)
            prods_k[k] = rA * rB
            rh_k[2 * k] = rA
            rh_k[2 * k + 1] = rB

        single_prods[m] = prods_k[0]
        rb_prods[m] = np.mean(prods_k, axis=0)
        R_half_mean[m] = np.mean(rh_k, axis=0)

        if (m + 1) % 5 == 0 or m == 0:
            el = time.perf_counter() - t0
            print(f"  [{name}] {m+1:2d}/{M} | {el:5.1f}s | ncore={ncores[-1]:4d} | "
                  f"eps=1.0 RB={rb_prods[m,0]:+9.0f} | eps=0.25 RB={rb_prods[m,2]:+7.1f} | "
                  f"eps=0.15 RB={rb_prods[m,3]:+6.1f} (Rf15={R_full[m,3]:+5.2f})")

    return {
        "name": name,
        "runtime_s": time.perf_counter() - t0,
        "mean_ncore": float(np.mean(ncores)),
        "mean_rho": float(np.mean(rhos)),
        "R_full": R_full.tolist(),
        "R_half_mean": R_half_mean.tolist(),
        "single_prods": single_prods.tolist(),
        "rb_prods": rb_prods.tolist(),
    }


def main():
    N_exp, M, K = 3500, 25, 15
    print(f"=== Test 1: Rao-Blackwellized Past-Buffered Bridge 2 (N_exp={N_exp}, M={M}, K={K}) ===")
    t0 = time.perf_counter()

    r_mink = run_geometry("Minkowski_4D", lambda rng: sprinkle_mink_diamond(N_exp, T=2.0, tau_buf_frac=0.45, rng=rng), M=M, K=K, seed=2201)
    r_ds4  = run_geometry("dS4_H1_R12",   lambda rng: sprinkle_ds4_diamond(N_exp, tau_D=2.0, eta_buf_frac=0.45, rng=rng), M=M, K=K, seed=2202)
    r_kas  = run_geometry("Kasner_4D_R0", lambda rng: sprinkle_kasner_slab(N_exp, t0=0.4, t1=1.4, L=2.4, t_core=0.95, rng=rng), M=M, K=K, seed=2203)

    total_t = time.perf_counter() - t0
    print(f"\nTotal Test 1 runtime: {total_t:.1f} s")

    def welch(a, b):
        diff = float(np.mean(a) - np.mean(b))
        se = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
        snr = diff / se if se > 0 else 0.0
        _, p = stats.ttest_ind(a, b, equal_var=False)
        return diff, se, snr, float(p)

    results_by_eps = {}
    for j, eps in enumerate(EPS_LIST):
        print(f"\n--- Results for eps = {eps:.2f} ---")
        block = {}
        for r in [r_mink, r_ds4, r_kas]:
            rb = np.array(r["rb_prods"])[:, j]
            sg = np.array(r["single_prods"])[:, j]
            rf = np.array(r["R_full"])[:, j]
            rh = np.array(r["R_half_mean"])[:, j]
            v_sg = float(np.var(sg, ddof=1))
            v_rb = float(np.var(rb, ddof=1))
            vr = v_sg / v_rb if v_rb > 0 else np.nan
            _, p0_rb = stats.ttest_1samp(rb, 0.0)
            _, p0_rf = stats.ttest_1samp(rf, 0.0)
            block[r["name"]] = {
                "R_full_mean": float(np.mean(rf)), "R_full_se": float(np.std(rf, ddof=1)/np.sqrt(M)), "R_full_p0": float(p0_rf),
                "R_half_mean": float(np.mean(rh)), "R_half_se": float(np.std(rh, ddof=1)/np.sqrt(M)),
                "RB_mean": float(np.mean(rb)), "RB_se": float(np.std(rb, ddof=1)/np.sqrt(M)), "RB_p0": float(p0_rb),
                "Single_mean": float(np.mean(sg)), "Single_se": float(np.std(sg, ddof=1)/np.sqrt(M)),
                "VR_ratio": float(vr),
            }
            print(f"  {r['name']:13s} | R_full={np.mean(rf):+7.2f}+/-{np.std(rf,ddof=1)/np.sqrt(M):5.2f} (p0={p0_rf:.4f}) | "
                  f"RB={np.mean(rb):+9.2f}+/-{np.std(rb,ddof=1)/np.sqrt(M):6.2f} (p0={p0_rb:.4f}) | "
                  f"Single_SE={np.std(sg,ddof=1)/np.sqrt(M):7.2f} | VR={vr:.2f}x")

        dm = welch(np.array(r_ds4["rb_prods"])[:, j], np.array(r_mink["rb_prods"])[:, j])
        dk = welch(np.array(r_ds4["rb_prods"])[:, j], np.array(r_kas["rb_prods"])[:, j])
        km = welch(np.array(r_kas["rb_prods"])[:, j], np.array(r_mink["rb_prods"])[:, j])
        dm_rf = welch(np.array(r_ds4["R_full"])[:, j], np.array(r_mink["R_full"])[:, j])
        dk_rf = welch(np.array(r_ds4["R_full"])[:, j], np.array(r_kas["R_full"])[:, j])

        print(f"  [RB Welch]     dS4 vs Mink:   diff={dm[0]:+9.2f}+/-{dm[1]:6.2f} | SNR={dm[2]:+5.2f} | p={dm[3]:.5g}")
        print(f"  [RB Welch]     dS4 vs Kasner: diff={dk[0]:+9.2f}+/-{dk[1]:6.2f} | SNR={dk[2]:+5.2f} | p={dk[3]:.5g}")
        print(f"  [RB Welch]     Kas vs Mink:   diff={km[0]:+9.2f}+/-{km[1]:6.2f} | SNR={km[2]:+5.2f} | p={km[3]:.5g}")
        print(f"  [R_full Welch] dS4 vs Mink:   diff={dm_rf[0]:+7.2f}+/-{dm_rf[1]:5.2f} | SNR={dm_rf[2]:+5.2f} | p={dm_rf[3]:.5g}")
        print(f"  [R_full Welch] dS4 vs Kasner: diff={dk_rf[0]:+7.2f}+/-{dk_rf[1]:5.2f} | SNR={dk_rf[2]:+5.2f} | p={dk_rf[3]:.5g}")

        results_by_eps[str(eps)] = {
            "stats": block,
            "RB_dS4_vs_Mink": {"diff": dm[0], "se": dm[1], "snr": dm[2], "p": dm[3]},
            "RB_dS4_vs_Kasner": {"diff": dk[0], "se": dk[1], "snr": dk[2], "p": dk[3]},
            "RB_Kasner_vs_Mink": {"diff": km[0], "se": km[1], "snr": km[2], "p": km[3]},
            "Rfull_dS4_vs_Mink": {"diff": dm_rf[0], "se": dm_rf[1], "snr": dm_rf[2], "p": dm_rf[3]},
            "Rfull_dS4_vs_Kasner": {"diff": dk_rf[0], "se": dk_rf[1], "snr": dk_rf[2], "p": dk_rf[3]},
        }

    with open("test1_bridge2_results.json", "w") as f:
        json.dump({
            "params": {"N_exp": N_exp, "M": M, "K": K, "eps_list": EPS_LIST},
            "total_runtime_s": total_t,
            "geometries": {
                "mink": {"runtime_s": r_mink["runtime_s"], "mean_ncore": r_mink["mean_ncore"], "mean_rho": r_mink["mean_rho"]},
                "ds4": {"runtime_s": r_ds4["runtime_s"], "mean_ncore": r_ds4["mean_ncore"], "mean_rho": r_ds4["mean_rho"]},
                "kasner": {"runtime_s": r_kas["runtime_s"], "mean_ncore": r_kas["mean_ncore"], "mean_rho": r_kas["mean_rho"]},
            },
            "results_by_eps": results_by_eps,
        }, f, indent=2)
    print("\nSaved test1_bridge2_results.json")


if __name__ == "__main__":
    main()
