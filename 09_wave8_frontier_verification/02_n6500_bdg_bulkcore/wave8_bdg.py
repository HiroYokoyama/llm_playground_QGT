import time
import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq

# Constants
V4 = 2.0 * np.pi / 3.0
H_DS = 1.0
R_DS = 12.0 * H_DS**2
L_EPS = 0.35
PREFACTOR_BASE = (4.0 / np.sqrt(6.0)) * (L_EPS ** -2)


def ds_diamond_vol(T, H=1.0):
    eta0 = -np.exp(0.5 * H * T) / H
    eta1 = -np.exp(-0.5 * H * T) / H
    etac = 0.5 * (eta0 + eta1)
    deta = 0.5 * (eta1 - eta0)

    def integrand(eta):
        r = deta - abs(eta - etac)
        return (4.0 * np.pi / 3.0) * (r**3) / ((H * eta) ** 4)

    val, _ = quad(integrand, eta0, eta1, points=[etac], epsrel=1e-12)
    return val


T_DS = brentq(lambda T: ds_diamond_vol(T, H_DS) - V4, 0.5, 5.0, xtol=1e-12)
ETA0 = -np.exp(0.5 * H_DS * T_DS) / H_DS
ETA1 = -np.exp(-0.5 * H_DS * T_DS) / H_DS
ETAC = 0.5 * (ETA0 + ETA1)
DETA = 0.5 * (ETA1 - ETA0)


def build_ds_eta_cdf(num_grid=20000):
    etas = np.linspace(ETA0, ETA1, num_grid)
    r = np.maximum(0.0, DETA - np.abs(etas - ETAC))
    pdf = (4.0 * np.pi / 3.0) * (r**3) / ((H_DS * etas) ** 4)
    # Trapezoidal cumulative integral
    d_eta = np.diff(etas)
    cdf = np.empty_like(etas)
    cdf[0] = 0.0
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * d_eta)
    cdf /= cdf[-1]
    return etas, cdf


DS_ETAS, DS_CDF = build_ds_eta_cdf()


def sample_minkowski(N_exp, rng):
    N = rng.poisson(N_exp)
    u = rng.random(N)
    s = u**0.25
    signs = rng.choice([-1.0, 1.0], size=N)
    t = signs * (1.0 - s)
    order = np.argsort(t)
    t = t[order]
    r_max = 1.0 - np.abs(t)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    vecs = rng.standard_normal((N, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    x = vecs * r[:, None]
    coords = np.column_stack((t, x)).astype(np.float32)
    # Proper times from past tip (-1, 0) and future tip (1, 0)
    tau_minus = np.sqrt(np.maximum(0.0, (t + 1.0) ** 2 - r**2))
    tau_plus = np.sqrt(np.maximum(0.0, (1.0 - t) ** 2 - r**2))
    # Concentric diamond fraction |t| + r
    frac = np.abs(t) + r
    return coords, tau_minus, tau_plus, frac


def sample_desitter(N_exp, rng):
    N = rng.poisson(N_exp)
    u = rng.random(N)
    eta = np.interp(u, DS_CDF, DS_ETAS)
    order = np.argsort(eta)
    eta = eta[order]
    r_max = np.maximum(0.0, DETA - np.abs(eta - ETAC))
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    vecs = rng.standard_normal((N, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    x = vecs * r[:, None]
    coords = np.column_stack((eta, x)).astype(np.float32)
    # Exact geodesic proper times in dS from past tip (ETA0, 0) and future tip (ETA1, 0)
    arg_minus = (eta**2 + ETA0**2 - r**2) / (2.0 * eta * ETA0)
    tau_minus = np.arccosh(np.maximum(1.0, arg_minus)) / H_DS
    arg_plus = (eta**2 + ETA1**2 - r**2) / (2.0 * eta * ETA1)
    tau_plus = np.arccosh(np.maximum(1.0, arg_plus)) / H_DS
    frac = (np.abs(eta - ETAC) + r) / DETA
    return coords, tau_minus, tau_plus, frac


def build_causal_matrix(coords):
    N = coords.shape[0]
    t = coords[:, 0]
    x = coords[:, 1]
    y = coords[:, 2]
    z = coords[:, 3]
    # Compute in row chunks to keep peak RAM low
    C = np.zeros((N, N), dtype=np.float32)
    chunk = 1024
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        dt = t[None, :] - t[i0:i1, None]
        dx = x[None, :] - x[i0:i1, None]
        dy = y[None, :] - y[i0:i1, None]
        dz = z[None, :] - z[i0:i1, None]
        cond = (dt > 0.0) & (dt * dt > dx * dx + dy * dy + dz * dz)
        C[i0:i1] = cond.astype(np.float32)
    return C


def f4_table(max_n, eps):
    n = np.arange(max_n + 1, dtype=np.float64)
    q = 1.0 - eps
    r = eps / q
    # Exact Belenchia-Benincasa-Dowker (2015) 4D kernel
    f = (q**n) * (
        1.0
        - 9.0 * n * r
        + 8.0 * n * (n - 1.0) * (r**2)
        - (4.0 / 3.0) * n * (n - 1.0) * (n - 2.0) * (r**3)
    )
    return f


def compute_local_bdg(coords, N_exp, verify_int64=False):
    C = build_causal_matrix(coords)
    N = C.shape[0]
    # C2[i, j] = number of elements k strictly between i and j (i < k < j)
    t0 = time.perf_counter()
    C2 = C @ C
    dt_mm = time.perf_counter() - t0
    max_c2 = float(C2.max())
    max_err = None
    if verify_int64:
        # Exact int64 check on 64 representative rows spread across the matrix
        idx = np.linspace(0, N - 1, 64, dtype=int)
        ref = C[idx].astype(np.int64) @ C.astype(np.int64)
        got = C2[idx].astype(np.int64)
        max_err = int(np.max(np.abs(got - ref)))

    eps = V4 / (N_exp * (L_EPS**4))
    max_n = int(round(max_c2))
    ftab = f4_table(max_n, eps)

    # For each element j, sum_{i < j} f4(n(i, j), eps) using column-wise accumulation
    # (equivalently C[:, j] > 0 selects predecessors i of j)
    # Using chunked indexing avoids allocating extra full N x N float64 arrays
    pred_sum = np.zeros(N, dtype=np.float64)
    chunk = 512
    for j0 in range(0, N, chunk):
        j1 = min(N, j0 + chunk)
        cj = C[:, j0:j1] > 0.5
        n_ij = C2[:, j0:j1].astype(np.int32)
        # Map n_ij through ftab only for causal pairs
        vals = np.where(cj, ftab[n_ij], 0.0)
        pred_sum[j0:j1] = vals.sum(axis=0)

    # Per-element BDG action contribution:
    # S_tilde = (4/sqrt(6)) * l_eps^-2 * (V4/N_exp) * sum_j [1 - eps * sum_{i < j} f4(n(i,j), eps)]
    elem_scale = PREFACTOR_BASE * (V4 / N_exp)
    s_elem = elem_scale * (1.0 - eps * pred_sum)
    return s_elem, dt_mm, max_c2, max_err, eps


def summarize(arr_m, arr_d):
    m_mean, d_mean = float(np.mean(arr_m)), float(np.mean(arr_d))
    m_std, d_std = float(np.std(arr_m, ddof=1)), float(np.std(arr_d, ddof=1))
    delta = d_mean - m_mean
    sigma_pool = float(np.sqrt(0.5 * (m_std**2 + d_std**2)))
    snr1 = delta / sigma_pool if sigma_pool > 0 else np.nan
    t_stat, p_val = stats.ttest_ind(arr_d, arr_m, equal_var=False)
    return {
        "m_mean": m_mean,
        "m_std": m_std,
        "d_mean": d_mean,
        "d_std": d_std,
        "delta": delta,
        "sigma_pool": sigma_pool,
        "snr1": snr1,
        "t_welch": float(t_stat),
        "p_val": float(p_val),
    }


def main():
    print(f"V4 = {V4:.8f}, H_dS = {H_DS}, R_dS = {R_DS}, T_dS = {T_DS:.8f}")
    print(f"l_eps = {L_EPS}, continuum bulk (1/2)*R*V4 = {0.5 * R_DS * V4:.8f}")
    print("-" * 80)

    M = 10
    Ns = [1000, 2000, 3500, 5000, 6500]
    rng = np.random.default_rng(20261221)

    scaling_rows = []
    # For N=6500, track all bulk-core estimators
    core_defs = [
        ("full", lambda tm, tp, fr: np.ones(len(tm), dtype=bool)),
        ("subdiam_f0.55", lambda tm, tp, fr: fr <= 0.55),
        ("subdiam_f0.70", lambda tm, tp, fr: fr <= 0.70),
        ("past_tau>=1le", lambda tm, tp, fr: tm >= L_EPS),
        ("past_tau>=2le", lambda tm, tp, fr: tm >= 2.0 * L_EPS),
        ("past_tau>=3le", lambda tm, tp, fr: tm >= 3.0 * L_EPS),
        ("sym_tau>=1le", lambda tm, tp, fr: np.minimum(tm, tp) >= L_EPS),
        ("sym_tau>=2le", lambda tm, tp, fr: np.minimum(tm, tp) >= 2.0 * L_EPS),
    ]
    core_m = {name: [] for name, _ in core_defs}
    core_d = {name: [] for name, _ in core_defs}
    core_nm = {name: [] for name, _ in core_defs}
    core_nd = {name: [] for name, _ in core_defs}

    t_start_all = time.perf_counter()
    for N_exp in Ns:
        t_n0 = time.perf_counter()
        s_m_list = []
        s_d_list = []
        mm_times = []
        max_c2_all = 0.0
        max_err_val = None
        eps_val = None
        for k in range(M):
            verify = (N_exp == 6500 and k == 0)
            # Minkowski
            cm, tmm, tpm, frm = sample_minkowski(N_exp, rng)
            sm_elem, dt1, mc1, err1, eps_val = compute_local_bdg(cm, N_exp, verify_int64=verify)
            s_m_list.append(float(sm_elem.sum()))
            mm_times.append(dt1)
            max_c2_all = max(max_c2_all, mc1)
            if verify:
                max_err_val = err1
            # de Sitter
            cd, tmd, tpd, frd = sample_desitter(N_exp, rng)
            sd_elem, dt2, mc2, _, _ = compute_local_bdg(cd, N_exp, verify_int64=False)
            s_d_list.append(float(sd_elem.sum()))
            mm_times.append(dt2)
            max_c2_all = max(max_c2_all, mc2)

            if N_exp == 6500:
                for name, mask_fn in core_defs:
                    mm = mask_fn(tmm, tpm, frm)
                    md = mask_fn(tmd, tpd, frd)
                    core_m[name].append(float(sm_elem[mm].sum()))
                    core_d[name].append(float(sd_elem[md].sum()))
                    core_nm[name].append(int(mm.sum()))
                    core_nd[name].append(int(md.sum()))

        st = summarize(s_m_list, s_d_list)
        dt_n = time.perf_counter() - t_n0
        scaling_rows.append((N_exp, eps_val, st, np.mean(mm_times), max_c2_all, max_err_val, dt_n))
        print(
            f"N={N_exp:4d} eps={eps_val:.5f} | Mink={st['m_mean']:+.4f}±{st['m_std']:.4f} "
            f"| dS={st['d_mean']:+.4f}±{st['d_std']:.4f} | Δ={st['delta']:+.4f} "
            f"| σ_pool={st['sigma_pool']:.4f} | SNR1={st['snr1']:.3f} "
            f"| t={st['t_welch']:.2f} (p={st['p_val']:.2e}) | mm={np.mean(mm_times):.3f}s | tot={dt_n:.2f}s"
        )
        if max_err_val is not None:
            print(f"  [VERIFIED] N={N_exp} float32 C@C max_c2={max_c2_all:.0f} (<2^24), max_err_vs_int64 (64-row check)={max_err_val}")

    print(f"\nTotal runtime: {time.perf_counter() - t_start_all:.2f} s")

    # Power-law fits across N in [1000, 2000, 3500, 5000, 6500]
    logN = np.log([r[0] for r in scaling_rows])
    log_sig = np.log([r[2]["sigma_pool"] for r in scaling_rows])
    log_snr = np.log([r[2]["snr1"] for r in scaling_rows])
    slope_sig, int_sig = np.polyfit(logN, log_sig, 1)
    slope_snr, int_snr = np.polyfit(logN, log_snr, 1)
    print("\n--- Power-Law Fits (N in {1000, 2000, 3500, 5000, 6500}) ---")
    print(f"sigma_pool ~ N^({slope_sig:+.4f}), exp(int)={np.exp(int_sig):.4f}")
    print(f"SNR1_pool  ~ N^({slope_snr:+.4f}), exp(int)={np.exp(int_snr):.4f}")
    n_proj_3 = np.exp((np.log(3.0) - int_snr) / slope_snr)
    print(f"Projected N for SNR1_pool = 3.0: {n_proj_3:.0f}")

    # Bulk-core estimator summary at N=6500
    print("\n--- Bulk-Core 4D BDG Estimator Results at N_exp = 6500 (M=10 pairs) ---")
    print(
        f"{'Region':15s} | {'N_c(M/dS)':13s} | {'V_c/V4':6s} | {'1/2 R Vc':8s} | "
        f"{'Δ<S_core>':9s} | {'Recov%':7s} | {'σ_pool':7s} | {'SNR1':6s} | {'t_Welch':7s} | {'p_val':9s}"
    )
    print("-" * 112)
    for name, _ in core_defs:
        st = summarize(core_m[name], core_d[name])
        nm_avg = float(np.mean(core_nm[name]))
        nd_avg = float(np.mean(core_nd[name]))
        v_frac = 0.5 * (nm_avg + nd_avg) / 6500.0
        eh_core = 0.5 * R_DS * V4 * v_frac
        recov = (st["delta"] / eh_core) if eh_core > 0 else np.nan
        print(
            f"{name:15s} | {nm_avg:6.1f}/{nd_avg:6.1f} | {v_frac:6.4f} | {eh_core:8.4f} | "
            f"{st['delta']:+9.4f} | {100.0*recov:+6.2f}% | {st['sigma_pool']:7.4f} | "
            f"{st['snr1']:+6.3f} | {st['t_welch']:+7.2f} | {st['p_val']:.2e}"
        )


if __name__ == "__main__":
    main()
