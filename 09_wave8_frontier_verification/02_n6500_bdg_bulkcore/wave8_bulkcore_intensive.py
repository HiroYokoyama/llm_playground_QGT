import time
import numpy as np
from scipy import stats
from wave8_bdg import (
    V4, H_DS, R_DS, L_EPS, PREFACTOR_BASE,
    sample_minkowski, sample_desitter, compute_local_bdg, summarize
)


def main():
    N_exp = 6500
    M = 6
    rng = np.random.default_rng(20261222)
    elem_vol = V4 / N_exp

    # Intensive per-element curvature estimator:
    # R_hat(x) = 2 * s_elem(x) / elem_vol
    # Check: sum_{x in D} s_elem(x) = (1/2) * mean_D(R_hat) * V_core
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

    r_m = {name: [] for name, _ in core_defs}
    r_d = {name: [] for name, _ in core_defs}
    n_m = {name: [] for name, _ in core_defs}
    n_d = {name: [] for name, _ in core_defs}

    # Also compute exact Minkowski/dS R_hat profile vs tau_minus bins
    bins = np.array([0.0, 0.35, 0.70, 1.05, 1.40, 1.75, 2.50])
    prof_m = np.zeros(len(bins) - 1)
    prof_d = np.zeros(len(bins) - 1)
    cnt_m = np.zeros(len(bins) - 1)
    cnt_d = np.zeros(len(bins) - 1)

    t0 = time.perf_counter()
    for k in range(M):
        cm, tmm, tpm, frm = sample_minkowski(N_exp, rng)
        sm_elem, _, _, _, _ = compute_local_bdg(cm, N_exp, verify_int64=False)
        rm_elem = 2.0 * sm_elem / elem_vol

        cd, tmd, tpd, frd = sample_desitter(N_exp, rng)
        sd_elem, _, _, _, _ = compute_local_bdg(cd, N_exp, verify_int64=False)
        rd_elem = 2.0 * sd_elem / elem_vol

        for name, mask_fn in core_defs:
            mm = mask_fn(tmm, tpm, frm)
            md = mask_fn(tmd, tpd, frd)
            r_m[name].append(float(np.mean(rm_elem[mm])))
            r_d[name].append(float(np.mean(rd_elem[md])))
            n_m[name].append(int(mm.sum()))
            n_d[name].append(int(md.sum()))

        for b in range(len(bins) - 1):
            bm = (tmm >= bins[b]) & (tmm < bins[b + 1])
            bd = (tmd >= bins[b]) & (tmd < bins[b + 1])
            prof_m[b] += np.sum(rm_elem[bm])
            cnt_m[b] += np.sum(bm)
            prof_d[b] += np.sum(rd_elem[bd])
            cnt_d[b] += np.sum(bd)

    print(f"Completed N={N_exp}, M={M} pairs in {time.perf_counter() - t0:.2f} s\n")
    print("INTENSIVE (Volume-Unbiased) Scalar Curvature Estimator R_hat = 2 * <s_elem> / (V4/N_exp):")
    print(
        f"{'Region':15s} | {'N_c(M/dS)':13s} | {'R_Mink':9s} | {'R_dS':9s} | "
        f"{'ΔR_hat':9s} | {'ΔR/12':7s} | {'σ_pool':7s} | {'SNR1':6s} | {'t_Welch':7s} | {'p_val':9s}"
    )
    print("-" * 116)
    for name, _ in core_defs:
        st = summarize(r_m[name], r_d[name])
        nm_avg = float(np.mean(n_m[name]))
        nd_avg = float(np.mean(n_d[name]))
        recov = st["delta"] / R_DS
        print(
            f"{name:15s} | {nm_avg:6.1f}/{nd_avg:6.1f} | {st['m_mean']:+9.3f} | {st['d_mean']:+9.3f} | "
            f"{st['delta']:+9.3f} | {100.0*recov:+6.2f}% | {st['sigma_pool']:7.3f} | "
            f"{st['snr1']:+6.3f} | {st['t_welch']:+7.2f} | {st['p_val']:.2e}"
        )

    print("\nRadial/Proper-Time Profile of R_hat vs. tau_minus (distance from past tip):")
    print(f"{'tau_- bin':14s} | {'N_Mink':7s} | {'R_Mink':9s} | {'N_dS':7s} | {'R_dS':9s} | {'ΔR_hat':9s} | {'ΔR/12':7s}")
    print("-" * 78)
    for b in range(len(bins) - 1):
        rm_b = prof_m[b] / cnt_m[b] if cnt_m[b] > 0 else np.nan
        rd_b = prof_d[b] / cnt_d[b] if cnt_d[b] > 0 else np.nan
        dr_b = rd_b - rm_b
        print(
            f"[{bins[b]:.2f}, {bins[b+1]:.2f}) | {cnt_m[b]/M:7.1f} | {rm_b:+9.3f} | "
            f"{cnt_d[b]/M:7.1f} | {rd_b:+9.3f} | {dr_b:+9.3f} | {100.0*dr_b/R_DS:+6.2f}%"
        )


if __name__ == "__main__":
    main()
