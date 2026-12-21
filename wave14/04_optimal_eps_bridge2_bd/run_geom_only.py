import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import stats
import wave14_bd_opt_eps as w

def main():
    mode = sys.argv[1]
    T = 2.0
    t0_kasner = 2.5
    N = 5000
    M = 60
    eps_list = [0.015, 0.025, 0.04, 0.06, 0.10, 0.15]
    tau_buf_min = 1.15
    core_frac_max = 0.10

    V_mink = w.exact_volume_minkowski(T)
    V_dS4 = w.exact_volume_dS4(T)
    dS4_cdf = w.build_dS4_eta_cdf(T)
    kasner_cdf = w.build_kasner_t_cdf(t0_kasner, T)
    V_kasner = kasner_cdf[2]
    rho_map = {"mink": N / V_mink, "dS4": N / V_dS4, "kasner": N / V_kasner}
    extra = {"dS4_cdf": dS4_cdf, "kasner_cdf": kasner_cdf, "kasner_t0": t0_kasner}
    f4_luts = {eps: w.precompute_f4_lut(N, eps) for eps in eps_list}

    out_dir = Path(__file__).parent
    if mode in ("mink", "dS4", "kasner"):
        seed_map = {"mink": 20261221, "dS4": 20261222, "kasner": 20261223}
        rng = np.random.default_rng(seed_map[mode])
        res = {str(e): [] for e in eps_list}
        Ks = []
        t0 = time.perf_counter()
        for m in range(M):
            out, K = w.evaluate_sprinkling(
                mode, N, T, rho_map[mode], eps_list, f4_luts,
                tau_buf_min, core_frac_max, rng, extra=extra
            )
            Ks.append(K)
            for e in eps_list:
                res[str(e)].append(out[e])
            if (m + 1) % 15 == 0 or (m + 1) == 1:
                print(f"[{mode:6s}] {m+1:2d}/{M} in {time.perf_counter()-t0:.1f}s (K={K}, e0.015={out[0.015]:+.2f}, e0.15={out[0.15]:+.2f})", flush=True)
        payload = {
            "geom": mode, "N": N, "M": M, "T": T, "rho": rho_map[mode],
            "mean_K": float(np.mean(Ks)), "eps_list": eps_list,
            "runtime_sec": time.perf_counter() - t0, "raw": res,
        }
        p = out_dir / f"wave14_results_{mode}.json"
        p.write_text(json.dumps(payload, indent=2))
        print(f"Saved {p} in {payload['runtime_sec']:.1f}s", flush=True)
    elif mode == "analyze":
        data = {}
        for g in ["mink", "dS4", "kasner"]:
            data[g] = json.loads((out_dir / f"wave14_results_{g}.json").read_text())
        R_true = {"mink": 0.0, "dS4": 12.0, "kasner": 0.0}
        print(f"=== Wave 14 Agent 4: M={M}, N={N}, T={T}, tau_buf>={tau_buf_min}, core_frac<={core_frac_max} ===")
        print(f"{'eps':>6s} | {'Mink mean±SD':>16s} | {'dS4 mean±SD':>16s} | {'Kasner mean±SD':>16s} | {'t(dS-M)':>8s} | {'p(dS-M)':>9s} | {'t(dS-K)':>8s} | {'p(dS-K)':>9s} | {'t(K-M)':>7s} | {'SNR(dS-M)':>9s}")
        print("-" * 130)
        summary = {}
        best_eps, best_snr = None, -1e9
        for e in eps_list:
            xm = np.array(data["mink"]["raw"][str(e)])
            xd = np.array(data["dS4"]["raw"][str(e)])
            xk = np.array(data["kasner"]["raw"][str(e)])
            mm, sm = float(xm.mean()), float(xm.std(ddof=1))
            md, sd = float(xd.mean()), float(xd.std(ddof=1))
            mk, sk = float(xk.mean()), float(xk.std(ddof=1))
            t_dm, p_dm = stats.ttest_ind(xd, xm, equal_var=False)
            t_dk, p_dk = stats.ttest_ind(xd, xk, equal_var=False)
            t_km, p_km = stats.ttest_ind(xk, xm, equal_var=False)
            snr_dm = (md - mm) / math.sqrt(0.5 * (sd**2 + sm**2))
            snr_dk = (md - mk) / math.sqrt(0.5 * (sd**2 + sk**2))
            if snr_dm > best_snr:
                best_snr = snr_dm
                best_eps = e
            summary[str(e)] = {
                "eps": e,
                "mink": {"mean": mm, "bias": mm - R_true["mink"], "sd": sm, "se": sm / math.sqrt(M)},
                "dS4":  {"mean": md, "bias": md - R_true["dS4"],  "sd": sd, "se": sd / math.sqrt(M)},
                "kasner": {"mean": mk, "bias": mk - R_true["kasner"], "sd": sk, "se": sk / math.sqrt(M)},
                "dS_vs_Mink": {"diff": md - mm, "se": math.sqrt((sd**2+sm**2)/M), "t": float(t_dm), "p": float(p_dm)},
                "dS_vs_Kasner": {"diff": md - mk, "se": math.sqrt((sd**2+sk**2)/M), "t": float(t_dk), "p": float(p_dk)},
                "Kasner_vs_Mink": {"diff": mk - mm, "se": math.sqrt((sk**2+sm**2)/M), "t": float(t_km), "p": float(p_km)},
                "SNR_dS_vs_Mink": float(snr_dm),
                "SNR_dS_vs_Kasner": float(snr_dk),
            }
            print(f"{e:6.3f} | {mm:+7.2f}±{sm:5.2f}  | {md:+7.2f}±{sd:5.2f}  | {mk:+7.2f}±{sk:5.2f}  | "
                  f"{t_dm:+8.2f} | {p_dm:9.2e} | {t_dk:+8.2f} | {p_dk:9.2e} | {t_km:+7.2f} | {snr_dm:+9.3f}")

        eps_arr = np.array(eps_list)
        for g in ["mink", "dS4", "kasner"]:
            sd_arr = np.array([summary[str(e)][g]["sd"] for e in eps_list])
            b, lnA = np.polyfit(np.log(eps_arr), np.log(sd_arr), 1)
            print(f"SD_eps fit ({g:6s}): SD = {math.exp(lnA):.3f} * eps^{b:.3f}")

        print(f"\nBEST eps = {best_eps} (single-sprinkling SNR dS4 vs Mink = {best_snr:+.3f})")
        (out_dir / "wave14_summary.json").write_text(json.dumps({"best_eps": best_eps, "summary": summary}, indent=2))
    elif mode == "nscale":
        best_eps = json.loads((out_dir / "wave14_summary.json").read_text())["best_eps"]
        rng = np.random.default_rng(20261299)
        N_list = [1500, 2500, 4000]
        M_sc = 25
        sd_m_map = {str(N): json.loads((out_dir / "wave14_summary.json").read_text())["summary"][str(best_eps)]["mink"]["sd"]}
        sd_d_map = {str(N): json.loads((out_dir / "wave14_summary.json").read_text())["summary"][str(best_eps)]["dS4"]["sd"]}
        mean_d_map = {str(N): json.loads((out_dir / "wave14_summary.json").read_text())["summary"][str(best_eps)]["dS4"]["mean"]}
        mean_m_map = {str(N): json.loads((out_dir / "wave14_summary.json").read_text())["summary"][str(best_eps)]["mink"]["mean"]}
        for Ns in N_list:
            f4_s = {best_eps: w.precompute_f4_lut(Ns, best_eps)}
            xm, xd = [], []
            t0 = time.perf_counter()
            for _ in range(M_sc):
                om, _ = w.evaluate_sprinkling("mink", Ns, T, Ns / V_mink, [best_eps], f4_s, tau_buf_min, core_frac_max, rng, extra=extra)
                od, _ = w.evaluate_sprinkling("dS4", Ns, T, Ns / V_dS4, [best_eps], f4_s, tau_buf_min, core_frac_max, rng, extra=extra)
                xm.append(om[best_eps])
                xd.append(od[best_eps])
            sd_m_map[str(Ns)] = float(np.std(xm, ddof=1))
            sd_d_map[str(Ns)] = float(np.std(xd, ddof=1))
            mean_m_map[str(Ns)] = float(np.mean(xm))
            mean_d_map[str(Ns)] = float(np.mean(xd))
            print(f"N={Ns:4d} (M={M_sc}, {time.perf_counter()-t0:.1f}s): Mink={mean_m_map[str(Ns)]:+.2f}±{sd_m_map[str(Ns)]:.2f} | dS4={mean_d_map[str(Ns)]:+.2f}±{sd_d_map[str(Ns)]:.2f}", flush=True)
        Ns_arr = np.array([1500, 2500, 4000, 5000], dtype=np.float64)
        am, lnBm = np.polyfit(np.log(Ns_arr), np.log([sd_m_map[str(int(n))] for n in Ns_arr]), 1)
        ad, lnBd = np.polyfit(np.log(Ns_arr), np.log([sd_d_map[str(int(n))] for n in Ns_arr]), 1)
        print(f"SD_N fit at eps_opt={best_eps}: Mink SD = {math.exp(lnBm):.3f} * N^{am:.3f} | dS4 SD = {math.exp(lnBd):.3f} * N^{ad:.3f}")
        out = {
            "eps_opt": best_eps, "M_sc": M_sc,
            "sd_mink": sd_m_map, "sd_dS4": sd_d_map,
            "mean_mink": mean_m_map, "mean_dS4": mean_d_map,
            "a_mink": float(am), "B_mink": float(math.exp(lnBm)),
            "a_dS4": float(ad), "B_dS4": float(math.exp(lnBd)),
        }
        (out_dir / "wave14_nscale.json").write_text(json.dumps(out, indent=2))
        print("Saved wave14_nscale.json", flush=True)

if __name__ == "__main__":
    main()
