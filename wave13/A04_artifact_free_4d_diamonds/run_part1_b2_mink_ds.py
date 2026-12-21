"""Part 1: Experiment 1 Minkowski and dS_4 (N=4000, M=30, K=15, eps=0.15)."""
import json, time
import numpy as np
import run_wave13_agent4 as w

def main():
    t0 = time.time()
    rng = np.random.default_rng(2026122101)
    N, M, K_split, eps, tau, H_ds = 4000, 30, 15, 0.15, 1.0, 1.0
    ev_lo, ev_hi = 0.10, 0.45

    V_mink = float(np.pi * (tau ** 4) / 24.0)
    ds = w.ds4_diamond_setup(tau=tau, H=H_ds)
    rho_mink = N / V_mink
    rho_ds = N / ds["V"]
    ker = w.f4_kernel(N, eps)

    res = {g: {"ts_K": [], "rb_inf": [], "r_ord": [], "n_eval": []} for g in ["Minkowski", "dS_4"]}
    for i in range(M):
        tM, xyzM = w.sprinkle_minkowski_diamond(rng, N, tau)
        CM = w.causal_matrix_flat_fast(tM, xyzM)
        maskM = (tM >= ev_lo) & (tM <= ev_hi)
        idxM = np.flatnonzero(maskM)
        res["Minkowski"]["r_ord"].append(2.0 * float(CM.sum()) / (N * (N - 1)))
        res["Minkowski"]["n_eval"].append(int(idxM.size))
        res["Minkowski"]["rb_inf"].append(float(w.bd_rao_blackwell_inf(CM, rho_mink, eps, idxM, ker)))
        res["Minkowski"]["ts_K"].append(float(w.bd_thinsplit_K(rng, CM, rho_mink, eps, maskM, K=K_split)))

        eta_d, xyz_d, t_d = w.sprinkle_ds4_diamond(rng, N, ds)
        Cd = w.causal_matrix_flat_fast(eta_d, xyz_d)
        mask_d = (t_d >= ev_lo) & (t_d <= ev_hi)
        idx_d = np.flatnonzero(mask_d)
        res["dS_4"]["r_ord"].append(2.0 * float(Cd.sum()) / (N * (N - 1)))
        res["dS_4"]["n_eval"].append(int(idx_d.size))
        res["dS_4"]["rb_inf"].append(float(w.bd_rao_blackwell_inf(Cd, rho_ds, eps, idx_d, ker)))
        res["dS_4"]["ts_K"].append(float(w.bd_thinsplit_K(rng, Cd, rho_ds, eps, mask_d, K=K_split)))

        if (i + 1) % 5 == 0 or i == 0:
            print(f"[Part1] {i+1}/{M} ({time.time()-t0:.1f}s)", flush=True)

    out = {"params": {"N": N, "M": M, "K": K_split, "eps": eps, "tau": tau, "H_ds": H_ds, "ev_lo": ev_lo, "ev_hi": ev_hi},
           "volumes": {"V_mink": V_mink, "V_ds4": ds["V"]}, "results": res, "runtime_s": time.time() - t0}
    with open("part1_mink_ds.json", "w") as f:
        json.dump(out, f)
    print(f"[Part1] Done in {out['runtime_s']:.1f}s", flush=True)

if __name__ == "__main__":
    main()
