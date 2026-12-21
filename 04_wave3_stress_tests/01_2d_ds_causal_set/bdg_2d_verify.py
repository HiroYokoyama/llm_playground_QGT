import time
import numpy as np
from bdg_2d_ds import sample_2d_ds_diamond, compute_interval_counts, bdg_action_2d, smeared_f2

def run_ensemble(N_exp, H_vals, eps_vals, M, seed=123):
    rng = np.random.default_rng(seed)
    out = {eps: {} for eps in eps_vals}
    for H in H_vals:
        S_dict = {eps: np.empty(M) for eps in eps_vals}
        for m in range(M):
            n_pts = rng.poisson(N_exp)
            eta, x = sample_2d_ds_diamond(n_pts, H, rng, V=1.0)
            n, Nk = compute_interval_counts(eta, x)
            for eps in eps_vals:
                S_dict[eps][m] = bdg_action_2d(n, Nk, eps)
        for eps in eps_vals:
            arr = S_dict[eps]
            out[eps][H] = (np.mean(arr), np.std(arr, ddof=1))
    return out

def main():
    t0 = time.time()
    H_vals = [0.0, 0.3, 0.6, 0.9, 1.5, 2.0]
    eps_vals = [1.0, 0.2, 0.1, 0.05]
    N_exp = 600
    M = 200
    res = run_ensemble(N_exp, H_vals, eps_vals, M, seed=2026)
    print(f"High-stat check (N_exp={N_exp}, M={M}) completed in {time.time()-t0:.2f}s")
    for eps in eps_vals:
        print(f"\n=== eps = {eps:.2f} (N_exp={N_exp}, M={M}) ===")
        mu0, sd0 = res[eps][0.0]
        print(f"{'H':>5} {'H^2':>6} {'2+H^2':>7} {'<S>':>9} {'std(S)':>9} {'SEM':>7} {'<S>-<S0>':>9} {'SNR_1':>7} {'SNR_ens':>8}")
        for H in H_vals:
            mu, sd = res[eps][H]
            sem = sd / np.sqrt(M)
            dS = mu - mu0
            snr1 = dS / sd
            sem_diff = np.sqrt((sd*sd + sd0*sd0) / M)
            snre = dS / sem_diff if H > 0 else 0.0
            print(f"{H:5.1f} {H*H:6.2f} {2+H*H:7.2f} {mu:9.3f} {sd:9.3f} {sem:7.3f} {dS:9.3f} {snr1:7.3f} {snre:8.3f}")

    # Also test N_exp = 2000 for eps = 0.05, 0.1 to check convergence to 2 + H^2 vs 2 - H^2
    t1 = time.time()
    H_sub = [0.0, 0.9, 1.5, 2.0]
    eps_sub = [0.2, 0.1, 0.05]
    res2 = run_ensemble(1500, H_sub, eps_sub, 80, seed=999)
    print(f"\nLarger N check (N_exp=1500, M=80) completed in {time.time()-t1:.2f}s")
    for eps in eps_sub:
        print(f"\n=== eps = {eps:.2f} (N_exp=1500, M=80) ===")
        mu0, sd0 = res2[eps][0.0]
        print(f"{'H':>5} {'H^2':>6} {'2+H^2':>7} {'<S>':>9} {'std(S)':>9} {'SEM':>7} {'<S>-<S0>':>9} {'SNR_1':>7} {'SNR_ens':>8}")
        for H in H_sub:
            mu, sd = res2[eps][H]
            sem = sd / np.sqrt(80)
            dS = mu - mu0
            snr1 = dS / sd
            sem_diff = np.sqrt((sd*sd + sd0*sd0) / 80)
            snre = dS / sem_diff if H > 0 else 0.0
            print(f"{H:5.1f} {H*H:6.2f} {2+H*H:7.2f} {mu:9.3f} {sd:9.3f} {sem:7.3f} {dS:9.3f} {snr1:7.3f} {snre:8.3f}")

if __name__ == "__main__":
    main()
