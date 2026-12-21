import time
import numpy as np
from scipy import special
from run_bdg_4d import (
    V4_TARGET, TAU_MINK, ZETA4, EPS_LIST,
    solve_delta, make_eta_cdf, sprinkle_minkowski, sprinkle_ds,
    interval_histogram, action_from_hist, bdg_flat_exact
)

print("=== 1. Verify Smeared Flat-Space Mean vs. Eq.(66) at N_eff = eps * N ===")
N_test = 1200
for eps in EPS_LIST:
    N_eff = eps * N_test
    # Eq.(66) with l -> xi = (V4 / N_eff)^(1/4)
    exact_eps = bdg_flat_exact(N_eff, V4_TARGET)
    print(f"  eps={eps:4.2f} -> N_eff={N_eff:6.1f} -> Analytical Eq.(66) <S_eps> = {exact_eps:.4f}")

print("\n=== 2. Higher-N Check: N_exp = 2000, M = 25 (Minkowski vs dS H=0.5 vs dS H=1.0) ===")
N_exp = 2000
M = 25
rng = np.random.default_rng(777)
l = (V4_TARGET / N_exp) ** 0.25
l2 = l * l
print(f"N_exp={N_exp}, M={M}, l={l:.5f}")

geoms = [("Minkowski", 0.0, 1.0, None, None, np.pi * TAU_MINK**2, 0.0)]
for H in [0.5, 1.0]:
    delta = solve_delta(H)
    etas, cdf = make_eta_cdf(H, delta)
    S_EH = 0.5 * (12.0 * H * H) * V4_TARGET
    A_J = 4.0 * np.pi * delta * delta
    geoms.append((f"dS_H{H}", H, delta, etas, cdf, A_J, S_EH))

res = {}
t0 = time.perf_counter()
for name, H, delta, etas, cdf, A_J, S_EH in geoms:
    S_eps = {eps: np.empty(M) for eps in EPS_LIST}
    N_arr = np.empty(M, dtype=np.int64)
    for m in range(M):
        if H == 0.0:
            t, x = sprinkle_minkowski(rng, N_exp, TAU_MINK)
        else:
            t, x = sprinkle_ds(rng, N_exp, H, delta, etas, cdf)
        N, hist = interval_histogram(t, x)
        N_arr[m] = N
        for eps in EPS_LIST:
            S_eps[eps][m] = action_from_hist(N, hist, eps, l2)
    res[name] = {"S_eps": S_eps, "N": N_arr, "A_J": A_J, "S_EH": S_EH}
    print(f"  Done {name:<10} (<N>={N_arr.mean():.1f})")
print(f"Total runtime for N=2000, M=25: {time.perf_counter()-t0:.2f}s")

print("\n--- Mean +/- SD of S_eps^(4D) at N_exp=2000 ---")
print(f"{'eps':>6} {'N_eff':>6} {'xi':>7} | {'Minkowski':>19} {'Eq66(Neff)':>10} | {'dS H=0.5':>19} | {'dS H=1.0':>19}")
for eps in EPS_LIST:
    xi = l * (eps ** -0.25)
    neff = eps * N_exp
    eq66 = bdg_flat_exact(neff, V4_TARGET)
    mk = res["Minkowski"]["S_eps"][eps]
    d05 = res["dS_H0.5"]["S_eps"][eps]
    d10 = res["dS_H1.0"]["S_eps"][eps]
    print(f"{eps:6.2f} {neff:6.0f} {xi:7.4f} | {mk.mean():6.2f} +/- {mk.std(ddof=1):6.2f} {eq66:10.2f} | {d05.mean():6.2f} +/- {d05.std(ddof=1):6.2f} | {d10.mean():6.2f} +/- {d10.std(ddof=1):6.2f}")

print("\n--- SNR at N_exp=2000 (M=25) ---")
print(f"{'Pair':<12} {'eps':>6} {'Delta<S>':>9} {'sig_comb':>9} {'SNR_1':>7} {'t_Welch':>8}")
for ds_name in ["dS_H0.5", "dS_H1.0"]:
    for eps in EPS_LIST:
        v_ds = res[ds_name]["S_eps"][eps]
        v_mk = res["Minkowski"]["S_eps"][eps]
        diff = v_ds.mean() - v_mk.mean()
        sc = np.sqrt(v_ds.var(ddof=1) + v_mk.var(ddof=1))
        tw = diff / np.sqrt(v_ds.var(ddof=1)/M + v_mk.var(ddof=1)/M)
        print(f"{ds_name:<12} {eps:6.2f} {diff:9.3f} {sc:9.3f} {diff/sc:7.3f} {tw:8.2f}")
