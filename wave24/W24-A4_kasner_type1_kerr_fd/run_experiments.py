import ctypes
import json
import math
import time
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lib = ctypes.CDLL("./libcausal_engine.so")

lib.run_kasner_batch.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
]
lib.run_kerr_batch.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
]

def welch_stats(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    na, nb = len(a), len(b)
    se = math.sqrt(va / na + vb / nb + 1e-30)
    t_stat = (ma - mb) / se
    # Welch-Satterthwaite dof
    num = (va / na + vb / nb) ** 2
    den = (va / na) ** 2 / max(na - 1, 1) + (vb / nb) ** 2 / max(nb - 1, 1) + 1e-30
    df = num / den
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    # Pooled std effect size (Cohen's d)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1) + 1e-30)
    d = (ma - mb) / sp
    return {
        "mean_a": float(ma), "std_a": float(math.sqrt(va)), "n_a": int(na),
        "mean_b": float(mb), "std_b": float(math.sqrt(vb)), "n_b": int(nb),
        "diff": float(ma - mb), "se": float(se),
        "t_welch": float(t_stat), "df": float(df), "p_val": p_val, "cohen_d": float(d),
    }

def run_kasner_one(mode, N, M, seed_base, t0=0.5, t1=2.0, L=1.5):
    qsym = np.zeros(M, dtype=np.float64)
    q23 = np.zeros(M, dtype=np.float64)
    l1234 = np.zeros((M, 4), dtype=np.float64)
    quad = np.zeros((M, 6), dtype=np.float64)
    nlinks = np.zeros(M, dtype=np.float64)
    nrel = np.zeros(M, dtype=np.float64)
    t_start = time.time()
    lib.run_kasner_batch(
        mode, N, M, seed_base, t0, t1, L, L, L,
        qsym.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q23.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        l1234.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        quad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nlinks.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nrel.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    elapsed = time.time() - t_start
    # Traceless spatial quadrupole Q_ab = T_ab - (1/3) delta_ab Tr(T)
    tr = quad[:, 0] + quad[:, 1] + quad[:, 2]
    Qxx = quad[:, 0] - tr / 3.0
    Qyy = quad[:, 1] - tr / 3.0
    Qzz = quad[:, 2] - tr / 3.0
    Qxy, Qxz, Qyz = quad[:, 3], quad[:, 4], quad[:, 5]
    Qfrob = np.sqrt(Qxx**2 + Qyy**2 + Qzz**2 + 2.0 * (Qxy**2 + Qxz**2 + Qyz**2))
    Q23_quad = quad[:, 1] - quad[:, 2]
    return {
        "elapsed_s": float(elapsed),
        "Q_sym": qsym.tolist(),
        "Q_23": q23.tolist(),
        "evals_mean": np.mean(l1234, axis=0).tolist(),
        "Tdiag_mean": np.mean(quad[:, :3], axis=0).tolist(),
        "Q_xx": Qxx.tolist(),
        "Q_23_quad": Q23_quad.tolist(),
        "Q_frob": Qfrob.tolist(),
        "nlinks_mean": float(np.mean(nlinks)),
        "nrel_mean": float(np.mean(nrel)),
    }

def run_kerr_one(mode, N, M, seed_base, a_spin, r_min=2.5, r_max=6.5, th_min=0.4, th_max=np.pi-0.4, t_max=3.0):
    J = np.zeros(M, dtype=np.float64)
    Cz = np.zeros(M, dtype=np.float64)
    al = np.zeros(M, dtype=np.float64)
    J2 = np.zeros(M, dtype=np.float64)
    qs = np.zeros(M, dtype=np.float64)
    q23 = np.zeros(M, dtype=np.float64)
    nl = np.zeros(M, dtype=np.float64)
    nr = np.zeros(M, dtype=np.float64)
    t_start = time.time()
    lib.run_kerr_batch(
        mode, N, M, seed_base, a_spin, r_min, r_max, th_min, th_max, t_max,
        J.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Cz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        al.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        J2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q23.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    elapsed = time.time() - t_start
    return {
        "elapsed_s": float(elapsed),
        "J_link": J.tolist(),
        "C_z": Cz.tolist(),
        "alpha_FD": al.tolist(),
        "J_2chain": J2.tolist(),
        "Q_sym": qs.tolist(),
        "Q_23": q23.tolist(),
        "nlinks_mean": float(np.mean(nl)),
        "nrel_mean": float(np.mean(nr)),
    }

def main():
    results = {"kasner": {}, "kasner_stats": {}, "kerr": {}, "kerr_stats": {}}
    M = 40

    print("=== EXPERIMENT 1: PETROV TYPE I KASNER N-SCALING (M=40) ===", flush=True)
    Ns = [3000, 5000, 8000, 12000]
    modes = [(0, "minkowski"), (1, "flrw"), (2, "kasner_axisym"), (3, "kasner_generic")]

    for N in Ns:
        keyN = str(N)
        results["kasner"][keyN] = {}
        results["kasner_stats"][keyN] = {}
        for mode, name in modes:
            res = run_kasner_one(mode, N, M, seed_base=1000 + N)
            results["kasner"][keyN][name] = res
            print(
                f"  N={N:5d} {name:15s} | t={res['elapsed_s']:5.1f}s | "
                f"E_L={res['nlinks_mean']:9.0f} | "
                f"Qsym={np.mean(res['Q_sym']):.5f}±{np.std(res['Q_sym'],ddof=1):.5f} | "
                f"Q23={np.mean(res['Q_23']):.5f}±{np.std(res['Q_23'],ddof=1):.5f} | "
                f"Qfrob={np.mean(res['Q_frob']):.5f}",
                flush=True
            )
        # Compute Welch t-stats
        d = results["kasner"][keyN]
        for obs in ["Q_sym", "Q_23", "Q_xx", "Q_23_quad", "Q_frob"]:
            results["kasner_stats"][keyN][obs] = {
                "kasner_axisym_vs_minkowski": welch_stats(d["kasner_axisym"][obs], d["minkowski"][obs]),
                "kasner_axisym_vs_flrw": welch_stats(d["kasner_axisym"][obs], d["flrw"][obs]),
                "kasner_generic_vs_flrw": welch_stats(d["kasner_generic"][obs], d["flrw"][obs]),
                "flrw_vs_minkowski": welch_stats(d["flrw"][obs], d["minkowski"][obs]),
            }
        st = results["kasner_stats"][keyN]
        print(
            f"  --> N={N} t_Welch(Kasner_axisym vs FLRW): "
            f"Qsym={st['Q_sym']['kasner_axisym_vs_flrw']['t_welch']:+.2f}σ, "
            f"Q23={st['Q_23']['kasner_axisym_vs_flrw']['t_welch']:+.2f}σ, "
            f"Qfrob={st['Q_frob']['kasner_axisym_vs_flrw']['t_welch']:+.2f}σ | "
            f"Gen vs FLRW: Qsym={st['Q_sym']['kasner_generic_vs_flrw']['t_welch']:+.2f}σ, "
            f"Q23={st['Q_23']['kasner_generic_vs_flrw']['t_welch']:+.2f}σ | "
            f"FLRW leak Qsym={st['Q_sym']['flrw_vs_minkowski']['t_welch']:+.2f}σ",
            flush=True
        )

    # Power-law SNR scaling fit: log|t_Welch| = a + gamma * log(N)
    scaling = {}
    for pair in ["kasner_axisym_vs_flrw", "kasner_axisym_vs_minkowski", "kasner_generic_vs_flrw"]:
        scaling[pair] = {}
        for obs in ["Q_sym", "Q_23", "Q_frob"]:
            ts = np.array([abs(results["kasner_stats"][str(N)][obs][pair]["t_welch"]) for N in Ns])
            if np.all(ts > 0):
                slope, intercept, r_val, _, _ = stats.linregress(np.log(Ns), np.log(ts))
                scaling[pair][obs] = {"gamma": float(slope), "r2": float(r_val**2), "snrs": ts.tolist(), "Ns": Ns}
    results["kasner_snr_scaling"] = scaling
    print("\n--- SNR Power-Law Exponents (SNR ~ N^gamma) ---", flush=True)
    for pair, d in scaling.items():
        for obs, v in d.items():
            print(f"  {pair:28s} {obs:6s}: gamma={v['gamma']:.3f} (R^2={v['r2']:.4f})", flush=True)

    print("\n=== EXPERIMENT 2: KERR FRAME-DRAGGING (N=8000, M=40) ===", flush=True)
    N_kerr = 8000
    kerr_configs = [
        ("flrw", 1, 0.0),
        ("schwarzschild_a0", 0, 0.0),
        ("kerr_a0.7", 0, 0.7),
        ("kerr_a0.9", 0, 0.9),
        ("kerr_a-0.7", 0, -0.7),
    ]
    for name, mode, a in kerr_configs:
        res = run_kerr_one(mode, N_kerr, M, seed_base=5000, a_spin=a)
        results["kerr"][name] = res
        print(
            f"  {name:18s} | t={res['elapsed_s']:5.1f}s | E_L={res['nlinks_mean']:7.0f} | "
            f"Jlink={np.mean(res['J_link']):+.5f}±{np.std(res['J_link'],ddof=1):.5f} | "
            f"Cz={np.mean(res['C_z']):+.4f} | alpha={np.mean(res['alpha_FD']):+.5f} | "
            f"J2={np.mean(res['J_2chain']):+.5f} | Qsym={np.mean(res['Q_sym']):+.4f}",
            flush=True
        )

    kd = results["kerr"]
    for obs in ["J_link", "C_z", "alpha_FD", "J_2chain", "Q_sym"]:
        results["kerr_stats"][obs] = {
            "a0.7_vs_schw": welch_stats(kd["kerr_a0.7"][obs], kd["schwarzschild_a0"][obs]),
            "a0.9_vs_schw": welch_stats(kd["kerr_a0.9"][obs], kd["schwarzschild_a0"][obs]),
            "a-0.7_vs_schw": welch_stats(kd["kerr_a-0.7"][obs], kd["schwarzschild_a0"][obs]),
            "a0.7_vs_flrw": welch_stats(kd["kerr_a0.7"][obs], kd["flrw"][obs]),
            "a0.9_vs_flrw": welch_stats(kd["kerr_a0.9"][obs], kd["flrw"][obs]),
            "schw_vs_flrw": welch_stats(kd["schwarzschild_a0"][obs], kd["flrw"][obs]),
        }
        s = results["kerr_stats"][obs]
        print(
            f"  --> {obs:9s} t_Welch: "
            f"a0.7 vs Schw={s['a0.7_vs_schw']['t_welch']:+.2f}σ | "
            f"a0.9 vs Schw={s['a0.9_vs_schw']['t_welch']:+.2f}σ | "
            f"a-0.7 vs Schw={s['a-0.7_vs_schw']['t_welch']:+.2f}σ | "
            f"a0.9 vs FLRW={s['a0.9_vs_flrw']['t_welch']:+.2f}σ | "
            f"Schw vs FLRW leak={s['schw_vs_flrw']['t_welch']:+.2f}σ",
            flush=True
        )

    with open("wave24_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved wave24_results.json", flush=True)

    # ===== PLOT 1: KASNER SCALING & DISTRIBUTIONS =====
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    for label, pair, obs, ls, mk in [
        ("Axisym Q_sym vs FLRW", "kasner_axisym_vs_flrw", "Q_sym", "-", "o"),
        ("Axisym Q_frob vs FLRW", "kasner_axisym_vs_flrw", "Q_frob", "--", "s"),
        ("Generic Q_sym vs FLRW", "kasner_generic_vs_flrw", "Q_sym", "-", "^"),
        ("Generic Q_23 vs FLRW", "kasner_generic_vs_flrw", "Q_23", ":", "D"),
    ]:
        if obs in scaling[pair]:
            v = scaling[pair][obs]
            ax.loglog(v["Ns"], v["snrs"], ls + mk, lw=2, markersize=7,
                      label=f"{label} (γ={v['gamma']:.2f})")
    ax.axhline(5.0, color="red", linestyle="--", lw=1.2, alpha=0.8, label="5σ threshold")
    ax.set_xlabel("Causal-set size N")
    ax.set_ylabel("|Welch t-statistic| (σ)")
    ax.set_title("Kasner SNR Scaling vs N (M=40)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    d12 = results["kasner"]["12000"]
    labels = ["Minkowski", "FLRW", "Kasner\n(-1/3,2/3,2/3)", "Kasner Gen.\n(-2/7,3/7,6/7)"]
    data_q = [d12["minkowski"]["Q_sym"], d12["flrw"]["Q_sym"],
              d12["kasner_axisym"]["Q_sym"], d12["kasner_generic"]["Q_sym"]]
    bp = ax.boxplot(data_q, tick_labels=labels, patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#9ecae1", "#a1d99b", "#fdae6b", "#fc9272"]):
        patch.set_facecolor(col)
    ax.set_ylabel("Q_sym = 0.5 ln(λ₂λ₃/λ₄²)")
    ax.set_title("Intrinsic Q_sym at N=12,000 (M=40)")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[2]
    x = np.arange(3)
    w = 0.2
    for idx, (mkey, lbl, col) in enumerate([
        ("minkowski", "Minkowski", "#3182bd"),
        ("flrw", "FLRW", "#31a354"),
        ("kasner_axisym", "Kasner LRS", "#e6550d"),
        ("kasner_generic", "Kasner Gen.", "#de2d26"),
    ]):
        ax.bar(x + (idx - 1.5) * w, d12[mkey]["Tdiag_mean"], width=w, label=lbl, color=col)
    ax.axhline(1.0 / 3.0, color="k", linestyle="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(["T_xx", "T_yy", "T_zz"])
    ax.set_ylabel("Mean link direction tensor T_ii")
    ax.set_title("Rank-2 Link Quadrupole (N=12,000)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("kasner_scaling.png", dpi=160)
    plt.close()

    # ===== PLOT 2: KERR FRAME-DRAGGING =====
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    spins = [-0.7, 0.0, 0.7, 0.9]
    skeys = ["kerr_a-0.7", "schwarzschild_a0", "kerr_a0.7", "kerr_a0.9"]
    means_J = [np.mean(kd[k]["J_link"]) for k in skeys]
    stds_J = [np.std(kd[k]["J_link"], ddof=1) for k in skeys]
    ax.errorbar(spins, means_J, yerr=stds_J, fmt="o-", color="#08519c", lw=2, markersize=8, capsize=5, label="Kerr/Schw (±1σ)")
    ax.axhline(np.mean(kd["flrw"]["J_link"]), color="#31a354", linestyle="--", lw=1.8, label="FLRW control mean")
    ax.axhline(0.0, color="k", linestyle=":", lw=1.0)
    ax.set_xlabel("Kerr spin parameter a/M")
    ax.set_ylabel("J_link = ⟨(L−Lᵀ)·Δφ⟩ / (2|E_L|)")
    ax.set_title("Chiral Frame-Dragging Skew vs Spin (N=8,000)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    klabels = ["FLRW", "Schw.\n(a=0)", "Kerr\n(a=-0.7)", "Kerr\n(a=+0.7)", "Kerr\n(a=+0.9)"]
    kdata = [kd["flrw"]["alpha_FD"], kd["schwarzschild_a0"]["alpha_FD"],
             kd["kerr_a-0.7"]["alpha_FD"], kd["kerr_a0.7"]["alpha_FD"], kd["kerr_a0.9"]["alpha_FD"]]
    bp = ax.boxplot(kdata, tick_labels=klabels, patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#a1d99b", "#bdbdbd", "#9ecae1", "#fdae6b", "#fc9272"]):
        patch.set_facecolor(col)
    ax.axhline(0.0, color="k", linestyle=":", lw=1.0)
    ax.set_ylabel("α_FD = (N_+ − N_−) / (N_+ + N_−)")
    ax.set_title("Prograde−Retrograde Link Asymmetry (M=40)")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[2]
    obs_list = ["J_link", "C_z", "alpha_FD", "J_2chain"]
    t_a07 = [results["kerr_stats"][o]["a0.7_vs_schw"]["t_welch"] for o in obs_list]
    t_a09 = [results["kerr_stats"][o]["a0.9_vs_schw"]["t_welch"] for o in obs_list]
    t_leak = [abs(results["kerr_stats"][o]["schw_vs_flrw"]["t_welch"]) for o in obs_list]
    x = np.arange(len(obs_list))
    ax.bar(x - 0.25, t_a07, width=0.25, label="a=+0.7 vs Schw", color="#3182bd")
    ax.bar(x, t_a09, width=0.25, label="a=+0.9 vs Schw", color="#de2d26")
    ax.bar(x + 0.25, t_leak, width=0.25, label="|Schw vs FLRW leak|", color="#31a354")
    ax.axhline(5.0, color="k", linestyle="--", lw=1.0, label="5σ threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(obs_list)
    ax.set_ylabel("Welch t-statistic (σ)")
    ax.set_title("Kerr Chiral Observables Detection Significance")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("kerr_frame_dragging.png", dpi=160)
    plt.close()
    print("Saved kasner_scaling.png and kerr_frame_dragging.png", flush=True)

if __name__ == "__main__":
    main()
