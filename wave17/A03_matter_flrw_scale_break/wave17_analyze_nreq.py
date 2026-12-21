"""
Wave 17 Agent 3: Comprehensive Cross-Run Analysis & Minimum N_req (5-sigma) Quantification.
"""
import json
import numpy as np
from scipy import stats


EPS_LIST = (0.015, 0.025, 0.040)
THRESHOLDS = (50, 100, 200, 300, 400, 600, 800, 1000)


def welch(a, b):
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    na, nb = len(a), len(b)
    diff = ma - mb
    se = float(np.sqrt(va / na + vb / nb))
    t = diff / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    p_t = float(2.0 * stats.t.sf(abs(t), df))
    p_z = float(2.0 * stats.norm.sf(abs(t)))
    sd_pool_pair = float(np.sqrt(va + vb))
    return {
        "mean_a": ma, "sd_a": float(np.sqrt(va)), "se_a": float(np.sqrt(va / na)), "n_a": na,
        "mean_b": mb, "sd_b": float(np.sqrt(vb)), "se_b": float(np.sqrt(vb / nb)), "n_b": nb,
        "diff": diff, "se_diff": se, "sd_pair": sd_pool_pair,
        "t": float(t), "df": float(df), "p_t": p_t, "p_z": p_z,
    }


def load_run(tag):
    mat = np.load(f"wave17_{tag}_matter.npz")
    rad = np.load(f"wave17_{tag}_radiation.npz")
    mk = np.load(f"wave17_{tag}_minkowski.npz")
    return mat, rad, mk


def main():
    runs = [
        ("N6000_f65", 6000, 0.65),
        ("N6000_f75", 6000, 0.75),
        ("N8000_f75", 8000, 0.75),
    ]

    # 1. Print full focused tables at th=400 and th=600 (and 200, 800 for context)
    print("=== FOCUSED DEEP-INTERIOR COMPARISON (th in {200, 400, 600, 800}) ===")
    records = {}
    for tag, N, f in runs:
        mat, rad, mk = load_run(tag)
        records[tag] = {"N": N, "f": f, "M": len(mat["R_bd"]), "data": {}}
        print(f"\n*** {tag} (N={N}, f={f:.2f}, M={len(mat['R_bd'])}, tau={float(mat['tau']):.5f}) ***")
        print(f"{'eps':>5} {'th':>4} | {'n_mat':>6} {'<R_t>':>6} | {'Mat±SE (SD)':>18} {'rec':>5} | {'Rad±SE':>12} | {'Mink±SE':>12} | {'M-Mk t(p)':>16} | {'M-R t(p)':>16} | {'R-Mk t(p)':>16} | {'Mreq(5s)':>8}")
        for ei, eps in enumerate(EPS_LIST):
            for th in (200, 400, 600, 800):
                ti = THRESHOLDS.index(th)
                rt = float(np.nanmean(mat["R_true"][:, ti]))
                nb_m = float(np.mean(mat["n_bulk"][:, ti]))
                w_mm = welch(mat["R_bd"][:, ei, ti], mk["R_bd"][:, ei, ti])
                w_mr = welch(mat["R_bd"][:, ei, ti], rad["R_bd"][:, ei, ti])
                w_rm = welch(rad["R_bd"][:, ei, ti], mk["R_bd"][:, ei, ti])
                rec = w_mm["mean_a"] / rt
                # Exact M_req per ensemble for 5-sigma Welch z vs Minkowski
                m_req = (5.0 * w_mm["sd_pair"] / w_mm["diff"]) ** 2 if w_mm["diff"] > 0 else np.inf
                print(
                    f"{eps:>5.3f} {th:>4} | {nb_m:>6.1f} {rt:>6.3f} | "
                    f"{w_mm['mean_a']:>+6.2f}±{w_mm['se_a']:<4.2f} ({w_mm['sd_a']:>4.2f}) {rec:>5.2f} | "
                    f"{w_rm['mean_a']:>+6.2f}±{w_rm['se_a']:<4.2f} | "
                    f"{w_mm['mean_b']:>+6.2f}±{w_mm['se_b']:<4.2f} | "
                    f"{w_mm['t']:>+5.2f}({w_mm['p_t']:.4g}) | "
                    f"{w_mr['t']:>+5.2f}({w_mr['p_t']:.4g}) | "
                    f"{w_rm['t']:>+5.2f}({w_rm['p_t']:.4g}) | "
                    f"{m_req:>8.1f}"
                )
                records[tag]["data"][(eps, th)] = {
                    "n_bulk_mat": nb_m,
                    "R_true": rt,
                    "M_Mk": w_mm,
                    "M_R": w_mr,
                    "R_Mk": w_rm,
                    "rec_raw": rec,
                    "rec_diff": w_mm["diff"] / rt,
                    "M_req_5s": m_req,
                }

    # 2. Exact minimum N_req for >= 5-sigma Matter-FLRW recovery at f=0.75, past_count >= 400 (and >= 600)
    print("\n=== MINIMUM N_req FOR >= 5-SIGMA MATTER-FLRW RECOVERY (f=0.75, M=40 per ensemble) ===")
    print("Note: Compares conservative theoretical scaling (SNR ~ N^0.5 at fixed M) vs empirical SD(N) scaling between N=6000 and N=8000.")
    nreq_table = []
    for th in (400, 600):
        for eps in EPS_LIST:
            r6 = records["N6000_f75"]["data"][(eps, th)]
            r8 = records["N8000_f75"]["data"][(eps, th)]
            # Normalized z at M=40 per ensemble
            z6_40 = r6["M_Mk"]["diff"] / (r6["M_Mk"]["sd_pair"] / np.sqrt(40.0))
            z8_40 = r8["M_Mk"]["diff"] / (r8["M_Mk"]["sd_pair"] / np.sqrt(40.0))

            # Single-realization SNR_1 = diff / sd_pair
            snr6 = r6["M_Mk"]["diff"] / r6["M_Mk"]["sd_pair"]
            snr8 = r8["M_Mk"]["diff"] / r8["M_Mk"]["sd_pair"]

            # Empirical SD power-law exponent alpha: SD_pair ~ N^(-alpha)
            alpha_sd = -np.log(r8["M_Mk"]["sd_pair"] / r6["M_Mk"]["sd_pair"]) / np.log(8000.0 / 6000.0)
            # Standard theoretical 4D BD scaling at fixed f, eps, full interior: SD ~ N^(-0.5) => N_req = N0 * (5 / z0)^2
            # Also check using diff_true = <R_true>_bulk (exact signal) vs observed diff
            N_req_cons_6 = 6000.0 * (5.0 / z6_40) ** 2
            N_req_cons_8 = 8000.0 * (5.0 / z8_40) ** 2
            # Using empirical alpha_sd (if positive)
            if alpha_sd > 0.05:
                N_req_emp_8 = 8000.0 * (5.0 / z8_40) ** (1.0 / alpha_sd)
            else:
                N_req_emp_8 = np.inf

            # Using theoretical pure-signal SNR (Minkowski centered at 0, signal = <R_true>_bulk)
            z8_true_40 = r8["R_true"] / (r8["M_Mk"]["sd_pair"] / np.sqrt(40.0))
            N_req_ideal_8 = 8000.0 * (5.0 / z8_true_40) ** 2

            # Combined variance-weighted M_req for 5-sigma (at fixed N=8000)
            m_req_8 = (5.0 / snr8) ** 2

            # Radiation-FLRW null purity flag at N=8000
            rm_t8 = r8["R_Mk"]["t"]
            null_ok = abs(rm_t8) < 2.0

            print(
                f"th={th:>3}, eps={eps:.3f} | "
                f"z6@M40={z6_40:+.2f}, z8@M40={z8_40:+.2f} | "
                f"SD6={r6['M_Mk']['sd_pair']:.2f}, SD8={r8['M_Mk']['sd_pair']:.2f} (alpha={alpha_sd:.2f}) | "
                f"Nreq(N^-0.5,M=40)={N_req_cons_8:>7.0f} | "
                f"Nreq(emp,M=40)={N_req_emp_8:>7.0f} | "
                f"Nreq(ideal R_t,M=40)={N_req_ideal_8:>7.0f} | "
                f"Mreq@N8k={m_req_8:>5.1f} | "
                f"Null(R-Mk t={rm_t8:+.2f}): {'PASS' if null_ok else 'FAIL'}"
            )
            nreq_table.append({
                "th": th, "eps": eps,
                "z6_M40": z6_40, "z8_M40": z8_40,
                "sd6_pair": r6["M_Mk"]["sd_pair"], "sd8_pair": r8["M_Mk"]["sd_pair"],
                "alpha_sd": alpha_sd,
                "N_req_cons_from_6000": N_req_cons_6,
                "N_req_cons_from_8000": N_req_cons_8,
                "N_req_emp_from_8000": N_req_emp_8,
                "N_req_ideal_Rt_from_8000": N_req_ideal_8,
                "M_req_at_8000": m_req_8,
                "R_Mk_t_8000": rm_t8,
                "null_purity_pass": bool(null_ok),
            })

    with open("wave17_nreq_summary.json", "w") as fp:
        json.dump({"nreq_table": nreq_table}, fp, indent=2)
    print("\nSaved wave17_nreq_summary.json")


if __name__ == "__main__":
    main()
