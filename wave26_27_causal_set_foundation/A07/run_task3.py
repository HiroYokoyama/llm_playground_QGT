import subprocess
import os
import json
import csv
import numpy as np
from scipy.stats import skew, kurtosis

OUT_DIR = "results_task3"
os.makedirs(OUT_DIR, exist_ok=True)

BETA_C_MAP = {24: 9.352, 36: 5.470, 48: 3.925, 64: 2.895}

def load_pt_hist(path):
    """Return list of (beta, samples_array) from PT hist CSV."""
    data = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 20:
                continue
            b = float(parts[0])
            arr = np.array([float(x) for x in parts[1:]], dtype=float)
            data.append((b, arr))
    return data

def main():
    subprocess.run(["gcc", "-O3", "-march=native", "sample_uniform_S.c", "-lm", "-o", "sample_uniform_S"], check=True)

    Ns = [24, 36, 48, 64]
    eps = 0.10
    M = 200000

    summary = {"eps": eps, "M_uniform": M, "uniform_sign": {}, "wick_rotation": {}, "optimal_contour": {}}

    print("=== TASK 3A: EXACT LORENTZIAN AVERAGE PHASE FACTOR (theta=0, M=200k i.i.d.) ===")
    var0_list = []
    b01_list = []
    b01_gauss_list = []
    ratio_list = []

    for N in Ns:
        out_f = os.path.join(OUT_DIR, f"unif_N{N}_e0.10.txt")
        if not os.path.exists(out_f):
            subprocess.run(["./sample_uniform_S", str(N), f"{eps:.6f}", str(M), str(50000 + N), out_f], check=True)
        S = np.loadtxt(out_f)
        mS = float(np.mean(S))
        vS = float(np.var(S))
        stdS = float(np.std(S))
        sk = float(skew(S))
        ku = float(kurtosis(S, fisher=True))  # excess kurtosis

        bc = BETA_C_MAP[N]
        betas = np.linspace(0.0, bc * 1.15, 250)
        # Vectorized chunked evaluation of |<exp(i beta S)>_0|
        abs_phase = np.zeros_like(betas)
        for i, b in enumerate(betas):
            z = np.mean(np.exp(1j * b * S))
            abs_phase[i] = abs(z)
        gauss_phase = np.exp(-0.5 * betas * betas * vS)

        # First beta where |<exp(i*beta*S)>_0| < 0.01 (and Gaussian prediction)
        # Also note MC noise floor: 1/sqrt(M) = 0.00224
        idx_01 = np.where(abs_phase < 0.01)[0]
        b01 = float(betas[idx_01[0]]) if len(idx_01) > 0 else float("nan")
        b01_g = float(np.sqrt(2.0 * np.log(100.0) / vS))
        ratio_bc = b01 / bc if not np.isnan(b01) else float("nan")

        # Value at beta_c
        z_bc = np.mean(np.exp(1j * bc * S))
        ph_bc = float(abs(z_bc))
        ph_bc_gauss = float(np.exp(-0.5 * bc * bc * vS))

        # Check at half beta_c
        z_half = np.mean(np.exp(1j * 0.5 * bc * S))
        ph_half = float(abs(z_half))

        # Check max relative error of Gaussian approximation while abs_phase > 0.05
        mask = abs_phase > 0.05
        max_gauss_err = float(np.max(np.abs(abs_phase[mask] - gauss_phase[mask]))) if np.any(mask) else float("nan")

        var0_list.append(vS)
        b01_list.append(b01)
        b01_gauss_list.append(b01_g)
        ratio_list.append(ratio_bc)

        summary["uniform_sign"][str(N)] = {
            "N": N,
            "beta_c": bc,
            "S_mean_0": mS,
            "S_var_0": vS,
            "S_std_0": stdS,
            "skew_0": sk,
            "excess_kurt_0": ku,
            "beta_001_emp": b01,
            "beta_001_gauss": b01_g,
            "beta_001_over_beta_c": ratio_bc,
            "abs_phase_at_0.5bc": ph_half,
            "abs_phase_at_bc_emp": ph_bc,
            "abs_phase_at_bc_gauss": ph_bc_gauss,
            "mc_noise_floor": float(1.0 / np.sqrt(M)),
            "max_gauss_err_gt005": max_gauss_err,
        }
        print(f"N={N:2d} | S0={mS:.3f}±{stdS:.3f} (var={vS:.3f}, sk={sk:.2f}, exK={ku:.2f}) | "
              f"beta_0.01={b01:.3f} (gauss={b01_g:.3f}) vs bc={bc:.3f} -> ratio={ratio_bc:.3f} | "
              f"|<e^ibcS>|={ph_bc:.5f} (gauss={ph_bc_gauss:.2e}) | max_g_err={max_gauss_err:.4f}")

    # Power-law fits
    logN = np.log(np.array(Ns, dtype=float))
    p_var = float(np.polyfit(logN, np.log(var0_list), 1)[0])
    p_b01 = float(np.polyfit(logN, np.log(b01_gauss_list), 1)[0])
    p_bc = float(np.polyfit(logN, np.log([BETA_C_MAP[n] for n in Ns]), 1)[0])
    p_ratio = p_b01 - p_bc

    summary["scaling"] = {
        "var_S0_exp": p_var,
        "beta_001_gauss_exp": p_b01,
        "beta_c_exp": p_bc,
        "beta_001_over_bc_exp": p_ratio,
        "note": "Since beta_001 ~ N^(-var_exp/2) and beta_c ~ N^(p_bc), ratio beta_001/beta_c scales as N^(p_ratio)."
    }
    print(f"\nSCALING: Var_0(S) ~ N^({p_var:+.3f}) | beta_0.01 ~ N^({p_b01:+.3f}) | "
          f"beta_c ~ N^({p_bc:+.3f}) | beta_0.01/beta_c ~ N^({p_ratio:+.3f})")

    # === TASK 3B: WICK ROTATION / COMPLEXIFIED BETA (beta = beta_R + i*beta_I) ===
    print("\n=== TASK 3B: WICK ROTATION & REWEIGHTED SIGN FACTOR AT |beta| = beta_c(N) ===")
    for N in Ns:
        bc = BETA_C_MAP[N]
        hist_path = os.path.join("results_task1", f"hist_fixed_e0.10_N{N}_e0.1000.csv")
        pt_data = load_pt_hist(hist_path)
        if not pt_data:
            print(f"Missing PT hist for N={N}")
            continue
        # Also include beta_I=0 uniform samples
        unif_S = np.loadtxt(os.path.join(OUT_DIR, f"unif_N{N}_e0.10.txt"))

        # Evaluate Wick-rotation angle theta in [0, pi/2] at |beta| = beta_c(N)
        # Note: beta_I = bc * sin(theta), beta_R = bc * cos(theta)
        # Reweighting from nearest PT replica beta_ref using w(S) = exp(-(beta_I - beta_ref)*S)
        thetas_deg = [0, 15, 30, 45, 60, 70, 75, 80, 82, 85, 87, 89, 90]
        wick_rows = []
        for th_d in thetas_deg:
            th = np.deg2rad(th_d)
            bI = bc * np.sin(th)
            bR = bc * np.cos(th)
            if th_d == 0:
                S_ref = unif_S
                b_ref = 0.0
            else:
                # Choose nearest beta_ref in PT data (or beta=0 if bI < min_pt/2)
                b_min_pt = min(b for b, _ in pt_data)
                if bI < b_min_pt * 0.5:
                    S_ref = unif_S
                    b_ref = 0.0
                else:
                    b_ref, S_ref = min(pt_data, key=lambda x: abs(x[0] - bI))

            # Log-sum-exp safe reweighting
            logw = -(bI - b_ref) * S_ref
            logw -= np.max(logw)
            w = np.exp(logw)
            w /= np.sum(w)
            ess = float(1.0 / np.sum(w * w))
            var_I = float(np.sum(w * (S_ref - np.sum(w * S_ref)) ** 2))
            z = np.sum(w * np.exp(1j * bR * S_ref))
            abs_ph = float(abs(z))
            ph_gauss = float(np.exp(-0.5 * bR * bR * var_I))
            wick_rows.append({
                "theta_deg": th_d,
                "beta_I": float(bI),
                "beta_R": float(bR),
                "beta_ref": float(b_ref),
                "ESS": ess,
                "var_S_at_bI": var_I,
                "abs_phase_emp": abs_ph,
                "abs_phase_gauss": ph_gauss,
                "accessible_gt_001": bool(abs_ph > 0.01 and ess > 100),
            })

        # Find minimum theta (from Gaussian model & empirical) where |phase| > 0.01
        acc_emp = [r["theta_deg"] for r in wick_rows if r["accessible_gt_001"]]
        th_min_emp = min(acc_emp) if acc_emp else 90
        # Also compute exact contour-shift test: for fixed beta_R = bc, maximize |<e^{i bR S}>_{bI}| over PT replicas
        best_bI = None
        best_ph = -1.0
        contour_scan = []
        for b_ref, S_ref in pt_data:
            vI = float(np.var(S_ref))
            z = np.mean(np.exp(1j * bc * S_ref))
            ph = float(abs(z))
            ph_g = float(np.exp(-0.5 * bc * bc * vI))
            contour_scan.append({
                "beta_I": float(b_ref),
                "var_S": vI,
                "abs_phase_emp": ph,
                "abs_phase_gauss": ph_g,
            })
            if ph_g > best_ph:
                best_ph = ph_g
                best_bI = b_ref

        summary["wick_rotation"][str(N)] = wick_rows
        summary["optimal_contour"][str(N)] = {
            "beta_R_fixed": bc,
            "best_beta_I_gauss": float(best_bI),
            "best_abs_phase_gauss_at_bc": float(best_ph),
            "min_theta_deg_emp": th_min_emp,
            "min_theta_over_90": th_min_emp / 90.0,
            "max_var_S_PT": max(r["var_S"] for r in contour_scan),
            "min_var_S_PT": min(r["var_S"] for r in contour_scan),
        }

        print(f"N={N:2d} (bc={bc:.3f}) | min_theta(emp, |ph|>0.01) = {th_min_emp}° | "
              f"best shifted contour at bR=bc: bI*={best_bI:.2f}, max_gauss_ph={best_ph:.2e}")
        for r in wick_rows:
            if r["theta_deg"] in [0, 45, 60, 75, 80, 85, 87, 89, 90]:
                print(f"   theta={r['theta_deg']:2d}° (bR={r['beta_R']:.2f}, bI={r['beta_I']:.2f}) | "
                      f"var={r['var_S_at_bI']:.3f} ESS={r['ESS']:.0f} | "
                      f"|ph|_emp={r['abs_phase_emp']:.5f} |ph|_g={r['abs_phase_gauss']:.2e}")

    # Save JSON and CSV
    with open(os.path.join(OUT_DIR, "task3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(OUT_DIR, "task3_uniform_sign.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "beta_c", "S_mean_0", "S_var_0", "S_std_0", "skew_0", "excess_kurt_0",
                    "beta_001_emp", "beta_001_gauss", "beta_001_over_beta_c",
                    "abs_phase_at_0.5bc", "abs_phase_at_bc_emp", "abs_phase_at_bc_gauss"])
        for N in Ns:
            r = summary["uniform_sign"][str(N)]
            w.writerow([r["N"], r["beta_c"], f"{r['S_mean_0']:.5f}", f"{r['S_var_0']:.5f}",
                        f"{r['S_std_0']:.5f}", f"{r['skew_0']:.4f}", f"{r['excess_kurt_0']:.4f}",
                        f"{r['beta_001_emp']:.4f}", f"{r['beta_001_gauss']:.4f}",
                        f"{r['beta_001_over_beta_c']:.4f}", f"{r['abs_phase_at_0.5bc']:.5f}",
                        f"{r['abs_phase_at_bc_emp']:.5f}", f"{r['abs_phase_at_bc_gauss']:.3e}"])

    with open(os.path.join(OUT_DIR, "task3_wick_rotation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "theta_deg", "beta_R", "beta_I", "ESS", "var_S_at_bI",
                    "abs_phase_emp", "abs_phase_gauss", "accessible_gt_001"])
        for N in Ns:
            for r in summary["wick_rotation"][str(N)]:
                w.writerow([N, r["theta_deg"], f"{r['beta_R']:.4f}", f"{r['beta_I']:.4f}",
                            f"{r['ESS']:.1f}", f"{r['var_S_at_bI']:.4f}",
                            f"{r['abs_phase_emp']:.6f}", f"{r['abs_phase_gauss']:.3e}",
                            int(r["accessible_gt_001"])])

if __name__ == "__main__":
    main()
