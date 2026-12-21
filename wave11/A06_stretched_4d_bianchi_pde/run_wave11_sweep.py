"""
Full Wave 11 Agent 6 parameter sweep:
- A_phi in {0.03, 0.05}
- omega * l_Pl^4 in {0.0, 0.01, 0.1, 1.0, 5.0}
- Stretched resolutions: N = 250 and N = 500
- Uniform baseline comparison at N = 250 for omega * l_Pl^4 in {0.1, 1.0}
Saves all results to wave11_results.json.
"""

from dataclasses import asdict
import json
import sys
import time
from wave11_solver import run_simulation


def fmt_row(r):
    return (
        f"A={r.a_phi:.2f} om={r.omega_l4:4.2f} N={r.n_grid:3d} | "
        f"{r.status:13s} stop=({r.stop_u:.3f},{r.stop_v:.3f}) | "
        f"trap={int(r.trapped_formed)}({r.trapped_cells:4d}) AH_r={r.ah_r:6.4f} | "
        f"r_min_tr={r.r_min_trapped:8.4e} | "
        f"rv_flip={int(r.bounce_rv_flip)}({r.bounce_rv_cells:3d}) ru_flip={int(r.bounce_ru_flip)}({r.bounce_ru_cells:3d}) | "
        f"K_max={r.k_max:9.3e} m_max={r.m_ms_max:.4f} | "
        f"Lam_max={r.lambda_eff_max:9.3e} G_min={r.geff_min:.4f} | "
        f"B_max={r.b_res_max:9.3e} B_p99={r.b_res_p99:9.3e} m_res={r.m_res_max:8.2e} | t={r.runtime_s:.1f}s"
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "n250"
    results_file = "wave11_results.json"
    try:
        with open(results_file, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = {"uniform_baseline": [], "n250": [], "n500": []}

    a_list = [0.03, 0.05]
    om_list = [0.0, 0.01, 0.1, 1.0, 5.0]

    if mode in ("n250", "all"):
        print("=== Uniform-Grid Baseline (N=250) ===")
        data["uniform_baseline"] = []
        for a in a_list:
            for om in [0.1, 1.0]:
                res = run_simulation(a_phi=a, omega_l4=om, n_grid=250, v_max=4.0, uniform=True)
                data["uniform_baseline"].append(asdict(res))
                print("[UNIF] " + fmt_row(res), flush=True)

        print("\n=== Stretched Grid Sweep (N=250) ===")
        data["n250"] = []
        for a in a_list:
            for om in om_list:
                res = run_simulation(a_phi=a, omega_l4=om, n_grid=250, v_max=4.0, uniform=False)
                data["n250"].append(asdict(res))
                print("[N250] " + fmt_row(res), flush=True)

        with open(results_file, "w") as f:
            json.dump(data, f, indent=2)

    if mode in ("n500", "all"):
        print("\n=== Stretched Grid Sweep (N=500) ===")
        data["n500"] = []
        for a in a_list:
            for om in om_list:
                res = run_simulation(a_phi=a, omega_l4=om, n_grid=500, v_max=4.0, uniform=False)
                data["n500"].append(asdict(res))
                print("[N500] " + fmt_row(res), flush=True)
                with open(results_file, "w") as f:
                    json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
