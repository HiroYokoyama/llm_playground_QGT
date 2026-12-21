#!/usr/bin/env python3
"""
Cross-check: Uniform partial-SWAP greybody scattering gate
  U = cos(theta) I + i sin(theta) SWAP, cos^2(theta) = eta_back
on chi=2, N=12 (dim=4,096, 24 seeds) to verify invariance of trends.
"""
import json
import numpy as np
from w18_a8_greybody_tn import (
    partial_swap_unitary, apply_two_site_gate, apply_brickwork_layer,
    von_neumann_entropy_bits
)

def main():
    chi, N = 2, 12
    dim = chi ** N
    n_seeds = 24
    eta_values = [0.0, 0.05, 0.15, 0.30]
    out = {}
    for eta in eta_values:
        U_ps = partial_swap_unitary(chi, eta)
        S_rad_all = np.zeros((n_seeds, N + 1))
        t_cents = []
        bek_v = 0
        bek_c = 0
        max_pur = 0.0
        for s in range(n_seeds):
            rng = np.random.default_rng(5000 + s)
            psi = np.zeros(dim, dtype=np.complex128)
            idx = 0
            for _ in range(N):
                idx = idx * chi + int(rng.integers(0, chi))
            psi[idx] = 1.0
            bh = list(range(N))
            rad = []
            psi = apply_brickwork_layer(psi, bh, chi, N, rng, n_layers=2)
            for step in range(1, N + 1):
                h = bh[-1]
                if len(bh) >= 2:
                    psi = apply_two_site_gate(psi, U_ps, bh[-2], h, chi, N)
                rad.append(h)
                bh = bh[:-1]
                if len(bh) >= 2:
                    psi = apply_brickwork_layer(psi, bh, chi, N, rng, n_layers=2)
                max_pur = max(max_pur, abs(float(np.vdot(psi, psi).real) - 1.0))
                sr = von_neumann_entropy_bits(psi, rad, chi, N)
                S_rad_all[s, step] = sr
                S_BH = len(bh) * np.log2(chi)
                bek_c += 1
                if sr > S_BH + 1e-10:
                    bek_v += 1
            sr_arr = S_rad_all[s]
            ts = np.arange(N + 1, dtype=float)
            w = sr_arr ** 2
            t_cents.append(float(np.sum(ts * w) / np.sum(w)))
        mS = np.mean(S_rad_all, axis=0)
        out[str(eta)] = {
            "eta_back": eta,
            "peak_S_rad_bits": round(float(np.max(mS)), 6),
            "t_page_centroid": round(float(np.mean(t_cents)), 4),
            "early_flux_bits_per_step": round(float(mS[N // 2] / (N // 2)), 6),
            "bek_violations": bek_v,
            "bek_checks": bek_c,
            "max_purity_err": float(f"{max_pur:.3e}"),
        }
    t0 = out["0.0"]["t_page_centroid"]
    f0 = out["0.0"]["early_flux_bits_per_step"]
    for v in out.values():
        v["delta_t_page"] = round(v["t_page_centroid"] - t0, 4)
        v["flux_ratio"] = round(v["early_flux_bits_per_step"] / f0, 4)
    with open("w18_a8_pswap_crosscheck.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"{'eta':>5} {'S_peak':>8} {'t_cent':>8} {'dt_cent':>8} {'flux':>8} {'f_ratio':>8} {'bek':>8} {'pur_err':>10}")
    for v in out.values():
        print(f"{v['eta_back']:>5.2f} {v['peak_S_rad_bits']:>8.4f} {v['t_page_centroid']:>8.4f} {v['delta_t_page']:>+8.4f} {v['early_flux_bits_per_step']:>8.4f} {v['flux_ratio']:>8.4f} {v['bek_violations']:>2}/{v['bek_checks']:<5} {v['max_purity_err']:>10.2e}")

if __name__ == "__main__":
    main()
