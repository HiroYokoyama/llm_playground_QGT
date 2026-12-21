"""Part 2: Experiment 1 Kasner (N=4000, M=30, K=15, eps=0.15) + Experiment 2 Myrheim-Meyer Weyl scaling."""
import json, time
import numpy as np
import run_wave13_agent4 as w

def causal_kasner_opt(xyz, H_pts, sin_t, cos_t, block=250):
    N = xyz.shape[0]
    n_theta = sin_t.shape[0]
    xy = xyz[:, :2]
    z = xyz[:, 2]
    C = np.zeros((N, N), dtype=np.float32)
    tol = np.float32(1e-6)
    mid = n_theta // 2
    check_order = [mid] + [m for m in range(1, n_theta - 1) if m != mid]
    H0 = H_pts[:, 0]
    HL = H_pts[:, -1]
    for i0 in range(0, N, block):
        i1 = min(i0 + block, N)
        j0 = i0
        dz = np.abs(z[None, j0:] - z[i0:i1, None])
        ok = dz <= (H0[None, j0:] - H0[i0:i1, None]) + tol
        rows = np.arange(i1 - i0)[:, None] + i0
        cols = np.arange(N - j0)[None, :] + j0
        ok &= cols > rows
        if not np.any(ok):
            continue
        rr, cc = np.nonzero(ok)
        dx = xy[i0 + rr, 0] - xy[j0 + cc, 0]
        dy = xy[i0 + rr, 1] - xy[j0 + cc, 1]
        r_sub = np.sqrt(dx * dx + dy * dy)
        z_sub = dz[rr, cc]
        keep = r_sub <= (HL[j0 + cc] - HL[i0 + rr]) + tol
        if not np.any(keep):
            continue
        rr, cc, r_sub, z_sub = rr[keep], cc[keep], r_sub[keep], z_sub[keep]
        for m in check_order:
            lhs = r_sub * sin_t[m] + z_sub * cos_t[m]
            rhs = (H_pts[j0 + cc, m] - H_pts[i0 + rr, m]) + tol
            keep = lhs <= rhs
            if not np.any(keep):
                rr = rr[:0]
                break
            if not np.all(keep):
                rr, cc, r_sub, z_sub = rr[keep], cc[keep], r_sub[keep], z_sub[keep]
        if rr.size > 0:
            C[i0 + rr, j0 + cc] = 1.0
    return C

def main():
    t0 = time.time()
    rng = np.random.default_rng(2026122102)
    N, M, K_split, eps, tau, t_c = 4000, 30, 15, 0.15, 1.0, 0.70
    ev_lo, ev_hi = 0.10, 0.45

    ks_b2 = w.kasner_diamond_setup(t_c - tau / 2.0, t_c + tau / 2.0, n_t=2001, n_theta=24, n_z=96)
    rho_ks = N / ks_b2["V"]
    ker = w.f4_kernel(N, eps)

    res_k = {"ts_K": [], "rb_inf": [], "r_ord": [], "n_eval": []}
    for i in range(M):
        tK, xyzK, H_pts = w.sprinkle_kasner_diamond(rng, N, ks_b2)
        CK = causal_kasner_opt(xyzK, H_pts, ks_b2["sin_t"], ks_b2["cos_t"])
        maskK = (tK >= t_c + ev_lo) & (tK <= t_c + ev_hi)
        idxK = np.flatnonzero(maskK)
        res_k["r_ord"].append(2.0 * float(CK.sum()) / (N * (N - 1)))
        res_k["n_eval"].append(int(idxK.size))
        res_k["rb_inf"].append(float(w.bd_rao_blackwell_inf(CK, rho_ks, eps, idxK, ker)))
        res_k["ts_K"].append(float(w.bd_thinsplit_K(rng, CK, rho_ks, eps, maskK, K=K_split)))
        if (i + 1) % 5 == 0 or i == 0:
            print(f"[Part2-E1] {i+1}/{M} ({time.time()-t0:.1f}s)", flush=True)

    # Experiment 2: Artifact-free Myrheim-Meyer O(tau^4 K) scaling
    N_mm, M_mm = 2000, 20
    V_mink = float(np.pi * (tau ** 4) / 24.0)
    r_mink_mm = []
    for i in range(M_mm):
        tM, xyzM = w.sprinkle_minkowski_diamond(rng, N_mm, tau)
        CM = w.causal_matrix_flat_fast(tM, xyzM)
        r_mink_mm.append(2.0 * float(CM.sum()) / (N_mm * (N_mm - 1)))

    mm_regimes = []
    for tc in [1.50, 1.00, 0.70, 0.55]:
        ks = w.kasner_diamond_setup(tc - tau / 2.0, tc + tau / 2.0, n_t=2001, n_theta=24, n_z=96)
        r_vals = []
        for i in range(M_mm):
            tK, xyzK, H_pts = w.sprinkle_kasner_diamond(rng, N_mm, ks)
            CK = causal_kasner_opt(xyzK, H_pts, ks["sin_t"], ks["cos_t"])
            r_vals.append(2.0 * float(CK.sum()) / (N_mm * (N_mm - 1)))
        mm_regimes.append({
            "t_c": tc, "t_p": ks["t_p"], "t_q": ks["t_q"],
            "V_kasner": ks["V"], "V_ratio": ks["V"] / V_mink,
            "K_tc": ks["K_tc"], "K_avg": ks["K_avg"],
            "r_vals": r_vals,
        })
        print(f"[Part2-E2] tc={tc:.2f} K(tc)={ks['K_tc']:.3f} <K>={ks['K_avg']:.3f} r={np.mean(r_vals):.6f} ({time.time()-t0:.1f}s)", flush=True)

    out = {
        "kasner_b2": {"t_c": t_c, "t_p": ks_b2["t_p"], "t_q": ks_b2["t_q"], "V_kasner": ks_b2["V"], "K_tc": ks_b2["K_tc"], "K_avg": ks_b2["K_avg"]},
        "results_k": res_k,
        "mm": {"N_mm": N_mm, "M_mm": M_mm, "r_mink_mm": r_mink_mm, "regimes": mm_regimes},
        "runtime_s": time.time() - t0,
    }
    with open("part2_kasner.json", "w") as f:
        json.dump(out, f)
    print(f"[Part2] Done in {out['runtime_s']:.1f}s", flush=True)

if __name__ == "__main__":
    main()
