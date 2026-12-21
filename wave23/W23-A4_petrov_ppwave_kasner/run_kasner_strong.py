import json, os, sys, time
import numpy as np
from run_wave23_stress_test import (
    KasnerDiamond, compute_triplet_observables, load_ckpt_path,
    welch_test, joint_residualize_welch, WAVE22_DIR, HERE
)

def run_strong(name, p, t0=1.40, tau=2.40, N=3000, M=40, seed_base=24500000):
    ckpt = os.path.join(HERE, f"ckpt_{name}_N{N}.jsonl")
    done = {}
    if os.path.exists(ckpt):
        for line in open(ckpt):
            if line.strip():
                r = json.loads(line)
                done[int(r["m"])] = r
    model = KasnerDiamond(p=p, tau=tau, t0=t0)
    E = np.array([-pi * (1.0 - pi) / (t0 * t0) for pi in p])
    K = 8.0 * float(np.sum(E * E))
    print(f"INIT {name} p={p} t0={t0} t=[{t0-tau/2:.2f},{t0+tau/2:.2f}] E(t0)={np.round(E,3)} K(t0)={K:.3f}", flush=True)
    t_start = time.time()
    with open(ckpt, "a") as f:
        for m in range(M):
            if m in done:
                continue
            rng = np.random.default_rng(seed_base + m)
            pts = model.sample_diamond(N, rng)
            C = model.build_causal_matrix(pts)
            obs = compute_triplet_observables(C, k_eig=6, tol=1e-6)
            rec = {"m": m, "geom": name, "N": N, **obs}
            done[m] = rec
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (m + 1) % 10 == 0 or m == M - 1:
                el = time.time() - t_start
                print(f"  [{name}] m={m+1}/{M} ({el:.1f}s)", flush=True)
    return [done[k] for k in sorted(done.keys())]

if __name__ == "__main__":
    d_rows = run_strong("kasner_D_t140", (-1/3, 2/3, 2/3), t0=1.40, seed_base=24500000)
    i_rows = run_strong("kasner_I_t140", (-2/7, 3/7, 6/7), t0=1.40, seed_base=24600000)
    ref = load_ckpt_path(os.path.join(WAVE22_DIR, "ckpt_minkowski_N3000.jsonl"))
    def col(r, k): return np.array([x[k] for x in r], dtype=np.float64)
    def cov(r): return np.column_stack([col(r, "n_links"), col(r, "r_global"), col(r, "a_mid")])
    print("\n=== STRONG KASNER (t0=1.40, t=[0.20,2.60], N=3000, M=40) vs Minkowski ===")
    for name, rows in [("kasner_D_t140", d_rows), ("kasner_I_t140", i_rows)]:
        print(f"  {name}: n_links={col(rows,'n_links').mean():.1f} r_glob={col(rows,'r_global').mean():.4f} a_mid={col(rows,'a_mid').mean():.1f} l2={col(rows,'l2').mean():.2f} l3={col(rows,'l3').mean():.2f} l4={col(rows,'l4').mean():.2f}")
        for k in ["Q_24", "Q_34", "Q_sym", "Q_23", "spec_sym_l1_l3"]:
            tr, pr, dr = welch_test(col(rows, k), col(ref, k))
            tj, pj, dj = joint_residualize_welch(col(rows, k), col(ref, k), cov(rows), cov(ref))
            print(f"    {k:14s}: raw={dr:+.5f} (t={tr:+.2f}, p={pr:.2e}) | jnt={dj:+.5f} (t={tj:+.2f}, p={pj:.2e})")
