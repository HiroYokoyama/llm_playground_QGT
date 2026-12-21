import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from probe_flrw_stats import sample_flrw_diamond, causal_and_hasse

def exact_min_cut(edges, n_nodes, A, B):
    """Exact edge-connectivity min-cut between node sets A and B."""
    S = n_nodes
    T = n_nodes + 1
    rows, cols, data = [], [], []
    INF = 1000
    for a in A:
        rows.append(S); cols.append(a); data.append(INF)
    for b in B:
        rows.append(b); cols.append(T); data.append(INF)
    for u, v in edges:
        rows.extend([u, v])
        cols.extend([v, u])
        data.extend([1, 1])
    graph = csr_matrix((data, (rows, cols)), shape=(n_nodes + 2, n_nodes + 2), dtype=np.int32)
    return int(maximum_flow(graph, S, T).flow_value)

def ols_resid(y, n1, n2):
    X = np.column_stack([np.ones_like(n1, dtype=float), n1.astype(float), n2.astype(float)])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta

def main():
    rng = np.random.default_rng(7)
    for N, Nb in [(12, 6), (16, 8)]:
        target_lo, target_hi = (5, 9) if N == 12 else (9, 13)
        M_per = 150
        A = list(range(Nb // 2))
        B = list(range(N - Nb // 2, N))

        data = {c: [] for c in ["minkowski", "matter", "radiation"]}
        # Exact window match
        for c in ["minkowski", "matter", "radiation"]:
            while len(data[c]) < M_per:
                eta, xyz, _ = sample_flrw_diamond(N, c, 0.85, rng)
                C, L = causal_and_hasse(eta, xyz)
                n1 = int(L.sum())
                if target_lo <= n1 <= target_hi:
                    n2 = int(C.sum())
                    edges = [(i, j) for i in range(N) for j in range(i + 1, N) if L[i, j] == 1]
                    mc = exact_min_cut(edges, N, A, B)
                    # Also spatial z-cut min-cut (split by z rank among bdry nodes)
                    z_order = np.argsort(xyz[A + B, 2])
                    bdry_all = A + B
                    Az = [bdry_all[i] for i in z_order[:Nb // 2]]
                    Bz = [bdry_all[i] for i in z_order[Nb // 2:]]
                    mcz = exact_min_cut(edges, N, Az, Bz)
                    # Also bulk-present vs bulk-absent / past-future link count crossing midpoint
                    n_cross = sum(1 for u, v in edges if u < N // 2 <= v)
                    data[c].append((n1, n2, mc, mcz, n_cross))

        print(f"\n=== N_sub={N}, N_bdry={Nb}, matched links [{target_lo},{target_hi}], M={M_per} ===")
        for metric_idx, name in [(2, "min_cut(past|fut)"), (3, "min_cut(spatial_z)"), (4, "n_cross(mid)")]:
            vals = {}
            all_y, all_n1, all_n2, all_g = [], [], [], []
            for gi, c in enumerate(["minkowski", "matter", "radiation"]):
                arr = np.array(data[c])
                vals[c] = arr[:, metric_idx]
                all_y.append(arr[:, metric_idx])
                all_n1.append(arr[:, 0])
                all_n2.append(arr[:, 1])
                all_g.append(np.full(len(arr), gi))
            y = np.concatenate(all_y)
            n1 = np.concatenate(all_n1)
            n2 = np.concatenate(all_n2)
            g = np.concatenate(all_g)
            r = ols_resid(y, n1, n2)
            t_rm, p_rm = stats.ttest_ind(r[g == 2], r[g == 0], equal_var=False)
            t_mm, p_mm = stats.ttest_ind(r[g == 1], r[g == 0], equal_var=False)
            t_mr, p_mr = stats.ttest_ind(r[g == 1], r[g == 2], equal_var=False)
            print(f"  {name:18s} | raw means: Mink={vals['minkowski'].mean():.3f} Mat={vals['matter'].mean():.3f} Rad={vals['radiation'].mean():.3f} | "
                  f"resid t(Rad-Mink)={t_rm:+.2f} (p={p_rm:.2e}), t(Mat-Mink)={t_mm:+.2f} (p={p_mm:.2e}), t(Mat-Rad)={t_mr:+.2f} (p={p_mr:.2e})")

if __name__ == "__main__":
    main()
