import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

def volume_ds4_diamond(eta0, eta1):
    """Exact proper 4-volume of flat-slicing dS_4 (H=1) causal diamond eta in [eta0, eta1], eta1 < 0."""
    # Split at midpoint eta_m = (eta0 + eta1)/2
    # Integrate (4*pi/3) * r_max(eta)^3 / eta^4 d(eta) numerically via high-order Gauss-Legendre
    eta_m = 0.5 * (eta0 + eta1)
    xs, ws = np.polynomial.legendre.leggauss(128)
    # Left half: [eta0, eta_m], r_max = eta - eta0
    eL = 0.5 * (eta_m - eta0) * xs + 0.5 * (eta_m + eta0)
    wL = 0.5 * (eta_m - eta0) * ws
    vL = np.sum(wL * (4.0 * np.pi / 3.0) * ((eL - eta0) ** 3) / (eL ** 4))
    # Right half: [eta_m, eta1], r_max = eta1 - eta
    eR = 0.5 * (eta1 - eta_m) * xs + 0.5 * (eta1 + eta_m)
    wR = 0.5 * (eta1 - eta_m) * ws
    vR = np.sum(wR * (4.0 * np.pi / 3.0) * ((eta1 - eR) ** 3) / (eR ** 4))
    return vL + vR

def sprinkle_ds4(n, eta0, eta1, rng):
    """Sprinkle n points uniformly w.r.t. proper 4-volume in dS_4 (H=1) diamond [eta0, eta1]."""
    # Build inverse CDF on fine grid for eta
    eta_grid = np.linspace(eta0, eta1, 4096)
    r_max = np.minimum(eta_grid - eta0, eta1 - eta_grid)
    pdf = (r_max ** 3) / (eta_grid ** 4)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(eta_grid))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    u = rng.random(n)
    eta = np.interp(u, cdf, eta_grid)
    rm = np.minimum(eta - eta0, eta1 - eta)
    # Uniform in 3-ball of radius rm
    r = rm * (rng.random(n) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(n) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th ** 2))
    phi = 2.0 * np.pi * rng.random(n)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    order = np.argsort(eta)
    return np.column_stack([eta[order], x[order], y[order], z[order]])

def sprinkle_mink4(n, T, rng):
    """Sprinkle n points uniformly in 4D Minkowski causal diamond t in [0, T]."""
    t_grid = np.linspace(0.0, T, 4096)
    r_max = np.minimum(t_grid, T - t_grid)
    pdf = r_max ** 3
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(t_grid))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    u = rng.random(n)
    t = np.interp(u, cdf, t_grid)
    rm = np.minimum(t, T - t)
    r = rm * (rng.random(n) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(n) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th ** 2))
    phi = 2.0 * np.pi * rng.random(n)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    order = np.argsort(t)
    return np.column_stack([t[order], x[order], y[order], z[order]])

def causal_matrix(pts):
    """Upper-triangular boolean causal matrix C[i,j] = True iff pts[i] < pts[j] (pts sorted by time)."""
    t = pts[:, 0]
    xyz = pts[:, 1:]
    dt = t[None, :] - t[:, None]
    # Squared spatial distance
    sq = np.sum(xyz ** 2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (xyz @ xyz.T)
    C = (dt > 0) & (dt ** 2 > d2)
    return C

def hasse_matrix(C):
    """Transitive reduction of DAG causal matrix C (uint8/bool upper triangular)."""
    # L[i,j] = True iff C[i,j] and (C @ C)[i,j] == 0
    Cu = C.astype(np.float32)
    paths2 = Cu @ Cu
    L = C & (paths2 == 0)
    return L

def max_antichain_from_C(C):
    """Exact maximum-cardinality antichain via König's theorem (maximum bipartite matching)."""
    n = C.shape[0]
    # Bipartite graph with left vertices 0..n-1, right vertices 0..n-1
    # Edge (i, j) if C[i, j] is True
    match_r = maximum_bipartite_matching(csr_matrix(C), perm_type='column')
    # Actually maximum_bipartite_matching returns for each row (left) the matched col (right), -1 if unmatched
    match_l = match_r
    matched_r = set(match_l[match_l >= 0])
    # König's theorem: minimum vertex cover from alternating BFS starting at unmatched left vertices
    unmatched_l = [i for i in range(n) if match_l[i] == -1]
    vis_l = set(unmatched_l)
    vis_r = set()
    # Inverse match
    inv_match = {}
    for l_idx, r_idx in enumerate(match_l):
        if r_idx >= 0:
            inv_match[r_idx] = l_idx
    rows, cols = np.nonzero(C)
    adj = [[] for _ in range(n)]
    for r, c in zip(rows, cols):
        adj[r].append(c)
    stack = list(unmatched_l)
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in vis_r:
                vis_r.add(v)
                if v in inv_match:
                    w = inv_match[v]
                    if w not in vis_l:
                        vis_l.add(w)
                        stack.append(w)
    # Min vertex cover = (L \ vis_l) U vis_r
    # Max independent set = (L U R) \ MVC = vis_l U (R \ vis_r)
    # Max antichain = {i : i in vis_l AND i not in vis_r}
    ac = np.array([i for i in range(n) if (i in vis_l and i not in vis_r)], dtype=int)
    return ac

rng = np.random.default_rng(42)
eta0, eta1 = -2.0, -0.5
V_ds = volume_ds4_diamond(eta0, eta1)
T_m = (24.0 * V_ds / np.pi) ** 0.25
print(f"dS_4 diamond [{eta0}, {eta1}]: V={V_ds:.6f}, H*dt={np.log(eta0/eta1):.3f}, volume-matched Mink T={T_m:.6f}")

for label, fn in [("dS_4", lambda: sprinkle_ds4(800, eta0, eta1, rng)),
                  ("Mink", lambda: sprinkle_mink4(800, T_m, rng))]:
    t0 = time.perf_counter()
    pts = fn()
    C = causal_matrix(pts)
    L = hasse_matrix(C)
    ac = max_antichain_from_C(C)
    t1 = time.perf_counter()
    A = (L | L.T)
    degs = A.sum(axis=1)
    of = 2.0 * C.sum() / (800 * 799)
    print(f"{label}: time={1e3*(t1-t0):.1f}ms, ordering_frac={of:.4f}, |C|={C.sum()}, |L|={L.sum()}, |AC_max|={len(ac)}, mean_deg={degs.mean():.2f}, max_deg={degs.max()}")
    # Check 2-step neighborhood sizes from ac vertices
    sizes = []
    for s in ac[:15]:
        nb1 = np.where(A[s])[0]
        nb2 = set(nb1)
        nb2.add(s)
        for u in nb1:
            nb2.update(np.where(A[u])[0])
        sizes.append(len(nb2))
    print(f"  2-step sizes (first 15 AC nodes): {sizes[:10]}")
