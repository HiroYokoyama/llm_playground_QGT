import numpy as np

def sample_causal_matrix(geom, N, T, rng, dt=0.18, L=0.55, H=0.0):
    t0 = 1.0 if geom == 'kasner' else 0.0
    t = t0 + np.arange(T) * dt
    coords = rng.uniform(0.0, L, size=(T, N, 3))
    C = np.zeros((T, T, N, N), dtype=bool)
    for k1 in range(T):
        for k2 in range(k1 + 1, T):
            dx = np.abs(coords[k1, :, None, :] - coords[k2, None, :, :])
            dx = np.minimum(dx, L - dx)
            if geom == 'minkowski':
                d_eff = np.sqrt(np.sum(dx**2, axis=-1))
                r = t[k2] - t[k1]
                C[k1, k2] = (d_eff <= r)
            elif geom == 'ds4':
                d_eff = np.sqrt(np.sum(dx**2, axis=-1))
                r = (np.exp(-H * t[k1]) - np.exp(-H * t[k2])) / H
                C[k1, k2] = (d_eff <= r)
            elif geom == 'kasner':
                p = np.array([-1.0/3.0, 2.0/3.0, 2.0/3.0])
                rx = (t[k2]**(1.0 - p) - t[k1]**(1.0 - p)) / (1.0 - p)
                norm_d2 = np.sum((dx / rx[None, None, :])**2, axis=-1)
                C[k1, k2] = (norm_d2 <= 1.0)
    return C

# First check calibrated L per geometry so that E[nn(k=4)] >= 4.0 links for N=8
# Using dt = 0.25, t = [0, 0.25, 0.5, 0.75, 1.0, 1.25]
# For a fixed L_geom chosen so ALL geometries have E[links(k->k+1)] >= m_k = 6 at every k=0..4
def check_calibrated_L(geom, H, L, N=8, T=6, dt=0.25, M=120):
    rng = np.random.default_rng(123)
    nn = np.zeros((M, T-1))
    c2 = np.zeros((M, T-2))
    h2 = np.zeros((M, T-2))
    tri = np.zeros((M, T-2))
    dia = np.zeros((M, T-2))
    for m in range(M):
        C = sample_causal_matrix(geom, N, T, rng, dt=dt, L=L, H=H)
        for k in range(T-1):
            nn[m, k] = C[k, k+1].sum()
        for k in range(T-2):
            paths = C[k, k+1].astype(int) @ C[k+1, k+2].astype(int)
            s = C[k, k+2]
            c2[m, k] = s.sum()
            h2[m, k] = (s & (paths == 0)).sum()
            tri[m, k] = (s & (paths >= 1)).sum()
            dia[m, k] = (s & (paths >= 2)).sum()
    print(f"{geom:10s} H={H:.1f} L={L:.3f} | nn={np.round(nn.mean(0),1)} | c2={np.round(c2.mean(0),1)} | h2={np.round(h2.mean(0),1)} | tri={np.round(tri.mean(0),1)} | dia={np.round(dia.mean(0),1)}")

print("=== Check L calibrated for N=8, dt=0.20 so late layer nn >= 5 ===")
check_calibrated_L('minkowski', 0.0, L=0.72, dt=0.20)
check_calibrated_L('ds4',       1.0, L=0.35, dt=0.20)
check_calibrated_L('ds4',       1.5, L=0.26, dt=0.20)
check_calibrated_L('kasner',    0.0, L=0.58, dt=0.20)

print("\n=== Check SAME L=0.40, dt=0.14 (common box, no per-geom L tuning) ===")
for geom, H in [('minkowski', 0.0), ('ds4', 1.0), ('ds4', 1.5), ('kasner', 0.0)]:
    check_calibrated_L(geom, H, L=0.40, dt=0.14)
