import numpy as np

def causal_matrix_geometry(geom, N, T, rng, dt=0.20, L=1.0, H=0.0):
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

# Test raw link counts with dt=0.22, L=1.0
for dt, L in [(0.22, 1.0), (0.20, 0.8), (0.25, 0.9), (0.18, 0.65)]:
    print(f"\n=== dt={dt}, L={L} ===")
    for geom, H in [('minkowski', 0.0), ('ds4', 1.0), ('ds4', 1.5), ('kasner', 0.0)]:
        rng = np.random.default_rng(42)
        nn = np.zeros((150, 5))
        c2 = np.zeros((150, 4))
        hasse2 = np.zeros((150, 4))
        tri = np.zeros((150, 4))
        dia = np.zeros((150, 4))
        for m in range(150):
            C = causal_matrix_geometry(geom, 8, 6, rng, dt=dt, L=L, H=H)
            for k in range(5):
                nn[m, k] = C[k, k+1].sum()
            for k in range(4):
                paths = C[k, k+1].astype(int) @ C[k+1, k+2].astype(int)
                s = C[k, k+2]
                c2[m, k] = s.sum()
                hasse2[m, k] = (s & (paths == 0)).sum()
                tri[m, k] = (s & (paths >= 1)).sum()
                dia[m, k] = (s & (paths >= 2)).sum()
        print(f"{geom:10s} H={H:.1f} | nn={np.round(nn.mean(0),1)} | c2={np.round(c2.mean(0),1)} | hasse2={np.round(hasse2.mean(0),1)} | tri={np.round(tri.mean(0),1)} | dia={np.round(dia.mean(0),1)}")
