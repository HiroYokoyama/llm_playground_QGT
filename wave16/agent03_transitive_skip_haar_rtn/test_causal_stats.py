import numpy as np

def causal_matrix_geometry(geom, N, T, rng, dt=0.45, L=1.0, H=0.0):
    """
    Generate 4D causal set on T equal-proper-time antichain slices, N sites/slice.
    Coordinates x in [0, L)^3 with periodic (torus) distance to avoid boundary artifacts.
    Returns:
      C: (T, T, N, N) boolean causal matrix C[k1, k2, i, j] = 1 iff (k1,i) < (k2,j)
      coords: (T, N, 3)
    """
    # For Kasner, shift start time t0 > 0 to avoid initial singularity t=0
    t0 = 1.0 if geom == 'kasner' else 0.0
    t = t0 + np.arange(T) * dt

    coords = rng.uniform(0.0, L, size=(T, N, 3))
    C = np.zeros((T, T, N, N), dtype=bool)

    for k1 in range(T):
        for k2 in range(k1 + 1, T):
            # Periodic difference in [0, L/2]
            dx = np.abs(coords[k1, :, None, :] - coords[k2, None, :, :])
            dx = np.minimum(dx, L - dx)

            if geom == 'minkowski':
                # ds^2 = -dt^2 + dx^2 + dy^2 + dz^2
                d_eff = np.sqrt(np.sum(dx**2, axis=-1))
                r = t[k2] - t[k1]
                C[k1, k2] = (d_eff <= r)
            elif geom == 'ds4':
                # ds^2 = -dt^2 + e^{2Ht} (dx^2 + dy^2 + dz^2)
                # conformal time eta(t) = (1 - e^{-Ht})/H
                d_eff = np.sqrt(np.sum(dx**2, axis=-1))
                r = (np.exp(-H * t[k1]) - np.exp(-H * t[k2])) / H
                C[k1, k2] = (d_eff <= r)
            elif geom == 'kasner':
                # Vacuum Kasner: p = (-1/3, 2/3, 2/3), sum p = 1, sum p^2 = 1
                # ds^2 = -dt^2 + t^{2p_1} dx^2 + t^{2p_2} dy^2 + t^{2p_3} dz^2
                # For null geodesic between t1 and t2 along axis a:
                # comoving horizon Delta x_a = int_{t1}^{t2} t^{-p_a} dt = (t2^{1-p_a} - t1^{1-p_a})/(1-p_a)
                p = np.array([-1.0/3.0, 2.0/3.0, 2.0/3.0])
                rx = (t[k2]**(1.0 - p) - t[k1]**(1.0 - p)) / (1.0 - p)
                # Ellipsoidal lightcone approximation (exact for principal axes, standard causal-set approximation)
                norm_d2 = np.sum((dx / rx[None, None, :])**2, axis=-1)
                C[k1, k2] = (norm_d2 <= 1.0)
            else:
                raise ValueError(geom)
    return C

def analyze_raw(geom, H=0.0, N=8, T=6, M=200, dt=0.45, L=1.0, seed=42):
    rng = np.random.default_rng(seed)
    nn = np.zeros((M, T-1))
    s2 = np.zeros((M, T-2))
    tri = np.zeros((M, T-2))
    dia = np.zeros((M, T-2))
    hasse2 = np.zeros((M, T-2))
    for m in range(M):
        C = causal_matrix_geometry(geom, N, T, rng, dt=dt, L=L, H=H)
        for k in range(T-1):
            nn[m, k] = C[k, k+1].sum()
        for k in range(T-2):
            paths = C[k, k+1].astype(int) @ C[k+1, k+2].astype(int)
            c2 = C[k, k+2]
            s2[m, k] = c2.sum()
            tri[m, k] = (c2 & (paths >= 1)).sum()
            dia[m, k] = (c2 & (paths >= 2)).sum()
            hasse2[m, k] = (c2 & (paths == 0)).sum()
    print(f"{geom:10s} H={H:.1f} L={L:.2f} | nn={nn.mean(0).round(2)} | c2={s2.mean(0).round(2)} | hasse2={hasse2.mean(0).round(2)} | tri={tri.mean(0).round(2)} | dia={dia.mean(0).round(2)}")

print("=== Raw uncalibrated (dt=0.45, L=1.0, N=8, T=6) ===")
analyze_raw('minkowski', 0.0, L=1.0)
analyze_raw('ds4', 1.0, L=1.0)
analyze_raw('ds4', 1.5, L=1.0)
analyze_raw('kasner', 0.0, L=1.0)
