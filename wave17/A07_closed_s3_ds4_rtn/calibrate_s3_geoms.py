#!/usr/bin/env python3
"""
Wave 17 Agent 7: Calibration of 4D closed global S^3 dS_4, flat T^3 Minkowski,
and vacuum 4D Kasner causal sets for strict double gate-count matching.
"""
import numpy as np

def conformal_time_ds4_global(t, H):
    """Exact conformal time eta(t) = 2 * arctan(tanh(H*t/2)) for global S^3 dS_4."""
    return 2.0 * np.arctan(np.tanh(0.5 * H * t))

def sample_causal_matrix(geom, N, T, rng, dt=0.20, L=0.50, H=1.0, t0=None):
    if geom == 'ds4_s3':
        if t0 is None:
            t0 = -0.5 * (T - 1) * dt  # symmetric across throat t=0
        t = t0 + np.arange(T) * dt
        eta = conformal_time_ds4_global(t, H)
        # Uniform points on unit 3-sphere S^3 embedded in R^4
        pts = rng.normal(size=(T, N, 4))
        pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
        C = np.zeros((T, T, N, N), dtype=bool)
        for k1 in range(T):
            for k2 in range(k1 + 1, T):
                d_eta = eta[k2] - eta[k1]
                dots = np.clip(pts[k1] @ pts[k2].T, -1.0, 1.0)
                ang = np.arccos(dots)
                C[k1, k2] = (ang <= d_eta)
        return C, eta
    else:
        if t0 is None:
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
                elif geom == 'kasner':
                    p = np.array([-1.0/3.0, 2.0/3.0, 2.0/3.0])
                    rx = (t[k2]**(1.0 - p) - t[k1]**(1.0 - p)) / (1.0 - p)
                    norm_d2 = np.sum((dx / rx[None, None, :])**2, axis=-1)
                    C[k1, k2] = (norm_d2 <= 1.0)
        return C, t

def diag(label, geom, N=8, T=6, M=200, **kw):
    rng = np.random.default_rng(42)
    c1 = np.zeros((M, T - 1))
    c2 = np.zeros((M, T - 2))
    tri = np.zeros((M, T - 2))
    dia = np.zeros((M, T - 2))
    h2 = np.zeros((M, T - 2))
    for m in range(M):
        C, param = sample_causal_matrix(geom, N, T, rng, **kw)
        for k in range(T - 1):
            c1[m, k] = C[k, k+1].sum()
        for k in range(T - 2):
            paths = C[k, k+1].astype(int) @ C[k+1, k+2].astype(int)
            cc = C[k, k+2]
            c2[m, k] = cc.sum()
            tri[m, k] = (cc & (paths >= 1)).sum()
            dia[m, k] = (cc & (paths >= 2)).sum()
            h2[m, k] = (cc & (paths == 0)).sum()
    p1 = c1.mean(0) / (N * N)
    p2 = c2.mean(0) / (N * N)
    tf = np.sum(tri) / np.maximum(np.sum(c2), 1.0)
    df = np.sum(dia) / np.maximum(np.sum(c2), 1.0)
    hf = np.sum(h2) / np.maximum(np.sum(c2), 1.0)
    print(f"{label:20s} | p1={np.round(p1,3)} | p2={np.round(p2,3)} | c1_min={c1.min(0).astype(int)} | c2_min={c2.min(0).astype(int)} | tri/c2={tf:.3f} | dia/c2={df:.3f} | h2/c2={hf:.3f}")

if __name__ == '__main__':
    print("=== N=8, T=6 Calibration ===")
    diag("dS4_S3 Hdt=0.70", "ds4_s3", N=8, dt=0.70, H=1.0)
    diag("dS4_S3 Hdt=0.80", "ds4_s3", N=8, dt=0.80, H=1.0)
    diag("dS4_S3 Hdt=0.90", "ds4_s3", N=8, dt=0.90, H=1.0)
    diag("dS4_S3 Hdt=1.00", "ds4_s3", N=8, dt=1.00, H=1.0)
    diag("dS4_S3 Hdt=1.10", "ds4_s3", N=8, dt=1.10, H=1.0)
    diag("Mink L=0.50", "minkowski", N=8, dt=0.20, L=0.50)
    diag("Mink L=0.45", "minkowski", N=8, dt=0.20, L=0.45)
    diag("Mink L=0.40", "minkowski", N=8, dt=0.20, L=0.40)
    diag("Mink L=0.35", "minkowski", N=8, dt=0.20, L=0.35)
    diag("Kasner L=0.55", "kasner", N=8, dt=0.20, L=0.55)
    diag("Kasner L=0.45", "kasner", N=8, dt=0.20, L=0.45)
    diag("Kasner L=0.40", "kasner", N=8, dt=0.20, L=0.40)
    diag("Kasner L=0.35", "kasner", N=8, dt=0.20, L=0.35)
