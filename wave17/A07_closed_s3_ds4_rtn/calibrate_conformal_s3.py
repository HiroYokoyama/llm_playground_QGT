#!/usr/bin/env python3
"""Calibrate constant-conformal-time global S^3 dS_4, static S^3 (R x S^3),
flat T^3 Minkowski, and Kasner at matching p1 for strict double matching."""
import numpy as np

def sample_s3(N, T, d_eta, rng):
    pts = rng.normal(size=(T, N, 4))
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    C = np.zeros((T, T, N, N), dtype=bool)
    for k1 in range(T):
        for k2 in range(k1 + 1, T):
            dots = np.clip(pts[k1] @ pts[k2].T, -1.0, 1.0)
            C[k1, k2] = (np.arccos(dots) <= (k2 - k1) * d_eta)
    return C

def sample_mink(N, T, L, rng, dt=0.20):
    coords = rng.uniform(0.0, L, size=(T, N, 3))
    C = np.zeros((T, T, N, N), dtype=bool)
    for k1 in range(T):
        for k2 in range(k1 + 1, T):
            dx = np.abs(coords[k1, :, None, :] - coords[k2, None, :, :])
            dx = np.minimum(dx, L - dx)
            C[k1, k2] = (np.sqrt(np.sum(dx**2, axis=-1)) <= (k2 - k1) * dt)
    return C

def sample_kasner(N, T, L, rng, dt=0.20, t0=1.0):
    t = t0 + np.arange(T) * dt
    coords = rng.uniform(0.0, L, size=(T, N, 3))
    p = np.array([-1.0/3.0, 2.0/3.0, 2.0/3.0])
    C = np.zeros((T, T, N, N), dtype=bool)
    for k1 in range(T):
        for k2 in range(k1 + 1, T):
            dx = np.abs(coords[k1, :, None, :] - coords[k2, None, :, :])
            dx = np.minimum(dx, L - dx)
            rx = (t[k2]**(1.0 - p) - t[k1]**(1.0 - p)) / (1.0 - p)
            C[k1, k2] = (np.sum((dx / rx[None, None, :])**2, axis=-1) <= 1.0)
    return C

def check(label, fn, N=10, T=6, M=200):
    rng = np.random.default_rng(123)
    c1 = np.zeros((M, T - 1), dtype=int)
    c2 = np.zeros((M, T - 2), dtype=int)
    tri = np.zeros((M, T - 2), dtype=int)
    for m in range(M):
        C = fn(N, T, rng)
        for k in range(T - 1):
            c1[m, k] = C[k, k+1].sum()
        for k in range(T - 2):
            paths = C[k, k+1].astype(int) @ C[k+1, k+2].astype(int)
            cc = C[k, k+2]
            c2[m, k] = cc.sum()
            tri[m, k] = (cc & (paths >= 1)).sum()
    acc_2_6 = np.mean((c1.min(1) >= 2) & (c2.min(1) >= 6))
    acc_3_8 = np.mean((c1.min(1) >= 3) & (c2.min(1) >= 8))
    print(f"{label:24s} | p1={c1.mean()/N**2:.4f} | p2={c2.mean()/N**2:.4f} | c1_m={c1.mean():.1f} | c2_m={c2.mean():.1f} | tri/c2={tri.sum()/max(c2.sum(),1):.3f} | acc(2,6)={acc_2_6:.2f} | acc(3,8)={acc_3_8:.2f}")

if __name__ == '__main__':
    print("=== N=10, T=6 ===")
    check("dS4_S3 d_eta=0.62", lambda N,T,r: sample_s3(N,T,0.62,r), N=10)
    check("S3_wide d_eta=0.95", lambda N,T,r: sample_s3(N,T,0.95,r), N=10)
    check("S3_wide d_eta=1.15", lambda N,T,r: sample_s3(N,T,1.15,r), N=10)
    check("Mink L=0.88", lambda N,T,r: sample_mink(N,T,0.88,r), N=10)
    check("Mink L=0.65", lambda N,T,r: sample_mink(N,T,0.65,r), N=10)
    check("Mink L=0.50", lambda N,T,r: sample_mink(N,T,0.50,r), N=10)
    check("Kasner L=0.80", lambda N,T,r: sample_kasner(N,T,0.80,r), N=10)
    check("Kasner L=0.60", lambda N,T,r: sample_kasner(N,T,0.60,r), N=10)
    check("Kasner L=0.45", lambda N,T,r: sample_kasner(N,T,0.45,r), N=10)
