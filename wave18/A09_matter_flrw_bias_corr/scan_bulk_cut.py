import numpy as np
from calibrate_bd import bd_weights, make_eta_cdf, sample_diamond

def compute_bd_and_npast(eta, x, y, z, V_phys, eps, th, weights):
    N = len(eta)
    eta32 = eta.astype(np.float32)
    x32 = x.astype(np.float32)
    y32 = y.astype(np.float32)
    z32 = z.astype(np.float32)
    C = np.zeros((N, N), dtype=np.float32)
    bs = 1024
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        dt = eta32[None, :] - eta32[i0:i1, None]
        dx = x32[None, :] - x32[i0:i1, None]
        dy = y32[None, :] - y32[i0:i1, None]
        dz = z32[None, :] - z32[i0:i1, None]
        mask = (dt > 0.0) & (dt * dt >= dx * dx + dy * dy + dz * dz)
        C[i0:i1, :] = mask.astype(np.float32)

    n_past = C.sum(axis=0).astype(np.int32)
    L = C @ C
    rho = N / V_phys
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(eps) * np.sqrt(rho)
    S = np.zeros(N, dtype=np.float64)
    for j0 in range(0, N, bs):
        j1 = min(j0 + bs, N)
        c_blk = C[:, j0:j1] > 0.5
        l_blk = L[:, j0:j1]
        in_range = c_blk & (l_blk < th + 0.5)
        rows, cols = np.nonzero(in_range)
        vals = np.rint(l_blk[rows, cols]).astype(np.int32)
        np.add.at(S[j0:j1], cols, weights[vals])
    R_bd = prefactor * (1.0 - eps * S)
    return R_bd, n_past

N = 6000
f = 0.75
eps = 0.025
th = 400
weights = bd_weights(th, eps)
rng = np.random.default_rng(101)

data = {}
for name, pwr in [("Mink", 0), ("Rad", 4), ("Mat", 8)]:
    eta_g, cdf_g, V_phys = make_eta_cdf(f, pwr)
    eta, x, y, z = sample_diamond(N, f, pwr, rng, eta_g, cdf_g)
    R_bd, n_past = compute_bd_and_npast(eta, x, y, z, V_phys, eps, th, weights)
    data[name] = (eta, R_bd, n_past, V_phys)

print(f"=== Single-realization bulk cut scan at N={N}, f={f}, eps={eps}, th={th} ===")
print(f"{'n_past >=':>9s} | {'Mink':>10s} {'(cnt)':>6s} | {'Rad':>10s} {'(cnt)':>6s} | {'Mat':>10s} {'(cnt)':>6s} | {'R_true':>8s} | {'M-Mk':>8s} | {'(M-Mk)/Rt':>9s}")
for nc in [200, 400, 600, 800, 1000, 1500, 2000]:
    row = f"{nc:9d}"
    vals = {}
    rt = 0.0
    for name in ["Mink", "Rad", "Mat"]:
        eta, R_bd, n_past, _ = data[name]
        m = n_past >= nc
        cnt = int(np.sum(m))
        val = float(np.mean(R_bd[m])) if cnt > 0 else np.nan
        vals[name] = val
        if name == "Mat" and cnt > 0:
            rt = float(np.mean(12.0 / (eta[m] ** 6)))
        row += f" | {val:+10.3f} ({cnt:4d})"
    diff = vals["Mat"] - vals["Mink"]
    ratio = diff / rt if rt > 0 else np.nan
    row += f" | {rt:8.3f} | {diff:+8.3f} | {ratio:9.3f}"
    print(row)
