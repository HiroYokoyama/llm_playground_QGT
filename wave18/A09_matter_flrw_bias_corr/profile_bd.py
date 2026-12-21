import numpy as np
from calibrate_bd import bd_weights, make_eta_cdf, sample_diamond, compute_bd_local

N = 6000
f = 0.75
eps = 0.025
th = 400
weights = bd_weights(th, eps)
rng = np.random.default_rng(7)

print(f"Checking R_BD(eta) profile at N={N}, f={f}, eps={eps}, th={th}")
profiles = {}
for name, pwr in [("Mink", 0), ("Rad", 4), ("Mat", 8)]:
    eta_g, cdf_g, V_phys = make_eta_cdf(f, pwr)
    eta, x, y, z = sample_diamond(N, f, pwr, rng, eta_g, cdf_g)
    R_bd = compute_bd_local(eta, x, y, z, V_phys, eps, th, weights)
    profiles[name] = (eta, x, y, z, R_bd)

# Print binned by eta
edges = np.linspace(1.0 - f, 1.0 + f, 11)
print(f"{'eta bin':15s} | {'Mink':>10s} {'(n)':>5s} | {'Rad':>10s} {'(n)':>5s} | {'Mat':>10s} {'(n)':>5s} | {'R_true(Mat)':>11s}")
for i in range(len(edges) - 1):
    a, b = edges[i], edges[i + 1]
    row = f"[{a:.2f},{b:.2f}]   "
    for name in ["Mink", "Rad", "Mat"]:
        eta, x, y, z, R_bd = profiles[name]
        m = (eta >= a) & (eta < b)
        if np.sum(m) > 0:
            row += f" | {np.mean(R_bd[m]):+10.3f} ({np.sum(m):3d})"
        else:
            row += f" | {'nan':>10s} (  0)"
    eta_mid = 0.5 * (a + b)
    row += f" | {12.0 / (eta_mid ** 6):11.3f}"
    print(row)

# Also check by quantile of eta (equal number of elements)
print("\nBy element rank (past-depth quantile, 0=past tip, 1=future tip):")
print(f"{'q bin':15s} | {'Mink':>10s} | {'Rad':>10s} | {'Mat':>10s} | {'Mat-Mink':>10s} | {'Rad-Mink':>10s}")
for i in range(10):
    i0, i1 = i * (N // 10), (i + 1) * (N // 10)
    vals = {name: np.mean(profiles[name][4][i0:i1]) for name in ["Mink", "Rad", "Mat"]}
    print(f"[{i/10:.1f},{(i+1)/10:.1f}]     | {vals['Mink']:+10.3f} | {vals['Rad']:+10.3f} | {vals['Mat']:+10.3f} | {vals['Mat']-vals['Mink']:+10.3f} | {vals['Rad']-vals['Mink']:+10.3f}")
