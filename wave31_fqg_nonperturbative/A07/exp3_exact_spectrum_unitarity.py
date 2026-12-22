import json
import numpy as np
from scipy.linalg import eig

# ==============================================================================
# EXPERIMENT 3: Exact Non-Perturbative Spectrum, PT-Symmetry Breaking & Unitarity
# 0+1D Pais-Uhlenbeck Oscillator in canonical Mannheim-Davidson variables:
#   H_PT   = H_x(w1) + H_z(w2) + lambda * (x - i z)^4     (Bender-Mannheim PT contour)
#   H_Herm = H_x(w1) - H_y(w2) + lambda * (x + y)^4       (Standard Hermitian ghost contour)
# ==============================================================================

w1 = 1.0
w2 = 2.0
beta = 4.0

def ho_matrices(n_max, omega):
    # Operators x, p in HO basis |0>, ..., |n_max>
    dim = n_max + 1
    a = np.zeros((dim, dim), dtype=np.complex128)
    for n in range(1, dim):
        a[n - 1, n] = np.sqrt(n)
    ad = a.conj().T
    x = (a + ad) / np.sqrt(2.0 * omega)
    H0 = np.diag([(n + 0.5) * omega for n in range(dim)]).astype(np.complex128)
    return x, H0

def build_2d_hamiltonian(N_cut, w1, w2, lam, mode="PT"):
    # Basis: all pairs (nx, nz) with nx + nz <= N_cut
    basis = [(nx, nz) for nx in range(N_cut + 1) for nz in range(N_cut + 1 - nx)]
    dim = len(basis)
    idx_map = {b: i for i, b in enumerate(basis)}

    x1d, H1d_1 = ho_matrices(N_cut, w1)
    y1d, H1d_2 = ho_matrices(N_cut, w2)

    # Full operators in truncated basis
    H0 = np.zeros((dim, dim), dtype=np.complex128)
    X = np.zeros((dim, dim), dtype=np.complex128)
    Y = np.zeros((dim, dim), dtype=np.complex128)

    for i, (nx, nz) in enumerate(basis):
        e1 = (nx + 0.5) * w1
        e2 = (nz + 0.5) * w2
        H0[i, i] = (e1 + e2) if mode == "PT" else (e1 - e2)
        for nx2 in range(N_cut + 1):
            if abs(x1d[nx, nx2]) > 0 and (nx2, nz) in idx_map:
                X[i, idx_map[(nx2, nz)]] = x1d[nx, nx2]
        for nz2 in range(N_cut + 1):
            if abs(y1d[nz, nz2]) > 0 and (nx, nz2) in idx_map:
                Y[i, idx_map[(nx, nz2)]] = y1d[nz, nz2]

    Q = (X - 1j * Y) if mode == "PT" else (X + Y)
    Q2 = Q @ Q
    Q4 = Q2 @ Q2
    H = H0 + lam * Q4
    return H, Q, basis

def analyze_spectrum(H, Q, beta=4.0, n_low=12):
    # Right eigenvectors: H v_R = E v_R
    # Left eigenvectors:  v_L^H H = E v_L^H  (i.e. H^H v_L = conj(E) v_L)
    evals, VL, VR = eig(H, left=True, right=True)
    # Sort by real part
    order = np.argsort(np.real(evals))
    evals = evals[order]
    VL = VL[:, order]
    VR = VR[:, order]

    # Biorthogonal normalization: <v_L_i | v_R_i> = 1
    overlaps = np.sum(VL.conj() * VR, axis=0)
    # Guard against near-exceptional-point zero overlap
    VL_n = VL.copy()
    VR_n = VR.copy()
    min_ov = float(np.min(np.abs(overlaps[:n_low])))
    for i in range(len(evals)):
        if abs(overlaps[i]) > 1e-14:
            VR_n[:, i] /= overlaps[i]

    # Count complex eigenvalues (|Im E| > 1e-4) among lowest n_low and all
    n_complex_low = int(np.sum(np.abs(np.imag(evals[:n_low])) > 1e-4))
    n_complex_all = int(np.sum(np.abs(np.imag(evals)) > 1e-4))
    max_imag_low = float(np.max(np.abs(np.imag(evals[:n_low]))))

    # Spectral weights W_n = <0_L | Q | n_R> <n_L | Q | 0_R>
    Q_0R = Q @ VR_n[:, 0]
    Q_0L = Q.conj().T @ VL_n[:, 0]
    E0 = evals[0]
    weights = []
    sum_rule_val = 0.0 + 0.0j
    for n in range(1, len(evals)):
        a = np.vdot(VL_n[:, 0], Q @ VR_n[:, n])  # <0_L | Q | n_R>
        b = np.vdot(VL_n[:, n], Q_0R)            # <n_L | Q | 0_R>
        Wn = a * b
        dE = evals[n] - E0
        sum_rule_val += Wn * dE
        if n < n_low:
            weights.append({
                "n": n,
                "E_real": float(np.real(evals[n])),
                "E_imag": float(np.imag(evals[n])),
                "dE_real": float(np.real(dE)),
                "W_n_real": float(np.real(Wn)),
                "W_n_imag": float(np.imag(Wn))
            })

    # Partition function using real-part-sorted eigenvalues (meaningful only when low-lying E_n are real)
    Z_pt = float(np.real(np.sum(np.exp(-beta * evals)))) if n_complex_low == 0 else None

    return {
        "E0_real": float(np.real(E0)),
        "E0_imag": float(np.imag(E0)),
        "low_evals_real": [float(np.real(e)) for e in evals[:8]],
        "low_evals_imag": [float(np.imag(e)) for e in evals[:8]],
        "n_complex_low12": n_complex_low,
        "n_complex_all": n_complex_all,
        "max_imag_low12": max_imag_low,
        "min_biorth_overlap_low12": min_ov,
        "sum_rule_sum_Wn_dEn_real": float(np.real(sum_rule_val)),
        "sum_rule_sum_Wn_dEn_imag": float(np.imag(sum_rule_val)),
        "Z_beta4": Z_pt,
        "spectral_weights_low": weights
    }

# ------------------------------------------------------------------------------
# 3A. Convergence Check of H_PT at lambda = 0.0 and 0.1 across N_cut = 8, 12, 14
# ------------------------------------------------------------------------------
print("Experiment 3A: H_PT Basis Convergence (w1=1, w2=2)")
conv_results = []
for lam in [0.0, 0.1, 0.5]:
    for N_cut in [8, 12, 14]:
        H, Q, basis = build_2d_hamiltonian(N_cut, w1, w2, lam, mode="PT")
        res = analyze_spectrum(H, Q, beta=beta, n_low=10)
        conv_results.append({
            "lambda": lam, "N_cut": N_cut, "dim": len(basis),
            "E0": res["E0_real"], "E1": res["low_evals_real"][1],
            "n_complex_low12": res["n_complex_low12"],
            "n_complex_all": res["n_complex_all"]
        })
        print(f"lam={lam:3.1f} N_cut={N_cut:2d} (dim={len(basis):3d}) E0={res['E0_real']:8.5f} "
              f"E1={res['low_evals_real'][1]:8.5f} cpx_low={res['n_complex_low12']} cpx_all={res['n_complex_all']}")

# ------------------------------------------------------------------------------
# 3B. Full Coupling Scan of H_PT at N_cut = 12 (dim = 91)
# ------------------------------------------------------------------------------
print("\nExperiment 3B: H_PT Coupling Scan (N_cut=12, dim=91, w1=1, w2=2)")
lam_scan = [0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
results_3b = []
Z_free_exact = 1.0 / (4.0 * np.sinh(0.5 * beta * w1) * np.sinh(0.5 * beta * w2))

for lam in lam_scan:
    H, Q, basis = build_2d_hamiltonian(12, w1, w2, lam, mode="PT")
    res = analyze_spectrum(H, Q, beta=beta, n_low=12)
    res["lambda"] = lam
    res["dim"] = len(basis)
    results_3b.append(res)
    # Find largest positive and most negative spectral weight in low-lying states
    ws = [w["W_n_real"] for w in res["spectral_weights_low"]]
    w_pos = max(ws) if ws else 0.0
    w_neg = min(ws) if ws else 0.0
    print(f"lam={lam:4.2f} E0={res['E0_real']:7.4f} (Im={res['E0_imag']:+.2e}) "
          f"cpx_low={res['n_complex_low12']:2d} cpx_all={res['n_complex_all']:2d} "
          f"W_max={w_pos:+.4f} W_min={w_neg:+.4f} sum(W*dE)={res['sum_rule_sum_Wn_dEn_real']:+.2e}")

# ------------------------------------------------------------------------------
# 3C. Standard Hermitian Ghost Contour H_Herm at lambda = 0.0 and 0.1
# ------------------------------------------------------------------------------
print("\nExperiment 3C: Standard Hermitian Ghost Contour H_Herm (N_cut=10, dim=66)")
results_3c = []
for lam in [0.0, 0.05, 0.1, 0.5]:
    H, Q, basis = build_2d_hamiltonian(10, w1, w2, lam, mode="Herm")
    evals = np.linalg.eigvalsh(H)
    min_e = float(np.min(evals))
    max_e = float(np.max(evals))
    n_neg = int(np.sum(evals < 0))
    results_3c.append({
        "lambda": lam,
        "dim": len(basis),
        "min_eval": min_e,
        "max_eval": max_e,
        "n_negative_evals": n_neg,
        "unbounded_below": True
    })
    print(f"lam={lam:4.2f} E_min={min_e:+9.4f} E_max={max_e:+9.4f} n_neg={n_neg}/{len(basis)}")

# ------------------------------------------------------------------------------
# 3D. Free Propagator Comparison: Feynman vs Fakeon Average Continuation
#   G_F(w)   = 1/(w^2 - w1^2 + i*eps) - 1/(w^2 - w2^2 + i*eps)
#   G_avg(w) = 1/(w^2 - w1^2 + i*eps) - (1/2)[1/(w^2 - w2^2 + i*eps) + 1/(w^2 - w2^2 - i*eps)]
# Check optical theorem Im G(w) at w = w1 = 1.0 and w = w2 = 2.0
# ------------------------------------------------------------------------------
eps_p = 0.05
w_grid = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
results_3d = []
print("\nExperiment 3D: Propagator Im-Part / Optical Theorem Check (eps=0.05, w1=1, w2=2)")
for w in w_grid:
    g_graviton = 1.0 / (w**2 - w1**2 + 1j * eps_p)
    g_ghost_p = -1.0 / (w**2 - w2**2 + 1j * eps_p)
    g_ghost_m = -1.0 / (w**2 - w2**2 - 1j * eps_p)
    g_feyn = g_graviton + g_ghost_p
    g_fakeon_avg = g_graviton + 0.5 * (g_ghost_p + g_ghost_m)
    row = {
        "omega": float(w),
        "Re_G_Feynman": float(np.real(g_feyn)),
        "Im_G_Feynman": float(np.imag(g_feyn)),
        "Re_G_FakeonAvg": float(np.real(g_fakeon_avg)),
        "Im_G_FakeonAvg": float(np.imag(g_fakeon_avg)),
        "ghost_im_cancelled": bool(abs(np.imag(0.5 * (g_ghost_p + g_ghost_m))) < 1e-12)
    }
    results_3d.append(row)
    print(f"w={w:3.1f}  Im(G_Feyn)={row['Im_G_Feynman']:+8.4f}  Im(G_FakeonAvg)={row['Im_G_FakeonAvg']:+8.4f}  "
          f"Re(G_FakeonAvg)={row['Re_G_FakeonAvg']:+8.4f}")

summary = {
    "experiment": "exp3_exact_spectrum_unitarity",
    "params": {"w1": w1, "w2": w2, "beta": beta},
    "Z_free_exact_PT": Z_free_exact,
    "exp3a_pt_convergence": conv_results,
    "exp3b_pt_coupling_scan": results_3b,
    "exp3c_hermitian_ghost_scan": results_3c,
    "exp3d_propagator_fakeon_avg": results_3d
}

with open("exp3_results.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved exp3_results.json successfully.")
