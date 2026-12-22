import json
import numpy as np
import sympy as sp

print("=== STEP 1: EXACT 2-FIELD SCALARON-SINGLET GEOMETRY & VD HESSIAN ===")

# Symbols (M_P = 1 units)
s, phi = sp.symbols('s phi', real=True)
alpha, xi, lam = sp.symbols('alpha xi lam', positive=True)
beta = sp.sqrt(sp.Rational(2, 3))

# Field-space metric in Einstein frame (s, phi) coordinates
# S_E = \int d^4x \sqrt{-g_E} [ R_E/2 - (1/2) G_{IJ} \partial \Phi^I \partial \Phi^J - V_E ]
G = sp.Matrix([
    [1, 0],
    [0, sp.exp(-beta * s)]
])
G_inv = G.inv()
coords = [s, phi]

# Exact Christoffel symbols Gamma^K_{IJ}
Gamma = [[[sp.Integer(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
for k in range(2):
    for i in range(2):
        for j in range(2):
            val = sp.Integer(0)
            for l in range(2):
                val += sp.Rational(1, 2) * G_inv[k, l] * (
                    sp.diff(G[l, j], coords[i])
                    + sp.diff(G[l, i], coords[j])
                    - sp.diff(G[i, j], coords[l])
                )
            Gamma[k][i][j] = sp.simplify(val)

print("\nChristoffel symbols Gamma^K_{IJ}(s, phi):")
names = ['s', 'phi']
for k in range(2):
    for i in range(2):
        for j in range(2):
            if Gamma[k][i][j] != 0:
                print(f"  Gamma^{names[k]}_{{{names[i]},{names[j]}}} = {Gamma[k][i][j]}")

# Riemann tensor R^l_{ijk}
Riemann = [[[[sp.Integer(0) for _ in range(2)] for _ in range(2)] for _ in range(2)] for _ in range(2)]
for l in range(2):
    for i in range(2):
        for j in range(2):
            for k in range(2):
                val = sp.diff(Gamma[l][i][k], coords[j]) - sp.diff(Gamma[l][i][j], coords[k])
                for m in range(2):
                    val += Gamma[l][j][m] * Gamma[m][i][k] - Gamma[l][k][m] * Gamma[m][i][j]
                Riemann[l][i][j][k] = sp.simplify(val)

# Ricci tensor R_{ik} = R^j_{ijk}
Ricci = sp.Matrix.zeros(2, 2)
for i in range(2):
    for k in range(2):
        val = sum(Riemann[j][i][j][k] for j in range(2))
        Ricci[i, k] = sp.simplify(val)

# Ricci scalar R_field = G^{ik} R_{ik}
R_field = sp.simplify(sum(G_inv[i, k] * Ricci[i, k] for i in range(2) for k in range(2)))
print(f"\nRicci tensor R_IJ = {Ricci.tolist()}")
print(f"Field-space Ricci scalar R_field(s, phi) = {R_field}")
print(f"Check: -2 * (beta/2)^2 = {-2 * (beta/2)**2} = -1/3 (constant negative curvature H^2!)")

# Exact Einstein-frame potential V_E(s, phi)
# Omega^2 = e^{beta s} = 1 + xi phi^2 + alpha chi
# V_E = e^{-2 beta s} * (lam/4) phi^4 + (1/(4 alpha)) * (1 - (1 + xi phi^2) e^{-beta s})^2
V_E = sp.exp(-2 * beta * s) * (lam / 4) * phi**4 + (1 / (4 * alpha)) * (1 - (1 + xi * phi**2) * sp.exp(-beta * s))**2

# Gradient \partial_I V_E
dV_E = [sp.simplify(sp.diff(V_E, c)) for c in coords]

# Ordinary (non-covariant) Hessian \partial_I \partial_J V_E
H_ord = sp.Matrix.zeros(2, 2)
for i in range(2):
    for j in range(2):
        H_ord[i, j] = sp.simplify(sp.diff(V_E, coords[i], coords[j]))

# Vilkovisky-DeWitt covariant Hessian D_I D_J V_E = \partial_I \partial_J V_E - \Gamma^K_{IJ} \partial_K V_E
H_VD = sp.Matrix.zeros(2, 2)
for i in range(2):
    for j in range(2):
        val = H_ord[i, j]
        for k in range(2):
            val -= Gamma[k][i][j] * dV_E[k]
        H_VD[i, j] = sp.simplify(val)

# Mixed mass-squared matrix M_VD^2 = G^{IK} D_K D_J V_E
M2_VD = sp.simplify(G_inv * H_VD)
M2_ord = sp.simplify(G_inv * H_ord)

print("\nVD covariant Hessian correction term (-Gamma^K_{IJ} d_K V_E):")
corr = sp.simplify(H_VD - H_ord)
for i in range(2):
    for j in range(2):
        if corr[i, j] != 0:
            print(f"  Delta H_{{{names[i]},{names[j]}}} = {corr[i, j]}")

# Coordinate transformation to Jordan-frame variables (chi, phi)
# Omega^2 = 1 + xi phi^2 + alpha chi = e^{beta s}
# s = (1/beta) * ln(1 + xi phi^2 + alpha chi)
chi = sp.symbols('chi', real=True)
Om2 = 1 + xi * phi**2 + alpha * chi
s_of_chi_phi = sp.log(Om2) / beta

# Jacobian J^I_a = \partial (s, phi) / \partial (chi, phi)
J = sp.Matrix([
    [sp.diff(s_of_chi_phi, chi), sp.diff(s_of_chi_phi, phi)],
    [0, 1]
])
# Pulled-back metric in (chi, phi) coordinates (still Einstein-frame action, Jordan coordinates!)
G_Jcoord = sp.simplify(J.T * G.subs(s, s_of_chi_phi) * J)
G_Jcoord_inv = sp.simplify(G_Jcoord.inv())

# Christoffel symbols in (chi, phi) coordinates
j_coords = [chi, phi]
Gamma_J = [[[sp.Integer(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
for k in range(2):
    for i in range(2):
        for j in range(2):
            val = sp.Integer(0)
            for l in range(2):
                val += sp.Rational(1, 2) * G_Jcoord_inv[k, l] * (
                    sp.diff(G_Jcoord[l, j], j_coords[i])
                    + sp.diff(G_Jcoord[l, i], j_coords[j])
                    - sp.diff(G_Jcoord[i, j], j_coords[l])
                )
            Gamma_J[k][i][j] = sp.simplify(val)

V_E_Jcoord = sp.simplify(V_E.subs(s, s_of_chi_phi))
dV_E_Jcoord = [sp.simplify(sp.diff(V_E_Jcoord, c)) for c in j_coords]
H_ord_J = sp.Matrix([[sp.diff(V_E_Jcoord, c1, c2) for c2 in j_coords] for c1 in j_coords])
H_VD_J = sp.Matrix.zeros(2, 2)
for i in range(2):
    for j in range(2):
        val = H_ord_J[i, j]
        for k in range(2):
            val -= Gamma_J[k][i][j] * dV_E_Jcoord[k]
        H_VD_J[i, j] = val

# Numerical verification of exact coordinate covariance (eigenvalues of M_VD^2 vs naive M_ord^2)
# Representative benchmark: lambda_phi = 0.05, xi = 1000, alpha = 2 * xi^2, s = 5.5
params_list = [
    {"label": "plateau_ratio1", "lam": 0.05, "xi": 1e3, "alpha_over_xi2": 1.0, "s_val": 5.5},
    {"label": "plateau_ratio2", "lam": 0.05, "xi": 1e3, "alpha_over_xi2": 2.0, "s_val": 5.5},
    {"label": "plateau_ratio5", "lam": 0.05, "xi": 1e3, "alpha_over_xi2": 5.0, "s_val": 5.5},
    {"label": "off_valley_test", "lam": 0.05, "xi": 1e3, "alpha_over_xi2": 2.0, "s_val": 5.5, "phi_mult": 1.3},
]

# Lambdify
M2_VD_fn = sp.lambdify((s, phi, alpha, xi, lam), M2_VD, 'numpy')
M2_ord_fn = sp.lambdify((s, phi, alpha, xi, lam), M2_ord, 'numpy')
G_Jcoord_inv_fn = sp.lambdify((chi, phi, alpha, xi), G_Jcoord_inv, 'numpy')
H_VD_J_fn = sp.lambdify((chi, phi, alpha, xi, lam), H_VD_J, 'numpy')
H_ord_J_fn = sp.lambdify((chi, phi, alpha, xi, lam), H_ord_J, 'numpy')
R_field_fn = sp.lambdify((s, phi), R_field, 'numpy')

results = []
print("\nNumerical verification of field-space covariance (Einstein (s,phi) vs Jordan-coord (chi,phi)):")
for p in params_list:
    b = np.sqrt(2.0 / 3.0)
    lam_v = p["lam"]
    xi_v = p["xi"]
    alpha_v = p["alpha_over_xi2"] * xi_v**2
    s_v = p["s_val"]
    Om2_v = np.exp(b * s_v)
    phi_valley = np.sqrt(xi_v / (xi_v**2 + alpha_v * lam_v) * (Om2_v - 1.0))
    phi_v = phi_valley * p.get("phi_mult", 1.0)
    chi_v = (Om2_v - 1.0 - xi_v * phi_v**2) / alpha_v

    m2_vd_E = M2_VD_fn(s_v, phi_v, alpha_v, xi_v, lam_v)
    m2_ord_E = M2_ord_fn(s_v, phi_v, alpha_v, xi_v, lam_v)
    m2_vd_J = G_Jcoord_inv_fn(chi_v, phi_v, alpha_v, xi_v) @ H_VD_J_fn(chi_v, phi_v, alpha_v, xi_v, lam_v)
    m2_ord_J = G_Jcoord_inv_fn(chi_v, phi_v, alpha_v, xi_v) @ H_ord_J_fn(chi_v, phi_v, alpha_v, xi_v, lam_v)

    eig_vd_E = np.sort(np.linalg.eigvals(m2_vd_E).real)
    eig_vd_J = np.sort(np.linalg.eigvals(m2_vd_J).real)
    eig_ord_E = np.sort(np.linalg.eigvals(m2_ord_E).real)
    eig_ord_J = np.sort(np.linalg.eigvals(m2_ord_J).real)

    rel_err_vd = np.max(np.abs(eig_vd_E - eig_vd_J) / np.maximum(np.abs(eig_vd_E), 1e-30))
    rel_err_ord = np.max(np.abs(eig_ord_E - eig_ord_J) / np.maximum(np.abs(eig_ord_E), 1e-30))

    print(f"  [{p['label']}]")
    print(f"    M2_VD  eigvals (E): {eig_vd_E}")
    print(f"    M2_VD  eigvals (J): {eig_vd_J}  (max rel err = {rel_err_vd:.3e})")
    print(f"    M2_ord eigvals (E): {eig_ord_E}")
    print(f"    M2_ord eigvals (J): {eig_ord_J}  (max rel err = {rel_err_ord:.3e})")
    results.append({
        "label": p["label"],
        "s": s_v,
        "phi": phi_v,
        "chi": chi_v,
        "Omega2": Om2_v,
        "R_field": float(R_field_fn(s_v, phi_v)),
        "eig_VD_Einstein": eig_vd_E.tolist(),
        "eig_VD_JordanCoord": eig_vd_J.tolist(),
        "rel_err_VD": float(rel_err_vd),
        "eig_ord_Einstein": eig_ord_E.tolist(),
        "eig_ord_JordanCoord": eig_ord_J.tolist(),
        "rel_err_ord": float(rel_err_ord),
    })

out = {
    "Christoffel": {
        "Gamma_s_phiphi": str(Gamma[0][1][1]),
        "Gamma_phi_sphi": str(Gamma[1][0][1]),
        "Gamma_phi_phis": str(Gamma[1][1][0]),
    },
    "Ricci_scalar_R_field": str(R_field),
    "VD_correction_matrix": [[str(corr[i, j]) for j in range(2)] for i in range(2)],
    "numerical_checks": results,
}
with open("step1_vd_geometry.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved step1_vd_geometry.json")
