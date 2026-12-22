import json
import numpy as np
import mpmath as mp

mp.mp.dps = 50  # 50 decimal digits for exact machine-precision verification

print("=== STEP 2: EXACT 1-LOOP VD EFFECTIVE POTENTIAL & WEYL INVARIANCE CHECK ===")

beta = mp.sqrt(mp.mpf(2) / mp.mpf(3))

def V_E_mp(s, phi, alpha, xi, lam):
    Om2 = mp.exp(beta * s)
    return (lam / 4) * phi**4 / Om2**2 + (1 / (4 * alpha)) * (1 - (1 + xi * phi**2) / Om2)**2

def vd_eigenvalues_einstein(s, phi, alpha, xi, lam):
    """Exact 2x2 VD covariant mass-squared matrix M^2_VD = G^{IK} D_K D_J V_E in (s, phi)."""
    Om2 = mp.exp(beta * s)
    invOm2 = 1 / Om2
    # First derivatives of V_E
    dV_ds = (
        -2 * beta * (lam / 4) * phi**4 * invOm2**2
        + (1 / (2 * alpha)) * (1 - (1 + xi * phi**2) * invOm2) * (beta * (1 + xi * phi**2) * invOm2)
    )
    dV_dphi = (
        lam * phi**3 * invOm2**2
        - (1 / alpha) * (1 - (1 + xi * phi**2) * invOm2) * (xi * phi * invOm2)
    )
    # Second derivatives of V_E
    d2V_ds2 = (
        4 * beta**2 * (lam / 4) * phi**4 * invOm2**2
        + (beta**2 / (2 * alpha)) * (1 + xi * phi**2) * invOm2 * (2 * (1 + xi * phi**2) * invOm2 - 1)
    )
    d2V_dsdphi = (
        -2 * beta * lam * phi**3 * invOm2**2
        + (beta / alpha) * xi * phi * invOm2 * (1 - 2 * (1 + xi * phi**2) * invOm2)
    )
    d2V_dphi2 = (
        3 * lam * phi**2 * invOm2**2
        - (1 / alpha) * xi * invOm2 * (1 - (1 + xi * phi**2) * invOm2)
        + (2 / alpha) * xi**2 * phi**2 * invOm2**2
    )
    # Christoffel symbols: Gamma^s_{phi,phi} = (beta/2) e^{-beta s}, Gamma^phi_{s,phi} = -beta/2
    Gam_s_pp = (beta / 2) * invOm2
    Gam_p_sp = -beta / 2
    # Covariant Hessian D_I D_J V_E
    H_ss = d2V_ds2
    H_sp = d2V_dsdphi - Gam_p_sp * dV_dphi
    H_pp = d2V_dphi2 - Gam_s_pp * dV_ds
    # Mixed matrix M^I_J = G^{IK} H_{KJ} with G^{ss}=1, G^{pp}=Om2
    m00 = H_ss
    m01 = H_sp
    m10 = Om2 * H_sp
    m11 = Om2 * H_pp
    # Exact eigenvalues of 2x2 matrix
    tr = m00 + m11
    det = m00 * m11 - m01 * m10
    disc = mp.sqrt(tr**2 - 4 * det)
    e1 = (tr - disc) / 2
    e2 = (tr + disc) / 2
    return (e1, e2) if e1 <= e2 else (e2, e1)

def vd_eigenvalues_jordan_coord(chi, phi, alpha, xi, lam):
    """Exact 2x2 VD covariant mass-squared matrix in Jordan-frame coordinates (chi, phi),
    using the exact pulled-back Einstein-frame metric G_ab(chi, phi) = J^T G_E J."""
    Om2 = 1 + xi * phi**2 + alpha * chi
    # Jacobian J = d(s, phi)/d(chi, phi)
    J00 = alpha / (beta * Om2)
    J01 = 2 * xi * phi / (beta * Om2)
    # G_J = J^T diag(1, 1/Om2) J
    g00 = J00**2
    g01 = J00 * J01
    g11 = J01**2 + 1 / Om2
    det_g = g00 * g11 - g01**2
    ginv00 = g11 / det_g
    ginv01 = -g01 / det_g
    ginv11 = g00 / det_g

    # Compute partial derivatives of g using central diff or exact formulas via mpmath
    def V_Jcoord(c, p):
        om2 = 1 + xi * p**2 + alpha * c
        return ((lam / 4) * p**4 + (alpha / 4) * c**2) / om2**2

    def g_mat(c, p):
        om2 = 1 + xi * p**2 + alpha * c
        j00 = alpha / (beta * om2)
        j01 = 2 * xi * p / (beta * om2)
        return (j00**2, j00 * j01, j01**2 + 1 / om2)

    # Exact derivatives of V_Jcoord and g_mat using mpmath.diff (high precision)
    coords_val = [chi, phi]
    dV = [
        mp.diff(lambda c: V_Jcoord(c, phi), chi),
        mp.diff(lambda p: V_Jcoord(chi, p), phi),
    ]
    d2V = [
        [mp.diff(lambda c: V_Jcoord(c, phi), chi, 2),
         mp.diff(lambda c: mp.diff(lambda p: V_Jcoord(c, p), phi), chi)],
        [mp.diff(lambda c: mp.diff(lambda p: V_Jcoord(c, p), phi), chi),
         mp.diff(lambda p: V_Jcoord(chi, p), phi, 2)],
    ]
    # Metric derivatives dg[k][i][j] = d_k g_{ij}
    dg = [[[mp.mpf(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
    for idx in range(2):
        if idx == 0:
            d00 = mp.diff(lambda c: g_mat(c, phi)[0], chi)
            d01 = mp.diff(lambda c: g_mat(c, phi)[1], chi)
            d11 = mp.diff(lambda c: g_mat(c, phi)[2], chi)
        else:
            d00 = mp.diff(lambda p: g_mat(chi, p)[0], phi)
            d01 = mp.diff(lambda p: g_mat(chi, p)[1], phi)
            d11 = mp.diff(lambda p: g_mat(chi, p)[2], phi)
        dg[idx][0][0] = d00
        dg[idx][0][1] = d01
        dg[idx][1][0] = d01
        dg[idx][1][1] = d11

    ginv = [[ginv00, ginv01], [ginv01, ginv11]]
    Gam = [[[mp.mpf(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
    for k in range(2):
        for i in range(2):
            for j in range(2):
                val = mp.mpf(0)
                for l in range(2):
                    val += mp.mpf('0.5') * ginv[k][l] * (dg[i][l][j] + dg[j][l][i] - dg[l][i][j])
                Gam[k][i][j] = val

    H = [[mp.mpf(0) for _ in range(2)] for _ in range(2)]
    for i in range(2):
        for j in range(2):
            H[i][j] = d2V[i][j] - Gam[0][i][j] * dV[0] - Gam[1][i][j] * dV[1]

    m00 = ginv[0][0] * H[0][0] + ginv[0][1] * H[1][0]
    m01 = ginv[0][0] * H[0][1] + ginv[0][1] * H[1][1]
    m10 = ginv[1][0] * H[0][0] + ginv[1][1] * H[1][0]
    m11 = ginv[1][0] * H[0][1] + ginv[1][1] * H[1][1]
    tr = m00 + m11
    det = m00 * m11 - m01 * m10
    disc = mp.sqrt(tr**2 - 4 * det)
    e1 = (tr - disc) / 2
    e2 = (tr + disc) / 2
    return (e1, e2) if e1 <= e2 else (e2, e1)

def cw_term(m2, mu2, n_dof, c_const=mp.mpf('1.5')):
    """Coleman-Weinberg 1-loop term: n_dof / (64 pi^2) * m^4 * (ln(|m^2|/mu^2) - c_const)."""
    if m2 == 0:
        return mp.mpf(0)
    return (n_dof / (64 * mp.pi**2)) * (m2**2) * (mp.log(abs(m2) / mu2) - c_const)

def compute_full_1loop_E(s, phi, h, alpha, xi, lam, lam_Hphi, lam_H, y_t, g_W, g_Y, mu_E):
    """Exact 1-loop VD effective potential in Einstein frame:
    scalaron-singlet VD (2 real) + Higgs (4 real, n_H=4) + top (-12) + W (6) + Z (3)."""
    Om2 = mp.exp(beta * s)
    mu2_E = mu_E**2
    e1, e2 = vd_eigenvalues_einstein(s, phi, alpha, xi, lam)
    # SM field-dependent masses in Einstein frame: m_E^2 = m_J^2 / Omega^2
    mH_r_E2 = (lam_Hphi * phi**2 + 3 * lam_H * h**2) / Om2  # 1 Higgs radial
    mH_g_E2 = (lam_Hphi * phi**2 + lam_H * h**2) / Om2      # 3 Goldstones
    mt_E2 = (y_t**2 * h**2 / 2) / Om2
    mW_E2 = (g_W**2 * h**2 / 4) / Om2
    mZ_E2 = ((g_W**2 + g_Y**2) * h**2 / 4) / Om2

    V1_s = cw_term(e1, mu2_E, 1, mp.mpf('1.5')) + cw_term(e2, mu2_E, 1, mp.mpf('1.5'))
    V1_H = cw_term(mH_r_E2, mu2_E, 1, mp.mpf('1.5')) + cw_term(mH_g_E2, mu2_E, 3, mp.mpf('1.5'))
    V1_t = cw_term(mt_E2, mu2_E, -12, mp.mpf('1.5'))
    V1_WZ = cw_term(mW_E2, mu2_E, 6, mp.mpf('5') / mp.mpf('6')) + cw_term(mZ_E2, mu2_E, 3, mp.mpf('5') / mp.mpf('6'))
    return V1_s + V1_H + V1_t + V1_WZ, (e1, e2), (mH_r_E2, mH_g_E2, mt_E2, mW_E2, mZ_E2)

def compute_full_1loop_J(chi, phi, h, alpha, xi, lam, lam_Hphi, lam_H, y_t, g_W, g_Y, mu_J):
    """Exact 1-loop VD effective potential in Jordan frame (density sqrt(-g_J) * V1_J).
    With Weyl rescaling g_E = Omega^2 g_J, M_J^2 = Omega^2 M_E^2, so
    Omega^{-4} V1_J(mu_J = Omega * mu_E) === V1_E(mu_E) identically!"""
    Om2 = 1 + xi * phi**2 + alpha * chi
    mu2_J = mu_J**2
    e1_E, e2_E = vd_eigenvalues_jordan_coord(chi, phi, alpha, xi, lam)
    # Jordan-frame physical mass-squareds: M_J^2 = Omega^2 * M_E^2
    e1_J, e2_J = Om2 * e1_E, Om2 * e2_E
    mH_r_J2 = lam_Hphi * phi**2 + 3 * lam_H * h**2
    mH_g_J2 = lam_Hphi * phi**2 + lam_H * h**2
    mt_J2 = y_t**2 * h**2 / 2
    mW_J2 = g_W**2 * h**2 / 4
    mZ_J2 = (g_W**2 + g_Y**2) * h**2 / 4

    V1_s = cw_term(e1_J, mu2_J, 1, mp.mpf('1.5')) + cw_term(e2_J, mu2_J, 1, mp.mpf('1.5'))
    V1_H = cw_term(mH_r_J2, mu2_J, 1, mp.mpf('1.5')) + cw_term(mH_g_J2, mu2_J, 3, mp.mpf('1.5'))
    V1_t = cw_term(mt_J2, mu2_J, -12, mp.mpf('1.5'))
    V1_WZ = cw_term(mW_J2, mu2_J, 6, mp.mpf('5') / mp.mpf('6')) + cw_term(mZ_J2, mu2_J, 3, mp.mpf('5') / mp.mpf('6'))
    return V1_s + V1_H + V1_t + V1_WZ

# Parameters (M_P = 1 units)
lam_v = mp.mpf('0.05')
lam_Hphi_v = mp.mpf('0.35')
lam_H_v = mp.mpf('0.01')
y_t_v = mp.mpf('0.45')
g_W_v = mp.mpf('0.52')
g_Y_v = mp.mpf('0.40')
xi_v = mp.mpf('1000')
h_v = mp.mpf('0.001')  # non-zero Higgs probe to test top/W/Z invariance too

test_cases = [
    ("ratio1_valley", mp.mpf('1.0'), mp.mpf('5.5'), mp.mpf('1.0')),
    ("ratio2_valley", mp.mpf('2.0'), mp.mpf('5.5'), mp.mpf('1.0')),
    ("ratio5_valley", mp.mpf('5.0'), mp.mpf('5.5'), mp.mpf('1.0')),
    ("ratio2_off_valley", mp.mpf('2.0'), mp.mpf('5.5'), mp.mpf('1.3')),
]

records = []
for name, ratio, s_v, phi_mult in test_cases:
    alpha_v = ratio * xi_v**2
    Om2_v = mp.exp(beta * s_v)
    Om_v = mp.sqrt(Om2_v)
    phi_valley = mp.sqrt(xi_v / (xi_v**2 + alpha_v * lam_v) * (Om2_v - 1))
    phi_v = phi_valley * phi_mult
    chi_v = (Om2_v - 1 - xi_v * phi_v**2) / alpha_v

    # Test 1: Fixed Einstein-frame scale mu_E = mu_0 <=> mu_J = Omega * mu_0
    mu0 = mp.mpf('1e-3')
    V1E_fixed, eigs, sm_masses = compute_full_1loop_E(s_v, phi_v, h_v, alpha_v, xi_v, lam_v, lam_Hphi_v, lam_H_v, y_t_v, g_W_v, g_Y_v, mu0)
    V1J_fixed = compute_full_1loop_J(chi_v, phi_v, h_v, alpha_v, xi_v, lam_v, lam_Hphi_v, lam_H_v, y_t_v, g_W_v, g_Y_v, Om_v * mu0)
    rel_err_fixed = abs(V1E_fixed - V1J_fixed / Om2_v**2) / abs(V1E_fixed)

    # Test 2: Prescription II: mu_E = phi / Omega <=> mu_J = phi
    mu_II_E = phi_v / Om_v
    mu_II_J = phi_v
    V1E_II, _, _ = compute_full_1loop_E(s_v, phi_v, h_v, alpha_v, xi_v, lam_v, lam_Hphi_v, lam_H_v, y_t_v, g_W_v, g_Y_v, mu_II_E)
    V1J_II = compute_full_1loop_J(chi_v, phi_v, h_v, alpha_v, xi_v, lam_v, lam_Hphi_v, lam_H_v, y_t_v, g_W_v, g_Y_v, mu_II_J)
    rel_err_II = abs(V1E_II - V1J_II / Om2_v**2) / abs(V1E_II)

    # Test 3: Prescription I mismatch: mu_E = phi vs mu_J = phi (inconsistent!)
    mu_I_E = phi_v
    V1E_I, _, _ = compute_full_1loop_E(s_v, phi_v, h_v, alpha_v, xi_v, lam_v, lam_Hphi_v, lam_H_v, y_t_v, g_W_v, g_Y_v, mu_I_E)
    rel_err_I_vs_Jphi = abs(V1E_I - V1J_II / Om2_v**2) / abs(V1E_I)

    print(f"\n[{name}] s={float(s_v):.2f}, Omega={float(Om_v):.4f}, phi={float(phi_v):.5f}, phi/Omega={float(phi_v/Om_v):.5f}")
    print(f"  VD eigvals (E): e1={float(eigs[0]):.6e}, e2={float(eigs[1]):.6e}")
    print(f"  SM m_H,E={float(mp.sqrt(sm_masses[0])):.6e}, m_t,E={float(mp.sqrt(sm_masses[2])):.6e}, m_W,E={float(mp.sqrt(sm_masses[3])):.6e}")
    print(f"  V1_E (mu_E=mu0):           {float(V1E_fixed):.10e}")
    print(f"  Omega^-4 V1_J (mu_J=Om*mu0): {float(V1J_fixed / Om2_v**2):.10e}  | rel_err = {float(rel_err_fixed):.3e}")
    print(f"  V1_E (Presc II, phi/Om):   {float(V1E_II):.10e}  | rel_err vs J(mu_J=phi) = {float(rel_err_II):.3e}")
    print(f"  V1_E (Presc I,  phi):      {float(V1E_I):.10e}  | rel_err vs J(mu_J=phi) = {float(rel_err_I_vs_Jphi):.3e}")

    records.append({
        "name": name,
        "alpha_over_xi2": float(ratio),
        "s": float(s_v),
        "Omega": float(Om_v),
        "phi": float(phi_v),
        "phi_over_Omega": float(phi_v / Om_v),
        "e1_VD_E": float(eigs[0]),
        "e2_VD_E": float(eigs[1]),
        "mH_E": float(mp.sqrt(sm_masses[0])),
        "V1E_fixed": float(V1E_fixed),
        "rel_err_fixed_Weyl": float(rel_err_fixed),
        "V1E_PrescII": float(V1E_II),
        "rel_err_PrescII_Weyl": float(rel_err_II),
        "V1E_PrescI": float(V1E_I),
        "rel_err_PrescI_vs_Jphi": float(rel_err_I_vs_Jphi),
    })

with open("step2_weyl_invariance.json", "w") as f:
    json.dump(records, f, indent=2)
print("\nSaved step2_weyl_invariance.json")
