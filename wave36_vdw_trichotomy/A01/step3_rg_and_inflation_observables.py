import csv
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

print("=== STEP 3: RG-IMPROVED EFFECTIVE POTENTIAL & INFLATION OBSERVABLES (N* = 55.3) ===")

BETA = np.sqrt(2.0 / 3.0)
N_STAR = 55.3
A_S_OBS = 2.1e-9
LAM_HPHI = 0.35
LAM_PHI_0 = 0.05  # baseline singlet quartic at pivot scale mu_0
# Standard 1-loop RG beta function for V = (lam_phi/4) phi^4 + (lam_Hphi/2) phi^2 |H|^2 + lam_H |H|^4
# m_{H,i}^2 = (lam_Hphi/2) phi^2 (4 real dof) -> beta_{lam_phi} = (18 lam_phi^2 + 2 lam_Hphi^2) / (16 pi^2)
BETA_LAM_PHI = (18.0 * LAM_PHI_0**2 + 2.0 * LAM_HPHI**2) / (16.0 * np.pi**2)
print(f"beta_lam_phi(1-loop) = {BETA_LAM_PHI:.6e} (portal term = {2*LAM_HPHI**2/(16*np.pi**2):.6e})")

def lam_running(mu, mu0, beta_lam=BETA_LAM_PHI, lam0=LAM_PHI_0):
    return lam0 + beta_lam * np.log(np.maximum(mu, 1e-30) / mu0)

def compute_alpha_xi_from_ratio(ratio, lam0=LAM_PHI_0):
    """COBE/Planck normalization fixes alpha_eff = alpha + xi^2 / lam_phi."""
    # Pure Starobinsky plateau at N_* = 55.3
    # V_0 = 1 / (4 alpha_eff)
    # Approximate Starobinsky alpha_eff for A_s = 2.1e-9 at N_* = 55.3
    alpha_eff = 2.05e9
    xi2 = alpha_eff / (ratio + 1.0 / lam0)
    xi = np.sqrt(xi2)
    alpha = ratio * xi2
    return alpha, xi, alpha_eff

def valley_potential(s, alpha, xi, prescription, mu0=None, lam0=LAM_PHI_0):
    """Exact Einstein-frame valley potential V_E(s) with 1-loop RG-improved lam_phi(mu)."""
    Om2 = np.exp(BETA * s)
    Om = np.sqrt(Om2)
    # Tree-level valley phi(s)
    phi_tree = np.sqrt(np.maximum(0.0, xi / (xi**2 + alpha * lam0) * (Om2 - 1.0)))
    # Reference mu0 at s_ref = 5.45 if not passed
    if mu0 is None:
        Om2_ref = np.exp(BETA * 5.45)
        Om_ref = np.sqrt(Om2_ref)
        phi_ref = np.sqrt(xi / (xi**2 + alpha * lam0) * (Om2_ref - 1.0))
        if prescription == "Presc_I":
            mu0 = phi_ref
        elif prescription == "Presc_II":
            mu0 = phi_ref / Om_ref
        elif prescription == "VD_heavy":
            mu0 = np.sqrt(2.0 * xi**2 * phi_ref**2 / (alpha * Om2_ref))
        else:
            mu0 = phi_ref / Om_ref

    # Choose RG scale mu(s, phi)
    if prescription == "Starobinsky":
        lam_eff = lam0
    elif prescription == "Presc_I":
        mu = phi_tree
        lam_eff = lam_running(mu, mu0, BETA_LAM_PHI, lam0)
    elif prescription == "Presc_II":
        mu = phi_tree / Om
        lam_eff = lam_running(mu, mu0, BETA_LAM_PHI, lam0)
    elif prescription == "VD_heavy":
        # Heavy eigenvalue of M_VD^2 along valley: M_VD,2^2(s) = G^{phi phi} D_phi D_phi V_E
        m2_heavy = (
            2.0 * xi**2 * phi_tree**2 / (alpha * Om2)
            + 2.0 * lam0 * phi_tree**2 / Om2
            + (1.0 / (6.0 * alpha)) * (1.0 - 1.0 / Om2)
        )
        mu = np.sqrt(np.maximum(m2_heavy, 1e-30))
        lam_eff = lam_running(mu, mu0, BETA_LAM_PHI, lam0)
    elif prescription == "VD_mHE":
        # Physical Einstein-frame Higgs mass m_{H,E}(s) = sqrt(lam_Hphi/2) * phi / Omega
        mu = np.sqrt(0.5 * LAM_HPHI) * phi_tree / Om
        lam_eff = lam_running(mu, mu0, BETA_LAM_PHI, lam0)
    elif prescription == "VD_fixed_E":
        # Fixed Einstein-frame scale mu_E = mu_0 (exact Weyl invariance: mu_J = Omega * mu_0)
        lam_eff = lam0
    else:
        raise ValueError(prescription)

    # Exact valley potential with running lam_eff(s):
    # V_E,valley = (1 / (4 * (alpha + xi^2 / lam_eff))) * (1 - e^{-beta s})^2
    lam_eff = np.maximum(lam_eff, 1e-8)
    alpha_eff = alpha + xi**2 / lam_eff
    return (1.0 / (4.0 * alpha_eff)) * (1.0 - np.exp(-BETA * s))**2

def derivs(f, x, h=1e-4):
    """4th-order central finite differences for f', f'', f'''."""
    fm2, fm1, f0, fp1, fp2 = f(x - 2*h), f(x - h), f(x), f(x + h), f(x + 2*h)
    fp = (fm2 - 8*fm1 + 8*fp1 - fp2) / (12*h)
    fpp = (-fm2 + 16*fm1 - 30*f0 + 16*fp1 - fp2) / (12*h**2)
    fppp = (-fm2 + 2*fm1 - 2*fp1 + fp2) / (2*h**3)
    return f0, fp, fpp, fppp

def solve_inflation(alpha, xi, prescription):
    # First get reference scale mu0 at Starobinsky s_star
    V_star_fn = lambda s: valley_potential(s, alpha, xi, "Starobinsky")
    def eps_fn_star(s):
        v, vp, _, _ = derivs(V_star_fn, s)
        return 0.5 * (vp / v)**2
    s_end_star = brentq(lambda s: eps_fn_star(s) - 1.0, 0.2, 2.5)
    s_star_0 = brentq(
        lambda s: quad(lambda x: V_star_fn(x) / derivs(V_star_fn, x)[1], s_end_star, s, epsabs=1e-10, epsrel=1e-10)[0] - N_STAR,
        3.0, 7.0
    )
    Om2_0 = np.exp(BETA * s_star_0)
    Om_0 = np.sqrt(Om2_0)
    phi_0 = np.sqrt(xi / (xi**2 + alpha * LAM_PHI_0) * (Om2_0 - 1.0))
    if prescription == "Presc_I":
        mu0 = phi_0
    elif prescription == "Presc_II":
        mu0 = phi_0 / Om_0
    elif prescription == "VD_heavy":
        m2_h0 = 2.0 * xi**2 * phi_0**2 / (alpha * Om2_0) + 2.0 * LAM_PHI_0 * phi_0**2 / Om2_0 + (1.0/(6.0*alpha))*(1.0 - 1.0/Om2_0)
        mu0 = np.sqrt(m2_h0)
    elif prescription == "VD_mHE":
        mu0 = np.sqrt(0.5 * LAM_HPHI) * phi_0 / Om_0
    else:
        mu0 = phi_0 / Om_0

    V_fn = lambda s: valley_potential(s, alpha, xi, prescription, mu0=mu0)
    def eps_fn(s):
        v, vp, _, _ = derivs(V_fn, s)
        return 0.5 * (vp / v)**2

    s_end = brentq(lambda s: eps_fn(s) - 1.0, 0.2, 2.5)
    s_star = brentq(
        lambda s: quad(lambda x: V_fn(x) / derivs(V_fn, x)[1], s_end, s, epsabs=1e-10, epsrel=1e-10)[0] - N_STAR,
        3.0, 7.5
    )

    v, vp, vpp, vppp = derivs(V_fn, s_star, h=2e-4)
    eps = 0.5 * (vp / v)**2
    eta = vpp / v
    xi2_sr = (vp * vppp) / v**2
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps**2 - 2.0 * xi2_sr
    A_s = v / (24.0 * np.pi**2 * eps)
    return {
        "prescription": prescription,
        "s_end": float(s_end),
        "s_star": float(s_star),
        "epsilon": float(eps),
        "eta": float(eta),
        "n_s": float(n_s),
        "r": float(r),
        "alpha_s": float(alpha_s),
        "A_s": float(A_s),
    }

# P-ACT-LB 1-sigma range (ACT DR6 + Planck + LB, 2025): n_s = 0.9743 +/- 0.0034
NS_PACTLB_MEAN = 0.9743
NS_PACTLB_SIG = 0.0034

all_rows = []
prescriptions = ["Starobinsky", "Presc_I", "Presc_II", "VD_heavy", "VD_mHE", "VD_fixed_E"]

for ratio in [1.0, 2.0, 5.0]:
    alpha, xi, alpha_eff = compute_alpha_xi_from_ratio(ratio)
    print(f"\n--- alpha / xi^2 = {ratio:.1f}  (xi = {xi:.3e}, alpha = {alpha:.3e}, alpha_eff = {alpha_eff:.3e}) ---")
    print(f"{'Prescription':<14} {'n_s':>9} {'dn_s':>9} {'r':>9} {'alpha_s':>11} {'z_PACTLB':>9} {'P-ACT-LB 1sig':>14}")
    base = None
    for presc in prescriptions:
        res = solve_inflation(alpha, xi, presc)
        if base is None:
            base = res
        dns = res["n_s"] - base["n_s"]
        z = (res["n_s"] - NS_PACTLB_MEAN) / NS_PACTLB_SIG
        in_1sig = abs(z) <= 1.0
        res["alpha_over_xi2"] = ratio
        res["xi"] = float(xi)
        res["alpha"] = float(alpha)
        res["delta_n_s"] = float(dns)
        res["delta_r"] = float(res["r"] - base["r"])
        res["delta_alpha_s"] = float(res["alpha_s"] - base["alpha_s"])
        res["z_PACTLB"] = float(z)
        res["in_PACTLB_1sig"] = bool(in_1sig)
        all_rows.append(res)
        print(f"{presc:<14} {res['n_s']:9.5f} {dns:+9.5f} {res['r']:9.5f} {res['alpha_s']:+11.5e} {z:+9.2f} {'PASS' if in_1sig else 'FAIL':>14}")

with open("step3_observables.json", "w") as f:
    json.dump(all_rows, f, indent=2)

with open("step3_observables.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
    writer.writeheader()
    writer.writerows(all_rows)

print("\nSaved step3_observables.json and step3_observables.csv")
