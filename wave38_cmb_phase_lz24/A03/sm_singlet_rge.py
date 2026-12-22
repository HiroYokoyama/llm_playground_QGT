"""
Canonical 2-loop Standard Model + real singlet scalar (Z2-symmetric) RGEs.
Portal convention: V_portal = (1/2) * lambda_Hphi * |H|^2 * phi^2
Higgs potential:   V_H = mu_H^2 |H|^2 + lambda_H |H|^4  (so m_H^2 = 2 lambda_H v^2)
Singlet potential: V_phi = (1/2) mu_phi^2 phi^2 + (1/4) lambda_phi phi^4

PDG 2024 central values:
  m_t = 172.57 +- 0.29 GeV
  m_H = 125.20 +- 0.11 GeV
  alpha_s(M_Z) = 0.1180 +- 0.0009
  M_W = 80.3692 GeV, M_Z = 91.1880 GeV, v = 246.21965 GeV

2-loop SM beta functions and matching at mu = m_t follow Buttazzo et al. (2013),
arXiv:1307.3536 Appendix A (with GUT normalization g1^2 = (5/3) g'^2).
"""
import numpy as np
from scipy.integrate import solve_ivp

# Physical constants (PDG 2024)
M_T_PDG = 172.57
M_T_ERR = 0.29
M_H_PDG = 125.20
M_H_ERR = 0.11
ALPHA_S_PDG = 0.1180
ALPHA_S_ERR = 0.0009
M_W_PDG = 80.3692
M_Z_PDG = 91.1880
V_EW = 246.21965
M_P_REDUCED = 2.435e18   # GeV
M_P_FULL = 1.2209e19     # GeV

PI = np.pi
K1 = 1.0 / (16.0 * PI**2)
K2 = K1**2


def sm_msbar_at_mt(m_t=M_T_PDG, m_h=M_H_PDG, alpha_s=ALPHA_S_PDG, m_w=M_W_PDG):
    """
    2-loop MS-bar boundary conditions at mu = m_t, following Buttazzo et al. (2013)
    Eqs. (A.1)-(A.6) linearized around the reference point.
    Returns (g1, g2, g3, yt, lam_H) with GUT-normalized g1 = sqrt(5/3) g'.
    """
    dm_t = m_t - 173.34
    dm_h = m_h - 125.15
    da_s = alpha_s - 0.1184
    dm_w = m_w - 80.384

    # Buttazzo et al. 2013 Table 1 / Appendix A exact linearized formulas at mu = m_t
    lam_H = (0.12604
             + 0.00206 * dm_h
             - 0.00004 * dm_t
             + 0.00004 * (da_s / 0.0007))
    # Note: Buttazzo quotes lambda(m_t) with tiny alpha_s dependence; keep consistent
    yt = (0.93690
          + 0.00556 * dm_t
          - 0.00042 * (da_s / 0.0007)
          - 0.00003 * dm_h)
    g3 = (1.1666
          + 0.00314 * (da_s / 0.0007)
          - 0.00046 * dm_t)
    g2 = (0.64779
          + 0.00004 * dm_t
          + 0.00011 * (dm_w / 0.015))
    # g' (hypercharge) -> GUT normalized g1 = sqrt(5/3) g'
    g_prime = (0.35830
               + 0.00011 * dm_t
               - 0.00020 * (dm_w / 0.015))
    g1 = np.sqrt(5.0 / 3.0) * g_prime
    return g1, g2, g3, yt, lam_H


def beta_functions(t, y, m_phi=1000.0):
    """
    2-loop RGE system in t = ln(mu / GeV).
    State y = [g1, g2, g3, yt, lam_H, lam_Hp, lam_p]
    with GUT-normalized g1 = sqrt(5/3) g'.
    Singlet phi decouples below mu = m_phi.
    """
    g1, g2, g3, yt, lam, lhp, lp = y
    g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
    g1_4, g2_4, g3_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2
    yt2, yt4 = yt*yt, yt**4
    lam2 = lam*lam
    lhp2 = lhp*lhp
    lp2 = lp*lp

    # Singlet threshold activation
    active = 1.0 if (np.exp(t) >= m_phi) else 0.0

    # --- 1-loop beta functions (SM + singlet) ---
    b1_g1 = (41.0 / 10.0) * g1**3
    b1_g2 = -(19.0 / 6.0) * g2**3
    b1_g3 = -7.0 * g3**3

    b1_yt = yt * ((9.0 / 2.0) * yt2 - (17.0 / 20.0) * g1_2 - (9.0 / 4.0) * g2_2 - 8.0 * g3_2)

    b1_lam = (24.0 * lam2
              - 3.0 * lam * (3.0 * g2_2 + (3.0 / 5.0) * g1_2)
              + (3.0 / 8.0) * (2.0 * g2_4 + (g2_2 + (3.0 / 5.0) * g1_2)**2)
              + 12.0 * lam * yt2
              - 6.0 * yt4
              + active * 0.5 * lhp2)

    # Portal & singlet 1-loop (canonical V = (1/2) lhp |H|^2 phi^2 + (1/4) lp phi^4)
    b1_lhp = active * lhp * (
        12.0 * lam + 6.0 * lp + 4.0 * lhp
        + 6.0 * yt2 - (9.0 / 2.0) * g2_2 - (9.0 / 10.0) * g1_2
    )
    b1_lp = active * (18.0 * lp2 + 2.0 * lhp2)

    # --- 2-loop beta functions (Buttazzo et al. 2013 Appendix A, GUT-normalized g1) ---
    b2_g1 = g1**3 * (
        (199.0 / 50.0) * g1_2 + (27.0 / 10.0) * g2_2 + (44.0 / 5.0) * g3_2 - (17.0 / 10.0) * yt2
    )
    b2_g2 = g2**3 * (
        (9.0 / 10.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - (3.0 / 2.0) * yt2
    )
    b2_g3 = g3**3 * (
        (11.0 / 10.0) * g1_2 + (9.0 / 2.0) * g2_2 - 26.0 * g3_2 - 2.0 * yt2
    )

    b2_yt = yt * (
        -12.0 * yt4 + 6.0 * lam2 - 12.0 * lam * yt2
        + yt2 * ((131.0 / 16.0) * (3.0 / 5.0) * g1_2 + (225.0 / 16.0) * g2_2 + 36.0 * g3_2)
        + (1187.0 / 216.0) * (9.0 / 25.0) * g1_4 - (3.0 / 4.0) * (3.0 / 5.0) * g1_2 * g2_2
        + (19.0 / 9.0) * (3.0 / 5.0) * g1_2 * g3_2 - (23.0 / 4.0) * g2_4
        + 9.0 * g2_2 * g3_2 - 108.0 * g3_4
        + active * 0.25 * lhp2
    )

    gp2 = (3.0 / 5.0) * g1_2
    gp4 = gp2 * gp2
    gp6 = gp4 * gp2
    g2_6 = g2_4 * g2_2

    b2_lam = (
        -312.0 * lam**3
        - 144.0 * lam2 * yt2
        + 36.0 * lam2 * (3.0 * g2_2 + gp2)
        - 3.0 * lam * yt4
        + lam * yt2 * ((85.0 / 6.0) * gp2 + (45.0 / 2.0) * g2_2 + 80.0 * g3_2)
        - (73.0 / 8.0) * lam * g2_4
        + (39.0 / 4.0) * lam * g2_2 * gp2
        + (629.0 / 24.0) * lam * gp4
        + 30.0 * yt**6
        - 32.0 * yt4 * g3_2
        - (8.0 / 3.0) * yt4 * gp2
        - (9.0 / 4.0) * yt2 * g2_4
        + (21.0 / 2.0) * yt2 * g2_2 * gp2
        - (19.0 / 4.0) * yt2 * gp4
        + (305.0 / 16.0) * g2_6
        - (289.0 / 48.0) * g2_4 * gp2
        - (559.0 / 48.0) * g2_2 * gp4
        - (379.0 / 48.0) * gp6
        + active * (-5.0 * lam * lhp2 - 2.0 * lhp**3)
    )

    # 2-loop singlet & portal contributions (Elias-Miro et al. 2012, Falkowski et al. 2015)
    b2_lhp = active * lhp * (
        -60.0 * lam2 - 15.0 * lp2 - (21.0 / 2.0) * lhp2
        - 72.0 * lam * lhp - 36.0 * lp * lhp
        - 72.0 * lam * yt2 - 12.0 * lhp * yt2 - (27.0 / 2.0) * yt4
        + 24.0 * lam * (3.0 * g2_2 + gp2)
        + lhp * (2.0 * g2_2 + (2.0 / 3.0) * gp2)
        + 40.0 * yt2 * g3_2 + (45.0 / 4.0) * yt2 * g2_2 + (85.0 / 12.0) * yt2 * gp2
        - (145.0 / 16.0) * g2_4 + (15.0 / 8.0) * g2_2 * gp2 + (557.0 / 48.0) * gp4
    )

    b2_lp = active * (
        -312.0 * lp**3 - 20.0 * lp * lhp2 - 8.0 * lhp**3
        - 12.0 * lhp2 * yt2 + 2.0 * lhp2 * (3.0 * g2_2 + gp2)
    )

    return np.array([
        K1 * b1_g1 + K2 * b2_g1,
        K1 * b1_g2 + K2 * b2_g2,
        K1 * b1_g3 + K2 * b2_g3,
        K1 * b1_yt + K2 * b2_yt,
        K1 * b1_lam + K2 * b2_lam,
        K1 * b1_lhp + K2 * b2_lhp,
        K1 * b1_lp + K2 * b2_lp,
    ])


def run_rge(m_t=M_T_PDG, m_h=M_H_PDG, alpha_s=ALPHA_S_PDG, m_w=M_W_PDG,
            lam_hp0=0.0, lam_p0=0.01, m_phi=1000.0, mu_max=1.0e20, n_pts=2000):
    """
    Integrate the 2-loop SM + real singlet RGE from mu = m_t to mu_max.
    Returns dict with arrays mu, g1, g2, g3, yt, lam_H, lam_Hp, lam_p, lam_eff.
    """
    g1, g2, g3, yt, lam_H = sm_msbar_at_mt(m_t=m_t, m_h=m_h, alpha_s=alpha_s, m_w=m_w)
    y0 = np.array([g1, g2, g3, yt, lam_H, lam_hp0, lam_p0], dtype=float)
    t0 = np.log(m_t)
    t1 = np.log(mu_max)

    # Split integration at m_phi if m_t < m_phi < mu_max to keep ODE solver exact across step
    if m_t < m_phi < mu_max:
        t_split = np.log(m_phi)
        n1 = max(20, int(n_pts * (t_split - t0) / (t1 - t0)))
        n2 = max(100, n_pts - n1)
        t_eval1 = np.linspace(t0, t_split, n1, endpoint=False)
        t_eval2 = np.linspace(t_split, t1, n2)
        sol1 = solve_ivp(lambda t, y: beta_functions(t, y, m_phi=m_phi),
                         (t0, t_split), y0, method='RK45', t_eval=t_eval1,
                         rtol=1e-9, atol=1e-11)
        y_split = sol1.y[:, -1] if len(t_eval1) > 0 else y0
        sol2 = solve_ivp(lambda t, y: beta_functions(t, y, m_phi=m_phi),
                         (t_split, t1), y_split, method='RK45', t_eval=t_eval2,
                         rtol=1e-9, atol=1e-11)
        t_all = np.concatenate([sol1.t, sol2.t])
        y_all = np.concatenate([sol1.y, sol2.y], axis=1)
        success = sol1.success and sol2.success
    else:
        t_eval = np.linspace(t0, t1, n_pts)
        sol = solve_ivp(lambda t, y: beta_functions(t, y, m_phi=m_phi),
                        (t0, t1), y0, method='RK45', t_eval=t_eval,
                        rtol=1e-9, atol=1e-11)
        t_all = sol.t
        y_all = sol.y
        success = sol.success

    if not success or not np.all(np.isfinite(y_all)):
        return {'success': False}

    mu = np.exp(t_all)
    g1_a, g2_a, g3_a, yt_a, lam_a, lhp_a, lp_a = y_all
    gp_a = np.sqrt(3.0 / 5.0) * g1_a

    # 1-loop finite Coleman-Weinberg correction to lambda_eff at mu = h (h >> v, Buttazzo et al. 2013)
    # V_eff(h) = (1/4) lambda_eff(h) h^4
    # Delta lambda_eff = (1/(16 pi^2)) [ -3 yt^4 (ln(yt^2/2) - 3/2)
    #                                    + (3/8) g2^4 (ln(g2^2/4) - 5/6)
    #                                    + (3/16) (g2^2+gp^2)^2 (ln((g2^2+gp^2)/4) - 5/6)
    #                                    + (1/16) lhp^2 (ln(lhp/2) - 3/2) * step ]
    dlam_top = -3.0 * yt_a**4 * (np.log(np.maximum(yt_a**2 / 2.0, 1e-30)) - 1.5)
    dlam_W = (3.0 / 8.0) * g2_a**4 * (np.log(np.maximum(g2_a**2 / 4.0, 1e-30)) - 5.0 / 6.0)
    gZ2 = g2_a**2 + gp_a**2
    dlam_Z = (3.0 / 16.0) * gZ2**2 * (np.log(np.maximum(gZ2 / 4.0, 1e-30)) - 5.0 / 6.0)
    active_mask = (mu >= m_phi).astype(float)
    dlam_phi = active_mask * (1.0 / 16.0) * lhp_a**2 * (
        np.log(np.maximum(0.5 * np.abs(lhp_a), 1e-30)) - 1.5
    )
    lam_eff = lam_a + K1 * (dlam_top + dlam_W + dlam_Z + dlam_phi)

    # Check perturbativity (Landau pole / |coupling| > 4 pi)
    pert_ok = bool(np.all(np.abs(lam_a[mu <= M_P_REDUCED]) < 4.0 * PI) and
                   np.all(np.abs(lhp_a[mu <= M_P_REDUCED]) < 4.0 * PI) and
                   np.all(np.abs(lp_a[mu <= M_P_REDUCED]) < 4.0 * PI))

    return {
        'success': True,
        'pert_ok': pert_ok,
        'mu': mu,
        'g1': g1_a, 'g2': g2_a, 'g3': g3_a, 'yt': yt_a,
        'lam_H': lam_a, 'lam_Hp': lhp_a, 'lam_p': lp_a,
        'lam_eff': lam_eff,
    }


def analyze_sm_baseline():
    """Print quick diagnostic for pure SM PDG 2024 central and +-1sigma, +-2sigma."""
    print("=== Pure SM 2-loop RGE Diagnostic (PDG 2024) ===")
    for label, dm_t, da_s in [
        ("Central", 0.0, 0.0),
        ("m_t +1sig", +1.0, 0.0),
        ("m_t -1sig", -1.0, 0.0),
        ("m_t +2sig", +2.0, 0.0),
        ("m_t -2sig", -2.0, 0.0),
        ("a_s -1sig", 0.0, -1.0),
        ("a_s +1sig", 0.0, +1.0),
        ("a_s -2sig", 0.0, -2.0),
        ("a_s +2sig", 0.0, +2.0),
        ("m_t +2sig, a_s -2sig", +2.0, -2.0),
        ("m_t -2sig, a_s +2sig", -2.0, +2.0),
    ]:
        r = run_rge(m_t=M_T_PDG + dm_t * M_T_ERR,
                    alpha_s=ALPHA_S_PDG + da_s * ALPHA_S_ERR)
        mu = r['mu']
        lam = r['lam_H']
        leff = r['lam_eff']
        mask = mu <= M_P_FULL
        idx_min = np.argmin(leff[mask])
        mu_min = mu[mask][idx_min]
        leff_min = leff[mask][idx_min]
        lam_min = np.min(lam[mask])
        # Zero crossing of lam_eff
        neg = np.where(leff[mask] < 0)[0]
        mu0 = mu[mask][neg[0]] if len(neg) > 0 else np.inf
        print(f"  {label:22s}: mu0(eff)={mu0:9.2e} GeV | lam_eff_min={leff_min:+.5f} @ {mu_min:.2e} GeV | lam_H_min={lam_min:+.5f}")


if __name__ == '__main__':
    analyze_sm_baseline()
