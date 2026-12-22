"""
Exact 2-loop SM + Real Singlet Scalar Portal RGE solver.
Based on Buttazzo et al. (2013) arXiv:1307.3536 Appendix A for SM matching & 2-loop RGEs,
and Machacek-Vaughn / Elias-Miro et al. (2012) arXiv:1203.0237 for the real Z2 singlet portal.

Potential normalization:
  V(H, phi) = -mu_H^2 |H|^2 + lam_H |H|^4 + 1/2 m_phi^2 phi^2 + 1/4 lam_phi phi^4 + 1/2 lam_Hphi phi^2 |H|^2
"""
import numpy as np
from scipy.integrate import solve_ivp

M_P = 2.435e18  # Reduced Planck mass in GeV
V_EW = 246.22   # GeV
M_Z = 91.1876   # GeV
M_W = 80.377    # GeV

# PDG central values & 1-sigma uncertainties
PDG_MH = 125.25
PDG_MH_ERR = 0.17
PDG_MT = 172.69
PDG_MT_ERR = 0.30
PDG_ALPHAS = 0.1179


def sm_matching_at_mt(MH=PDG_MH, Mt=PDG_MT, alphas=PDG_ALPHAS):
    """
    Buttazzo et al. (2013) eqs. (57)-(62) MSbar couplings at mu = Mt.
    Uses standard (non-GUT) g' = gY, g = g2, g3, yt, lam_H.
    """
    dMt = Mt - 173.10
    dMH = MH - 125.09
    das = (alphas - 0.1184) / 0.0007

    # Note: Buttazzo et al. give g' (hypercharge, g1_GUT = sqrt(5/3)*g')
    gY = 0.35761 + 0.00011 * dMt
    g2 = 0.64822 + 0.00004 * dMt
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dMt
    yt = 0.93558 + 0.00550 * dMt - 0.00042 * das - 0.00042 * dMH
    lam_H = 0.12604 + 0.00206 * dMH - 0.00004 * dMt
    return gY, g2, g3, yt, lam_H


def sm_betas_2loop(gY, g2, g3, yt, lam):
    """
    2-loop SM beta functions in standard hypercharge normalization gY (= sqrt(3/5) g1_GUT).
    d x / d ln(mu) = beta1 / (16 pi^2) + beta2 / (16 pi^2)^2
    """
    gY2, g22, g32 = gY**2, g2**2, g3**2
    gY4, g24, g34 = gY2**2, g22**2, g32**2
    yt2, yt4, yt6 = yt**2, yt**4, yt**6
    lam2, lam3 = lam**2, lam**3

    # 1-loop (Buttazzo et al. 2013 eq. A.1)
    bgY_1 = (41.0 / 6.0) * gY**3
    bg2_1 = (-19.0 / 6.0) * g2**3
    bg3_1 = -7.0 * g3**3
    byt_1 = yt * (4.5 * yt2 - (17.0 / 12.0) * gY2 - 2.25 * g22 - 8.0 * g32)
    blam_1 = (24.0 * lam2 - 6.0 * yt4 + (3.0 / 8.0) * (2.0 * g24 + (g22 + gY2)**2)
              + lam * (12.0 * yt2 - 9.0 * g22 - 3.0 * gY2))

    # 2-loop (Buttazzo et al. 2013 eq. A.2)
    bgY_2 = gY**3 * ((199.0 / 18.0) * gY2 + (9.0 / 2.0) * g22 + (44.0 / 3.0) * g32 - (17.0 / 6.0) * yt2)
    bg2_2 = g2**3 * ((3.0 / 2.0) * gY2 + (35.0 / 6.0) * g22 + 12.0 * g32 - 1.5 * yt2)
    bg3_2 = g3**3 * ((11.0 / 6.0) * gY2 + 4.5 * g22 - 26.0 * g32 - 2.0 * yt2)

    byt_2 = yt * (
        -12.0 * yt4 + 6.0 * lam2 - 12.0 * lam * yt2
        + yt2 * ((131.0 / 16.0) * gY2 + (225.0 / 16.0) * g22 + 36.0 * g32)
        + (1187.0 / 216.0) * gY4 - 0.75 * gY2 * g22 + (19.0 / 9.0) * gY2 * g32
        - (23.0 / 4.0) * g24 + 9.0 * g22 * g32 - 108.0 * g34
    )

    blam_2 = (
        -312.0 * lam3 - 144.0 * lam2 * yt2 - 3.0 * lam * yt4 + 30.0 * yt6
        + 36.0 * lam2 * (3.0 * g22 + gY2)
        + lam * yt2 * ((85.0 / 6.0) * gY2 + (45.0 / 2.0) * g22 + 80.0 * g32)
        - yt4 * ((8.0 / 3.0) * gY2 + 32.0 * g32)
        + yt2 * (-(19.0 / 4.0) * gY4 + (21.0 / 2.0) * gY2 * g22 - (9.0 / 4.0) * g24)
        + lam * (-(73.0 / 8.0) * g24 + (39.0 / 4.0) * g22 * gY2 + (629.0 / 24.0) * gY4)
        + (305.0 / 16.0) * g2**6 - (289.0 / 48.0) * g24 * gY2 - (559.0 / 48.0) * g22 * gY4 - (379.0 / 48.0) * gY**6
    )

    return (bgY_1, bg2_1, bg3_1, byt_1, blam_1), (bgY_2, bg2_2, bg3_2, byt_2, blam_2)


def singlet_portal_betas_2loop(gY, g2, g3, yt, lamH, lamHp, lamp):
    """
    Additional 1-loop and 2-loop beta functions from real Z2 singlet portal:
      V_portal = 1/2 lamHp phi^2 |H|^2 + 1/4 lamp phi^4
    In standard hypercharge gY normalization (g1_GUT^2 = 5/3 gY^2).
    """
    gY2, g22, g32 = gY**2, g2**2, g3**2
    gY4, g24 = gY2**2, g22**2
    yt2, yt4 = yt**2, yt**4

    # 1-loop
    d_blamH_1 = 0.5 * lamHp**2
    blamHp_1 = lamHp * (12.0 * lamH + 6.0 * lamp + 4.0 * lamHp + 6.0 * yt2 - 4.5 * g22 - 1.5 * gY2)
    blamp_1 = 18.0 * lamp**2 + 2.0 * lamHp**2

    # 2-loop
    d_byt_2 = 0.25 * yt * lamHp**2
    d_blamH_2 = -2.0 * lamHp**3 - 5.0 * lamH * lamHp**2
    blamHp_2 = lamHp * (
        -10.5 * lamHp**2 - 60.0 * lamH**2 - 15.0 * lamp**2
        - 72.0 * lamH * lamHp - 36.0 * lamp * lamHp
        - 24.0 * lamH * yt2 - 12.0 * lamHp * yt2 - 13.5 * yt4
        + lamHp * (1.5 * gY2 + 4.5 * g22)
        + 36.0 * lamH * (gY2 / 3.0 + g22)
        + yt2 * ((17.0 / 4.0) * gY2 + (45.0 / 4.0) * g22 + 40.0 * g32)
        + (557.0 / 96.0) * gY4 - (145.0 / 16.0) * g24 + (3.0 / 16.0) * gY2 * g22
    )
    blamp_2 = (
        -204.0 * lamp**3 - 20.0 * lamp * lamHp**2 - 8.0 * lamHp**3
        - 12.0 * yt2 * lamHp**2 + lamHp**2 * (4.0 * gY2 + 12.0 * g22)
    )
    return (d_blamH_1, blamHp_1, blamp_1), (d_byt_2, d_blamH_2, blamHp_2, blamp_2)


def run_rge(
    MH=PDG_MH,
    Mt=PDG_MT,
    alphas=PDG_ALPHAS,
    M_phi=None,
    lam_Hphi_thr=0.0,
    lam_phi_thr=0.01,
    use_threshold_jump=False,
    mu_max=M_P,
    max_step=0.1,
    n_points=400,
):
    """
    Integrate 2-loop RGEs from mu = Mt to mu_max.
    If M_phi is provided and M_phi > Mt, integrate pure SM from Mt to M_phi,
    then optionally apply tree-level jump delta_lam_H = lam_Hphi^2 / (4 * lam_phi) at M_phi,
    and integrate SM + singlet portal from M_phi to mu_max.
    If M_phi is None, run pure SM.
    """
    c1 = 1.0 / (16.0 * np.pi**2)
    c2 = c1**2

    gY0, g20, g30, yt0, lamH0 = sm_matching_at_mt(MH, Mt, alphas)
    t0 = np.log(Mt)
    t_max = np.log(mu_max)

    def rhs_sm(t, y):
        gY, g2, g3, yt, lamH = y
        if any(abs(v) > 50.0 or not np.isfinite(v) for v in y):
            return [0.0] * 5
        b1, b2 = sm_betas_2loop(gY, g2, g3, yt, lamH)
        return [c1 * b1[i] + c2 * b2[i] for i in range(5)]

    def rhs_full(t, y):
        gY, g2, g3, yt, lamH, lamHp, lamp = y
        if any(abs(v) > 50.0 or not np.isfinite(v) for v in y):
            return [0.0] * 7
        b1, b2 = sm_betas_2loop(gY, g2, g3, yt, lamH)
        p1, p2 = singlet_portal_betas_2loop(gY, g2, g3, yt, lamH, lamHp, lamp)
        return [
            c1 * b1[0] + c2 * b2[0],
            c1 * b1[1] + c2 * b2[1],
            c1 * b1[2] + c2 * b2[2],
            c1 * b1[3] + c2 * (b2[3] + p2[0]),
            c1 * (b1[4] + p1[0]) + c2 * (b2[4] + p2[1]),
            c1 * p1[1] + c2 * p2[2],
            c1 * p1[2] + c2 * p2[3],
        ]

    # Stop event if any coupling hits Landau pole 4*pi
    def landau_event(t, y):
        return 4.0 * np.pi - np.max(np.abs(y))
    landau_event.terminal = True
    landau_event.direction = -1

    y_sm0 = [gY0, g20, g30, yt0, lamH0]

    if M_phi is None or lam_Hphi_thr == 0.0 and lam_phi_thr == 0.0:
        t_eval = np.linspace(t0, t_max, n_points)
        sol = solve_ivp(rhs_sm, (t0, t_max), y_sm0, method="RK45",
                        rtol=1e-9, atol=1e-11, max_step=max_step,
                        t_eval=t_eval, events=landau_event)
        ts = sol.t
        ys = sol.y
        lamHp_arr = np.zeros_like(ts)
        lamp_arr = np.zeros_like(ts)
        landau_hit = len(sol.t_events[0]) > 0
        landau_mu = float(np.exp(sol.t_events[0][0])) if landau_hit else None
        delta_lam = 0.0
    else:
        t_thr = max(t0, np.log(M_phi))
        if t_thr > t0:
            n1 = max(10, int(n_points * (t_thr - t0) / (t_max - t0)))
            t_eval1 = np.linspace(t0, t_thr, n1)
            sol1 = solve_ivp(rhs_sm, (t0, t_thr), y_sm0, method="RK45",
                             rtol=1e-9, atol=1e-11, max_step=max_step,
                             t_eval=t_eval1, events=landau_event)
            y_thr_sm = list(sol1.y[:, -1])
            ts1 = sol1.t[:-1]
            ys1 = sol1.y[:, :-1]
        else:
            y_thr_sm = y_sm0
            ts1 = np.array([])
            ys1 = np.empty((5, 0))

        delta_lam = (lam_Hphi_thr**2 / (4.0 * lam_phi_thr)) if use_threshold_jump else 0.0
        y_full0 = [y_thr_sm[0], y_thr_sm[1], y_thr_sm[2], y_thr_sm[3],
                   y_thr_sm[4] + delta_lam, lam_Hphi_thr, lam_phi_thr]

        n2 = max(20, n_points - len(ts1))
        t_eval2 = np.linspace(t_thr, t_max, n2)
        sol2 = solve_ivp(rhs_full, (t_thr, t_max), y_full0, method="RK45",
                         rtol=1e-9, atol=1e-11, max_step=max_step,
                         t_eval=t_eval2, events=landau_event)
        landau_hit = len(sol2.t_events[0]) > 0
        landau_mu = float(np.exp(sol2.t_events[0][0])) if landau_hit else None

        ts = np.concatenate([ts1, sol2.t])
        ys = np.hstack([ys1, sol2.y[:5, :]])
        lamHp_arr = np.concatenate([np.zeros(len(ts1)), sol2.y[5, :]])
        lamp_arr = np.concatenate([np.zeros(len(ts1)), sol2.y[6, :]])

    mu = np.exp(ts)
    lamH = ys[4, :]
    min_lamH = float(np.min(lamH))
    min_idx = int(np.argmin(lamH))
    mu_min_lamH = float(mu[min_idx])

    # Find instability scale mu_I where lamH crosses 0
    neg_idx = np.where(lamH < 0.0)[0]
    if len(neg_idx) > 0:
        i = neg_idx[0]
        if i > 0:
            # linear interpolation in log(mu)
            frac = -lamH[i - 1] / (lamH[i] - lamH[i - 1])
            mu_I = float(np.exp(ts[i - 1] + frac * (ts[i] - ts[i - 1])))
        else:
            mu_I = float(mu[0])
    else:
        mu_I = None

    max_coupling = float(max(
        np.max(np.abs(ys)),
        np.max(np.abs(lamHp_arr)) if len(lamHp_arr) else 0.0,
        np.max(np.abs(lamp_arr)) if len(lamp_arr) else 0.0,
    ))

    return {
        "mu": mu,
        "gY": ys[0, :],
        "g2": ys[1, :],
        "g3": ys[2, :],
        "yt": ys[3, :],
        "lamH": lamH,
        "lamHp": lamHp_arr,
        "lamp": lamp_arr,
        "delta_lam_jump": float(delta_lam),
        "min_lamH": min_lamH,
        "mu_min_lamH": mu_min_lamH,
        "mu_I": mu_I,
        "stable_to_MP": (mu_I is None) and (not landau_hit),
        "landau_hit": landau_hit,
        "landau_mu": landau_mu,
        "max_coupling": max_coupling,
        "lamH_MP": float(lamH[-1]) if not landau_hit else float("nan"),
        "lamHp_MP": float(lamHp_arr[-1]) if not landau_hit else float("nan"),
        "lamp_MP": float(lamp_arr[-1]) if not landau_hit else float("nan"),
    }


if __name__ == "__main__":
    print("=== Pure SM 2-loop Stability Baseline ===")
    for label, mh, mt in [
        ("PDG central", PDG_MH, PDG_MT),
        ("Mt +1sigma", PDG_MH, PDG_MT + PDG_MT_ERR),
        ("Mt -1sigma", PDG_MH, PDG_MT - PDG_MT_ERR),
        ("MH +1sigma", PDG_MH + PDG_MH_ERR, PDG_MT),
        ("MH -1sigma", PDG_MH - PDG_MH_ERR, PDG_MT),
        ("Best-case (MH+1s, Mt-1s)", PDG_MH + PDG_MH_ERR, PDG_MT - PDG_MT_ERR),
        ("Worst-case (MH-1s, Mt+1s)", PDG_MH - PDG_MH_ERR, PDG_MT + PDG_MT_ERR),
    ]:
        res = run_rge(MH=mh, Mt=mt, alphas=PDG_ALPHAS)
        mu_i_str = f"{res['mu_I']:.2e} GeV" if res["mu_I"] else "NONE"
        print(f"  {label:28s}: mu_I = {mu_i_str:14s}, min_lamH = {res['min_lamH']:+.5f}, lamH(M_P) = {res['lamH_MP']:+.5f}")
