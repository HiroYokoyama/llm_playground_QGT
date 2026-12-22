"""
2-loop Renormalization Group Equations (RGEs) for the Standard Model + real Z2-symmetric singlet.
Convention matching the W35 action:
  V(H, phi) = lambda_H (H^dag H)^2 + (lambda_phi / 4) phi^4 + (lambda_{H phi} / 2) (H^dag H) phi^2
where g_1 = sqrt(5/3) g' is in GUT normalization.
"""
import numpy as np
from scipy.integrate import solve_ivp

# PDG / Buttazzo et al. 2013 central values at mu = m_t = 172.76 GeV
MT_GEV = 172.76
MP_GEV = 2.435e18

SM_INIT_CENTRAL = dict(
    g1=0.461425,   # sqrt(5/3) * 0.3574
    g2=0.6480,
    g3=1.1666,
    yt=0.93558,
    lamH=0.12604,
)

# Approximate +/- 1 sigma uncertainties at m_t (dominated by m_t and alpha_s)
SM_INIT_PLUS1 = dict(g1=0.461425, g2=0.6480, g3=1.1695, yt=0.93258, lamH=0.12630)
SM_INIT_MINUS1 = dict(g1=0.461425, g2=0.6480, g3=1.1637, yt=0.93858, lamH=0.12578)


def rge_rhs(t, y, include_2loop=True):
    """d y / d(ln mu) for y = [g1, g2, g3, yt, lamH, lamHp, lamP]."""
    g1, g2, g3, yt, lamH, lamHp, lamP = y
    k1 = 1.0 / (16.0 * np.pi**2)
    k2 = k1**2

    g12, g22, g32 = g1**2, g2**2, g3**2
    g14, g24, g34 = g12**2, g22**2, g32**2
    yt2, yt4 = yt**2, yt**4

    # 1-loop beta functions
    bg1_1 = (41.0 / 10.0) * g1**3
    bg2_1 = (-19.0 / 6.0) * g2**3
    bg3_1 = -7.0 * g3**3
    byt_1 = yt * (4.5 * yt2 - 0.85 * g12 - 2.25 * g22 - 8.0 * g32)

    blamH_1 = (
        24.0 * lamH**2
        + 0.5 * lamHp**2
        - 3.0 * lamH * (0.6 * g12 + 3.0 * g22)
        + 0.375 * (0.6 * g12 + g22)**2
        + 0.75 * g24
        + 12.0 * lamH * yt2
        - 6.0 * yt4
    )
    blamHp_1 = lamHp * (
        12.0 * lamH
        + 6.0 * lamP
        + 4.0 * lamHp
        + 6.0 * yt2
        - 0.9 * g12
        - 4.5 * g22
    )
    blamP_1 = 18.0 * lamP**2 + 2.0 * lamHp**2

    if not include_2loop:
        return np.array([bg1_1, bg2_1, bg3_1, byt_1, blamH_1, blamHp_1, blamP_1]) * k1

    # 2-loop beta functions (Buttazzo et al. 2013 + Z2 real singlet portal terms)
    bg1_2 = g1**3 * (3.98 * g12 + 2.7 * g22 + 8.8 * g32 - 1.7 * yt2)
    bg2_2 = g2**3 * (0.9 * g12 + (35.0 / 6.0) * g22 + 12.0 * g32 - 1.5 * yt2)
    bg3_2 = g3**3 * (1.1 * g12 + 4.5 * g22 - 26.0 * g32 - 2.0 * yt2)

    byt_2 = yt * (
        -12.0 * yt4
        + 6.0 * lamH**2
        + 0.25 * lamHp**2
        - 12.0 * lamH * yt2
        + (131.0 / 16.0) * 0.6 * g12 * yt2
        + (225.0 / 16.0) * g22 * yt2
        + 36.0 * g32 * yt2
        + (1187.0 / 216.0) * (0.6**2) * g14
        - 0.75 * 0.6 * g12 * g22
        + (19.0 / 9.0) * 0.6 * g12 * g32
        - 5.75 * g24
        + 9.0 * g22 * g32
        - 108.0 * g34
    )

    g1p2 = 0.6 * g12  # g'^2
    g1p4 = g1p2**2
    blamH_2 = (
        -312.0 * lamH**3
        - 5.0 * lamH * lamHp**2
        - 2.0 * lamHp**3
        - 144.0 * lamH**2 * yt2
        + 36.0 * lamH**2 * (g1p2 + 3.0 * g22)
        - 3.0 * lamH * yt4
        + lamH * yt2 * (42.5 * 0.2 * g1p2 + 22.5 * g22 + 80.0 * g32)
        + 0.125 * (629.0 / 3.0) * g1p4 * lamH
        + 19.5 * g1p2 * g22 * lamH
        - (73.0 / 8.0) * g24 * lamH
        + 30.0 * yt**6
        - 32.0 * g32 * yt4
        - (8.0 / 3.0) * g1p2 * yt4
        - (9.0 / 4.0) * g24 * yt2
        + 10.5 * g1p2 * g22 * yt2
        - (19.0 / 4.0) * g1p4 * yt2
        + (305.0 / 16.0) * g2**6
        - (289.0 / 48.0) * g1p2 * g24
        - (559.0 / 48.0) * g1p4 * g22
        - (379.0 / 48.0) * g1p2**3
    )

    # Real singlet Z2 2-loop portal beta function
    blamHp_2 = lamHp * (
        -60.0 * lamH**2
        - 15.0 * lamP**2
        - 12.0 * lamH * lamHp
        - 12.0 * lamP * lamHp
        - 10.5 * lamHp**2
        - 72.0 * lamH * yt2
        - 13.5 * yt4
        + 24.0 * lamH * (0.6 * g12 + 3.0 * g22)
        + 12.0 * yt2 * (0.85 * g12 + 2.25 * g22 + 8.0 * g32)
        + (1671.0 / 400.0) * g14
        + (9.0 / 8.0) * g12 * g22
        - (145.0 / 16.0) * g24
        + (1.2 * g12 + 6.0 * g22 - 12.0 * yt2) * lamHp
    )

    blamP_2 = (
        -204.0 * lamP**3
        - 20.0 * lamP * lamHp**2
        - 8.0 * lamHp**3
        + 2.0 * lamHp**2 * (2.4 * g12 + 12.0 * g22 - 12.0 * yt2)
    )

    dy1 = np.array([bg1_1, bg2_1, bg3_1, byt_1, blamH_1, blamHp_1, blamP_1])
    dy2 = np.array([bg1_2, bg2_2, bg3_2, byt_2, blamH_2, blamHp_2, blamP_2])
    return k1 * dy1 + k2 * dy2


def solve_rge(lamHp_init, lamP_init=0.01, sm_init=None, include_2loop=True,
              mu_max=MP_GEV, n_pts=400):
    if sm_init is None:
        sm_init = SM_INIT_CENTRAL
    y0 = np.array([
        sm_init["g1"], sm_init["g2"], sm_init["g3"], sm_init["yt"],
        sm_init["lamH"], lamHp_init, lamP_init
    ])
    t_max = np.log(mu_max / MT_GEV)
    t_eval = np.linspace(0.0, t_max, n_pts)

    def landau_event(t, y):
        return 4.0 * np.pi - np.max(np.abs(y[4:]))
    landau_event.terminal = True
    landau_event.direction = -1

    sol = solve_ivp(
        lambda t, y: rge_rhs(t, y, include_2loop=include_2loop),
        (0.0, t_max), y0, t_eval=t_eval, method="DOP853",
        rtol=1e-10, atol=1e-12, events=landau_event
    )
    landau_hit = len(sol.t_events[0]) > 0
    mu = MT_GEV * np.exp(sol.t)
    return {
        "t": sol.t,
        "mu": mu,
        "mu_over_MP": mu / MP_GEV,
        "y": sol.y,
        "lamH": sol.y[4],
        "lamHp": sol.y[5],
        "lamP": sol.y[6],
        "lamH_min": float(np.min(sol.y[4])),
        "lamP_min": float(np.min(sol.y[6])),
        "lamP_MP": float(sol.y[6, -1]) if not landau_hit else float("nan"),
        "lamHp_MP": float(sol.y[5, -1]) if not landau_hit else float("nan"),
        "lamH_MP": float(sol.y[4, -1]) if not landau_hit else float("nan"),
        "max_coupling": float(np.max(np.abs(sol.y[4:]))),
        "landau_hit": landau_hit,
        "landau_mu_GeV": float(MT_GEV * np.exp(sol.t_events[0][0])) if landau_hit else None,
        "stable_EW": bool(np.min(sol.y[4]) > 0.0 and np.min(sol.y[6]) >= 0.0 and not landau_hit),
    }


if __name__ == "__main__":
    print(f"{'lamHp(mt)':>10} {'lamP(mt)':>9} {'min_lamH':>10} {'lamH(MP)':>10} {'lamHp(MP)':>10} {'lamP(MP)':>10} {'max|lam|':>9} {'Stable':>7} {'Landau':>8}")
    for lp0 in [0.00, 0.01]:
        print(f"--- lamP(mt) = {lp0:.2f} (PDG central) ---")
        for lhp in [0.28, 0.30, 0.32, 0.34, 0.35, 0.37, 0.40]:
            r = solve_rge(lhp, lamP_init=lp0, sm_init=SM_INIT_CENTRAL, include_2loop=True)
            print(f"{lhp:10.3f} {lp0:9.2f} {r['lamH_min']:10.5f} {r['lamH_MP']:10.5f} {r['lamHp_MP']:10.5f} {r['lamP_MP']:10.5f} {r['max_coupling']:9.4f} {str(r['stable_EW']):>7} {str(r['landau_hit']):>8}")
    print("--- PDG -1 sigma (worst case for EW stability: high yt, low alpha_s) ---")
    for lhp in [0.28, 0.30, 0.32, 0.35, 0.37, 0.40]:
        r = solve_rge(lhp, lamP_init=0.01, sm_init=SM_INIT_MINUS1, include_2loop=True)
        print(f"{lhp:10.3f} {0.01:9.2f} {r['lamH_min']:10.5f} {r['lamH_MP']:10.5f} {r['lamHp_MP']:10.5f} {r['lamP_MP']:10.5f} {r['max_coupling']:9.4f} {str(r['stable_EW']):>7} {str(r['landau_hit']):>8}")
