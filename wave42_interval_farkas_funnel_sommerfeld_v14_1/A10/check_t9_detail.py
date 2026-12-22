import numpy as np
from scipy.integrate import solve_ivp

m_t_pole = 172.57
g1_0 = 0.461425
g2_0 = 0.64779
g3_0 = 1.1666
yt_0 = 0.93558
lamH_0 = 0.12604
v_246 = 246.21965
m_nu_atm = 0.05e-9
M_P_red = 2.435e18

def run_1loop_vs_2loop(M_R, lam_Hp0, lam_S0=0.0, two_loop=True, mu_end=M_P_red):
    t_start, t_MR, t_end = np.log(m_t_pole), np.log(M_R), np.log(mu_end)
    ynu_MR = np.sqrt(2.0 * m_nu_atm * M_R / v_246**2)

    def betas(t, y, seesaw_on):
        g1, g2, g3, yt, lamH, lamHp, lamS, ynu = y
        if not seesaw_on:
            ynu = 0.0
        # Cap to avoid overflow during runaway Landau pole
        if max(abs(lamH), abs(lamHp), abs(lamS), abs(ynu)) > 4*np.pi:
            return [0.0]*8
        g1_2, g2_2, g3_2 = g1*g1, g2*g2, g3*g3
        yt_2, yt_4 = yt*yt, yt**4
        ynu_2, ynu_4 = ynu*ynu, ynu**4
        lamH_2, lamHp_2, lamS_2 = lamH*lamH, lamHp*lamHp, lamS*lamS
        k1 = 1.0 / (16.0 * np.pi**2)
        k2 = k1 * k1 if two_loop else 0.0

        bg1_1 = (41.0/10.0) * g1**3
        bg2_1 = (-19.0/6.0) * g2**3
        bg3_1 = -7.0 * g3**3
        bg1_2 = g1**3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2 - (3.0/10.0)*ynu_2)
        bg2_2 = g2**3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - (3.0/2.0)*yt_2 - (1.0/2.0)*ynu_2)
        bg3_2 = g3**3 * ((11.0/10.0)*g1_2 + (9.0/2.0)*g2_2 - 26.0*g3_2 - 2.0*yt_2)

        byt_1 = yt * ((9.0/2.0)*yt_2 + ynu_2 - (17.0/20.0)*g1_2 - (9.0/4.0)*g2_2 - 8.0*g3_2)
        byt_2 = yt * (
            -12.0*yt_4 - (9.0/4.0)*yt_2*ynu_2 - (9.0/4.0)*ynu_4
            + 6.0*lamH_2 - 12.0*lamH*yt_2 + 0.25*lamHp_2
            + yt_2*((393.0/80.0)*g1_2 + (225.0/16.0)*g2_2 + 36.0*g3_2)
            + ynu_2*((3.0/8.0)*g1_2 + (15.0/8.0)*g2_2)
            + (1187.0/600.0)*g1_2**2 - (9.0/20.0)*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2
            - (23.0/4.0)*g2_2**2 + 9.0*g2_2*g3_2 - 108.0*g3_2**2
        )

        # Real scalar singlet: V_portal = (1/2) lam_Hp S^2 |H|^2
        blamH_1 = (
            24.0*lamH_2 - 6.0*yt_4 - 2.0*ynu_4 + 12.0*lamH*yt_2 + 4.0*lamH*ynu_2
            - 9.0*lamH*g2_2 - (9.0/5.0)*lamH*g1_2
            + (9.0/8.0)*g2_2**2 + (9.0/20.0)*g1_2*g2_2 + (27.0/200.0)*g1_2**2
            + 0.5*lamHp_2
        )
        blamH_2 = (
            -312.0*lamH**3 - 144.0*lamH_2*yt_2 - 48.0*lamH_2*ynu_2
            + 36.0*lamH_2*(3.0*g2_2 + (3.0/5.0)*g1_2)
            - 3.0*lamH*(yt_4 + (1.0/3.0)*ynu_4)
            + lamH*yt_2*((17.0/2.0)*g1_2 + (45.0/2.0)*g2_2 + 80.0*g3_2)
            + lamH*ynu_2*((3.0/2.0)*g1_2 + (15.0/2.0)*g2_2)
            + lamH*((1887.0/200.0)*g1_2**2 + (117.0/20.0)*g1_2*g2_2 - (73.0/8.0)*g2_2**2)
            + 30.0*yt_4*yt_2 + 10.0*ynu_4*ynu_2
            - 32.0*yt_4*g3_2 - (8.0/5.0)*yt_4*g1_2
            - (9.0/4.0)*yt_2*g2_2**2 + (21.0/10.0)*yt_2*g1_2*g2_2 - (19.0/100.0)*yt_2*g1_2**2
            - (3.0/4.0)*ynu_2*g2_2**2 - (3.0/10.0)*ynu_2*g1_2*g2_2 - (3.0/100.0)*ynu_2*g1_2**2
            + (305.0/16.0)*g2_2**3 - (289.0/80.0)*g1_2*g2_2**2 - (559.0/400.0)*g1_2**2*g2_2 - (3411.0/2000.0)*g1_2**3
            - 5.0*lamH*lamHp_2 - 2.0*lamHp**3
        )

        blamHp_1 = lamHp * (12.0*lamH + 6.0*lamS + 4.0*lamHp + 6.0*yt_2 + 2.0*ynu_2 - (9.0/10.0)*g1_2 - (9.0/2.0)*g2_2)
        blamHp_2 = lamHp * (
            -60.0*lamH_2 - 15.0*lamS_2 - (21.0/2.0)*lamHp_2 - 72.0*lamH*lamHp - 36.0*lamS*lamHp
            - (27.0/2.0)*yt_4 - (9.0/2.0)*ynu_4
            + (17.0/4.0)*g1_2*yt_2 + (45.0/4.0)*g2_2*yt_2 + 40.0*g3_2*yt_2
            + (3.0/4.0)*g1_2*ynu_2 + (15.0/4.0)*g2_2*ynu_2
            + (557.0/400.0)*g1_2**2 + (9.0/16.0)*g1_2*g2_2 - (145.0/16.0)*g2_2**2
        )
        blamS_1 = 18.0*lamS_2 + 2.0*lamHp_2
        blamS_2 = -306.0*lamS**3 - 20.0*lamS*lamHp_2 - 8.0*lamHp**3 + lamHp_2*(12.0*g2_2 + (12.0/5.0)*g1_2 - 12.0*yt_2 - 4.0*ynu_2)

        bynu_1 = ynu * ((5.0/2.0)*ynu_2 + 3.0*yt_2 - (9.0/20.0)*g1_2 - (9.0/4.0)*g2_2) if seesaw_on else 0.0
        bynu_2 = ynu * (
            -3.0*ynu_4 - (27.0/4.0)*yt_4 - (27.0/4.0)*yt_2*ynu_2 + 6.0*lamH_2 - 12.0*lamH*ynu_2
            + ynu_2*((93.0/80.0)*g1_2 + (135.0/16.0)*g2_2)
            + yt_2*((17.0/8.0)*g1_2 + (45.0/8.0)*g2_2 + 20.0*g3_2)
            + (21.0/200.0)*g1_2**2 - (27.0/20.0)*g1_2*g2_2 - (23.0/4.0)*g2_2**2
        ) if seesaw_on else 0.0

        return [k1*bg1_1+k2*bg1_2, k1*bg2_1+k2*bg2_2, k1*bg3_1+k2*bg3_2,
                k1*byt_1+k2*byt_2, k1*blamH_1+k2*blamH_2, k1*blamHp_1+k2*blamHp_2,
                k1*blamS_1+k2*blamS_2, k1*bynu_1+k2*bynu_2]

    y0 = [g1_0, g2_0, g3_0, yt_0, lamH_0, lam_Hp0, lam_S0, 0.0]
    sol1 = solve_ivp(lambda t, y: betas(t, y, False), (t_start, t_MR), y0, method='RK45', rtol=1e-7, atol=1e-9, max_step=0.5)
    y_MR = sol1.y[:, -1].copy(); y_MR[7] = ynu_MR
    sol2 = solve_ivp(lambda t, y: betas(t, y, True), (t_MR, t_end), y_MR, method='RK45', rtol=1e-7, atol=1e-9, max_step=0.5)
    all_lamHp = np.concatenate([sol1.y[5], sol2.y[5]])
    all_lamH = np.concatenate([sol1.y[4], sol2.y[4]])
    all_lamS = np.concatenate([sol1.y[6], sol2.y[6]])
    all_t = np.concatenate([sol1.t, sol2.t])
    landau_idx = np.where((np.abs(all_lamHp) > 4*np.pi) | (np.abs(all_lamS) > 4*np.pi) | (np.abs(all_lamH) > 4*np.pi))[0]
    landau_mu = np.exp(all_t[landau_idx[0]]) if len(landau_idx) > 0 else np.inf
    return sol2.y[4,-1], np.min(all_lamH), np.max(all_lamHp), np.max(all_lamS), landau_mu

print("Landau-pole check at M_R = 3.27e14 GeV (lam_S0 = 0.0):")
for lhp in [0.0, 0.30, 0.40, 0.45, 0.50, 0.55, 0.59, 0.63]:
    for tl in [False, True]:
        l_end, l_min, max_hp, max_s, lmu = run_1loop_vs_2loop(3.27e14, lhp, lam_S0=0.0, two_loop=tl)
        mode = "2L" if tl else "1L"
        lmu_s = f"{lmu:.2e}" if np.isfinite(lmu) else "none"
        print(f"  [{mode}] lam_Hp0={lhp:.2f}: lamH(M_P)={l_end:+.4f}, min_lamH={l_min:+.4f}, max_Hp={max_hp:.2f}, max_S={max_s:.2f}, Landau_mu={lmu_s}")

print("\nCheck M_R^max for lam_Hp=0.00 (pure SM + seesaw, 2-loop):")
for mr in [1e14, 2e14, 3.0e14, 3.27e14, 3.5e14, 3.73e14, 4e14]:
    l_end, l_min, _, _, _ = run_1loop_vs_2loop(mr, 0.0, lam_S0=0.0, two_loop=True)
    print(f"  M_R = {mr:.2e} GeV -> lam_H(M_P_red) = {l_end:+.5f}, min(lam_H) = {l_min:+.5f}")
