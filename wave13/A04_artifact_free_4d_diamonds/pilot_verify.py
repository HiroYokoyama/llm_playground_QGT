import time
import numpy as np
from scipy import integrate

def kasner_support_integral(t_grid, theta):
    """Cumulative integral H(t, theta) = int_{t_grid[0]}^t sqrt(s^{-4/3} sin^2(theta) + s^{2/3} cos^2(theta)) ds."""
    s = np.asarray(t_grid, dtype=np.float64)
    st = np.sin(theta)
    ct = np.cos(theta)
    integrand = np.sqrt((s ** (-4.0 / 3.0)) * (st * st) + (s ** (2.0 / 3.0)) * (ct * ct))
    return integrate.cumulative_trapezoid(integrand, s, initial=0.0)

def kasner_diamond_profile(t_p, t_q, n_t=2001, n_theta=32):
    """Compute exact Kasner diamond cross-sectional area A(t) and total 4-volume V."""
    t_grid = np.linspace(t_p, t_q, n_t)
    thetas = np.linspace(0.0, np.pi / 2.0, n_theta)
    H = np.array([kasner_support_integral(t_grid, th) for th in thetas])  # (n_theta, n_t)
    # From past tip t_p to t: support is H[:, i]
    # From t to future tip t_q: support is H[:, -1:] - H[:, i]
    # Diamond boundary at time t is intersection: h(theta) = min(H(t, th), H(t_q, th) - H(t, th))
    # For axisymmetric convex body with support h(theta), sample/measure 3D volume of (x,y,z) s.t.
    # rho*sin(th) + |z|*cos(th) <= h(th) for all th.
    # Exact 3D volume of body of revolution:
    # For each z in [0, h(0)], max rho(z) = min_{th > 0} (h(th) - z*cos(th))/sin(th).
    # Volume = 2 * pi * int_0^{h(0)} rho(z)^2 dz
    areas = np.zeros(n_t, dtype=np.float64)
    sin_t = np.sin(thetas[1:])
    cos_t = np.cos(thetas[1:])
    for i in range(1, n_t - 1):
        h = np.minimum(H[:, i], H[:, -1] - H[:, i])
        z_max = h[0]
        if z_max <= 0:
            continue
        z = np.linspace(0.0, z_max, 64)
        # rho(z) = min_{m>=1} (h_m - z*cos_m) / sin_m
        rho = np.min((h[1:, None] - z[None, :] * cos_t[:, None]) / sin_t[:, None], axis=0)
        rho = np.maximum(rho, 0.0)
        areas[i] = 2.0 * np.pi * np.trapezoid(rho * rho, z)
    # Include sqrt(-g) = t (for t_0 = 1)
    dV_dt = areas * t_grid
    V = np.trapezoid(dV_dt, t_grid)
    K_grid = (64.0 / 27.0) * (t_grid ** (-4.0))
    K_avg = np.trapezoid(K_grid * dV_dt, t_grid) / V
    return t_grid, thetas, H, areas, dV_dt, V, K_avg

def ds4_diamond_volume(tau, H=1.0):
    eta_p = -np.exp(H * tau / 2.0) / H
    eta_q = -np.exp(-H * tau / 2.0) / H
    eta_0 = 0.5 * (eta_p + eta_q)
    d_eta = 0.5 * (eta_q - eta_p)
    def integrand(eta):
        r = d_eta - abs(eta - eta_0)
        return (4.0 * np.pi / 3.0) * (r ** 3) / ((H * eta) ** 4)
    val, _ = integrate.quad(integrand, eta_p, eta_q, points=[eta_0])
    return val

def main():
    tau = 1.0
    V_mink = np.pi * (tau ** 4) / 24.0
    V_ds = ds4_diamond_volume(tau, H=1.0)
    print(f"tau = {tau:.2f}")
    print(f"Minkowski V = {V_mink:.6f}")
    print(f"dS_4 (H=1) V = {V_ds:.6f} (ratio to Mink = {V_ds/V_mink:.6f})")
    print(f"dS_4 small-tau approx V = {V_mink * (1 + tau**2 / 15):.6f}")

    for t_c in [1.50, 1.00, 0.80, 0.65, 0.55]:
        t_p, t_q = t_c - tau/2, t_c + tau/2
        t_grid, thetas, H, areas, dV_dt, V_k, K_avg = kasner_diamond_profile(t_p, t_q, n_t=1001, n_theta=32)
        K_tc = (64.0 / 27.0) * (t_c ** (-4.0))
        print(f"Kasner t_c={t_c:.2f} [{t_p:.2f},{t_q:.2f}]: V={V_k:.6f} (V/V_M={V_k/V_mink:.6f}), K(t_c)={K_tc:.3f}, <K>_D={K_avg:.3f}")

if __name__ == "__main__":
    main()
