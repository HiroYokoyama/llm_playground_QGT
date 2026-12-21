import time
import numpy as np
from numpy.polynomial.legendre import leggauss

# Kasner p = (-1/3, 2/3, 2/3)
# ds^2 = -dt^2 + t^(-2/3) dx^2 + t^(4/3) (dy^2 + dz^2)
# Exact support function integral:
# h(t1, t2; theta) = F(t2; theta) - F(t1; theta)
# where F'(t; theta) = t^(-2/3) * sqrt(t^2 * cos^2(theta) + sin^2(theta))
# Exact for theta=0: F(t;0) = (3/4)*t^(4/3)
# Exact for theta=pi/2: F(t;pi/2) = 3*t^(1/3)

def make_F_func(thetas, n_quad=128, t_min=0.05, t_max=3.0):
    """Build fast accurate lookup table (via linear interp or direct quad) for F(t; theta)."""
    # Use substitution s = t^(1/3) so dt = 3 s^2 ds, t^(-2/3) dt = 3 ds!
    # Then F(t; theta) = int_0^(t^(1/3)) 3 * sqrt(s^6 * cos^2(theta) + sin^2(theta)) ds
    # Smooth integrand with NO singularity at t=0!
    s_grid = np.linspace(0.0, t_max**(1.0/3.0), 4001)
    ct2 = np.cos(thetas)**2
    st2 = np.sin(thetas)**2
    # integrand shape: (len(s_grid), len(thetas))
    integrand = 3.0 * np.sqrt((s_grid**6)[:, None] * ct2[None, :] + st2[None, :])
    ds = s_grid[1] - s_grid[0]
    # cumulative Simpson / trapezoid (trapezoid on 4000 pts is ~1e-8 accurate here)
    F_grid = np.zeros_like(integrand)
    F_grid[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * ds, axis=0)
    return s_grid, F_grid

def eval_F(t, s_grid, F_grid):
    s = np.cbrt(t)
    out = np.empty((len(t), F_grid.shape[1]), dtype=np.float64)
    for m in range(F_grid.shape[1]):
        out[:, m] = np.interp(s, s_grid, F_grid[:, m])
    return out

def check_volume_and_timing(t_c, tau=1.0, N=3000):
    t_p = t_c - tau/2.0
    t_q = t_c + tau/2.0
    # Angles in (0, pi/2)
    thetas = np.linspace(0.0, np.pi/2.0, 21)[1:-1]  # 19 interior angles
    ct = np.cos(thetas)
    st = np.sin(thetas)
    s_grid, F_grid = make_F_func(thetas, t_max=t_q + 0.1)

    # Bounding box in time
    tg = np.linspace(t_p, t_q, 501)
    hx_p = 0.75 * (tg**(4/3) - t_p**(4/3))
    hx_q = 0.75 * (t_q**(4/3) - tg**(4/3))
    X = np.minimum(hx_p, hx_q)
    hr_p = 3.0 * (tg**(1/3) - t_p**(1/3))
    hr_q = 3.0 * (t_q**(1/3) - tg**(1/3))
    R = np.minimum(hr_p, hr_q)

    # Box volume measure weight: sqrt(-g) * (2X) * (pi R^2) = t * 2X * pi R^2
    w = tg * (2.0 * X) * (np.pi * R**2)
    box_vol = np.trapezoid(w, tg)
    cdf = np.zeros_like(tg)
    cdf[1:] = np.cumsum(0.5 * (w[:-1] + w[1:]) * (tg[1] - tg[0]))
    cdf /= cdf[-1]

    rng = np.random.default_rng(42)
    # Rejection sampling for exact diamond
    t0 = time.time()
    n_tried = 0
    ts, xs, ys, zs = [], [], [], []
    n_got = 0
    while n_got < N:
        batch = int(max(1.5 * (N - n_got), 500))
        u = rng.random(batch)
        tb = np.interp(u, cdf, tg)
        # bounding dims at tb
        hxp = 0.75 * (tb**(4/3) - t_p**(4/3))
        hxq = 0.75 * (t_q**(4/3) - tb**(4/3))
        Xb = np.minimum(hxp, hxq)
        hrp = 3.0 * (tb**(1/3) - t_p**(1/3))
        hrq = 3.0 * (t_q**(1/3) - tb**(1/3))
        Rb = np.minimum(hrp, hrq)

        xb = (2.0 * rng.random(batch) - 1.0) * Xb
        rad = Rb * np.sqrt(rng.random(batch))
        phi = 2.0 * np.pi * rng.random(batch)
        yb = rad * np.cos(phi)
        zb = rad * np.sin(phi)
        ax = np.abs(xb)

        # Check exact membership in I+(p) and I-(q)
        Fp = eval_F(np.array([t_p]), s_grid, F_grid)[0]
        Fq = eval_F(np.array([t_q]), s_grid, F_grid)[0]
        Fb = eval_F(tb, s_grid, F_grid)

        lhs = ax[:, None] * ct[None, :] + rad[:, None] * st[None, :]
        ok_p = np.all(lhs <= (Fb - Fp[None, :]) + 1e-12, axis=1)
        ok_q = np.all(lhs <= (Fq[None, :] - Fb) + 1e-12, axis=1)
        ok = ok_p & ok_q

        n_tried += batch
        idx = np.nonzero(ok)[0]
        if len(idx) > 0:
            take = idx[:N - n_got]
            ts.append(tb[take])
            xs.append(xb[take])
            ys.append(yb[take])
            zs.append(zb[take])
            n_got += len(take)

    ts = np.concatenate(ts)
    xs = np.concatenate(xs)
    ys = np.concatenate(ys)
    zs = np.concatenate(zs)
    acc = n_got / n_tried
    vol_est = box_vol * acc
    v_mink = np.pi / 24.0 * tau**4
    K_tc = 64.0 / (27.0 * t_c**4)
    print(f"t_c={t_c:.2f} K={K_tc:7.3f} | acc={acc:.3f} | V_est={vol_est:.5f} (V_Mink={v_mink:.5f}, ratio={vol_est/v_mink:.4f}) | sample_t={time.time()-t0:.3f}s")

    # Now build causal matrix C
    t1 = time.time()
    order = np.argsort(ts)
    ts = ts[order]; xs = xs[order]; ys = ys[order]; zs = zs[order]
    hx = 0.75 * (ts**(4/3))
    hr = 3.0 * (ts**(1/3))
    F_pts = eval_F(ts, s_grid, F_grid)

    C = np.zeros((N, N), dtype=bool)
    n_ambig = 0
    for i in range(N - 1):
        dt_hx = hx[i+1:] - hx[i]
        dt_hr = hr[i+1:] - hr[i]
        dx = np.abs(xs[i+1:] - xs[i])
        dy = ys[i+1:] - ys[i]
        dz = zs[i+1:] - zs[i]
        r2 = dy*dy + dz*dz
        # necessary
        cand = (dx <= dt_hx) & (r2 <= dt_hr * dt_hr)
        if not np.any(cand):
            continue
        # sufficient (inscribed ellipse)
        cidx = np.nonzero(cand)[0]
        dx_c = dx[cidx]
        r2_c = r2[cidx]
        hx_c = dt_hx[cidx]
        hr_c = dt_hr[cidx]
        ell = (dx_c / hx_c)**2 + r2_c / (hr_c * hr_c)
        sure = ell <= 1.0
        if np.any(sure):
            C[i, i + 1 + cidx[sure]] = True
        amb = ~sure
        if np.any(amb):
            aidx = cidx[amb]
            n_ambig += len(aidx)
            r_a = np.sqrt(r2_c[amb])
            lhs = dx_c[amb][:, None] * ct[None, :] + r_a[:, None] * st[None, :]
            rhs = F_pts[i + 1 + aidx] - F_pts[i][None, :]
            ok = np.all(lhs <= rhs + 1e-12, axis=1)
            if np.any(ok):
                C[i, i + 1 + aidx[ok]] = True

    t_mat = time.time() - t1
    t2 = time.time()
    Cf = C.astype(np.float32)
    A2 = Cf @ Cf
    links = C & (A2 == 0)
    n_links = int(links.sum())
    n_rel = int(C.sum())
    of = n_rel / (N * (N - 1) / 2.0)
    print(f"  C_time={t_mat:.3f}s, A2_time={time.time()-t2:.3f}s | ambig={n_ambig} ({n_ambig/(N*(N-1)/2)*100:.2f}%) | r={of:.5f} | n_links={n_links}")

if __name__ == "__main__":
    for tc in [2.0, 1.5, 1.0, 0.7, 0.6]:
        check_volume_and_timing(tc, tau=1.0, N=3000)
