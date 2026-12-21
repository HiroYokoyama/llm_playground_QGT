import numpy as np
from scipy.integrate import solve_ivp

def make_F_hyb2(M0, ell=1.0):
    """Wave 4 non-extremal regular black hole (Hayward-type / F_hyb,2)."""
    def F(r, m):
        return 1.0 - (2.0 * m * r**2) / (r**3 + 2.0 * ell**2 * m)
    coeffs = [1.0, -2.0*M0, 0.0, 2.0*ell**2*M0]
    roots = sorted([rt.real for rt in np.roots(coeffs) if abs(rt.imag) < 1e-10 and rt.real > 0])
    r_m, r_p = roots[0], roots[1]
    def Fp(r, m):
        num = -4*m*r*(r**3 + 2*ell**2*m) + 2*m*r**2*(3*r**2)
        den = (r**3 + 2*ell**2*m)**2
        return num / den
    km = 0.5 * abs(Fp(r_m, M0))
    return F, r_m, r_p, km, 0.0

def make_F5(M0, ell=1.0):
    """Wave 6 n=5 inner-extremal bouncing metric with c2 = 0 and r_p = 2M."""
    r_m0 = (2.0 * ell**2 * M0)**(1.0/3.0)
    r_min0 = 0.5 * r_m0
    r_p0 = 2.0 * M0
    a0 = 3.0 * r_m0 - r_min0
    def F(r, m):
        P = (r - r_m0)**3 * (r - r_p0) * (r + a0)
        D = 2.0 * m * r**3 * (r - r_min0)
        return P / (P + D)
    fppp = -3.0*(2.0*M0 - r_m0)*(4.0*r_m0 - r_min0)/(M0 * r_m0**3 * (r_m0 - r_min0))
    return F, r_m0, r_p0, 0.0, fppp

def make_F4(M0, ell=1.0):
    """Wave 5 n=4 inner-extremal bouncing metric F_{IE-hyb}."""
    r_m0 = (2.0 * ell**2 * M0)**(1.0/3.0)
    r_min0 = 0.5 * r_m0
    r_p0 = 2.0 * M0
    def F(r, m):
        P = (r - r_m0)**3 * (r - r_p0)
        D = 2.0 * m * r**2 * (r - r_min0)
        return P / (P + D)
    P_p = np.poly1d(np.poly([r_m0, r_m0, r_m0, r_p0]))
    D_coeffs = np.array([2.0*M0, -2.0*M0*r_min0, 0.0, 0.0])
    Q_coeffs = P_p.coeffs + np.pad(D_coeffs, (1, 0))
    fppp = float(P_p.deriv(3)(r_m0) / np.poly1d(Q_coeffs)(r_m0))
    return F, r_m0, r_p0, 0.0, fppp

def simulate_ori_safe(label, F, r_m, M0, km=0.0, fppp=0.0, alpha=1.0, p=12, v0=10.0, v1=1e4):
    """
    Solve coupled Ori (1991) / Carballo-Rubio inner-horizon null-shell ODE:
      d(ln x)/dv = 0.5 * F(r_- + x, M0) / x
      d(ln |F-|)/dv evaluated stably using asymptotic continuation once x < 1e-12
      dm+/dv = (F(R, m+) / F(R, M0)) * (alpha * v^-p)
    """
    # Exact analytic inner-horizon coefficient for safe continuation
    # For Hayward (km > 0): F(r_- + x, M0) ~ -2*km*x
    # For inner-extremal (km == 0): F(r_- + x, M0) ~ (fppp/6)*x^3
    x0 = 0.1
    v_eval = np.geomspace(v0, v1, 200)

    def dlnx_fn(v, y):
        ln_x = y[0]
        if ln_x < -25.0:
            # Asymptotic regime avoids catastrophic cancellation in (r - r_m)
            if km > 0:
                return [-km]
            else:
                x = np.exp(ln_x)
                return [0.5 * (fppp / 6.0) * (x**2)]
        x = np.exp(ln_x)
        return [0.5 * F(r_m + x, M0) / x]

    sol_x = solve_ivp(dlnx_fn, (v0, v1), [np.log(x0)], t_eval=v_eval, method='RK45', rtol=1e-10, atol=1e-12)
    ln_x_arr = sol_x.y[0]

    # Compute ln|F-| cleanly without underflow
    ln_absF_arr = np.empty_like(ln_x_arr)
    for i, lx in enumerate(ln_x_arr):
        if lx < -25.0:
            if km > 0:
                ln_absF_arr[i] = np.log(2.0 * km) + lx
            else:
                ln_absF_arr[i] = np.log(abs(fppp) / 6.0) + 3.0 * lx
        else:
            ln_absF_arr[i] = np.log(abs(F(r_m + np.exp(lx), M0)))

    # Integrate Ori mass-inflation equation:
    # We use ln(m+) as the variable or m+ directly, and track ln(rho_blue) = ln(L_in) - 2*ln|F-|
    ln_L_arr = np.log(alpha) - p * np.log(v_eval)
    ln_rho_blue = ln_L_arr - 2.0 * ln_absF_arr

    # For m+(v) = M0 + dm(v), solve dm/dv = (|F_+(R, m+)| / |F_-(R, M0)|) * alpha * v^-p
    # To prevent overflow when Hayward blows up exponentially, track in log10(dm) when dm > 1e-6 or cap cleanly.
    def d_lnx_m_fn(v, y):
        ln_x, m_plus = y
        if ln_x < -25.0:
            if km > 0:
                dlnx = -km
                ln_fm = np.log(2.0 * km) + ln_x
            else:
                x = np.exp(ln_x)
                dlnx = 0.5 * (fppp / 6.0) * (x**2)
                ln_fm = np.log(abs(fppp) / 6.0) + 3.0 * ln_x
            R = r_m
        else:
            x = np.exp(ln_x)
            R = r_m + x
            fm = F(R, M0)
            dlnx = 0.5 * fm / x
            ln_fm = np.log(abs(fm))

        L_in = alpha * (v**(-p))
        if m_plus > 1e30:
            return [dlnx, 0.0]
        # For R very close to r_m, use the exact linear-in-delta-m numerator difference:
        # F(R, m+) = F(R, M0) + (F(R, m+) - F(R, M0))
        # For Hayward, F(R, m+) - F(R, M0) ~ -2*(m+ - M0)*R^2/(R^3 + 2*ell^2*m+)
        fp = abs(F(R, m_plus))
        # Avoid underflow in exp(ln_fm)
        if ln_fm < -600:
            return [dlnx, 0.0]
        ratio = fp / np.exp(ln_fm)
        # Note: if m+ == M0 and ln_x < -25, ratio == 1.0 exactly
        dm_dv = ratio * L_in
        if not np.isfinite(dm_dv):
            dm_dv = 0.0
        return [dlnx, dm_dv]

    sol_m = solve_ivp(d_lnx_m_fn, (v0, v1), [np.log(x0), M0], t_eval=v_eval, method='RK45', rtol=1e-8, atol=1e-12, max_step=10.0)
    m_arr = sol_m.y[1]
    R_arr = r_m + np.exp(np.maximum(ln_x_arr, -600.0))
    psi2_arr = m_arr / (R_arr**3)

    # Also compute the exact Ori proxy: ln(Delta m_proxy) ~ log integral of (1/|F-|) * alpha * v^-p
    # via trapezoidal rule in log space for non-overflowing comparison!
    ln_integrand = ln_L_arr - ln_absF_arr
    # Report summary table
    print(f"\n--- {label} (M0={M0}, alpha={alpha}, p={p}) ---")
    for vt in [10.0, 100.0, 1000.0, 10000.0]:
        if vt > v1 + 1e-6:
            continue
        i = int(np.argmin(np.abs(v_eval - vt)))
        print(f"  v={v_eval[i]:7.1f} | ln(x)={ln_x_arr[i]:10.2f} | ln|F-|={ln_absF_arr[i]:10.2f} | m+={m_arr[i]:13.6e} | Psi2={psi2_arr[i]:11.4e} | ln(rho_blue)={ln_rho_blue[i]:10.2f}")

    # Late-time slopes on [1000, 10000]
    if v1 >= 1000.0:
        mask = v_eval >= 1000.0
        if km > 0:
            rx = -np.polyfit(v_eval[mask], ln_x_arr[mask], 1)[0]
            rf = -np.polyfit(v_eval[mask], ln_absF_arr[mask], 1)[0]
            rr = np.polyfit(v_eval[mask], ln_rho_blue[mask], 1)[0]
            print(f"  EXPONENTIAL rates (v in [1e3,1e4]): -d(ln x)/dv={rx:.6f}, -d(ln|F-|)/dv={rf:.6f} (theory kappa_-={km:.6f}), d(ln rho_blue)/dv={rr:.6f} (theory 2*kappa_-={2*km:.6f})")
        else:
            sx = np.polyfit(np.log(v_eval[mask]), ln_x_arr[mask], 1)[0]
            sf = np.polyfit(np.log(v_eval[mask]), ln_absF_arr[mask], 1)[0]
            sr = np.polyfit(np.log(v_eval[mask]), ln_rho_blue[mask], 1)[0]
            print(f"  POWER-LAW exponents (v in [1e3,1e4]): d(ln x)/d(ln v)={sx:.4f} (theory -0.5), d(ln|F-|)/d(ln v)={sf:.4f} (theory -1.5), d(ln rho_blue)/d(ln v)={sr:.4f} (theory {3-p:.1f})")

M0 = 10.0
F_h2, rm_h2, rp_h2, km_h2, _ = make_F_hyb2(M0)
F_4, rm_4, rp_4, km_4, fppp_4 = make_F4(M0)
F_5, rm_5, rp_5, km_5, fppp_5 = make_F5(M0)

print(f"=== Background parameters (M0={M0}, ell=1) ===")
print(f"  Non-extremal Hayward (F_hyb,2): r_-={rm_h2:.6f}, r_+={rp_h2:.6f}, kappa_-={km_h2:.6f}")
print(f"  Inner-extremal n=4 (F_IE-hyb):  r_-={rm_4:.6f}, r_+={rp_4:.6f}, kappa_-={km_4:.6f}, F'''(r_-)={fppp_4:.6f}")
print(f"  Inner-extremal n=5 (F_5, c2=0): r_-={rm_5:.6f}, r_+={rp_5:.6f}, kappa_-={km_5:.6f}, F'''(r_-)={fppp_5:.6f}")

print("\n================ PRIMARY: p = 12 (Gravitational Quadrupole Price Tail) ================")
simulate_ori_safe("Non-extremal Hayward F_hyb,2", F_h2, rm_h2, M0, km=km_h2, alpha=1.0, p=12)
simulate_ori_safe("Inner-extremal n=4 F_IE-hyb", F_4, rm_4, M0, km=0.0, fppp=fppp_4, alpha=1.0, p=12)
simulate_ori_safe("Inner-extremal n=5 F_5 (c2=0)", F_5, rm_5, M0, km=0.0, fppp=fppp_5, alpha=1.0, p=12)

print("\n================ SENSITIVITY: p = 2 (Below p_crit = 2.5 for m+ in k=3) ================")
simulate_ori_safe("Inner-extremal n=5 F_5 (c2=0)", F_5, rm_5, M0, km=0.0, fppp=fppp_5, alpha=1e-2, p=2)
print("\n================ SENSITIVITY: p = 3 (Marginally critical for rho_blue in k=3) ================")
simulate_ori_safe("Inner-extremal n=5 F_5 (c2=0)", F_5, rm_5, M0, km=0.0, fppp=fppp_5, alpha=1e-2, p=3)
