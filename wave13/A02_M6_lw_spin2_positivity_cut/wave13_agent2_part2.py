import mpmath as mp
import numpy as np

mp.mp.dps = 60

def get_ass_coeffs(M):
    A = mp.matrix(M, M)
    b = mp.matrix(M, 1)
    for i in range(M):
        a = mp.mpf(i + 1) / 2
        b[i] = -mp.mpf(1)
        for j in range(M):
            n = j + 1
            A[i, j] = mp.rf(a, n) / mp.factorial(n)
    sol = mp.lu_solve(A, b)
    return [mp.mpf(1)] + [mp.nint(sol[j]) for j in range(M)]

def precompute_F_coeffs(M, c, kmax=260):
    Ak, Bk = [], []
    for k in range(1, kmax + 1):
        s = mp.mpf(k) / 2 + 1
        S0, S1 = mp.mpf(0), mp.mpf(0)
        for n in range(M + 1):
            g = mp.gamma(n + s) / mp.factorial(n)
            S0 += c[n] * g
            S1 += c[n] * g * mp.digamma(n + s)
        psi_k = (mp.digamma(k + 1) + mp.digamma(k + 2)) / 2
        pref = mp.mpf('0.5') / (mp.factorial(k) * mp.factorial(k + 1))
        Ak.append(pref * mp.mpf('0.5') * S0)
        Bk.append(pref * (mp.mpf('0.25') * S1 - psi_k * S0))
    return Ak, Bk

def eval_F_and_dF(y, Ak, Bk):
    ly = mp.log(y)
    F, dF = mp.mpc(0), mp.mpc(0)
    yk = mp.mpc(1)
    for idx in range(len(Ak)):
        k = idx + 1
        a, b = Ak[idx], Bk[idx]
        coeff = a * ly + b
        term = yk * y * coeff
        F += term
        dF += yk * (k * coeff + a)
        yk *= y
        if k > 25 and abs(term) < mp.mpf('1e-50') * max(1, abs(F)):
            break
    return F, dF

def eval_F_asymp(M, c, y):
    """
    For large s = |y| on the negative real axis y = -s + i 0^+,
    the causal-set d'Alembertian has a simple limit:
      B(y) -> a_0 (the local constant term)!
    Since F_M(y) = a_0 + G_M(y) with F_M(0)=0, here we defined F_M(y) = sum_{k>=1} ...
    so F_M(y) -> -a_0 = +0.25 * m(1)_log as |y| -> inf!
    WAIT: verify numerically that as y -> +inf (real positive), F_M(y) -> 0.25 * m(1)_log!
    """
    m1_log = sum(c[n] * mp.digamma(n + 1) for n in range(M + 1))
    return mp.mpf('0.25') * m1_log

print("=" * 78)
print("MISSION 3: 4D BD CONTINUUM SPECTRAL CUT rho_cut(s) FOR M=3 AND M=6")
print("=" * 78)

def analyze_cut(M, r_guess, ang_guess):
    c = get_ass_coeffs(M)
    Ak, Bk = precompute_F_coeffs(M, c, kmax=260)
    f0_prime = Bk[0]  # F_M'(0) < 0
    m1_log = sum(c[n] * mp.digamma(n + 1) for n in range(M + 1))
    f_inf_lim = mp.mpf('0.25') * m1_log / f0_prime  # normalized f_M(y) = F_M(y)/F_M'(0) -> f_inf_lim as y->+inf
    root = mp.findroot(lambda y: eval_F_and_dF(y, Ak, Bk)[0], r_guess * mp.exp(1j * mp.radians(ang_guess)), tol=mp.mpf('1e-35'))
    _, dFval = eval_F_and_dF(root, Ak, Bk)
    R_BD = f0_prime / dFval

    # Spectral density along y = -s + i 0^+ (s > 0):
    # G_M(y) = 1 / f_M(y) = f0_prime / F_M(y)
    # Using G_M(y) = 1/y + R/(y-y4) + R*/(y-y4*) + int_0^inf rho(s)/(y+s) ds
    # Take y = -s + i eps:
    #   Im [ 1 / (y + s') ] = -pi * delta(s' - s)
    #   Therefore: rho_cut(s) = -(1/pi) * Im[ G_M(-s + i 0^+) ]
    # Note: for y = s * exp(i * pi), ln(y) = ln(s) + i * pi!
    def rho_cut(s):
        s_mp = mp.mpf(s)
        y = s_mp * mp.exp(1j * mp.pi)  # ln(y) = ln(s) + i*pi
        # Direct evaluation of F_M(s * e^{i pi}) using exact ln(y) = ln(s) + i*pi
        ly = mp.log(s_mp) + 1j * mp.pi
        F = mp.mpc(0)
        yk = mp.mpc(1)
        for idx in range(len(Ak)):
            k = idx + 1
            a, b = Ak[idx], Bk[idx]
            term = yk * (-s_mp) * (a * ly + b)
            F += term
            yk *= (-s_mp)
            if k > 25 and abs(term) < mp.mpf('1e-45') * max(1, abs(F)):
                break
        G = f0_prime / F
        return -mp.im(G) / mp.pi

    # For large s where power series slows down, compute using exact Bessel K integral:
    # F_M(y) = a_0 + (1/2) sum_n c_n/n! int_0^inf u^{n - 1/4} K_1(2 sqrt(y) u^{1/4}) / sqrt(y) e^{-u} du
    # Check our power series accuracy at s = 1, 5, 10, 20, 40, 80, 120:
    print(f"\n--- M = {M} ---")
    print(f"  y_4      = {mp.nstr(root, 12)}")
    print(f"  R_BD     = {mp.nstr(R_BD, 12)}")
    print(f"  1+2Re(R) = {mp.nstr(1 + 2 * mp.re(R_BD), 12)}")
    print(f"  f_M(+inf)= {mp.nstr(f_inf_lim, 12)}  (Note: G_M(+inf) = {mp.nstr(1/f_inf_lim, 12)})")
    # Sample rho_cut(s) on a log-spaced grid to find min, max, sign changes, and tail!
    s_grid = np.concatenate([
        np.logspace(-2, 0.7, 30),
        np.linspace(5.5, 45.0, 120),
        np.linspace(46.0, 80.0, 35)
    ])
    rho_vals = []
    for sv in s_grid:
        if sv <= 80.0:
            rv = float(rho_cut(sv))
            rho_vals.append(rv)
    rho_arr = np.array(rho_vals)
    idx_min = int(np.argmin(rho_arr))
    idx_max = int(np.argmax(rho_arr))
    print(f"  min rho_cut(s) = {rho_arr[idx_min]:.6f} at s = {s_grid[idx_min]:.4f}")
    print(f"  max rho_cut(s) = {rho_arr[idx_max]:.6f} at s = {s_grid[idx_max]:.4f}")

    # Check high-precision integral I_cut = int_0^inf rho_cut(s) ds
    # Split into subintervals for accurate Gauss-Kronrod quadrature (mp.quad)
    # First check up to s = 60 using exact power series (with mp.dps=60, s=60 converges cleanly!)
    breakpoints = [0.0, 1.0, 5.0, 10.0, 15.0, 18.0, 22.0, 30.0, 40.0, 55.0, 75.0]
    I_parts = []
    I_tot = mp.mpf(0)
    for a, b in zip(breakpoints[:-1], breakpoints[1:]):
        ip = mp.quad(rho_cut, [mp.mpf(a), mp.mpf(b)], maxdegree=6)
        I_parts.append((a, b, float(ip)))
        I_tot += ip
    # Note: for large s > 75, check the asymptotic tail!
    # For M=3, recall Ak[k] for k=2 gives s^2 ln s at small s; at large s, B_M(-s + i0^+) = a_0 + O(s^{-1})!
    # Actually let's check rho_cut(s) at s = 55, 65, 75 to see the decay rate!
    print("  Sample rho_cut(s) values:")
    for sv in [0.5, 2.0, 5.0, 10.0, 15.0, 18.0, 22.0, 30.0, 40.0, 55.0, 75.0]:
        print(f"    s={sv:5.1f}: rho_cut = {float(rho_cut(sv)):+.8e}")
    print(f"  I_cut (0..75)          = {mp.nstr(I_tot, 12)}")
    print(f"  KL target -(1+2Re(R))  = {mp.nstr(-(1 + 2 * mp.re(R_BD)), 12)}")
    print(f"  KL residual (0..75)    = {mp.nstr(1 + 2 * mp.re(R_BD) + I_tot, 12)}")

    # 1-loop bubble Im Sigma_total(s) using the continuum cut (normalized to massless phase space = 1):
    # For a massless graviton + spectral mode of mass^2 = mu^2:
    #   Im Sigma_{0,cut}(s) = int_0^s dmu2 * rho_cut(mu2) * (1 - mu2/s)
    #   Total with (0,0) graviton loop = 1 + 2 * Im Sigma_{0,cut}(s)
    #   And also check pure cut-cut contribution if present!
    s_bubble = [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 55.0, 75.0]
    print("  1-loop bubble Im Sigma_{0,cut}(s) = int_0^s rho(mu^2)(1 - mu^2/s) dmu^2:")
    # Use precomputed dense trapezoidal integral for speed + accuracy:
    s_dense = np.linspace(1e-4, 75.0, 500)
    rho_dense = np.array([float(rho_cut(sv)) for sv in s_dense])
    min_ImSig_tot = 1e9
    s_min_ImSig = 0.0
    for s_val in s_bubble:
        mask = s_dense <= s_val
        sd = s_dense[mask]
        rd = rho_dense[mask]
        im_0cut = float(np.trapezoid(rd * (1.0 - sd / s_val), sd))
        im_tot_10 = 1.0 + 2.0 * im_0cut  # (0,0) + 2*(0,cut)
        if im_tot_10 < min_ImSig_tot:
            min_ImSig_tot = im_tot_10
            s_min_ImSig = s_val
        print(f"    s={s_val:5.1f}: ImSig_0cut = {im_0cut:+.6f},  1 + 2*ImSig_0cut = {im_tot_10:+.6f}")
    print(f"  min(1 + 2*ImSig_0cut) = {min_ImSig_tot:+.6f} at s = {s_min_ImSig:.1f}")

    # CEMZ shockwave profile T_BD(r) = -r f'(r) including continuum cut!
    # f_BD(r) = -ln(r) + 2 Re[ R_BD K_0(sqrt(-y_4) r) ] + int_0^inf rho_cut(s) K_0(sqrt(s) r) ds
    # T_BD(r) = 1 + 2 Re[ R_BD sqrt(-y_4) r K_1(sqrt(-y_4) r) ] + int_0^inf rho_cut(s) sqrt(s) r K_1(sqrt(s) r) ds
    sqrt_neg_y4 = mp.sqrt(-root)
    r_test = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
    print("  CEMZ shockwave T_BD(r) = -r f'_BD(r) (poles vs poles+cut):")
    from scipy.special import kv as scipy_kv
    min_T_total = 1e9
    r_min_T = 0.0
    for rv in r_test:
        r_mp = mp.mpf(rv)
        z = sqrt_neg_y4 * r_mp
        t_poles = float(1 + 2 * mp.re(R_BD * z * mp.besselk(1, z)))
        x_arr = np.sqrt(s_dense) * rv
        t_cut = float(np.trapezoid(rho_dense * x_arr * scipy_kv(1, x_arr), s_dense))
        t_tot = t_poles + t_cut
        if t_tot < min_T_total:
            min_T_total = t_tot
            r_min_T = rv
        print(f"    r={rv:4.2f}: T_poles = {t_poles:+.6f},  T_cut = {t_cut:+.6f},  T_total = {t_tot:+.6f}")
    print(f"  min T_total(r) = {min_T_total:+.6f} at r = {r_min_T:.2f}")

analyze_cut(3, 17.7, 171.5)
analyze_cut(6, 32.3, 154.1)
