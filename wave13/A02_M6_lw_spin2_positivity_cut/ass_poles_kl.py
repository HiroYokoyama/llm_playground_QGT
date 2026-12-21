import mpmath as mp

mp.mp.dps = 50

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
    # Round to exact integers (they are integers!)
    return [mp.mpf(1)] + [mp.nint(sol[j]) for j in range(M)]

def precompute_F_coeffs(M, c, kmax=220):
    """
    F_M(y) = sum_{k=1}^{kmax} y^k * (A_k * ln(y) + B_k)
    """
    Ak = []
    Bk = []
    for k in range(1, kmax + 1):
        s = mp.mpf(k) / 2 + 1
        S0 = mp.mpf(0)
        S1 = mp.mpf(0)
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
    F = mp.mpc(0)
    dF = mp.mpc(0)
    yk = mp.mpc(1) # y^{k-1}
    for idx in range(len(Ak)):
        k = idx + 1
        a = Ak[idx]
        b = Bk[idx]
        coeff = a * ly + b
        term = yk * y * coeff
        dterm = yk * (k * coeff + a)
        F += term
        dF += dterm
        yk *= y
        if k > 25 and abs(term) < mp.mpf('1e-42') * max(1, abs(F)):
            break
    return F, dF

print("=== Generalized 4D ASS Minimal-Nonlocality Kernels M=3,4,5,6 ===")
pole_data = {}
for M in [3, 4, 5, 6]:
    c = get_ass_coeffs(M)
    Ak, Bk = precompute_F_coeffs(M, c, kmax=220)
    f0_prime = Bk[0] # F_M'(0) since Ak[0] = 0 for all M>=3
    guess_angles = {3: 171.5, 4: 163.3, 5: 157.9, 6: 154.1}
    ang_rad = mp.radians(guess_angles[M])
    root = None
    for r_guess in [17.7, 22.7, 28.0, 32.0, 36.0, 40.0, 12.0, 50.0]:
        y0 = r_guess * mp.exp(1j * ang_rad)
        try:
            r = mp.findroot(lambda y: eval_F_and_dF(y, Ak, Bk)[0], y0, tol=mp.mpf('1e-35'))
            Fval, dFval = eval_F_and_dF(r, Ak, Bk)
            if abs(r) > 1.0 and abs(Fval) < mp.mpf('1e-25') and mp.im(r) > 0:
                root = r
                break
        except Exception:
            pass
    if root is None:
        print(f"M={M}: FAILED to find root")
        continue
    Fval, dFval = eval_F_and_dF(root, Ak, Bk)
    # Normalized function f_M(y) = F_M(y) / F_M'(0) = y + ...
    # Residue of 1/f_M(y) at y = root: R = f_M'(0) / F_M'(root) = Bk[0] / dFval
    R_BD = f0_prime / dFval
    theta_rad = abs(mp.arg(-root))
    theta_deg = mp.degrees(theta_rad)
    alpha_bd = 2 * mp.cos(theta_rad)
    pole_data[M] = (c, Ak, Bk, root, R_BD, theta_deg, alpha_bd)
    print(f"\nM = {M}:")
    print(f"  c_n      = {[int(x) for x in c]}")
    print(f"  F'(0)    = {mp.nstr(f0_prime, 14)}")
    print(f"  y_4      = {mp.nstr(root, 16)}")
    print(f"  |y_4|    = {mp.nstr(abs(root), 14)}")
    print(f"  arg(-y4) = {mp.nstr(theta_deg, 14)} deg")
    print(f"  alpha_BD = {mp.nstr(alpha_bd, 15)}")
    print(f"  R_BD     = {mp.nstr(R_BD, 15)}")
    print(f"  2 Re(R)  = {mp.nstr(2 * mp.re(R_BD), 15)}")
    print(f"  1+2Re(R) = {mp.nstr(1 + 2 * mp.re(R_BD), 15)}")
