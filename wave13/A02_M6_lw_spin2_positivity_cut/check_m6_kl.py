import mpmath as mp
import numpy as np

mp.mp.dps = 100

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

def precompute_F_coeffs(M, c, kmax=360):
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
        if k > 30 and abs(term) < mp.mpf('1e-80') * max(1, abs(F)):
            break
    return F, dF

def search_poles(M, r_list, ang_list):
    c = get_ass_coeffs(M)
    Ak, Bk = precompute_F_coeffs(M, c, kmax=360)
    f0_prime = Bk[0]
    found = []
    for r0 in r_list:
        for a0 in ang_list:
            y0 = r0 * mp.exp(1j * mp.radians(a0))
            try:
                rt = mp.findroot(lambda y: eval_F_and_dF(y, Ak, Bk)[0], y0, tol=mp.mpf('1e-35'))
                if abs(rt) > 1.0 and mp.im(rt) > 0.01 and abs(rt) < 200:
                    Fval, dFval = eval_F_and_dF(rt, Ak, Bk)
                    if abs(Fval) < mp.mpf('1e-25'):
                        if all(abs(rt - fr[0]) > 0.5 for fr in found):
                            R = f0_prime / dFval
                            found.append((rt, R))
            except Exception:
                pass
    print(f"\n=== M = {M}: Found {len(found)} distinct UHP complex poles ===")
    sum_2ReR = mp.mpf(1)
    for idx, (rt, R) in enumerate(sorted(found, key=lambda x: abs(x[0]))):
        ang = mp.degrees(abs(mp.arg(-rt)))
        print(f"  Pole {idx+1}: y = {mp.nstr(rt, 12)}, |y| = {mp.nstr(abs(rt), 10)}, arg(-y) = {mp.nstr(ang, 10)} deg")
        print(f"          R = {mp.nstr(R, 12)}, 2 Re(R) = {mp.nstr(2*mp.re(R), 12)}")
        sum_2ReR += 2 * mp.re(R)
    print(f"  1 + sum_poles 2 Re(R) = {mp.nstr(sum_2ReR, 12)}")

    # Also check rho_cut(s) for s = 70, 90, 110, 130, 150 (note: power series accuracy!)
    print(f"  Check rho_cut(s) at larger s for M={M}:")
    for sv in [55, 70, 85, 100, 120]:
        s_mp = mp.mpf(sv)
        ly = mp.log(s_mp) + 1j * mp.pi
        F = mp.mpc(0)
        yk = mp.mpc(1)
        for idx in range(len(Ak)):
            k = idx + 1
            a, b = Ak[idx], Bk[idx]
            term = yk * (-s_mp) * (a * ly + b)
            F += term
            yk *= (-s_mp)
            if k > 30 and abs(term) < mp.mpf('1e-60') * max(1, abs(F)):
                break
        G = f0_prime / F
        rho = -mp.im(G) / mp.pi
        print(f"    s={sv:3d}: rho_cut = {mp.nstr(rho, 10)}")

search_poles(3, [18, 45, 75, 110], [171, 140, 110, 75, 45])
search_poles(6, [32, 55, 80, 110, 140], [154, 135, 115, 95, 70, 45])
