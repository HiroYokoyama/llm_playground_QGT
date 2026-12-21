import mpmath as mp

mp.mp.dps = 40

def get_ass_coeffs(M):
    """
    Generalized 4D ASS minimal-nonlocality coefficients c_0..c_M
    with c_0 = 1 and sum_{n=0}^M c_n * Pochhammer(a, n)/n! = 0
    for a = 1/2, 1, 3/2, ..., M/2.
    """
    A = mp.matrix(M, M)
    b = mp.matrix(M, 1)
    for i in range(M):
        a = mp.mpf(i + 1) / 2
        b[i] = -mp.mpf(1)
        for j in range(M):
            n = j + 1
            A[i, j] = mp.rf(a, n) / mp.factorial(n)
    sol = mp.lu_solve(A, b)
    return [mp.mpf(1)] + [sol[j] for j in range(M)]

for M in [3, 4, 5, 6]:
    c = get_ass_coeffs(M)
    print(f"M={M}: c = {[mp.nstr(mp.mpf(x), 8) for x in c]}")
    # Check if they are exact integers/simple rationals:
    print(f"     float = {[round(float(x), 6) for x in c]}")
    # Check s=1 log-moment (constant term) and s=3/2 log-moment (p^2 term):
    m1_log = sum(c[n] * mp.gamma(n + 1) * mp.digamma(n + 1) / mp.factorial(n) for n in range(M+1))
    m32_log = sum(c[n] * mp.gamma(n + mp.mpf('1.5')) * mp.digamma(n + mp.mpf('1.5')) / mp.factorial(n) for n in range(M+1))
    print(f"     m(1)_log = {mp.nstr(m1_log, 10)}, m(3/2)_log / sqrt(pi) = {mp.nstr(m32_log/mp.sqrt(mp.pi), 10)}")

# Now compute the exact Fourier transform of the normalized causal set d'Alembertian
# For Euclidean / spacelike z = p^2 / sqrt(rho) > 0, with s = (pi/24)^{-1/2} p^2 / sqrt(rho)
# Let xi = p * (24/(pi rho))^{1/4}, so zeta = xi^2 = p^2 * sqrt(24/(pi rho))
# Actually, let's work with w = (xi/2)^4 = p^4 * 24 / (16 pi rho) = 3 p^4 / (2 pi rho)
# Wait: for a layer L_n(u) = (u^n/n!) e^{-u} with u = V rho = (pi/24) rho tau^4:
#   I_n(p) = (4 pi / p) int_0^infty tau^2 K_1(p tau) L_n(u) dtau
# Let p tau = xi * u^{1/4}, so tau^2 dtau = (1/4) (24/(pi rho))^{3/4} u^{-1/4} du.
#   I_n(xi) = (4 pi / xi) * (1/4) * (24/(pi rho)) * int_0^infty u^{-1/4} K_1(xi u^{1/4}) (u^n/n!) e^{-u} du
# And note that using the Mellin-Barnes representation of K_1(z):
#   int_0^infty u^{n - 1/4} K_1(xi u^{1/4}) e^{-u} du
# Since the Mellin transform of K_1(z) is:
#   int_0^infty z^{s-1} K_1(z) dz = 2^{s-2} Gamma((s-1)/2) Gamma((s+1)/2)
# Let's define the dimensionless normalized function F_M(zeta) where zeta = xi^2:
#   F_M(zeta) = [ a_0 + (1/xi) * sum_{n=0}^M c_n (1/n!) int_0^infty u^{n - 1/4} K_1(xi u^{1/4}) e^{-u} du ]
# Better yet, use Mellin-Barnes / power series in zeta = xi^2!
# Wait: for ANY fixed complex zeta (with arg(zeta) in (-pi, pi)), we have the exact
# convergent Taylor/hypergeometric series in zeta!
# Let's derive the power series of G_M(zeta) = (1/xi) sum c_n / n! int_0^infty u^{n-1/4} K_1(xi u^{1/4}) e^{-u} du:
# Recall K_1(z) = 1/z + sum_{k=0}^infty (z/2)^{2k+1} / (k! (k+1)!) * [ ln(z/2) - (psi(k+1)+psi(k+2))/2 ]
# Substitute z = xi u^{1/4}, divide by xi, multiply by u^{n-1/4} e^{-u}/n!, integrate over u in (0, inf):
# Let y = (xi/2)^2 = zeta / 4:
#   1/xi * 1/z = 1/(xi^2) u^{-1/4} -> integral = Gamma(n + 1/2)/n!  (gives 1/2-pole? No, tau^2 dtau * u^{-1/4}:)
#   CHECK POWER OF u: tau^2 dtau = (tau^3 dtau) / tau ~ du * u^{-1/4}.
#   Times u^{-1/4} from 1/z -> u^{-1/2} = u^{(1/2) - 1} -> Gamma(n + 1/2)/n!
#   Times u^{1/4} from z^{2k+1} = xi^{2k+1} u^{k/2 + 1/4} -> u^{k/2} = u^{(k/2 + 1) - 1} -> Gamma(n + k/2 + 1)/n!
# OH! That's SO CLEAN!
#   For k = 0: s = 1 -> Gamma(n+1)/n! = 1, and sum c_n = 0, so the ln(xi/2) cancels!
#              Finite part: sum_{n=0}^M c_n * (1/4) psi(n+1) = (1/4) m(1)_log !
#              That fixes a_0 = -(1/4) m(1)_log (wait, let's check the sign so F_M(0) = 0)!
#   For k >= 1: s = k/2 + 1.
#              For k = 1, 2, ..., M-2: s = 3/2, 2, ..., M/2, so sum c_n (s)_n / n! = 0!
#              Wait: the first nonzero log(zeta) term is at s = (M+1)/2, i.e., k = M - 1 -> y^{M-1} ln(y)!
# Let's check for M=3: k=2 -> y^2 ln(y) ~ p^4 ln(p^2)!! That's the famous 4D causal-set log term!

def F_M_series(M, y, c=None, kmax=80):
    """
    Evaluate the normalized 4D ASS operator Fourier transform as a function of y = (xi/2)^2.
    Using exact series of K_1(2 sqrt(y) u^{1/4}).
    Normalized so that F_M(y) = y + O(y^2) as y -> 0 (wait: up to sign/constant).
    """
    if c is None:
        c = get_ass_coeffs(M)
    # Term from 1/z cancels because sum c_n rf(1/2, n)/n! = 0.
    # For k >= 0:
    # (1/2) * y^k / (k! (k+1)!) * sum_{n=0}^M (c_n/n!) * Gamma(n + k/2 + 1) * [ (1/2) ln(y) + (1/4) psi(n + k/2 + 1) - (psi(k+1)+psi(k+2))/2 ]
    # Note: a_0 cancels the k=0 term identically!
    total = mp.mpf(0)
    log_y = mp.log(y)
    for k in range(1, kmax + 1):
        s = mp.mpf(k) / 2 + 1
        S0 = sum(c[n] * mp.gamma(n + s) / mp.factorial(n) for n in range(M + 1))
        S1 = sum(c[n] * mp.gamma(n + s) * mp.digamma(n + s) / mp.factorial(n) for n in range(M + 1))
        psi_k = (mp.digamma(k + 1) + mp.digamma(k + 2)) / 2
        coeff = (mp.mpf('0.5') * log_y - psi_k) * S0 + mp.mpf('0.25') * S1
        term = mp.mpf('0.5') * (y ** k) / (mp.factorial(k) * mp.factorial(k + 1)) * coeff
        total += term
        if k > 15 and abs(term) < mp.mpf('1e-35') * max(1, abs(total)):
            break
    return total

# Normalize by F_M'(0) so that f_M(zeta) = F_M(y) / (F_M'(0)) -> zeta + ...
# Note: in F_M(y), for k=1, S0 = 0, so coeff = 0.25 * S1 = 0.25 * m(3/2)_log.
# And term = 0.5 * y / (1! * 2!) * 0.25 * m(3/2)_log = (1/16) * m(3/2)_log * y.
# Since m(3/2)_log = -sqrt(pi)/3 < 0, let's check the sign of zeros of F_M(y)!
# For the BD 4D operator, we look for roots of f_M(y) = 0 in the complex y-plane!
# Note: B(k) = -k^2 * (1 + ...), so B(k) = 0 has the massless pole y=0 and complex conjugate poles y_4, y_4^*!
# Wait: for M=3, what is the angle of -y_4 (i.e. pi - arg(y_4) or arg(-y_4))?
for M in [3, 4, 5, 6]:
    c = get_ass_coeffs(M)
    # Find the primary complex root of F_M(y) = 0
    # Try initial guesses near angle (180 - theta) deg
    guess_angles = {3: 171.5, 4: 163.3, 5: 157.9, 6: 154.1}
    ang_rad = mp.radians(guess_angles[M])
    found = None
    for r_guess in [1.0, 2.0, 4.0, 8.0, 16.0, 0.5, 3.0]:
        y0 = r_guess * mp.exp(1j * ang_rad)
        try:
            root = mp.findroot(lambda y: F_M_series(M, y, c), y0, tol=mp.mpf('1e-30'))
            # Check not zero and actually a root
            if abs(root) > 0.1 and abs(F_M_series(M, root, c)) < mp.mpf('1e-20'):
                found = root
                break
        except Exception:
            pass
    if found is not None:
        neg_root = -found
        theta_deg = mp.degrees(abs(mp.arg(neg_root)))
        alpha_bd = 2 * mp.cos(abs(mp.arg(neg_root)))
        print(f"M={M}: y_root = {mp.nstr(found, 12)}, |y| = {mp.nstr(abs(found), 10)}, arg(-y) = {mp.nstr(theta_deg, 10)} deg, alpha_BD = {mp.nstr(alpha_bd, 12)}")
    else:
        print(f"M={M}: root not found yet")
