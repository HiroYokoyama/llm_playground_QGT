import mpmath as mp
mp.mp.dps = 50

c = [mp.mpf(1), mp.mpf(-9), mp.mpf(16), mp.mpf(-8)]
alpha = mp.pi / 24
pref = mp.mpf(4) / mp.sqrt(6)

# Exact 4D Euclideanized BD dispersion from the retarded Minkowski integral:
#   F_BD(k) = (4/sqrt(6)) * [ 1 - (4*pi/k) * int_0^inf dtau tau^2 K_1(k*tau) P(alpha*tau^4) e^(-alpha*tau^4) ]
# Wait: check the sign and factor of 4*pi vs 4*pi^2 or 2*pi!
# Let's compute both the constant term (m=1) and the k^2 term (m=2) first.

def f_s(s):
    return sum(c[n] / mp.factorial(n) * mp.gamma(n + s) for n in range(4))

def df_s(s):
    return sum(c[n] / mp.factorial(n) * mp.gamma(n + s) * mp.digamma(n + s) for n in range(4))

# Recall int_0^inf dtau tau^(2m+1) ln(tau) P(u) e^-u = (1/16) * alpha^-s * [df_s(s) - ln(alpha)*f_s(s)]
# Since tau = (u/alpha)^(1/4), ln(tau) = (1/4)*(ln(u) - ln(alpha)), and dtau factor is (1/4)*alpha^-s.
# So (1/4)*(1/4) = 1/16.

print("=== Checking m=1 (k^0 constant term) ===")
s = mp.mpf(1)
# K_1(x) coeff of x^1 is (1/2)*(ln(x/2) + gamma - 1/2)
# So (4*pi/k) * k * (1/2) * int tau^3 ln(tau) P e^-u dtau = 2*pi * (1/16) * alpha^(-1) * df_s(1)
m1_val = 2 * mp.pi * (mp.mpf(1)/16) * alpha**(-1) * df_s(1)
print(f"2*pi * (1/16) * alpha^(-1) * df_s(1) = {mp.nstr(m1_val, 30)}")
print(f"f_s(1) = {mp.nstr(f_s(1), 20)}")
print(f"df_s(1) = {mp.nstr(df_s(1), 20)}")
print(f"Note: 2*pi/(16 * pi/24) = 3, and df_s(1) = {mp.nstr(df_s(1), 20)}")
print(f"So m1_val = 3 * df_s(1) = {mp.nstr(3 * df_s(1), 30)}")

print("\n=== Checking m=2 (k^2 kinetic term) ===")
s = mp.mpf(3) / 2
# K_1(x) coeff of x^3 is 1/(2^3 * 1! * 2!) * (ln(x/2) + gamma - 5/4) = (1/16) * (...)
# So (4*pi/k) * k^3 * (1/16) * (1/16) * alpha^(-3/2) * df_s(3/2)
m2_val = 4 * mp.pi * (mp.mpf(1)/16) * (mp.mpf(1)/16) * alpha**(-s) * df_s(s)
print(f"coeff of k^2 in (4*pi/k)*I(k) = {mp.nstr(m2_val, 30)}")
print(f"pref * coeff of k^2           = {mp.nstr(pref * m2_val, 30)}")
print(f"f_s(3/2)  = {mp.nstr(f_s(s), 20)}")
print(f"df_s(3/2) = {mp.nstr(df_s(s), 20)}")
print(f"Check -1/pref = -sqrt(6)/4    = {mp.nstr(-1/pref, 30)}")
print(f"Ratio m2_val / (-1/pref)      = {mp.nstr(m2_val / (-1/pref), 30)}")
print(f"Check 1/24 * sqrt(pi/2) etc:")
print(f"  df_s(3/2) / sqrt(pi)        = {mp.nstr(df_s(s)/mp.sqrt(mp.pi), 30)}")
