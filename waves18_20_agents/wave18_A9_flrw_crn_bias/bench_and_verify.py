import time
import numpy as np
from scipy import stats

def bd_weights(th, eps):
    """Exact 4D smeared Benincasa-Dowker coefficients f_4(n, eps) for n = 0..th."""
    n = np.arange(th + 1, dtype=np.float64)
    om = 1.0 - eps
    # Standard Dowker-Glaser 2013 / Belenchia-Benincasa-Dowker 2015 coefficients for d=4:
    # c_1 = 1, c_2 = -9, c_3 = 16, c_4 = -8 (divided by 1, 1, 2, 6 -> 1, -9, 8, -4/3)
    # Wait: check exact d=4 polynomial using binomial coefficients:
    # C_0 = 1, C_1 = -9, C_2 = 16, C_3 = -8 with (eps/(1-eps))^k * C(n, k)
    # Note: 16 * n(n-1)/2 = 8 n(n-1); -8 * n(n-1)(n-2)/6 = -4/3 n(n-1)(n-2)
    t = eps / om
    f = (om ** n) * (
        1.0
        - 9.0 * t * n
        + 16.0 * (t ** 2) * (n * (n - 1.0) / 2.0)
        - 8.0 * (t ** 3) * (n * (n - 1.0) * (n - 2.0) / 6.0)
    )
    return f.astype(np.float64)

# Sanity check: sum_{n=0}^inf f_4(n, eps) * eps = 1 (flat-space cancellation of leading term)
for eps in [0.1, 0.05, 0.025]:
    f = bd_weights(2000, eps)
    # In continuum 4D Minkowski, P(n) ~ const for fixed V? Actually int_0^inf dV rho (1-eps)^{rho V} ...
    # The continuum limit has integral_0^inf u^0 e^{-u} (1 - 9u + 8u^2 - 4/3 u^3) du
    # Wait: in 4D, the volume of the past light cone slice between tau and tau+dtau gives a measure n^0!
    # Check moments of e^{-u} (1 - 9u + 8u^2 - 4/3 u^3):
    # int u^k e^{-u} du = k!
    # k=0: 1 - 9(1) + 8(2) - 4/3(6) = 1 - 9 + 16 - 8 = 0!
    # Wait: that's the constant-term cancellation!
    print(f"eps={eps}: sum(eps * f)={np.sum(eps * f):.6f}, f[0]={f[0]:.4f}, f[400]={f[400]:.6e}")

# Verify exact continuum integral identity for d=4:
# In Benincasa-Dowker (2010) eq. (1) / Dowker-Glaser (2013):
# f(n) = (1-eps)^n [ 1 - 9 eps n/(1-eps) + 8 eps^2 n(n-1)/(1-eps)^2 - 4/3 eps^3 n(n-1)(n-2)/(1-eps)^3 ]
# Let's check exact sum over n=0..inf of n^0 f(n):
# Since sum_{n>=k} C(n,k) x^n = x^k / (1-x)^{k+1}, with x = 1-eps, 1-x = eps:
# sum C(n,k) (eps/(1-eps))^k (1-eps)^n = (eps/(1-eps))^k * (1-eps)^k / eps^{k+1} = 1/eps.
# So sum_{n=0}^inf f(n) = (1 - 9 + 16 - 8)/eps = 0!
# What about R(x)?
# B_eps phi(x) = (4/sqrt(6)) sqrt(eps) rho^{1/2} [ -phi(x) + eps sum_{y < x} f_4(n, eps) phi(y) ]
# With phi = 1: B_eps[1](x) = -1/2 R(x)  =>  R_BD(x) = -2 B_eps[1](x)
#   = (4/sqrt(6)) sqrt(eps) rho^{1/2} [ 2 - 2 eps sum f_4 ]  OR is prefactor 4/sqrt(6) already for R?
# Let's check standard BD4 action:
# S_BD^(4) = (4/sqrt(6)) * [ N - N_1 + 9 N_2 - 16 N_3 + 8 N_4 ] * (l_p^2 / l^2)
# where N_k is number of elements with n(x,y) = k-1 (so N_1 = links, n=0).
# For a continuum manifold: <S_BD^(4)> -> (1 / 2) int d^4x sqrt(-g) R  (in units l_p = l = 1, 1/l_p^2 = 1).
# Wait: N - sum_{y < x} [ 1 - 9 C(n,1) + 16 C(n,2) - 8 C(n,3) ] corresponds to eps=1!
# Wait: when eps < 1:
# R_BD(x) = (4/sqrt(6)) * sqrt(eps) * rho^{1/2} * [ 1 - eps * sum_{y < x} f_4(n, eps) ]
# Check factor of 2 by testing on curved Matter-FLRW below!

def benchmark_matmul(N):
    rng = np.random.default_rng(42)
    A = (rng.random((N, N), dtype=np.float32) < 0.1).astype(np.float32)
    A = np.triu(A, k=1)
    t0 = time.perf_counter()
    B = A @ A
    t1 = time.perf_counter()
    print(f"N={N}: float32 C @ C time = {t1 - t0:.2f} s, mem ~ {2*A.nbytes/1e6:.0f} MB")

for N in [4000, 6000, 8000, 10000]:
    benchmark_matmul(N)
