#!/usr/bin/env python3
"""
dd_math.py — Pure Python + NumPy Double-Double (DD) Arithmetic (~31 decimal digits)
using exact Dekker/Knuth error-free transformations (QuickTwoSum, TwoSum, Split, TwoProd).

A double-double number is represented as a pair (hi, lo) of IEEE-754 float64 values
with |lo| <= 0.5 * ulp(hi), giving ~106 bits (~31.9 decimal digits) of significand precision.
"""
import math
import numpy as np

# Dekker splitting constant for IEEE-754 binary64: 2^27 + 1 = 134217729.0
_SPLIT = 134217729.0


# =====================================================================
# Scalar Double-Double (fast pure Python float ops, zero heap wrappers)
# =====================================================================

def quick_two_sum(a: float, b: float):
    """Error-free transformation assuming |a| >= |b|."""
    s = a + b
    e = b - (s - a)
    return s, e


def two_sum(a: float, b: float):
    """Knuth's error-free TwoSum (6 flops, no magnitude assumption)."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def split(a: float):
    """Dekker split of IEEE-754 float64 into hi + lo with <=26-bit halves."""
    c = _SPLIT * a
    hi = c - (c - a)
    lo = a - hi
    return hi, lo


def two_prod(a: float, b: float):
    """Dekker's error-free TwoProd (without FMA)."""
    p = a * b
    ahi, alo = split(a)
    bhi, blo = split(b)
    err = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo
    return p, err


def dd_add(ah: float, al: float, bh: float, bl: float):
    s, e = two_sum(ah, bh)
    e += al + bl
    return quick_two_sum(s, e)


def dd_add_d(ah: float, al: float, b: float):
    s, e = two_sum(ah, b)
    e += al
    return quick_two_sum(s, e)


def dd_sub(ah: float, al: float, bh: float, bl: float):
    s, e = two_sum(ah, -bh)
    e += al - bl
    return quick_two_sum(s, e)


def dd_sub_d(ah: float, al: float, b: float):
    s, e = two_sum(ah, -b)
    e += al
    return quick_two_sum(s, e)


def dd_mul(ah: float, al: float, bh: float, bl: float):
    p, e = two_prod(ah, bh)
    e += ah * bl + al * bh
    return quick_two_sum(p, e)


def dd_mul_d(ah: float, al: float, b: float):
    p, e = two_prod(ah, b)
    e += al * b
    return quick_two_sum(p, e)


def dd_sqr(ah: float, al: float):
    p, e = two_prod(ah, ah)
    e += 2.0 * ah * al
    return quick_two_sum(p, e)


def dd_div(ah: float, al: float, bh: float, bl: float):
    """Sloppy/accurate double-double division (Hida-Li-Bailey 3-step refinement)."""
    q1 = ah / bh
    ph, pl = dd_mul_d(bh, bl, q1)
    rh, rl = dd_sub(ah, al, ph, pl)
    q2 = rh / bh
    ph, pl = dd_mul_d(bh, bl, q2)
    rh, rl = dd_sub(rh, rl, ph, pl)
    q3 = rh / bh
    sh, sl = quick_two_sum(q1, q2)
    return dd_add_d(sh, sl, q3)


def dd_div_d(ah: float, al: float, b: float):
    q1 = ah / b
    ph, pl = two_prod(b, q1)
    rh, rl = dd_sub(ah, al, ph, pl)
    q2 = rh / b
    ph, pl = two_prod(b, q2)
    rh, rl = dd_sub(rh, rl, ph, pl)
    q3 = rh / b
    sh, sl = quick_two_sum(q1, q2)
    return dd_add_d(sh, sl, q3)


def dd_inv(bh: float, bl: float):
    return dd_div(1.0, 0.0, bh, bl)


def dd_sqrt(ah: float, al: float):
    """Double-double sqrt via float64 seed + 2 Karp/Newton refinements."""
    if ah <= 0.0:
        return 0.0, 0.0
    x = 1.0 / math.sqrt(ah)
    ax = ah * x
    # Newton step for sqrt(a): y = ax + 0.5 * x * (a - ax^2)
    sh, sl = dd_sqr(ax, 0.0)
    rh, rl = dd_sub(ah, al, sh, sl)
    yh, yl = dd_add_d(ax, 0.0, 0.5 * x * rh)
    # Second refinement in full DD
    sh, sl = dd_sqr(yh, yl)
    rh, rl = dd_sub(ah, al, sh, sl)
    dh, dl = dd_div(rh, rl, 2.0 * yh, 2.0 * yl)
    return dd_add(yh, yl, dh, dl)


# Precomputed ln(2) in double-double
LN2_HI = 0.6931471805599453
LN2_LO = 2.3190468138462996e-17
INV_LN2_HI = 1.4426950408889634
INV_LN2_LO = 2.0355273740931033e-17

# Precomputed 1/k! up to k=16 for exp range-reduced to |r| <= ln(2)/2^K
_EXP_K = 6
_EXP_INV2K = 1.0 / (1 << _EXP_K)
_EXP_INV_FACT = []
_fact = 1
for _k in range(1, 16):
    _fact *= _k
    _fhi = 1.0 / float(_fact)
    # Exact dd_inv of _fact as integer (exact up to 2^53)
    if _fact < (1 << 53):
        _EXP_INV_FACT.append(dd_div(1.0, 0.0, float(_fact), 0.0))
    else:
        _f_dd = dd_mul_d(*_EXP_INV_FACT[-1], 1.0)
        _EXP_INV_FACT.append(dd_div_d(_f_dd[0], _f_dd[1], float(_k)))


def dd_exp(ah: float, al: float):
    """Double-double exp(a) using range reduction by 2^K and Taylor series."""
    if ah > 700.0:
        return math.exp(700.0), 0.0
    if ah < -700.0:
        return 0.0, 0.0
    # n = round(a / ln2)
    n = round(ah * INV_LN2_HI)
    # r = a - n * ln2
    t1h, t1l = dd_mul_d(LN2_HI, LN2_LO, float(n))
    rh, rl = dd_sub(ah, al, t1h, t1l)
    # Scale r by 2^-K so |r| <= 0.0055
    rh *= _EXP_INV2K
    rl *= _EXP_INV2K
    # exp(r) = 1 + r + r^2/2! + ... (10 terms gives < 1e-34 for |r| <= 0.0055)
    sh, sl = 1.0, 0.0
    th, tl = 1.0, 0.0
    for k in range(1, 12):
        th, tl = dd_mul(th, tl, rh, rl)
        th, tl = dd_div_d(th, tl, float(k))
        sh, sl = dd_add(sh, sl, th, tl)
        if abs(th) < 1e-33:
            break
    # Square K times
    for _ in range(_EXP_K):
        sh, sl = dd_sqr(sh, sl)
    # Multiply by 2^n using math.ldexp (exact!)
    return math.ldexp(sh, n), math.ldexp(sl, n)


def dd_exp_from_float(x: float):
    return dd_exp(x, 0.0)


# =====================================================================
# Vectorized NumPy Double-Double Operations on (hi, lo) ndarray pairs
# =====================================================================

def np_quick_two_sum(a: np.ndarray, b: np.ndarray):
    s = a + b
    e = b - (s - a)
    return s, e


def np_two_sum(a: np.ndarray, b: np.ndarray):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def np_split(a: np.ndarray):
    c = _SPLIT * a
    hi = c - (c - a)
    lo = a - hi
    return hi, lo


def np_two_prod(a: np.ndarray, b: np.ndarray):
    p = a * b
    ahi, alo = np_split(a)
    bhi, blo = np_split(b)
    err = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo
    return p, err


def np_dd_add(ah, al, bh, bl):
    s, e = np_two_sum(ah, bh)
    e = e + (al + bl)
    return np_quick_two_sum(s, e)


def np_dd_sub(ah, al, bh, bl):
    s, e = np_two_sum(ah, -bh)
    e = e + (al - bl)
    return np_quick_two_sum(s, e)


def np_dd_mul(ah, al, bh, bl):
    p, e = np_two_prod(ah, bh)
    e = e + (ah * bl + al * bh)
    return np_quick_two_sum(p, e)


def np_dd_mul_d(ah, al, b):
    p, e = np_two_prod(ah, b)
    e = e + al * b
    return np_quick_two_sum(p, e)


def np_dd_sqr(ah, al):
    p, e = np_two_prod(ah, ah)
    e = e + 2.0 * ah * al
    return np_quick_two_sum(p, e)


def np_dd_div(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = np_dd_mul_d(bh, bl, q1)
    rh, rl = np_dd_sub(ah, al, ph, pl)
    q2 = rh / bh
    ph, pl = np_dd_mul_d(bh, bl, q2)
    rh, rl = np_dd_sub(rh, rl, ph, pl)
    q3 = rh / bh
    sh, sl = np_quick_two_sum(q1, q2)
    return np_two_sum_d_add(sh, sl, q3)


def np_two_sum_d_add(ah, al, b):
    s, e = np_two_sum(ah, b)
    e = e + al
    return np_quick_two_sum(s, e)


def np_dd_div_d(ah, al, b):
    q1 = ah / b
    ph, pl = np_two_prod(b, q1)
    rh, rl = np_dd_sub(ah, al, ph, pl)
    q2 = rh / b
    ph, pl = np_two_prod(b, q2)
    rh, rl = np_dd_sub(rh, rl, ph, pl)
    q3 = rh / b
    sh, sl = np_quick_two_sum(q1, q2)
    return np_two_sum_d_add(sh, sl, q3)


def np_dd_exp(ah: np.ndarray, al: np.ndarray):
    """Vectorized double-double exp(a) for finite float64 arrays."""
    ac = np.clip(ah, -700.0, 700.0)
    alc = np.where((ah >= -700.0) & (ah <= 700.0), al, 0.0)
    n = np.rint(ac * INV_LN2_HI)
    t1h, t1l = np_dd_mul_d(np.full_like(ac, LN2_HI), np.full_like(ac, LN2_LO), n)
    rh, rl = np_dd_sub(ac, alc, t1h, t1l)
    rh = rh * _EXP_INV2K
    rl = rl * _EXP_INV2K
    sh = np.ones_like(ac)
    sl = np.zeros_like(ac)
    th = np.ones_like(ac)
    tl = np.zeros_like(ac)
    for k in range(1, 12):
        th, tl = np_dd_mul(th, tl, rh, rl)
        th, tl = np_dd_div_d(th, tl, float(k))
        sh, sl = np_dd_add(sh, sl, th, tl)
    for _ in range(_EXP_K):
        sh, sl = np_dd_sqr(sh, sl)
    n_int = n.astype(np.int32)
    return np.ldexp(sh, n_int), np.ldexp(sl, n_int)


def self_test():
    import mpmath as mp
    mp.mp.dps = 50
    # Test scalar ops
    a = mp.mpf("1.234567890123456789012345678901234567")
    b = mp.mpf("0.987654321098765432109876543210987654")
    ah = float(a)
    al = float(a - mp.mpf(ah))
    bh = float(b)
    bl = float(b - mp.mpf(bh))

    def err(got, exact):
        return float(abs((mp.mpf(got[0]) + mp.mpf(got[1])) - exact) / abs(exact))

    e_add = err(dd_add(ah, al, bh, bl), a + b)
    e_sub = err(dd_sub(ah, al, bh, bl), a - b)
    e_mul = err(dd_mul(ah, al, bh, bl), a * b)
    e_div = err(dd_div(ah, al, bh, bl), a / b)
    e_sqrt = err(dd_sqrt(ah, al), mp.sqrt(a))
    e_exp = err(dd_exp(ah, al), mp.exp(a))
    e_exp_neg = err(dd_exp(-12.345, 0.0), mp.exp(mp.mpf(-12.345)))

    # Cancellation test: (1 + 1e-20) - 1
    ch, cl = dd_add_d(1.0, 0.0, 1e-20)
    dh, dl = dd_sub_d(ch, cl, 1.0)
    e_cancel = err((dh, dl), mp.mpf(1e-20))

    # Vectorized test
    va = np.array([ah, 1.0, -12.345])
    val = np.array([al, 0.0, 0.0])
    eh, el = np_dd_exp(va, val)
    e_vexp = max(
        err((float(eh[0]), float(el[0])), mp.exp(a)),
        err((float(eh[1]), float(el[1])), mp.exp(mp.mpf(1.0))),
        err((float(eh[2]), float(el[2])), mp.exp(mp.mpf(-12.345))),
    )

    print("dd_math.py self-test (relative error vs mpmath 50-dps):")
    print(f"  add        : {e_add:.3e}")
    print(f"  sub        : {e_sub:.3e}")
    print(f"  mul        : {e_mul:.3e}")
    print(f"  div        : {e_div:.3e}")
    print(f"  sqrt       : {e_sqrt:.3e}")
    print(f"  exp(+1.23) : {e_exp:.3e}")
    print(f"  exp(-12.3) : {e_exp_neg:.3e}")
    print(f"  cancel1e-20: {e_cancel:.3e}")
    print(f"  vec exp    : {e_vexp:.3e}")
    assert max(e_add, e_sub, e_mul, e_div, e_sqrt, e_exp, e_exp_neg, e_cancel, e_vexp) < 1e-29, "DD self-test failed!"
    print("ALL DD SELF-TESTS PASSED (< 1e-29 rel err).")


if __name__ == "__main__":
    self_test()
