import time
import numpy as np

def haar_tensor(shape, rng):
    """Sample a complex Gaussian tensor normalized to unit norm (or isometric? Let's test!)."""
    real = rng.standard_normal(shape)
    imag = rng.standard_normal(shape)
    t = real + 1j * imag
    t /= np.linalg.norm(t)
    return t

def build_1plus5_state(chi, rng):
    """
    Central tensor C: (R, e0, e1, e2, e3, e4) -> shape (chi, chi, chi, chi, chi, chi)
    Ring tensors T_i (i=0..4): (e_i, left_i, right_i, b_{2i}, b_{2i+1}) -> shape (chi,)*5
      where right_i connects to left_{i+1 mod 5}.
    Returns state of shape (chi,)*11 with axes (R, b0, b1, ..., b9).
    """
    C = haar_tensor((chi,)*6, rng)
    T = [haar_tensor((chi,)*5, rng) for _ in range(5)]

    # Sequential contraction
    # Start with C: axes (R, e0, e1, e2, e3, e4)
    # Contract e0 with T0[0]
    # T0 has (e0, l0, r0, b0, b1)
    psi = np.tensordot(C, T[0], axes=([1], [0]))
    # axes: (R, e1, e2, e3, e4, l0, r0, b0, b1)

    # Contract e1 with T1[0] and r0 with T1[1]
    # T1 has (e1, l1=r0, r1, b2, b3)
    psi = np.tensordot(psi, T[1], axes=([1, 6], [0, 1]))
    # axes: (R, e2, e3, e4, l0, b0, b1, r1, b2, b3)

    # Contract e2 with T2[0] and r1 with T2[1]
    psi = np.tensordot(psi, T[2], axes=([1, 7], [0, 1]))
    # axes: (R, e3, e4, l0, b0, b1, b2, b3, r2, b4, b5)

    # Contract e3 with T3[0] and r2 with T3[1]
    psi = np.tensordot(psi, T[3], axes=([1, 8], [0, 1]))
    # axes: (R, e4, l0, b0, b1, b2, b3, b4, b5, r3, b6, b7)

    # Contract e4 with T4[0], r3 with T4[1], l0 with T4[2]
    psi = np.tensordot(psi, T[4], axes=([1, 9, 2], [0, 1, 2]))
    # axes: (R, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9)

    psi /= np.linalg.norm(psi)
    return psi

def entropy_chi(psi, axes_A, chi):
    n = psi.ndim
    axes_A = list(axes_A)
    axes_B = [i for i in range(n) if i not in axes_A]
    dA = chi ** len(axes_A)
    dB = chi ** len(axes_B)
    mat = np.transpose(psi, axes_A + axes_B).reshape(dA, dB)
    s = np.linalg.svd(mat, compute_uv=False)
    p = s * s
    p = p[p > 1e-30]
    p /= p.sum()
    S_bits = -np.sum(p * np.log2(p))
    return S_bits / np.log2(chi)

def mi_chi(psi, bdy_A, chi):
    # bdy_A are 0-indexed boundary sites 0..9 -> axis index = site+1
    axes_A = [i + 1 for i in bdy_A]
    S_R = entropy_chi(psi, [0], chi)
    S_A = entropy_chi(psi, axes_A, chi)
    S_RA = entropy_chi(psi, [0] + axes_A, chi)
    return (S_R + S_A - S_RA) / 2.0

rng = np.random.default_rng(42)
chi = 2
t0 = time.time()
psi_list = [build_1plus5_state(chi, rng) for _ in range(10)]
print(f"Built 10 chi=2 states in {time.time()-t0:.3f}s")

print("\nContiguous |A| = 1..6 (S(A)/log2 chi):")
for k in range(1, 7):
    bdy = list(range(k))
    vals = [entropy_chi(p, [i+1 for i in bdy], chi) for p in psi_list]
    print(f"  |A|={k}: mean={np.mean(vals):.4f}, sd={np.std(vals, ddof=1):.4f}")

print("\nNon-contiguous (1,4) examples (cut=5):")
for label, bdy in [
    ("0 + 2,3,4,5", [0,2,3,4,5]),
    ("0 + 3,4,5,6", [0,3,4,5,6]),
    ("0 + 4,5,6,7", [0,4,5,6,7]),
    ("1 + 3,4,5,6", [1,3,4,5,6]),
    ("1 + 4,5,6,7", [1,4,5,6,7]),
]:
    vals = [entropy_chi(p, [i+1 for i in bdy], chi) for p in psi_list]
    print(f"  {label}: S={np.mean(vals):.4f}, 5-S={5-np.mean(vals):.4f}, sd={np.std(vals, ddof=1):.4f}")

print("\nNon-contiguous (2,3) examples (cut=5):")
for label, bdy in [
    ("0,1 + 3,4,5", [0,1,3,4,5]),
    ("0,1 + 4,5,6", [0,1,4,5,6]),
    ("0,1 + 5,6,7", [0,1,5,6,7]),
    ("1,2 + 4,5,6", [1,2,4,5,6]),
]:
    vals = [entropy_chi(p, [i+1 for i in bdy], chi) for p in psi_list]
    print(f"  {label}: S={np.mean(vals):.4f}, 5-S={5-np.mean(vals):.4f}, sd={np.std(vals, ddof=1):.4f}")

print("\n3-site leakage I(R:{0,1,4})/(2 log2 chi):")
vals = [mi_chi(p, [0,1,4], chi) for p in psi_list]
print(f"  I(R:{{0,1,4}})/(2 log2 chi): mean={np.mean(vals):.4f}, sd={np.std(vals, ddof=1):.4f}")

print("\nEWR I(R:A)/(2 log2 chi) for contiguous |A|=4,5,6:")
for k in [4, 5, 6]:
    bdy = list(range(k))
    vals = [mi_chi(p, bdy, chi) for p in psi_list]
    print(f"  |A|={k}: mean={np.mean(vals):.4f}, sd={np.std(vals, ddof=1):.4f}")
