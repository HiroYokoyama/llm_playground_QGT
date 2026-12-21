import itertools
import numpy as np
from wave7_rtn_vs_happy import build_happy_513_tensor, contract_ring, von_neumann_entropy_bits

T_happy = build_happy_513_tensor()
Psi_happy = contract_ring(T_happy, [T_happy[0]] * 5)
Psi_norm = Psi_happy / np.linalg.norm(Psi_happy)
S_R = von_neumann_entropy_bits(Psi_norm, [0], 2, 11)

hits_w2 = []
hits_w3 = []
for sub in itertools.combinations(range(10), 2):
    A = [1 + q for q in sub]
    S_A = von_neumann_entropy_bits(Psi_norm, A, 2, 11)
    S_RA = von_neumann_entropy_bits(Psi_norm, [0] + A, 2, 11)
    I = S_R + S_A - S_RA
    if I > 1e-9:
        hits_w2.append((sub, I))

for sub in itertools.combinations(range(10), 3):
    A = [1 + q for q in sub]
    S_A = von_neumann_entropy_bits(Psi_norm, A, 2, 11)
    S_RA = von_neumann_entropy_bits(Psi_norm, [0] + A, 2, 11)
    I = S_R + S_A - S_RA
    if I > 1e-9:
        hits_w3.append((sub, I))

print(f"HaPPY central qubit b0 (outer tiles fixed to |0_L>):")
print(f"  Weight-2 subsets with I(R:A)>0: {len(hits_w2)} / {10*9//2}")
print(f"  Weight-3 subsets with I(R:A)>0: {len(hits_w3)} / {10*9*8//6}")
print("  Sample weight-3 hits:", hits_w3[:10])
print("  All distinct I(R:A) values for weight-3:", sorted(set(round(x[1], 6) for x in hits_w3)))

# Check specifically {0, 1, 4} and its cyclic shifts
print("\nHaPPY I(R:A) on cyclic shifts of {0,1,4}:")
for s in range(10):
    sub = tuple(sorted((q + s) % 10 for q in [0, 1, 4]))
    A = [1 + q for q in sub]
    S_A = von_neumann_entropy_bits(Psi_norm, A, 2, 11)
    S_RA = von_neumann_entropy_bits(Psi_norm, [0] + A, 2, 11)
    I = S_R + S_A - S_RA
    print(f"  shift={s} {sub}: I={I:.6f} bits")
