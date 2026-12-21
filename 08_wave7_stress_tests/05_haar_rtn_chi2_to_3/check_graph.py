import itertools
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

# Build the 1+5 pentagon ring graph for min-cut calculation
# Nodes:
# 0: Center C
# 1..5: Outer tiles T0..T4
# 6..15: Boundary legs 0..9 (T_k owns boundary legs 2k and 2k+1)
# Source = 16, Sink = 17

def build_min_cut(A, b0_open=False):
    # Internal bonds (each capacity 1):
    # C (0) -- T_k (1+k) for k=0..4
    # T_k (1+k) -- T_{(k+1)%5} (1+(k+1)%5) for k=0..4
    # Boundary legs (each capacity 1):
    # T_k (1+k) -- bdy (6 + 2k) and (6 + 2k + 1)
    # In RTN with pure state on bdy (b0 fixed), a cut separates A from A^c.
    # If b0_open, b0 is treated as part of A^c (if computing S(A) of the state with R traced out,
    # R is in A^c).
    N = 18
    SRC, SNK = 16, 17
    cap = np.zeros((N, N), dtype=int)
    def add_undir(u, v, c=1):
        cap[u, v] += c
        cap[v, u] += c
    for k in range(5):
        add_undir(0, 1 + k, 1)
        add_undir(1 + k, 1 + ((k + 1) % 5), 1)
        add_undir(1 + k, 6 + 2*k, 1)
        add_undir(1 + k, 6 + 2*k + 1, 1)
    if b0_open:
        cap[0, SNK] += 1  # bulk leg b0 connected to R (in A^c)
    for q in range(10):
        if q in A:
            cap[SRC, 6 + q] += 100
        else:
            cap[6 + q, SNK] += 100
    res = maximum_flow(csr_matrix(cap), SRC, SNK)
    return res.flow_value

print("=== Graph Min-Cut |gamma_A| (b0 fixed, pure state on 10 bdy qubits) ===")
print("Contiguous intervals |A|=1..10 (starting at q=0):")
for L in range(1, 11):
    A = list(range(L))
    print(f"  |A|={L:2d} {A}: mincut={build_min_cut(A, False)} (b0_open={build_min_cut(A, True)})")

print("\nContiguous intervals starting at q=1:")
for L in range(1, 10):
    A = [(1 + i) % 10 for i in range(L)]
    print(f"  |A|={L:2d} {A}: mincut={build_min_cut(A, False)} (b0_open={build_min_cut(A, True)})")

print("\nAsymmetric non-contiguous pairs:")
for name, A in [
    ("(1,4) [0]+[2,3,4,5]", [0, 2, 3, 4, 5]),
    ("(2,3) [0,1]+[3,4,5]", [0, 1, 3, 4, 5]),
    ("(1,4) [1]+[3,4,5,6]", [1, 3, 4, 5, 6]),
    ("{0,1,4}", [0, 1, 4]),
]:
    print(f"  {name}: mincut={build_min_cut(A, False)} (b0_open={build_min_cut(A, True)})")
