import time
import numpy as np
from diag_bd import f4_kernel, sprinkle_minkowski_diamond, causal_matrix_flat, ds4_cdf_table, sprinkle_ds4_diamond

def bd_fast(C, I, rho, eps, eval_idx, ker):
    # C is float32 upper triangular (past is column x)
    # I is int32/float32 (C @ C)
    prefactor = (4.0 / np.sqrt(6.0)) * np.sqrt(rho)
    # Vectorized via chunking? Fast loop over eval_idx with nonzero indices is super quick
    vals = np.empty(len(eval_idx), dtype=np.float64)
    ker_len = len(ker)
    for m, x in enumerate(eval_idx):
        p_idx = np.flatnonzero(C[:, x])
        if p_idx.size == 0:
            vals[m] = prefactor * eps
        else:
            k = I[p_idx, x]
            # clip just in case
            k = np.clip(k, 0, ker_len - 1)
            vals[m] = prefactor * eps * (1.0 - eps * np.sum(ker[k]))
    return vals

def main():
    rng = np.random.default_rng(123)
    N = 4000
    tau = 1.0
    eps = 0.15
    V_M = np.pi * tau**4 / 24.0
    rho_M = N / V_M
    eta_grid, cdf, eta_0, d_eta, V_ds = ds4_cdf_table(tau=tau, H=1.0)
    rho_ds = N / V_ds

    # Precompute kernel up to N
    ker = f4_kernel(N, eps)

    # Check Dowker-Glaser coefficient of R:
    # B_eps = (4/sqrt(6)) * sqrt(rho) * eps * (-1 + eps * sum f4(n,eps) N_n)
    # Let's measure mean(eps * (1 - eps * sum f4(n,eps) N_n)) * (4/sqrt(6)) * sqrt(rho)
    m_list, d_list = [], []
    for i in range(6):
        t0 = time.time()
        tM, xyzM = sprinkle_minkowski_diamond(rng, N, tau)
        CM = causal_matrix_flat(tM, xyzM)
        t1 = time.time()
        IM = (CM @ CM).astype(np.int32)
        t2 = time.time()
        evalM = np.flatnonzero((tM >= 0.15) & (tM <= 0.45))
        bM = bd_fast(CM, IM, rho_M, eps, evalM, ker)
        t3 = time.time()
        m_list.append(bM.mean())

        eta_ds, xyz_ds = sprinkle_ds4_diamond(rng, N, eta_grid, cdf, eta_0, d_eta)
        Cds = causal_matrix_flat(eta_ds, xyz_ds)
        Ids = (Cds @ Cds).astype(np.int32)
        t_ds = -np.log(-eta_ds)
        eval_ds = np.flatnonzero((t_ds >= 0.15) & (t_ds <= 0.45))
        bds = bd_fast(Cds, Ids, rho_ds, eps, eval_ds, ker)
        d_list.append(bds.mean())
        if i == 0:
            print(f"Timing breakdown (N={N}): causal={t1-t0:.2f}s, C@C={t2-t1:.2f}s, bd_fast={t3-t2:.2f}s")

    m_arr = np.array(m_list)
    d_arr = np.array(d_list)
    print(f"Raw B_eps (4/sqrt(6) * sqrt(rho) * eps * (1 - eps*sum f4 N_n)):")
    print(f"  Minkowski: {m_arr.mean():+.3f} +/- {m_arr.std(ddof=1)/np.sqrt(len(m_arr)):.3f}")
    print(f"  dS_4     : {d_arr.mean():+.3f} +/- {d_arr.std(ddof=1)/np.sqrt(len(d_arr)):.3f}")
    print(f"  dS_4 - M : {(d_arr-m_arr).mean():+.3f}")
    print(f"With -1 * (4/sqrt(6)) -> Mink: {-m_arr.mean():+.3f}, dS_4: {-d_arr.mean():+.3f}")
    print(f"With +2 * (4/sqrt(6)) -> Mink: {2*m_arr.mean():+.3f}, dS_4: {2*d_arr.mean():+.3f}")
    print(f"With -2 * (4/sqrt(6)) -> Mink: {-2*m_arr.mean():+.3f}, dS_4: {-2*d_arr.mean():+.3f}")

if __name__ == "__main__":
    main()
