"""
Verify exact Petz recovery fidelity formulas on random pure and mixed states.
Checks equivalence of:
  1) F_Petz = (1/dQ) * || Tr_Q(sqrt(rho_{Q, Xbar})) ||_F^2
  2) F_Petz = (1/dQ) * Tr( [ (I_Q x rho_X^{-1/4}) rho_{QX} (I_Q x rho_X^{-1/4}) ]^2 )
and checks boundary cases (perfect recovery -> 1, decoupled -> 1/dQ^2).
"""
import numpy as np


def petz_fidelity_from_q_xbar(rho_q_xbar, dQ, eps=1e-12):
    """F_Petz(Q | X) from reduced density matrix rho_{Q, Xbar}."""
    dXbar = rho_q_xbar.shape[0] // dQ
    evals, evecs = np.linalg.eigh(rho_q_xbar)
    evals = np.clip(evals, 0.0, None)
    sqrt_evals = np.where(evals > eps, np.sqrt(evals), 0.0)
    sqrt_rho = (evecs * sqrt_evals) @ evecs.conj().T
    # Trace out Q
    M = sqrt_rho.reshape(dQ, dXbar, dQ, dXbar)
    trQ = np.einsum('iaib->ab', M)
    return float(np.real(np.sum(np.abs(trQ) ** 2)) / dQ)


def petz_fidelity_from_q_x(rho_qx, dQ, eps=1e-12):
    """F_Petz(Q | X) from reduced density matrix rho_{Q, X}."""
    dX = rho_qx.shape[0] // dQ
    M = rho_qx.reshape(dQ, dX, dQ, dX)
    rho_x = np.einsum('iaib->ab', M)
    evals, evecs = np.linalg.eigh(rho_x)
    evals = np.clip(evals, 0.0, None)
    inv_quarter = np.where(evals > eps, evals ** (-0.25), 0.0)
    op_x = (evecs * inv_quarter) @ evecs.conj().T
    # Apply (I_Q x op_x) on both sides of rho_qx
    temp = np.einsum('ab,icjd->...'.replace('ab,icjd->...', 'xb,iajd->iajx'), op_x, M) if False else None
    # Easier with kron or einsum:
    A = np.einsum('xc,icjd,dy->ixjy', op_x, M, op_x).reshape(dQ * dX, dQ * dX)
    return float(np.real(np.trace(A @ A)) / dQ)


def run_tests():
    rng = np.random.default_rng(42)
    # 1. Random pure state |Psi>_{Q, X, Xbar}
    dQ, dX, dXbar = 2, 6, 5
    psi = rng.normal(size=(dQ, dX, dXbar)) + 1j * rng.normal(size=(dQ, dX, dXbar))
    # Force rho_Q = I / dQ by orthogonalizing rows
    mat = psi.reshape(dQ, dX * dXbar)
    u, _, vh = np.linalg.svd(mat, full_matrices=False)
    psi = (vh / np.sqrt(dQ)).reshape(dQ, dX, dXbar)

    rho_qx = np.einsum('ixk,jyk->ixjy', psi, psi.conj()).reshape(dQ * dX, dQ * dX)
    rho_qxbar = np.einsum('ixk,jxl->ikjl', psi, psi.conj()).reshape(dQ * dXbar, dQ * dXbar)

    f1 = petz_fidelity_from_q_xbar(rho_qxbar, dQ)
    f2 = petz_fidelity_from_q_x(rho_qx, dQ)
    print(f"Random pure state: from_q_xbar={f1:.12f}, from_q_x={f2:.12f}, diff={abs(f1-f2):.2e}")
    assert abs(f1 - f2) < 1e-10

    # 2. Perfect recovery: Q maximally entangled with X, Xbar in |0>
    psi_perf = np.zeros((dQ, dX, dXbar), dtype=complex)
    for i in range(dQ):
        psi_perf[i, i, 0] = 1.0 / np.sqrt(dQ)
    rho_qx_p = np.einsum('ixk,jyk->ixjy', psi_perf, psi_perf.conj()).reshape(dQ * dX, dQ * dX)
    rho_qxb_p = np.einsum('ixk,jxl->ikjl', psi_perf, psi_perf.conj()).reshape(dQ * dXbar, dQ * dXbar)
    fp1 = petz_fidelity_from_q_xbar(rho_qxb_p, dQ)
    fp2 = petz_fidelity_from_q_x(rho_qx_p, dQ)
    print(f"Perfect recovery:  from_q_xbar={fp1:.12f}, from_q_x={fp2:.12f}")
    assert abs(fp1 - 1.0) < 1e-10 and abs(fp2 - 1.0) < 1e-10

    # 3. Decoupled: Q maximally entangled with Xbar, X in |0>
    psi_dec = np.zeros((dQ, dX, dXbar), dtype=complex)
    for i in range(dQ):
        psi_dec[i, 0, i] = 1.0 / np.sqrt(dQ)
    rho_qx_d = np.einsum('ixk,jyk->ixjy', psi_dec, psi_dec.conj()).reshape(dQ * dX, dQ * dX)
    rho_qxb_d = np.einsum('ixk,jxl->ikjl', psi_dec, psi_dec.conj()).reshape(dQ * dXbar, dQ * dXbar)
    fd1 = petz_fidelity_from_q_xbar(rho_qxb_d, dQ)
    fd2 = petz_fidelity_from_q_x(rho_qx_d, dQ)
    print(f"Decoupled:         from_q_xbar={fd1:.12f}, from_q_x={fd2:.12f} (expected {1/dQ**2:.6f})")
    assert abs(fd1 - 1/dQ**2) < 1e-10 and abs(fd2 - 1/dQ**2) < 1e-10

    print("ALL PETZ TESTS PASSED.")


if __name__ == "__main__":
    run_tests()
