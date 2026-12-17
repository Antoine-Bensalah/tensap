"""Experimental speed-ups of tensap's TT AMEn, applied by monkeypatching (tensap itself is not modified).
PATCH_BJ: block-Jacobi blocks built with an optimised einsum contraction path."""
import numpy as np
import scipy.sparse.linalg as spla
from tensap.solvers import tt_solvers as _tts


def _block_jacobi_fast(left, a_cores, right, shape):
    left_diag = np.einsum("xax->xa", left)
    right_diag = np.einsum("cbc->cb", right)
    a = a_cores[0]
    for other in a_cores[1:]:
        a = np.einsum("aijg,gklb->aikjlb", a, other).reshape(
            a.shape[0], a.shape[1] * other.shape[1], a.shape[2] * other.shape[2], -1)
    blocks = np.einsum("xa,aijb,cb->xcij", left_diag, a, right_diag, optimize=True)
    inverses = np.linalg.inv(blocks)
    r0, r1 = shape[0], shape[-1]
    n = int(np.prod(shape[1:-1]))

    def apply(vector):
        v = vector.reshape(r0, n, r1)
        return np.einsum("xcij,xjc->xic", inverses, v, optimize=True).ravel()

    size = r0 * n * r1
    return spla.LinearOperator((size, size), matvec=apply, dtype=float)


def apply(names):
    if 'bj' in names:
        _tts._Sweep._block_jacobi = staticmethod(_block_jacobi_fast)
