"""TT-matrix product C*A by zip-up with truncation at each core (randomized SVD with adaptive rank, relative
tolerance eps per core). Cores are numpy arrays (r, n_out, n_in, s)."""
import numpy as np


def _rsvd(M, eps, k0=128, rmax=4000, seed=0):
    m, n = M.shape; rng = np.random.default_rng(seed)
    if min(m, n) <= 2*k0:
        U, S, Vt = np.linalg.svd(M, full_matrices=False); return U, S, Vt
    k = k0
    while True:
        Om = rng.standard_normal((n, min(k + 10, n)))
        Qm, _ = np.linalg.qr(M @ Om)
        Qm, _ = np.linalg.qr(M @ (M.T @ Qm))                      # one power iteration
        B = Qm.T @ M; Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
        if S[-1] < eps*S[0] or k >= min(m, n, rmax):
            return Qm @ Ub, S, Vt
        k *= 2


def zipup_mm(C, A, eps=1e-8, rmax=4000):
    d = len(C); out = []; L = np.ones((1, 1, 1))
    for k in range(d):
        W = np.einsum('orc,rijs,cjkt->oikst', L, C[k], A[k], optimize=True)
        o, i, kk, s, t = W.shape
        if k == d - 1:
            out.append(W.reshape(o, i, kk, s*t)); break
        U, S, Vt = _rsvd(W.reshape(o*i*kk, s*t), eps/10)
        tail = np.sqrt(np.cumsum((S**2)[::-1])[::-1]); keep = max(1, min(rmax, int(np.sum(tail > eps*tail[0]))))
        out.append(U[:, :keep].reshape(o, i, kk, keep)); L = (S[:keep, None]*Vt[:keep]).reshape(keep, s, t)
        print(f'    zip-up core {k}: rank {keep}', flush=True)
    return out
