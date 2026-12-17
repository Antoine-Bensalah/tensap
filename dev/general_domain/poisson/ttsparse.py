"""TT-matrix (QTT) compression of a sparse matrix given in a tensor index ordering.

Two-sided TT-SVD: left-to-right on the first c modes and right-to-left on the last d-c modes,
each step computing the dominant subspace of the projected unfolding through its Gram matrix
F^T (A_k A_k^T) F, which only needs sparse products (no dense remainder). The two frames are
joined by S = W_c^T A_c V_c. Truncation: tail of squared singular values <= (delta ||A||_F)^2/(d-1)
per step, so ||A - A_TT||_F <~ delta ||A||_F.
Cores are returned as numpy arrays (r_prev, n_row, n_col, r_next).
"""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla


def _digits(idx, modes):
    d = len(modes); suf = np.cumprod([1] + modes[::-1])[::-1]
    return np.stack([(idx // suf[k+1]) % modes[k] for k in range(d)], 1)


def _prefix_ids(md, nn):
    """md: (nnz, K) pair digits; returns list of id arrays for prefixes of length 0..K, and
    for each length k>=1 the (parent, digit) of every unique id."""
    ids = [np.zeros(len(md), np.int32)]; par = [None]
    for k in range(md.shape[1]):
        key = ids[-1].astype(np.int64)*nn[k] + md[:, k]
        u, inv = np.unique(key, return_inverse=True); del key
        ids.append(inv.ravel().astype(np.int32)); par.append((u // nn[k], u % nn[k]))
    return ids, par


def _sweep(md, sid_at, v, nn, K, eps2, rmax):
    """Left sweep over the first K modes of pair digits md. sid_at[k] = suffix id per nnz for split k."""
    ids, par = _prefix_ids(md[:, :K], nn)
    W = np.ones((1, 1)); cores = []; sv = []
    for k in range(1, K+1):
        pu, du = par[k]; npk = len(pu); r0 = W.shape[1]; R = r0*nn[k-1]
        F = np.zeros((npk, R))
        cols = np.arange(r0)[None, :]*nn[k-1] + du[:, None]
        F[np.arange(npk)[:, None], cols] = W[pu]
        Ak = sp.csr_matrix((v, (ids[k], sid_at[k])), shape=(npk, sid_at[k].max()+1))
        # left singular vectors of Y = F^T A_k via a chunked QR of Y^T = A_k^T F (no squaring)
        AkT = Ak.T.tocsr(); ncol = AkT.shape[0]; ch = max(1, int(2e7 // R)); Racc = np.zeros((0, R))
        for s0 in range(0, ncol, ch):
            blk = np.asarray(AkT[s0:s0+ch] @ F)
            Racc = sla.qr(np.vstack([Racc, blk]), mode='r', check_finite=False)[0][:R]
        _, s_, Vt = np.linalg.svd(Racc, full_matrices=False)
        U = Vt.T; w = s_**2
        tail = np.r_[np.cumsum(w[::-1])[::-1][1:], 0.0]     # tail[r-1] = sum_{i>=r} w_i
        r = int(np.argmax(tail <= eps2)) + 1
        r = min(r, rmax, R)
        n = int(round(np.sqrt(nn[k-1])))
        cores.append(U[:, :r].reshape(r0, n, n, r)); sv.append(np.sqrt(w[:r+1]))
        W = F @ U[:, :r]
    return cores, W, ids[K], sv


def compress(A, modes, delta=1e-8, rmax=2000, c=None, verbose=False):
    A = A.tocoo(); d = len(modes)
    v = A.data.astype(float); nrm = np.sqrt(np.sum(v**2))
    Ri, Ci = _digits(A.row.astype(np.int64), modes), _digits(A.col.astype(np.int64), modes)
    nn = [n*n for n in modes]
    md = (Ri*np.array(modes)[None, :] + Ci).astype(np.int16)  # pair digit (i_k, j_k) -> i_k*n_k + j_k
    del Ri, Ci
    lid, _ = _prefix_ids(md, nn)                             # left ids for k = 0..d
    rid_rev, _ = _prefix_ids(md[:, ::-1], nn[::-1])          # right ids: rid_rev[j] = suffix of length j
    sid = [rid_rev[d-k] for k in range(d+1)]                 # suffix ids for split k
    npref = [int(x.max())+1 for x in lid]; nsuf = [int(x.max())+1 for x in sid]
    if c is None:
        c = int(np.argmin([max(npref[k], nsuf[k]) for k in range(1, d)])) + 1
    eps2 = (delta*nrm)**2/(d-1)
    Lc, W, lidc, svl = _sweep(md, sid, v, nn, c, eps2, rmax)
    pid_rev = [lid[d-j] for j in range(d+1)]                 # for the reversed sweep, "suffix" = left prefix
    Rc, V, ridc, svr = _sweep(md[:, ::-1], pid_rev, v, nn[::-1], d-c, eps2, rmax)
    Ac = sp.csr_matrix((v, (lidc, ridc)), shape=(W.shape[0], V.shape[0]))
    S = W.T @ (Ac @ V)
    cores = list(Lc)
    cores[-1] = np.einsum('aijb,bc->aijc', cores[-1], S)
    cores += [C.transpose(3, 1, 2, 0) for C in Rc[::-1]]
    ranks = [1] + [C.shape[3] for C in cores]
    if verbose:
        print(f'  split c={c}, prefixes {npref[c]}, suffixes {nsuf[c]}, ranks {ranks}', flush=True)
    return cores, dict(ranks=ranks, c=c, norm=nrm, npref=npref, nsuf=nsuf)


def tt_matvec_full(cores, x, modes):
    """Apply TT-matrix to a full vector (for checks)."""
    d = len(modes); X = x.reshape([1] + list(modes) + [1])
    # contract mode by mode: Y[a, i1.., b] ...
    T = x.reshape(modes)[None]                               # (r=1, j1, ..., jd)
    for k, C in enumerate(cores):
        # T: (r, i_1..i_{k}, j_{k+1}..j_d) with rank first; contract j_{k+1} and r
        T = np.moveaxis(T, 0, -1)                            # (i.., j_{k+1}, ..., r)
        T = np.moveaxis(T, k, -2)                            # move j_{k+1} next to r
        T = np.tensordot(T, C, axes=([T.ndim-2, T.ndim-1], [2, 0]))  # (..., i_{k+1}, r')
        T = np.moveaxis(T, -1, 0); T = np.moveaxis(T, -1, k+1)
    return T.reshape(-1)


def tt_matvec_check(cores, A, modes, ntest=2, seed=0):
    rng = np.random.default_rng(seed); errs = []
    for _ in range(ntest):
        x = rng.standard_normal(A.shape[1])
        y = A @ x; yt = tt_matvec_full(cores, x, modes)
        errs.append(np.linalg.norm(y - yt)/np.linalg.norm(y))
    return max(errs)


def tt_svd_vector(x, modes, delta):
    """TT-SVD of a full vector; returns cores (r, n, r) and ranks."""
    d = len(modes); nrm = np.linalg.norm(x); eps2 = (delta*nrm)**2/max(d-1, 1)
    cores = []; C = x.reshape(1, -1); r = 1
    for k in range(d-1):
        C = C.reshape(r*modes[k], -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.cumsum((s**2)[::-1])[::-1]
        rk = int(np.sum(tail > eps2)); rk = max(rk, 1)
        cores.append(U[:, :rk].reshape(r, modes[k], rk)); C = s[:rk, None]*Vt[:rk]; r = rk
    cores.append(C.reshape(r, modes[-1], 1))
    return cores


def tt_vector_full(cores):
    T = cores[0]
    for C in cores[1:]: T = np.tensordot(T, C, axes=(-1, 0))
    return T.reshape(-1)
