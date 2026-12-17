"""Coarse part of the online assembly for large l0, without sparse TT-SVD.
The coarse matrix C[(s,k),(t,k)] = c_k(s,t) (block (s,t), term k) is read as a tree over the coarse pair digits
(row digit, column digit) of the modes [2] + [4]*l0 + [Q]. Identical subtrees are merged bottom-up (a DAG): in the
regular and empty regions all subtrees of a given depth are equal, so they collapse to a few nodes (the merged DAG is
the minimal automaton of C, read from the fine end). The DAG is an exact TT with 0/1 cores; it is reduced exactly by a
right-to-left sweep (economic SVD) and then rounded (left-to-right SVD, relative tolerance delta).
Output: coarse cores (r, n, n, r') and the link L (r_c x R) to the fine TT, as online_assembly.online.
Cost: linear in the number of blocks for the DAG; the reduction works on the number of distinct nodes per level."""
import time, numpy as np, scipy.sparse as sp, scipy.linalg as sla


def block_coords(off, tabs, empty):
    """coordinates of every block in the offline basis: dict (s, t) -> (term index array, values), + diagnostics."""
    out = {}; miss = 0; perr = 0.0; gerr = {}
    for (g, s, t), tab in tabs.items():
        keys, V = off['basis'][g]; ki = {k: i for i, k in enumerate(keys)}
        x = np.zeros(len(keys))
        for k, val in tab.items():
            if k in ki: x[ki[k]] = val
            else: miss += 1
        c = np.linalg.lstsq(V.T, x, rcond=None)[0]; e_ = np.linalg.norm(x - V.T @ c)/max(np.linalg.norm(x), 1e-300)
        perr = max(perr, e_); gerr[str(g)] = max(gerr.get(str(g), 0.0), e_)
        out[(s, t)] = (off['link'][g] + np.arange(len(c)), c)
    ki = off['link'][('i',)]
    for s in empty: out[(s, s)] = (np.array([ki]), np.array([1.0]))
    return out, dict(missing_keys=miss, proj_err=perr, proj_err_groups=gerr)


def _lq_exact(M, tol=1e-13):
    """M (n x p) = Lm @ Qm with Qm (r x p) orthonormal rows, r = numerical rank (economic SVD)."""
    try: U, sv, Vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError: U, sv, Vt = sla.svd(M, full_matrices=False, lapack_driver='gesvd')
    r = max(1, int(np.sum(sv > tol*max(sv[0], 1e-300))))
    return U[:, :r]*sv[:r], Vt[:r]


def coarse_tt(coords, R, cm, delta=1e-12, verbose=False):
    t0 = time.time(); d = len(cm)
    S = np.array([k[0] for k in coords], np.int64); T = np.array([k[1] for k in coords], np.int64)
    # leaf values: dense (nblocks x R) is too big; dedupe the sparse value vectors exactly
    keys = [tuple(np.round(v, 14).tolist()) + tuple(i.tolist()) for i, v in coords.values()]
    uniq = {}; leaf = np.empty(len(keys), np.int64)
    for n, k in enumerate(keys): leaf[n] = uniq.setdefault(k, len(uniq))
    Vleaf = np.zeros((len(uniq), R))
    for (i, v), n in zip(coords.values(), leaf): Vleaf[n, i] = v
    suf = np.cumprod([1] + cm[::-1])[::-1]                  # suf[k] = prod(cm[k:])
    ids = leaf; levels = [None]*d                            # levels[k]: (parent id, pair digit, child id) of mode k
    nchild = len(uniq)
    for k in range(d-1, -1, -1):
        n = cm[k]; pr, pc = S // suf[k], T // suf[k]         # prefixes up to mode k-1 (inclusive of k-1)
        dig = ((S // suf[k+1]) % n)*n + (T // suf[k+1]) % n
        # group items by parent prefix (pr, pc): signature = set of (digit, child id)
        pkey = pr*(suf[0]//suf[k] if k > 0 else 1) + pc if k > 0 else np.zeros_like(pr)
        o = np.lexsort((ids, dig, pkey)); pkey, dig, ids, S, T = pkey[o], dig[o], ids[o], S[o], T[o]
        # remove duplicate (pkey, dig) items (same child reached twice cannot happen) and build signatures
        start = np.r_[0, np.nonzero(np.diff(pkey))[0] + 1]; stop = np.r_[start[1:], len(pkey)]
        sigs = {}; pid = np.empty(len(start), np.int64)
        for gi, (a, b) in enumerate(zip(start, stop)):
            sg = (dig[a:b].tobytes(), ids[a:b].tobytes()); pid[gi] = sigs.setdefault(sg, len(sigs))
        # edges of the DAG for this mode (one per distinct parent)
        first = {}
        for gi, p in enumerate(pid):
            if p not in first: first[p] = gi
        rows, digs, cols = [], [], []
        for p, gi in first.items():
            a, b = start[gi], stop[gi]; rows.append(np.full(b-a, p)); digs.append(dig[a:b]); cols.append(ids[a:b])
        levels[k] = (len(sigs), n, nchild, np.concatenate(rows), np.concatenate(digs), np.concatenate(cols))
        if verbose: print(f'   mode {k}: {len(sigs)} distinct nodes', flush=True)
        # move up: one item per parent group
        ids = pid; S, T = S[start], T[start]; nchild = len(sigs)
    t_dag = time.time() - t0
    # exact TT: core k = sparse (n_k, n*n, n_{k+1}); value matrix Vleaf (n_d, R). Right-to-left exact reduction.
    Rmat = Vleaf                                             # (n_{k+1} x p) right part (current), p = columns
    Lm, Qm = _lq_exact(Rmat); right = [Qm[:, :, None, None].transpose(0, 1, 2, 3)]   # value core (r, R, 1, 1)
    cores = [None]*d
    for k in range(d-1, -1, -1):
        npar, n, nch, rws, dgs, cls = levels[k]
        r = Lm.shape[1]
        # M[parent, dig*r + j] = sum over edges (parent, dig, child) Lm[child, j]
        M = np.zeros((npar, n*n*r))
        np.add.at(M, (rws[:, None], dgs[:, None]*r + np.arange(r)[None, :]), Lm[cls])
        Lm, Qm = _lq_exact(M)
        cores[k] = Qm.reshape(-1, n, n, r)                    # (r_k, n, n, r_{k+1}) right-orthonormal
    cores[0] = np.einsum('a,aijb->ijb', Lm[0], cores[0])[None]
    full = cores + [right[0].transpose(0, 1, 2, 3)]          # last: (r, R, 1, 1)
    import online_assembly as oa
    full = oa.round_tail(full, delta)
    L = full[-1][:, :, 0, 0]                                 # (r_c, R)
    return full[:-1], L, dict(dag_time=t_dag, coarse_time=time.time()-t0, dag_nodes=[lv[0] for lv in levels],
                               coarse_ranks=[1] + [c.shape[3] for c in full[:-1]], leaf_values=len(uniq))


def online_dag(off, ftt, tabs, empty, nslot, l0, Q, m, delta=1e-12, verbose=False):
    """drop-in replacement of online_assembly.online for large l0 (same arguments and outputs)."""
    t0 = time.time(); coords, diag = block_coords(off, tabs, empty); t_coef = time.time() - t0
    cm = [2] + [4]*l0 + ([Q] if Q > 1 else [])
    ccores, L, inf = coarse_tt(coords, off['R'], cm, delta, verbose)
    cores = ccores + [np.einsum('ak,kijb->aijb', L, ftt[0])] + ftt[1:]
    inf.update(diag); inf.update(coef_time=t_coef, online_time=time.time()-t0)
    return cores, inf
