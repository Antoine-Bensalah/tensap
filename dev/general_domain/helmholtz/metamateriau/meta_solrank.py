"""QTT rank of the reference Helmholtz solutions of the metamaterial test case.

The P1 field (meta_field_<tag>_k<k>.npz) is sampled at the centroids of the fine cells of the hierarchical
triangulation at level l0 + m, in the tensor ordering of the online assembly:
    index = ((root * 4^l0 + idx) * Q + q) * 4^m + fine digits,     modes [n_roots] + [4]*l0 + [Q] + [4]*m
(zero on metal / empty slots), then TT-SVD with a relative Frobenius tolerance. Baselines: the incident plane wave
alone and the scattered field u_s.
Usage: python meta_solrank.py <mesh tag> <m> <field npz...>   ->  meta_solrank.jsonl"""
import os, sys, json, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'cabine')); sys.path.insert(0, HERE)
import numpy as np
import matplotlib.tri as mtri
import meta_mesh                                    # strict cut test
import r41_mesh as rm


def tt_svd_ranks(v, modes, eps):
    """ranks of the TT-SVD of the vector v (modes), relative Frobenius tolerance eps."""
    d = len(modes); delta = eps*np.linalg.norm(v)/np.sqrt(d - 1); C = v.reshape(1, -1); ranks = [1]; r = 1
    for k in range(d - 1):
        C = C.reshape(r*modes[k], -1)
        if C.shape[0] > C.shape[1]:                  # tall: SVD of the Gram matrix side is cheaper via QR
            Q_, R_ = np.linalg.qr(C); U, S, Vt = np.linalg.svd(R_, full_matrices=False); U = Q_ @ U
        else:
            U, S, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.r_[np.sqrt(np.cumsum((S**2)[::-1])[::-1])[1:], 0.0]
        r = int(np.argmax(tail <= delta)) + 1
        ranks.append(r); C = S[:r, None]*Vt[:r]
    return ranks + [1]


def sample(D, F, m):
    """values of the P1 fields at the centroids of the fine cells (level l0 + m) and their tensor indices. Each P1
    element (leaf j, piece q, index e in the red refinement of the piece) is refined further; values are affine."""
    leaves = D['leaves']; l0 = max(L[1] for L in leaves)
    Q = max(len(ps) for ps in D['pieces']); nroot = max(L[2] for L in leaves) + 1
    E, lev, own = F['E'], F['lev'], F['owner']
    Ll = np.array([L[1] for L in leaves]); Lr = np.array([L[2] for L in leaves])
    Lb = np.array([sum(d*4**(len(L[3]) - 1 - i) for i, d in enumerate(L[3])) for L in leaves], dtype=np.int64)
    j, q, e = own[:, 0], own[:, 1], own[:, 2]; lj = Ll[j]
    rest = l0 + m - lev; assert rest.min() >= 0, 'P1 elements finer than the sampling level'
    out_idx, out_val = [], {name: [] for name in ('u', 'us')}
    for rr in np.unique(rest):
        sel = np.nonzero(rest == rr)[0]
        ref = rm.refine_tri(np.array([[0., 0.], [1., 0.], [0., 1.]]), int(rr)).mean(1)
        B = np.stack([1 - ref[:, 0] - ref[:, 1], ref[:, 0], ref[:, 1]], 1)          # (4^rr, 3) barycentric
        for name in out_val:
            out_val[name].append((F[name][E[sel]] @ B.T).ravel())
        D_ = (l0 + m - lj[sel]).astype(np.int64)                                       # depth below the leaf
        sub = e[sel].astype(np.int64)[:, None]*4**rr + np.arange(4**rr)[None, :]
        hi = sub // 4**m; lo = sub % 4**m
        base = (Lr[j[sel]].astype(np.int64)*4**l0 + Lb[j[sel]]*4**(l0 - lj[sel]))[:, None] + hi
        out_idx.append(((base*Q + q[sel][:, None])*4**m + lo).ravel())
    modes = [nroot] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m
    return np.concatenate(out_idx), {k_: np.concatenate(v) for k_, v in out_val.items()}, modes


if __name__ == '__main__':
    tag, m = sys.argv[1], int(sys.argv[2]); files = sys.argv[3:]
    D = pickle.load(open(os.path.join(HERE, f'meta_mesh_{tag}.pkl'), 'rb'))
    th = np.deg2rad(D['meta']['theta_inc']); dvec = np.array([np.cos(th), np.sin(th)])
    for f in files:
        F = np.load(f); k = float(F['k']); t0 = time.time()
        gidx, fields, modes = sample(D, F, m); N = int(np.prod(modes))
        assert len(np.unique(gidx)) == len(gidx) and gidx.max() < N
        X = F['X']; E = F['E']; own = F['owner']
        fields['u_inc'] = fields['u'] - fields['us']
        print(f'{f}: {len(gidx)} cells, N = {N}, modes {modes}, {time.time()-t0:.1f} s', flush=True)
        for name, val in fields.items():
            v = np.zeros(N, complex); v[gidx] = val
            rec = dict(tag=tag, m=m, k=k, field=name, N=N)
            for eps in (1e-2, 1e-4, 1e-6):
                rk = tt_svd_ranks(v, modes, eps); rec[f'max_rank_{eps:.0e}'] = max(rk); rec[f'ranks_{eps:.0e}'] = rk
            print(json.dumps({kk: vv for kk, vv in rec.items() if not kk.startswith('ranks')}), flush=True)
            with open(os.path.join(HERE, 'meta_solrank.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
