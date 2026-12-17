"""Full Laplacian (two-point flux finite volumes) on the conforming octree+psi_c mesh, with all
interface couplings, assembled as a sparse matrix in the tensor index ordering
(coarse interleaved bits | q | fine interleaved bits); TT-matrix ranks from the unfoldings.
Baseline: same scheme on the full Morton grid with a sharp mask (w=1 fluid, eta in D)."""
import numpy as np, json, sys, time
import scipy.sparse as sp
from collections import defaultdict
from mesh2 import star_polygon, build_mesh, patch_grid
from shapely.geometry import Polygon, Point
from matplotlib.path import Path

def interleave_perm(l0, Q, m):
    N0, M = 2**l0, 2**m; N = N0*N0*Q*M*M
    idx = np.arange(N).reshape((2,)*l0 + (2,)*l0 + (Q,) + (2,)*m + (2,)*m)
    order = []
    for k in range(l0): order += [k, l0+k]
    order += [2*l0]; base = 2*l0+1
    for k in range(m): order += [base+k, base+m+k]
    flat = idx.transpose(order).ravel()
    pos = np.empty(N, dtype=np.int64); pos[flat] = np.arange(N)
    modes = [2]*(2*l0) + [Q] + [2]*(2*m)
    return pos, modes

def mapped_operator(P, l0, m, mesh=None, return_geom=False):
    pa, Q, ty = mesh if mesh is not None else build_mesh(P, l0)
    N0, M = 2**l0, 2**m; pos, modes = interleave_perm(l0, Q, m)
    def gid(p, a, b): return pos[(((p['i']*N0 + p['j'])*Q + p['q'])*M + a)*M + b]
    rows, cols, vals = [], [], []
    def add(i, j, T):
        rows.extend([i, j, i, j]); cols.extend([i, j, j, i]); vals.extend([T, T, -T, -T])
    sides = defaultdict(list); geom = []
    for p in pa:
        X, cen, ar = patch_grid(p['Q'], m); geom.append((p, X, cen, ar))
        G = np.array([[gid(p, a, b) for b in range(M)] for a in range(M)])
        # interior faces
        fl = np.linalg.norm(X[1:-1, 1:] - X[1:-1, :-1], axis=-1)          # faces between (a,b),(a+1,b): a=0..M-2
        dist = np.linalg.norm(cen[1:] - cen[:-1], axis=-1)
        for a in range(M-1):
            for b in range(M):
                if fl[a, b] > 1e-14: add(G[a, b], G[a+1, b], fl[a, b]/dist[a, b])
        fl = np.linalg.norm(X[1:, 1:-1] - X[:-1, 1:-1], axis=-1)          # faces between (a,b),(a,b+1)
        dist = np.linalg.norm(cen[:, 1:] - cen[:, :-1], axis=-1)
        for a in range(M):
            for b in range(M-1):
                if fl[a, b] > 1e-14: add(G[a, b], G[a, b+1], fl[a, b]/dist[a, b])
        # sides: (start node, end node, cells in order, face lengths)
        sd = [(X[0, 0], X[-1, 0], [G[a, 0] for a in range(M)], [cen[a, 0] for a in range(M)], np.linalg.norm(X[1:, 0]-X[:-1, 0], axis=-1)),
              (X[-1, 0], X[-1, -1], [G[-1, b] for b in range(M)], [cen[-1, b] for b in range(M)], np.linalg.norm(X[-1, 1:]-X[-1, :-1], axis=-1)),
              (X[0, -1], X[-1, -1], [G[a, -1] for a in range(M)], [cen[a, -1] for a in range(M)], np.linalg.norm(X[1:, -1]-X[:-1, -1], axis=-1)),
              (X[0, 0], X[0, -1], [G[0, b] for b in range(M)], [cen[0, b] for b in range(M)], np.linalg.norm(X[0, 1:]-X[0, :-1], axis=-1))]
        for A, B, cells, cens, flen in sd:
            if np.linalg.norm(B-A) < 1e-12: continue          # collapsed (Duffy) side
            ka, kb = tuple(np.round(A, 10)), tuple(np.round(B, 10))
            if ka > kb: ka, kb, cells, cens, flen = kb, ka, cells[::-1], cens[::-1], flen[::-1]
            sides[(ka, kb)].append((cells, cens, flen))
    D = Polygon(P); nint = 0; nbd = 0; bad = 0
    for key, lst in sides.items():
        if len(lst) == 2:
            (c1, x1, f1), (c2, x2, f2) = lst; nint += 1
            for k in range(M):
                add(c1[k], c2[k], f1[k]/np.linalg.norm(np.asarray(x1[k])-np.asarray(x2[k])))
        elif len(lst) == 1:
            A, B = np.array(key[0]), np.array(key[1]); mid = 0.5*(A+B)
            on_outer = min(mid[0], 1-mid[0], mid[1], 1-mid[1]) < 1e-9
            on_wall = D.exterior.distance(Point(mid)) < 1e-9
            if on_outer or on_wall: nbd += 1
            else: bad += 1
        else: bad += 1
    N = int(np.prod(modes))
    A = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    info = dict(interfaces=nint, boundary_sides=nbd, unmatched=bad, N=N, nnz=A.nnz, patches=len(pa), Q=Q)
    return (A, modes, info, geom) if return_geom else (A, modes, info)

def morton_operator(P, L, eta=1e-3):
    N = 2**L; s = (np.arange(N)+0.5)/N; X, Y = np.meshgrid(s, s, indexing='ij')
    inside = Path(P).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(N, N); w = np.where(inside, eta, 1.0)
    idx = np.arange(N*N).reshape((2,)*L + (2,)*L); order = []
    for k in range(L): order += [k, L+k]
    flat = idx.transpose(order).ravel(); pos = np.empty(N*N, dtype=np.int64); pos[flat] = np.arange(N*N)
    G = pos.reshape(N, N)
    rows, cols, vals = [], [], []
    for (sl1, sl2) in [((slice(0, -1), slice(None)), (slice(1, None), slice(None))), ((slice(None), slice(0, -1)), (slice(None), slice(1, None)))]:
        i1, i2 = G[sl1].ravel(), G[sl2].ravel(); w1, w2 = w[sl1].ravel(), w[sl2].ravel()
        T = 2*w1*w2/(w1+w2)
        rows += [i1, i2, i1, i2]; cols += [i1, i2, i2, i1]; vals += [T, T, -T, -T]
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N*N, N*N)).tocsr()
    return A, [2]*(2*L)

def tt_matrix_ranks(A, modes, deltas, kmax=800, seed=0):
    A = A.tocoo(); d = len(modes); nrm = np.sqrt(np.sum(A.data**2))
    i, j, v = A.row.astype(np.int64), A.col.astype(np.int64), A.data
    suf = np.cumprod([1]+modes[::-1])[::-1]       # suf[k] = prod modes[k:]
    out = {dl: [] for dl in deltas}; rng = np.random.default_rng(seed)
    for k in range(1, d):
        S = int(suf[k]); Pk = int(np.prod(modes[:k]))
        ip, is_ = i // S, i % S; jp, js = j // S, j % S
        r = ip*Pk + jp; c = is_*S + js
        ur, ri = np.unique(r, return_inverse=True); uc, ci = np.unique(c, return_inverse=True)
        U = sp.coo_matrix((v, (ri, ci)), shape=(len(ur), len(uc))).tocsr()
        n1, n2 = U.shape
        if min(n1, n2) <= 6000:
            Gm = (U @ U.T) if n1 <= n2 else (U.T @ U)
            w = np.linalg.eigvalsh(Gm.toarray()); sv2 = np.clip(w[::-1], 0, None)
        else:
            kk = min(kmax, min(n1, n2))
            Om = rng.standard_normal((n2, kk)); Y = U @ Om; Y = U @ (U.T @ Y)
            Qm, _ = np.linalg.qr(Y); B = (U.T @ Qm).T
            sv2 = np.linalg.svd(B, compute_uv=False)**2
        tot = nrm**2
        for dl in deltas:
            eps2 = (dl*nrm)**2/(d-1)
            tail = tot - np.cumsum(sv2)
            rk = int(np.argmax(tail <= eps2))+1 if np.any(tail <= eps2) else -1
            out[dl].append(rk)
    return out

if __name__ == '__main__':
    P = star_polygon(); deltas = [1e-3, 1e-4, 1e-6]; res = []
    Ls = [int(a) for a in sys.argv[1:]] or [7, 8, 9]
    for L in Ls:
        t0 = time.time(); rec = dict(L=L)
        Am, modes_m = morton_operator(P, L)
        rk = tt_matrix_ranks(Am, modes_m, deltas); rec['morton_mask'] = {str(dl): max(rk[dl]) if min(rk[dl]) > 0 else -1 for dl in deltas}
        rec['morton_mask_ranks'] = {str(dl): rk[dl] for dl in deltas}
        A0, _ = morton_operator(P, L, eta=1.0)
        rk0 = tt_matrix_ranks(A0, modes_m, deltas); rec['laplacian_nomask'] = {str(dl): max(rk0[dl]) for dl in deltas}
        for l0 in [3, 4]:
            A, modes, info = mapped_operator(P, l0, L-l0)
            rk = tt_matrix_ranks(A, modes, deltas)
            rec[f'mapped_l0{l0}'] = {str(dl): max(rk[dl]) if min(rk[dl]) > 0 else -1 for dl in deltas}
            rec[f'mapped_l0{l0}_ranks'] = {str(dl): rk[dl] for dl in deltas}; rec[f'mapped_l0{l0}_info'] = info
        res.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if not k.endswith('_ranks')}), f'({time.time()-t0:.0f}s)', flush=True)
        json.dump(res, open(f'operator2_{"_".join(map(str, Ls))}.json', 'w'), indent=1)
