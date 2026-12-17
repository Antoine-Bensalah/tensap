"""Sparse prototype of the auxiliary-space P1 BPX on a hierarchical structured triangulation (before any TT):
  jac   : C = D^-1
  fine  : C = D^-1 + w sum_{l=0..m-1} Q_l Q_l^T, Q_l = level-l P1 hats of the red refinement of the pieces
          (level 0 = the pieces themselves), sampled at the fine centroids; hats are global (a hat centred on a
          piece vertex spans the neighbouring pieces); Dirichlet vertices removed
  full  : fine + the levels k = 1..l0 of the box lattice (auxiliary space restricted to the air: hats whose
          support meets the air, wall vertices removed)
kappa(C A_s) by PCG-Lanczos, A_s = symmetric part. Geometry: diag_small (cavity + 3 obstacles) or the cabin.
Usage: python bpx_hier_sparse.py r41|q  m1 m2 ...   [env GEOM=small|cabin]"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import cabine_geom as cg, r41_mesh as rm
cwd = os.getcwd(); os.chdir(POIS)
import structtri
from fvdiamond import assemble
from bpx_sparse import pcg_kappa, p1_prolong
from redtri import red_refine
os.chdir(cwd)


def geometry(name):
    o = np.array([0.0123, 0.0071])
    if name == 'small':
        polys = [cg.rect(0.6, 0.6, 6.5, 3.2) + o, cg.rect(2.0, 1.3, 0.5, 0.5) + o, cg.rect(3.4, 2.2, 0.6, 0.4) + o,
                 cg.ngon(5.0, 1.6, 0.35, 3, np.pi/2) + o]
    elif name == 'medium':                 # few small obstacles in a large cavity: most pieces regular
        polys = [cg.rect(0.6, 0.6, 6.5, 3.2) + o] + [cg.rect(x, y, 0.15, 0.15) + o for x, y in
                 [(1.6, 1.3), (2.9, 2.6), (4.1, 1.1), (5.3, 2.4), (2.2, 3.1), (4.8, 3.3)]] + [cg.ngon(3.6, 1.9, 0.12, 3, np.pi/2) + o]
    else:
        polys, _ = cg.cabin_coarse(nrow=1)
    return polys


def mesh(polys, mesher):
    geo = rm.Geometry(polys, (8.0, 8.0)); lev = rm.object_levels(geo); rm.SNAP = 0.0
    if mesher == 'q':
        import qmesh as qm
        leaves, _, _ = qm.mesh(geo, lev, quality=True, verbose=False)
    else:
        leaves = rm.conforming_tree(geo, lev, m_check=int(lev.max()) + 1)
    l0 = max(L[1] for L in leaves)
    c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
    return geo, [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)], Q, l0


def bary(T, X):
    """barycentric coordinates of points X (n,2) in triangles T (n,3,2)."""
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    v0, v1, v2 = B - A, C - A, X - A
    d = v0[:, 0]*v1[:, 1] - v0[:, 1]*v1[:, 0]
    l1 = (v2[:, 0]*v1[:, 1] - v2[:, 1]*v1[:, 0])/d; l2 = (v0[:, 0]*v2[:, 1] - v0[:, 1]*v2[:, 0])/d
    return np.stack([1 - l1 - l2, l1, l2], 1)


def piece_levels(pieces, m, cen_by_piece):
    """Q_l, l = 0..m-1: global P1 hats of the level-l refinement of the pieces at the fine centroids."""
    out = []
    for l in range(m):
        tris = np.concatenate([red_refine(T, l) for _, _, T in pieces])           # (npieces*4^l, 3, 2)
        key = np.round(tris.reshape(-1, 2)*2**30).astype(np.int64)
        _, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
        # boundary vertices: on edges used by a single level-l triangle
        E = np.sort(np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]]), 1)
        u, cnt = np.unique(E, axis=0, return_counts=True); bnd = np.unique(u[cnt == 1])
        # fine cell -> its level-l ancestor (path order: ancestor index = local index // 4^(m-l))
        rows, cols, vals = [], [], []; off = 0
        for k in range(len(pieces)):
            X = cen_by_piece[k]; anc = np.arange(len(X)) // 4**(m-l)
            Tk = tris[k*4**l + anc]; lam = bary(Tk, X); V = vid[k*4**l + anc]
            gid = np.arange(off, off + len(X)); off += len(X)
            for j in range(3):
                rows.append(gid); cols.append(V[:, j]); vals.append(lam[:, j])
        P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(off, vid.max()+1))
        keep = np.setdiff1d(np.arange(P.shape[1]), bnd); out.append(P[:, keep].tocsr())
    return out


def box_levels(cen, kmax, air_tris):
    """Q_k, k = 1..kmax: P1 hats of the box lattice (right triangles, unit square) at the fine centroids,
    restricted to the vertices whose hat is not centred outside the air."""
    out = []
    from matplotlib.path import Path
    for k in range(1, kmax + 1):
        n = 2**k; x = cen*n; i0 = np.floor(x).astype(int); f = x - i0
        # square [i,i+1]x[j,j+1] split along the anti-diagonal like the box roots (A=(0,0),B=(1,0),D=(0,1) | C)
        low = f[:, 0] + f[:, 1] <= 1
        rows, cols, vals = [], [], []; N = len(cen)
        def add(di, dj, w):
            vi, vj = i0[:, 0] + di, i0[:, 1] + dj
            rows.append(np.arange(N)); cols.append(vi*(n+1) + vj); vals.append(w)
        add(0, 0, np.where(low, 1 - f[:, 0] - f[:, 1], 0)); add(1, 0, np.where(low, f[:, 0], 1 - f[:, 1]))
        add(0, 1, np.where(low, f[:, 1], 1 - f[:, 0])); add(1, 1, np.where(low, 0, f[:, 0] + f[:, 1] - 1))
        P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, (n+1)**2))
        P.eliminate_zeros()
        used = np.unique(P.indices)
        I, J = used // (n+1), used % (n+1); xy = np.stack([I, J], 1)/n
        inside = air_tris(xy)                                                       # vertex in the air
        out.append(P[:, used[inside]].tocsr())
    return out


if __name__ == '__main__':
    mesher = sys.argv[1]; ms = [int(x) for x in sys.argv[2:]]
    polys = geometry(os.environ.get('GEOM', 'small'))
    geo, pieces, Q, l0 = mesh(polys, mesher)
    in_air = lambda xy: geo.in_air(xy*8.0)
    print(f'{mesher}: {len(pieces)} pieces, l0={l0}, Q={Q}', flush=True)
    z = lambda X: np.zeros(len(X))
    for m in ms:
        cells = structtri.cells(pieces, Q, l0, m)
        A, _, g = assemble(cells, z, z, lambda X: np.ones(len(X), bool)); A = A.tocsr()
        gid = cells["gid"]; A = A[gid][:, gid]; As = (0.5*(A + A.T)).tocsr(); As = -As if As.diagonal().mean() < 0 else As
        C4 = cells['corners'][:, :3]; cen = C4.mean(1)
        cbp = [cen[k*4**m:(k+1)*4**m] for k in range(len(pieces))]
        Dinv = 1.0/As.diagonal(); rng = np.random.default_rng(0); b = rng.standard_normal(A.shape[0])
        rec = dict(mesher=mesher, geom=os.environ.get('GEOM', 'small'), m=m, l0=l0, cells=A.shape[0])
        t = time.time(); Ql = piece_levels(pieces, m, cbp); Qb = box_levels(cen, l0, in_air); rec['t_build'] = time.time() - t
        npc = len(pieces); Qloc = [sp.kron(sp.identity(npc), p1_prolong(m, l)).tocsr() for l in range(1, m)]
        variants = [('jac', [], 0), ('fineu0.05', Ql, 0.05)] + [(f'local{w}', Qloc, w) for w in (0.05, 0.15)]
        for name, Ps, w in variants:
            if name == 'jac':
                C = lambda r: Dinv*r
            else:
                terms = [(P, (1.0/np.maximum(np.asarray((P.T @ As @ P).diagonal()), 1e-300)) if w is None else w*np.ones(P.shape[1])) for P in Ps]
                C = lambda r, terms=terms: Dinv*r + sum(P @ (wt*(P.T @ r)) for P, wt in terms)
            it, kap = pcg_kappa(As, C, b, tol=1e-8, maxit=3000)
            rec[f'{name}_its'] = it; rec[f'{name}_kappa'] = kap
        print(json.dumps(rec), flush=True)
        with open(os.path.join(HERE, 'bpx_hier_sparse.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
