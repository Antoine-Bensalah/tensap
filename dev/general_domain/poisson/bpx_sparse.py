"""T2, step 1-2 (sparse prototype): multilevel preconditioners for the diamond FV operator on one red-refined
triangle, before any TT work. Measures kappa(C A_s) (PCG-Lanczos estimate, A_s = symmetric part) and
GMRES / PCG iteration counts for
  jac  : C = D^-1 (Jacobi)
  p0   : C = sum_{l=0..m} P_l diag(P_l^T A_s P_l)^-1 P_l^T, P_l = indicators of the level-l cells (P0 BPX)
  p1   : C = D^-1 + sum_{l=1..m-1} Q_l diag(Q_l^T A_s Q_l)^-1 Q_l^T, Q_l[P, v] = hat_v^l(centroid_P)
         (auxiliary space: level-l P1 hats sampled at the fine cell centroids, Dirichlet vertices removed)
  p1u  : same as p1 with unit level weights (the form that the automaton/TT version will use)
"""
import sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import types
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):   # mesh2 (unused here) imports shapely
    sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                     unary_union=None, MultiPolygon=None))
from redtri import tri_cells
from fvdiamond import assemble
import automaton as au

T = np.array([[0.1, 0.1], [0.9, 0.25], [0.3, 0.85]])
z = lambda X: 0*X[:, 0]; onwall = lambda X: np.ones(len(X), bool)


def p0_prolong(m, l):
    """(4^m x 4^l) indicator of level-l ancestors (path order: ancestor = index // 4^(m-l))."""
    n = 4**m; return sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n)//4**(m-l))), shape=(n, 4**l))


def hat(d):
    """P1 hat of the Courant lattice with neighbours +-e1, +-e2, +-(e1-e2), in lattice units."""
    return np.maximum(0.0, 1.0 - np.max(np.abs(np.stack([d[..., 0], d[..., 1], d[..., 0]+d[..., 1]], -1)), -1))


def p1_prolong(m, l):
    """(4^m x nv_l) values of the interior level-l hats at the fine reference centroids."""
    o, v, _ = au.cell_lattice(m)
    c = (v + o[:, None]/3.0)/2**m*2**l                          # centroid in level-l lattice units
    nl = 2**l; I, J = np.meshgrid(np.arange(1, nl), np.arange(1, nl), indexing='ij')
    keep = (I + J) < nl; I, J = I[keep], J[keep]; vid = -np.ones((nl+1, nl+1), int); vid[I, J] = np.arange(len(I))
    rows, cols, vals = [], [], []
    base = np.floor(c).astype(int)
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            a, b = base[:, 0]+di, base[:, 1]+dj
            ok = (a >= 0) & (b >= 0) & (a <= nl) & (b <= nl)
            ok[ok] &= vid[a[ok], b[ok]] >= 0
            w = hat(c[ok] - np.stack([a[ok], b[ok]], 1))
            nz = w > 0
            rows.append(np.nonzero(ok)[0][nz]); cols.append(vid[a[ok], b[ok]][nz]); vals.append(w[nz])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(4**m, len(I)))


def bpx(As, Ps, unit=False):
    terms = []
    for P in Ps:
        d = np.asarray((P.T @ As @ P).diagonal()) if not unit else np.ones(P.shape[1])
        terms.append((P, 1.0/d))
    def apply(r):
        return sum(P @ (w*(P.T @ r)) for P, w in terms)
    return apply


def pcg_kappa(A, C, b, tol=1e-10, maxit=2000):
    """PCG on SPD A with preconditioner C; kappa estimate from the Lanczos tridiagonal."""
    x = np.zeros_like(b); r = b.copy(); zr = C(r); p = zr.copy(); rz = r @ zr
    al, be = [], []; nb = np.linalg.norm(b)
    for it in range(1, maxit+1):
        Ap = A @ p; a = rz/(p @ Ap); x += a*p; r -= a*Ap
        al.append(a)
        if np.linalg.norm(r) < tol*nb:
            break
        zr = C(r); rz1 = r @ zr; bt = rz1/rz; be.append(bt); p = zr + bt*p; rz = rz1
    k = len(al); Tm = np.zeros((k, k))
    for i in range(k):
        Tm[i, i] = 1/al[i] + (be[i-1]/al[i-1] if i else 0)
        if i+1 < k:
            Tm[i, i+1] = Tm[i+1, i] = np.sqrt(be[i])/al[i]
    ev = np.linalg.eigvalsh(Tm)
    return it, float(ev[-1]/ev[0])


def gmres_its(A, C, b, tol=1e-10):
    n = [0]; M = spla.LinearOperator(A.shape, matvec=C)
    spla.gmres(A, b, M=M, rtol=tol, restart=200, maxiter=50, callback=lambda _: n.__setitem__(0, n[0]+1),
               callback_type='pr_norm')
    return n[0]


if __name__ == '__main__':
    out = []
    for m in map(int, sys.argv[1:]):
        _, _, geo = assemble(tri_cells([T], m), z, z, onwall); A = geo['Acell'].tocsr()
        As = (0.5*(A + A.T)).tocsr(); asym = spla.norm(A - A.T)/spla.norm(A)
        Dinv = 1.0/As.diagonal()
        rng = np.random.default_rng(0); b = rng.standard_normal(4**m)
        P0 = [p0_prolong(m, l) for l in range(m+1)]
        P1 = [sp.identity(4**m, format='csr')] + [p1_prolong(m, l) for l in range(1, m)]
        precs = dict(jac=lambda r: Dinv*r, p0=bpx(As, P0), p1=bpx(As, P1))
        p1u_terms = bpx(As, P1[1:], unit=True); precs['p1u'] = lambda r: Dinv*r + p1u_terms(r)
        rec = dict(m=m, cells=4**m, asym=float(asym))
        for k, C in precs.items():
            t0 = time.time(); it, kap = pcg_kappa(As, C, b)
            rec[k] = dict(pcg=it, kappa=round(kap, 2), gmres=gmres_its(A, C, b), t=round(time.time()-t0, 2))
        print(json.dumps(rec), flush=True); out.append(rec)
        with open('results/bpx_sparse.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
