"""Hierarchical P1 BPX in TT: C = D^-1 + w * sum_g C_g (x) F_g.
The fine blocks F_g (4^m x 4^m) depend only on the topology (P1 hats are affine invariant): they are computed on
the reference triangle in barycentric coordinates, for
  ('d', dirichlet corners (3), wall edges (3))          diagonal block of a piece: all its non-Dirichlet hats
  ('e', (is1, is2), (it1, it2), dirichlet endpoints)     two pieces sharing an edge: hats of the shared edge
  ('v', is, it)                                          two pieces sharing only a corner: the corner hat
summed over the levels l = 0..m-1 of the red refinement of the pieces. The coarse matrices C_g (slot x slot) are
0/1 incidences. Validation against the sparse prototype (bpx_hier_sparse.piece_levels) on the small geometry."""
import os, sys, time, json, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np, scipy.sparse as sp
cwd = os.getcwd(); os.chdir(POIS)
from redtri import red_refine
from ttsparse import compress
import online_assembly as oa
os.chdir(cwd)

REF = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


def ref_bary(m):
    c = red_refine(REF, m).mean(1); return np.stack([1 - c[:, 0] - c[:, 1], c[:, 0], c[:, 1]], 1)


def hat_values(Lam, n, mu):
    """values at points of barycentric coords Lam (N,3) of the level-n hat at the lattice vertex mu (3 ints, sum n)."""
    d1 = n*Lam[:, 1] - mu[1]; d2 = n*Lam[:, 2] - mu[2]
    return np.maximum(0.0, 1.0 - np.max(np.abs(np.stack([d1, d2, d1 + d2], 1)), 1))


def level_vertices(n):
    return [(n - b - c, b, c) for b in range(n + 1) for c in range(n + 1 - b)]


def block_diag(m, dcorner, wedge, Lam):
    rows = []
    for l in range(m):
        n = 2**l
        for mu in level_vertices(n):
            if any(wedge[j] and mu[j] == 0 for j in range(3)):         # on the wall edge j (opposite corner j)
                continue
            if any(dcorner[i] and mu[i] == n for i in range(3)):
                continue
            rows.append(hat_values(Lam, n, mu))
    Phi = sp.csr_matrix(np.array(rows).T) if rows else sp.csr_matrix((len(Lam), 0))
    return (Phi @ Phi.T).tocsr()


def block_edge(m, cs, ct, dend, Lam):
    """cs = (is1, is2) corners of s on the shared edge, ct = matching corners of t, dend = Dirichlet flags."""
    Ps, Pt = [], []
    for l in range(m):
        n = 2**l
        for k in range(n + 1):
            if (k == n and dend[0]) or (k == 0 and dend[1]):
                continue
            ms = [0, 0, 0]; ms[cs[0]] = k; ms[cs[1]] = n - k
            mt = [0, 0, 0]; mt[ct[0]] = k; mt[ct[1]] = n - k
            Ps.append(hat_values(Lam, n, ms)); Pt.append(hat_values(Lam, n, mt))
    return (sp.csr_matrix(np.array(Ps).T) @ sp.csr_matrix(np.array(Pt).T).T).tocsr()


def block_vertex(m, i_s, i_t, Lam):
    Ps, Pt = [], []
    for l in range(m):
        n = 2**l; ms = [0, 0, 0]; ms[i_s] = n; mt = [0, 0, 0]; mt[i_t] = n
        Ps.append(hat_values(Lam, n, ms)); Pt.append(hat_values(Lam, n, mt))
    return (sp.csr_matrix(np.array(Ps).T) @ sp.csr_matrix(np.array(Pt).T).T).tocsr()


def topology(pieces, Q):
    """groups: {key: [(s, t), ...]} from the corners of the pieces (slots s = c*Q + q)."""
    kv = lambda x: (round(x[0]*2**32), round(x[1]*2**32))
    slot = [c*Q + q for c, q, _ in pieces]
    vfan = {}
    for k, (_, _, T) in enumerate(pieces):
        for i in range(3):
            vfan.setdefault(kv(T[i]), []).append((k, i))
    # boundary corners / wall edges: an edge used by a single piece is a wall edge
    edges = {}
    for k, (_, _, T) in enumerate(pieces):
        for j in range(3):
            a, b = kv(T[(j+1) % 3]), kv(T[(j+2) % 3]); edges.setdefault(tuple(sorted([a, b])), []).append((k, j))
    wall = set(); bvert = set()
    for e, inc in edges.items():
        if len(inc) == 1:
            wall.add(inc[0]); bvert |= set(e)
    groups = {}
    for k, (_, _, T) in enumerate(pieces):
        dc = tuple(kv(T[i]) in bvert for i in range(3)); we = tuple((k, j) in wall for j in range(3))
        groups.setdefault(('d', dc, we), []).append((slot[k], slot[k]))
        nbrs = {}
        for i in range(3):
            for (p, ip) in vfan[kv(T[i])]:
                if p != k:
                    nbrs.setdefault(p, []).append((i, ip))
        for p, sh in nbrs.items():
            if len(sh) == 2:
                sh = sorted(sh); dend = tuple(kv(T[i]) in bvert for i, _ in sh)
                groups.setdefault(('e', (sh[0][0], sh[1][0]), (sh[0][1], sh[1][1]), dend), []).append((slot[k], slot[p]))
            elif len(sh) == 1:
                i, ip = sh[0]
                if kv(T[i]) not in bvert:
                    groups.setdefault(('v', i, ip), []).append((slot[k], slot[p]))
    return groups


def fine_blocks(groups, m):
    Lam = ref_bary(m); F = {}
    for g in groups:
        if g[0] == 'd': F[g] = block_diag(m, g[1], g[2], Lam)
        elif g[0] == 'e': F[g] = block_edge(m, g[1], g[2], g[3], Lam)
        else: F[g] = block_vertex(m, g[1], g[2], Lam)
    return F


def sparse_aux(groups, F, nslot, m):
    """the whole sum_g C_g (x) F_g as a sparse matrix (validation, small cases only)."""
    M4 = 4**m; R, C, V = [], [], []
    for g, pairs in groups.items():
        Fc = F[g].tocoo()
        for s, t in pairs:
            R.append(s*M4 + Fc.row); C.append(t*M4 + Fc.col); V.append(Fc.data)
    N = nslot*M4
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(N, N))


def tt_aux(groups, F, nslot, coarse_modes, m, delta=1e-12):
    """TT of sum_g C_g (x) F_g: coarse TT of each incidence, fine TT of each block, summed with rounding."""
    total = None
    for g, pairs in groups.items():
        s, t = np.array(pairs).T
        Cg = sp.csr_matrix((np.ones(len(s)), (s, t)), shape=(nslot, nslot))
        cc, _ = compress(Cg, coarse_modes, delta); fc, _ = compress(F[g], [4]*m, delta)
        cores = list(cc) + list(fc)
        total = cores if total is None else oa.round_tail(tt_sum(total, cores), delta)
    return total


def tt_sum(a, b):
    d = len(a); out = []
    for k in range(d):
        ra, n1, n2, sa = a[k].shape; rb, _, _, sb = b[k].shape
        if k == 0:
            out.append(np.concatenate([a[k], b[k]], 3))
        elif k == d - 1:
            out.append(np.concatenate([a[k], b[k]], 0))
        else:
            X = np.zeros((ra + rb, n1, n2, sa + sb)); X[:ra, :, :, :sa] = a[k]; X[ra:, :, :, sa:] = b[k]; out.append(X)
    return out


if __name__ == '__main__':
    import bpx_hier_sparse as bh, structtri
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    polys = bh.geometry('small'); geo, pieces, Q, l0 = bh.mesh(polys, 'q')
    nslot = 2*4**l0*Q; cm = [2] + [4]*l0 + ([Q] if Q > 1 else [])
    groups = topology(pieces, Q); F = fine_blocks(groups, m)
    print(len(groups), 'groups:', sum(g[0] == 'd' for g in groups), 'diag,', sum(g[0] == 'e' for g in groups), 'edge,',
          sum(g[0] == 'v' for g in groups), 'vertex', flush=True)
    M = sparse_aux(groups, F, nslot, m)
    # reference: global hats of the sparse prototype, rows in the piece order of structtri.cells
    cells = structtri.cells(pieces, Q, l0, m); gid = cells['gid']; cen = cells['corners'][:, :3].mean(1)
    cbp = [cen[k*4**m:(k+1)*4**m] for k in range(len(pieces))]
    Pl = bh.piece_levels(pieces, m, cbp); Mref = sum(P @ P.T for P in Pl)
    Mg = M[gid][:, gid]
    print('sparse check: |M - Mref| / |Mref| =', sp.linalg.norm(Mg - Mref)/sp.linalg.norm(Mref), flush=True)
    t = time.time(); cores = tt_aux(groups, F, nslot, cm, m); print('TT built', round(time.time()-t, 1), 's, ranks', [1] + [c.shape[3] for c in cores], flush=True)
    Mc = M.tocoo(); rng = np.random.default_rng(0); sel = rng.choice(Mc.nnz, min(20000, Mc.nnz), replace=False)
    e = oa.tt_entries(cores, cm + [4]*m, Mc.row[sel].astype(np.int64), Mc.col[sel].astype(np.int64))
    print('TT check: max entry error', np.abs(e - Mc.data[sel]).max()/np.abs(Mc.data).max(), flush=True)
