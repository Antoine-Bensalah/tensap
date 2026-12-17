"""Block structure of the global diamond operator on the stuffing triangulation with an obstacle.

Layout: slot s = (c, q) (coarse path c = (b | d_1..d_l0), piece index q), fine path f (m digits).
    A = sum_{s, s'} E_{s s'} (x) B^{s s'}
Checks:
  V2  every diagonal block B^{ss} is an automaton with its own coefficient table: the coefficient of a pair
      (P, N) of cells of piece s only depends on the lattice state (delta, o_P, o_N, capped distances of P to
      the 3 edges of the piece), and the table read at m = 3 reproduces m = 4, 5;
  V3  every off-diagonal block between two pieces sharing an edge is (digit relabelling of the neighbour,
      a cyclic permutation of the corner digits 0,1,2 applied at every level) o (lattice crossing automaton),
      with its own table: same check, the neighbour's cells being placed in the 'virtual' triangle across
      the edge in the lattice of s;
  V4  blocks between pieces sharing only a vertex have O(1) nonzeros, independent of m.
Decomposition  A = P A_box P + (I - P) + dA,  P = projector on occupied slots, A_box = regular box operator
(box_automaton.py, exact closed form) placed in slot q = 0: support and TT ranks of each term.
Usage: python global_blocks.py <shape> <l0>"""
import os, sys, json, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
import shapely
from shapely.geometry import Polygon
import shapes, structtri
from fvdiamond import assemble
from automaton import cell_lattice, T_OFF, S_ORI, CAP
from box_automaton import box_sparse

shape, l0 = sys.argv[1], int(sys.argv[2])
P = shapes.get(shape); Dl = Polygon(P).exterior; h0 = 2.0**-l0
build = structtri.build if shape == 'star' else structtri.build_stuffing
pieces, Q, info = build(P, l0, 0.4); X, key = build.debug
N0 = 2**l0; G = np.array([[i, j] for i in range(N0+1) for j in range(N0+1)], float)/N0
cut_c = {c for c, q, T in pieces if q > 0} | {c for c, q, T in pieces if not np.allclose(T, X[key[c]])}
kind = {}
for c, q, T in pieces:
    s = c*Q + q
    if c in cut_c: kind[s] = 'cut'
    elif np.allclose(T, G[key[c]]): kind[s] = 'reg'
    else: kind[s] = 'snap'
geomT = {c*Q+q: T for c, q, T in pieces}
onwall = lambda Y: shapely.distance(shapely.points(Y), Dl) < 0.3*h0
z = lambda Y: np.zeros(len(Y))
cap = lambda d: tuple(int(x) if x < CAP else CAP for x in d)


def lattice_path(o0, v0, digits):
    o, v = o0, np.array(v0)
    for d in digits:
        v = 2*v + o*T_OFF[d]; o = o*S_ORI[d]
    return o, v


def digits_of(f, m):
    return [(f >> (2*(m-1-k))) & 3 for k in range(m)]


def edge_virtual(Ts, Tn):
    """Edge j of Ts shared with Tn; virtual down cell across it (o=-1, v) and the cyclic relabelling
    sigma: virtual role i <-> role sigma[i] of Tn. None if they share fewer than 2 vertices."""
    sh = [(i, k) for i in range(3) for k in range(3) if np.linalg.norm(Ts[i]-Tn[k]) < 1e-12]
    if len(sh) != 2: return None
    j = ({0, 1, 2} - {i for i, _ in sh}).pop()
    v = {0: (1, 1), 1: (0, 1), 2: (1, 0)}[j]
    ref = [np.array(v), np.array(v)-[1, 0], np.array(v)-[0, 1]]       # virtual vertices, roles 0,1,2
    roleTs = {(0, 0): 0, (1, 0): 1, (0, 1): 2}
    m_ = dict(sh); sigma = [None]*3
    for i, r in enumerate(ref):
        t = tuple(r)
        if t in roleTs: sigma[i] = m_[roleTs[t]]
    rest = ({0, 1, 2} - {x for x in sigma if x is not None}).pop()
    sigma = [rest if x is None else x for x in sigma]
    assert sigma in ([0, 1, 2], [1, 2, 0], [2, 0, 1]), sigma
    return j, v, sigma


res = dict(shape=shape, l0=l0, info=info, kinds={k: list(kind.values()).count(k) for k in ['reg', 'snap', 'cut']})
tables = {}
for m in [int(x) for x in os.environ.get('MS','4,5,6').split(',')]:
    cells = structtri.cells(pieces, Q, l0, m); M4 = 4**m
    A, _, geo = assemble(cells, z, z, onwall)
    o, v, dist = cell_lattice(m)
    Ac = A.tocoo(); si, sj = Ac.row // M4, Ac.col // M4; fi, fj = Ac.row % M4, Ac.col % M4
    occ = set(kind)
    sel = np.array([a in occ for a in si])
    si, sj, fi, fj, val = si[sel], sj[sel], fi[sel], fj[sel], Ac.data[sel]
    # --- diagonal blocks
    tab, spread = {}, 0.0
    d = si == sj
    for s, a, b, x in zip(si[d], fi[d], fj[d], val[d]):
        k = (s, int(v[b, 0]-v[a, 0]), int(v[b, 1]-v[a, 1]), int(o[a]), int(o[b])) + cap(dist[a])
        if k in tab: spread = max(spread, abs(tab[k]-x)/(1+abs(x)))
        else: tab[k] = x
    # --- off-diagonal blocks
    pairs = {}
    for s, t in set(zip(si[~d].tolist(), sj[~d].tolist())):
        pairs[(s, t)] = edge_virtual(geomT[s], geomT[t])
    nnz_vertex = {}; spread_e = 0.0; nedge = 0
    dn = ~d
    for s, t, a, b, x in zip(si[dn], sj[dn], fi[dn], fj[dn], val[dn]):
        ev = pairs[(s, t)]
        if ev is None:
            nnz_vertex[(s, t)] = nnz_vertex.get((s, t), 0) + 1; continue
        j, vv, sigma = ev; inv = {sg: i for i, sg in enumerate(sigma)}
        oN, vN = lattice_path(-1, vv, [3 if dd == 3 else inv[dd] for dd in digits_of(int(b), m)])
        k = ('e', s, t, int(vN[0]-v[a, 0]), int(vN[1]-v[a, 1]), int(o[a]), int(oN)) + cap(dist[a])
        if k in tab: spread_e = max(spread_e, abs(tab[k]-x))
        else: tab[k] = x
    tables[m] = tab
    nb = len(set(zip(si.tolist(), sj.tolist())))
    rec = dict(m=m, blocks=nb, edge_blocks=sum(1 for e in pairs.values() if e is not None),
               vertex_blocks=len(nnz_vertex), vertex_nnz_max=max(nnz_vertex.values()) if nnz_vertex else 0,
               spread_diag=spread, spread_edge=spread_e, table=len(tab))
    m0 = min(tables)
    if m > m0:
        T3 = tables[m0]; miss = [k for k in tab if k not in T3]
        devs = {}
        for k in tab:
            if k in T3:
                kk = 'edge' if k[0] == 'e' else kind[k[0]]
                devs[kk] = max(devs.get(kk, 0), abs(tab[k]-T3[k])/(1+abs(T3[k])))
        rec.update(base_m=m0, missing=len(miss), rel_dev=devs)
    print(json.dumps(rec), flush=True); res[f'm{m}'] = rec
with open('results/global_blocks.jsonl', 'a') as fh: fh.write(json.dumps(res) + '\n')
