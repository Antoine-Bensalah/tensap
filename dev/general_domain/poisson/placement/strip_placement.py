"""Lead 3 of the 2026-11-25 review: placement automaton / "object number + local coordinates" numbering.
New code, beside the existing chains (nothing else is modified; it only imports p1/p1mesh.py, ttsparse.py and the
cabin meshing modules).

Test bench: a strip of n identical seat benches (the reduced-ratio bench of cabine_geom.cabin_coarse: comb frame,
12 legs, 3 brackets) repeated along x at pitch p in the 8 m dyadic box, inside a rectangular air channel. Mesh =
quality local-l0 hierarchical triangulation (qmesh, exact geometry), P1 conforming operator (p1mesh.P1Mesh,
vertex layout coarse | z | fine). The same sparse matrix is then compressed in several TT numberings, which are
pure permutations of the index (same matrix, same entries):

  morton : (l0 Morton digits of the coarse cell (I, J) | z | m fine Morton digits)   -- current layout
  xy     : (l0 bits of I | l0 bits of J | z | fine)                                   -- spatial, x before y
  slab   : (j | I' | l0 bits of J | z | fine)  with I = s_j + I', s_j the first coarse column of slab j
           (slab j = coarse columns between the mid-gaps around bench j; variable length, padded with identity)
  slabb  : (j | bits of I' | bits of J | z | fine)
  slabm  : (j | Morton digits of (I', J) on max(bits) levels | z | fine)

The slab numbering is the "object number + local coordinates" numbering; the j-to-I' carry (s_j) is the placement
automaton.  Rank after the j mode = number of linearly independent slab blocks.
Usage: python strip_placement.py --pitch 0.79 --n 1 2 4 8 --m 1  -> results/strip_placement.jsonl"""
import argparse, os, sys, json, time, pickle, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POI = os.path.join(HERE, '..'); CAB = os.path.join(POI, '..', 'helmholtz', 'cabine')
for p in (POI, os.path.join(POI, 'p1'), CAB): sys.path.insert(0, p)
import cabine_geom as cg, r41_mesh as rm
from p1mesh import P1Mesh
from ttsparse import compress, _digits

BOX = 8.0; OFFSET = (0.0123, 0.0071)
X0, Y0, Y1, YB = 0.375, 0.125, 1.875, 0.1875       # first bench, air channel y-range, bench y
DEPTH = 0.45


def strip_geometry(n, pitch, nslab_min=None):
    ox, oy = OFFSET; sh = lambda P: np.asarray(P, float) + np.array([ox, oy])
    polys = [sh(cg.rect(0.0625, Y0, BOX - 0.125, Y1 - Y0))]
    for i in range(n):
        x = X0 + i*pitch
        polys.append(sh(cg.bench_frame(x, YB, t=0.06, b=0.08)))
        for j in range(3):
            y = YB + j*cg.SEAT_W
            for dx in (0.12, 0.33):
                for dy in (0.10, cg.SEAT_W-0.16):
                    polys.append(sh(cg.rect(x+dx, y+dy, 0.06, 0.06)))
            polys.append(sh(cg.ngon(x+0.255, y+cg.SEAT_W/2, 0.035, 3, np.pi/2)))
    return polys


def slab_bounds(pitch, l0):
    """first coarse column of every slab. Slab j >= 1 starts at the anchor column of bench j-1 minus a fixed gap
    g = floor((pitch - DEPTH)/2 / h0) (so that every bench has the same local position up to its sub-cell phase);
    slab 0 = the columns before the first anchor, the last slab runs to the end of the box (both padded)."""
    h0 = BOX/2**l0; N0 = 2**l0; ox = OFFSET[0]; g = int(np.floor((pitch - DEPTH)/2/h0))
    b = [0]
    for j in range(int(BOX/pitch) + 2):
        s = int(np.floor((X0 + ox + j*pitch)/h0)) - g
        if 0 < s < N0 and (N0 - s) >= int(DEPTH/h0): b.append(s)
    return np.array(b)


def canonical_order(pieces, l0):
    """sort the pieces by (x, y) of their level-l0 slot, then q: the vertex owner rule of P1Mesh ("first occurrence
    wins") becomes translation covariant, so translated objects get translated vertex labels (otherwise the red-tree
    traversal order makes two identical benches differ by a few vertex labels)."""
    from redtri import red_refine
    roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
    coarse = np.concatenate([red_refine(r, l0) for r in roots]); cen = coarse.mean(1)
    key = [(round(cen[c][0]*2**(l0+2)), round(cen[c][1]*2**(l0+2)), q) for c, q, _ in pieces]
    return [pieces[i] for i in sorted(range(len(pieces)), key=lambda i: key[i])]


def mesh_strip(n, pitch, cache_dir):
    f = os.path.join(cache_dir, f'mesh_p{pitch:.4f}_n{n}.pkl' if BOX == 8.0 else f'mesh_p{pitch:.4f}_n{n}_B{BOX:.4f}.pkl')
    if os.path.exists(f):
        out = pickle.load(open(f, 'rb'))
        if not out.get('canonical'): out['pieces'] = canonical_order(out['pieces'], out['l0']); out['canonical'] = True; pickle.dump(out, open(f, 'wb'))
        return out
    polys = strip_geometry(n, pitch); geo = rm.Geometry(polys, (BOX, BOX)); lev = rm.object_levels(geo)
    import qmesh as qm
    leaves, P, info = qm.mesh(geo, lev, quality=True, verbose=False)
    rep, _ = qm.quality_report(geo, leaves, P)
    l0 = max(l[1] for l in leaves)
    c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
    pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/BOX) for rr, ii, qq, T in zip(r, idx, q, c4)]
    pieces = canonical_order(pieces, l0)
    out = dict(canonical=True, pieces=pieces, Q=Q, l0=l0, rep=rep, levels=lev.tolist(), nleaves=len(leaves))
    pickle.dump(out, open(f, 'wb')); return out


def demorton(c, nb):
    I = np.zeros_like(c); J = np.zeros_like(c)
    for k in range(nb):
        d = (c >> (2*(nb-1-k))) & 3; I = 2*I + (d >> 1); J = 2*J + (d & 1)
    return I, J


def layouts(M, bounds):
    """index maps old TT index -> new index, and the new modes, for every numbering."""
    l0, m = M.l0, M.m; Z = M.modes[l0]; Nt = M.Ntt; F = 4**m
    idx = np.arange(Nt, dtype=np.int64)
    f = idx % F; cz = idx // F; z = cz % Z; c = cz // Z
    I, J = demorton(c, l0)
    j = np.searchsorted(bounds, I, side='right') - 1; Ip = I - bounds[j]
    K = len(bounds); W = int(max(np.diff(np.append(bounds, 2**l0))))
    nbI = int(np.ceil(np.log2(W))); WB = 2**nbI
    out = {}
    out['morton'] = (idx, M.modes)
    out['xy'] = (((I*2**l0 + J)*Z + z)*F + f, [2]*(2*l0) + [Z] + [4]*m)
    out['slab'] = ((((j*W + Ip)*2**l0 + J)*Z + z)*F + f, [K, W] + [2]*l0 + [Z] + [4]*m)
    out['slabb'] = ((((j*WB + Ip)*2**l0 + J)*Z + z)*F + f, [K] + [2]*nbI + [2]*l0 + [Z] + [4]*m)
    # Morton of (I', J) on nb = max(nbI, l0) levels (I' zero-padded on the top bits)
    nb = max(nbI, l0); cm = np.zeros_like(I)
    for k in range(nb):
        sh = nb-1-k; cm = 4*cm + 2*((Ip >> sh) & 1) + ((J >> sh) & 1)
    out['slabm'] = (((j*4**nb + cm)*Z + z)*F + f, [K] + [4]*nb + [Z] + [4]*m)
    return out, dict(K=K, W=W, slab_lengths=np.diff(np.append(bounds, 2**l0)).tolist())


def permuted(A, newidx, modes):
    N = int(np.prod(modes)); A = A.tocoo()
    B = sp.csr_matrix((A.data, (newidx[A.row], newidx[A.col])), shape=(N, N))
    used = np.zeros(N, bool); used[newidx] = True; un = np.nonzero(~used)[0]       # padding: identity rows
    if len(un): B = B + sp.csr_matrix((np.ones(len(un)), (un, un)), shape=(N, N))
    return B


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--pitch', type=float, required=True)
    ap.add_argument('--n', type=int, nargs='+', required=True); ap.add_argument('--m', type=int, default=1)
    ap.add_argument('--deltas', default='1e-8,1e-4'); ap.add_argument('--lay', default='morton,xy,slab,slabb,slabm')
    ap.add_argument('--box', type=float, default=8.0, help='box side (m); BOX = 2^l k_ell pitch makes the pitch a multiple of a coarse cell')
    a = ap.parse_args(); BOX = a.box; cache = os.path.join(HERE, 'results', 'meshes'); os.makedirs(cache, exist_ok=True)
    for n in a.n:
        t0 = time.time(); ms = mesh_strip(n, a.pitch, cache); tm = time.time() - t0
        M = P1Mesh.from_pieces(ms['pieces'], ms['Q'], ms['l0'], a.m)
        K = M.stiffness(); A = M.to_tt(K[M.free][:, M.free].tocsr())
        bounds = slab_bounds(a.pitch, ms['l0']); L, info = layouts(M, bounds)
        rec = dict(box=BOX, pitch=a.pitch, n=n, m=a.m, l0=ms['l0'], Q=ms['Q'], pieces=len(ms['pieces']), uncut=M.n_uncut,
                   nleaves=ms['nleaves'], min_angle=ms['rep']['min_angle'], frac_bad=ms['rep']['frac_bad'],
                   t_mesh=round(tm, 1), nnz=int(A.nnz), **info)
        print(json.dumps(rec), flush=True)
        for name in a.lay.split(','):
            newidx, modes = L[name]; B = permuted(A, newidx, modes)
            for dl in map(float, a.deltas.split(',')):
                t1 = time.time(); _, inf = compress(B, modes, dl)
                rec[f'{name}_{dl:.0e}'] = int(max(inf['ranks'])); rec[f'{name}_ranks_{dl:.0e}'] = inf['ranks']
                print(name, f'{dl:.0e}', max(inf['ranks']), inf['ranks'], round(time.time()-t1, 1), 's', flush=True)
        with open(os.path.join(HERE, 'results', 'strip_placement.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
