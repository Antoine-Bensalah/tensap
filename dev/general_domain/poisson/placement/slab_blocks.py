"""Direct measure of the repetition exposed by the slab numbering: the slab blocks A_{j,j'} (|j-j'| <= 1) of the
P1 operator written in local coordinates (I', J, z, fine), vectorised, and the numerical rank of the family
{A_jj}, {A_j,j+1}, {A_j+1,j}  (= rank of the TT bond right after the j mode, up to the identity padding).
Also: number of slabs whose diagonal block is EXACTLY (1e-12) equal to the block of another slab.
Usage: python slab_blocks.py --pitch 0.79 --n 1 4 8 --m 1  -> results/slab_blocks.jsonl"""
import argparse, os, sys, json, numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import strip_placement as spm
from p1mesh import P1Mesh


def block_vectors(A, newidx, modes, K):
    """dict (dj) -> list over j of sparse vectors (1 x local^2) of the block (j, j+dj) in local coordinates."""
    B = spm.permuted(A, newidx, modes).tocoo(); loc = int(np.prod(modes[1:]))
    jr, lr = B.row // loc, B.row % loc; jc, lc = B.col // loc, B.col % loc
    out = {}
    for dj in (0, 1, -1):
        vs = []
        for j in range(K):
            s = (jr == j) & (jc == j + dj)
            if not s.any(): continue
            key = lr[s].astype(np.int64)*loc + lc[s]
            vs.append((j, key, B.data[s]))
        out[dj] = vs
    return out, loc


def gram_rank(vs, tol):
    n = len(vs); G = np.zeros((n, n))
    D = [dict(zip(k.tolist(), v.tolist())) for _, k, v in vs]
    for a in range(n):
        for b in range(a, n):
            da, db = D[a], D[b]
            if len(da) > len(db): da, db = db, da
            G[a, b] = G[b, a] = sum(x*db.get(k, 0.0) for k, x in da.items())
    w = np.sort(np.abs(np.linalg.eigvalsh(G)))[::-1]; sv = np.sqrt(w)
    return int(np.sum(sv > tol*sv[0])), (sv/sv[0]).tolist()


def distinct(vs):
    keys = []
    for j, k, v in vs:
        o = np.argsort(k); keys.append((tuple(k[o].tolist()), np.round(v[o], 10).tobytes()))
    return len(set(keys))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--pitch', type=float, required=True)
    ap.add_argument('--n', type=int, nargs='+', required=True); ap.add_argument('--m', type=int, default=1)
    a = ap.parse_args(); cache = os.path.join(HERE, 'results', 'meshes'); os.makedirs(cache, exist_ok=True)
    for n in a.n:
        ms = spm.mesh_strip(n, a.pitch, cache); M = P1Mesh.from_pieces(ms['pieces'], ms['Q'], ms['l0'], a.m)
        K = M.stiffness(); A = M.to_tt(K[M.free][:, M.free].tocsr())
        bounds = spm.slab_bounds(a.pitch, ms['l0']); L, info = spm.layouts(M, bounds)
        newidx, modes = L['slab']; vb, loc = block_vectors(A, newidx, modes, info['K'])
        rec = dict(pitch=a.pitch, n=n, m=a.m, K=info['K'], slab_lengths=info['slab_lengths'])
        for dj, vs in vb.items():
            r8, sv = gram_rank(vs, 1e-8); r4, _ = gram_rank(vs, 1e-4)
            rec[f'blocks_{dj}'] = len(vs); rec[f'distinct_{dj}'] = distinct(vs); rec[f'rank8_{dj}'] = r8; rec[f'rank4_{dj}'] = r4
            rec[f'sv_{dj}'] = sv
        allv = vb[0] + vb[1] + vb[-1]
        # the three families live on different (row, col) supports of the unfolding -> bond rank = sum
        rec['bond_j_rank8'] = rec['rank8_0'] + rec['rank8_1'] + rec['rank8_-1']
        print(json.dumps({k: v for k, v in rec.items() if not k.startswith('sv')}), flush=True)
        with open(os.path.join(HERE, 'results', 'slab_blocks.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
