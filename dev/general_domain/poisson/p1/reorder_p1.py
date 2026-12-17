"""Numbering test: TT rank of the P1 operator when the modes of the vertex layout are permuted (z position).
Usage: python reorder_p1.py cstar256 4 3 4   -> results/p1_reorder.jsonl"""
import os, sys, json, time, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1mesh import P1Mesh
from ttsparse import compress, _digits


def permute(A, modes, perm):
    A = A.tocoo(); mp = [modes[p] for p in perm]
    def rec(idx):
        d = _digits(idx.astype(np.int64), modes)[:, perm]; out = np.zeros(len(idx), np.int64)
        for k, n in enumerate(mp): out = out*n + d[:, k]
        return out
    return sp.csr_matrix((A.data, (rec(A.row), rec(A.col))), shape=A.shape), mp


kind, l0 = sys.argv[1], int(sys.argv[2])
for m in map(int, sys.argv[3:]):
    M = P1Mesh(kind, l0, m); K = M.stiffness(); A = M.to_tt(K[M.free][:, M.free].tocsr()); d = len(M.modes)
    co, z, fi = list(range(l0)), [l0], list(range(l0+1, d))
    orders = {'coarse|z|fine': co+z+fi, 'z|coarse|fine': z+co+fi, 'coarse|fine|z': co+fi+z,
              'coarse|fine1|z|fine': co+fi[:1]+z+fi[1:]}
    for name, perm in orders.items():
        Ap, mp = permute(A, M.modes, perm); t = time.time()
        for dl in (1e-8, 1e-4):
            _, inf = compress(Ap, mp, dl)
            rec = dict(kind=kind, l0=l0, m=m, order=name, delta=dl, rank=int(max(inf['ranks'])), ranks=inf['ranks'], t=round(time.time()-t, 1))
            print(json.dumps(rec), flush=True)
            with open('results/p1_reorder.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
