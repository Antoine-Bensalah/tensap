"""A C versus C A around an obstacle (sparse, small m): C = D^-1 + w sum_l blockdiag_s(Q_l^s Q_l^s^T), with the
P1 hats of each piece's fine levels (interior vertices of the piece). TT ranks (TT-SVD of the sparse matrices,
coarse + fine digits) of A, C, C A, A C, and GMRES iterations (left / right). Output: results/ac_obstacle.jsonl"""
import os, sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
import online_assembly as oa, structtri
from fvdiamond import assemble
from bpx_sparse import p1_prolong
from ttsparse import compress
shape, l0 = sys.argv[1], int(sys.argv[2]); W = 0.1
pieces, Q, onwall = oa.geometry(shape, l0)
for m in map(int, sys.argv[3:]):
    cells = structtri.cells(pieces, Q, l0, m); z = lambda Y: np.zeros(len(Y))
    A, _, geo = assemble(cells, z, z, onwall); A = A.tocsr(); N = A.shape[0]; gid = cells['gid']
    Dinv = sp.diags(1.0/A.diagonal())
    slots = np.array([c*Q + q for c, q, T in pieces]); M4 = 4**m
    aux = sp.csr_matrix((N, N))
    for l in range(1, m):
        P = p1_prolong(m, l)
        if P.shape[1] == 0: continue
        K = (P @ P.T).tocoo()                                  # same reference block for every piece
        rows = (slots[:, None]*M4 + K.row[None]).ravel(); cols = (slots[:, None]*M4 + K.col[None]).ravel()
        aux = aux + sp.csr_matrix((np.tile(K.data, len(slots)), (rows, cols)), shape=(N, N))
    C = (Dinv + W*aux).tocsr(); CA = (C @ A).tocsr(); AC = (A @ C).tocsr()
    rec = dict(shape=shape, l0=l0, m=m, N=N, pieces=len(pieces))
    for name, Mx in [('A', A), ('C', C), ('CA', CA), ('AC', AC)]:
        for d in (1e-8, 1e-4):
            _, inf = compress(Mx, cells['modes'], d); rec[f'rank_{name}_{d:g}'] = max(inf['ranks'])
    b = np.zeros(N); b[gid] = np.random.default_rng(0).standard_normal(len(gid))
    for name, op in [('none', A), ('left', CA), ('right', AC)]:
        k = [0]; spla.gmres(op, b if name != 'left' else C @ b, rtol=1e-8, restart=300, maxiter=10,
                            callback=lambda _: k.__setitem__(0, k[0]+1), callback_type='pr_norm'); rec[f'gmres_{name}'] = k[0]
    print(json.dumps(rec), flush=True)
    with open('results/ac_obstacle.jsonl', 'a') as fh: fh.write(json.dumps(rec) + '\n')
