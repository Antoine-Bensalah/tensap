"""Right preconditioning A C (sparse prototype, one triangle): support and size of A Q_l (ribbon along the level-l
skeleton, entries O(2^(l-m))), TT ranks of A, C, C A and A C (TT-SVD of the sparse matrices), GMRES iterations.
Output: results/ac_sparse.jsonl"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, warnings; warnings.filterwarnings('ignore')
from redtri import tri_cells
from fvdiamond import assemble
from bpx_sparse import p1_prolong, T, z, onwall
from ttsparse import compress
W = 0.1
for m in map(int, sys.argv[1:]):
    _, _, geo = assemble(tri_cells([T], m), z, z, onwall); A = geo['Acell'].tocsr(); n = 4**m
    Dinv = sp.diags(1.0/A.diagonal())
    Q = [q for q in (p1_prolong(m, l) for l in range(1, m)) if q.shape[1] > 0]; LV = [l for l in range(1, m) if p1_prolong(m, l).shape[1] > 0]
    AQ = [(A @ q).tocsr() for q in Q]
    rib = []
    for l, aq in zip(LV, AQ):
        aq.eliminate_zeros(); a = abs(aq); a.data[a.data < 1e-12*a.max()] = 0; a.eliminate_zeros()
        rows = np.unique(a.nonzero()[0]); rib.append(dict(l=l, rows_frac=round(len(rows)/n, 4), max=float(a.max()),
                                                          max_x_2_m_minus_l=float(a.max()*2**(m-l))))
    C = Dinv + W*sum(q @ q.T for q in Q)
    AC = (A @ Dinv + W*sum(aq @ q.T for aq, q in zip(AQ, Q))).tocsr(); CA = (C @ A).tocsr()
    rec = dict(m=m, ribbon=rib, nnz=dict(A=A.nnz, C=C.nnz, CA=CA.nnz, AC=AC.nnz))
    modes = [4]*m
    for name, M in [('A', A), ('C', C.tocsr()), ('CA', CA), ('AC', AC)]:
        for d in (1e-8, 1e-4):
            _, inf = compress(M, modes, d); rec[f'rank_{name}_{d:g}'] = max(inf['ranks'])
    b = np.random.default_rng(0).standard_normal(n)
    for name, op in [('none', lambda x: A @ x), ('right', lambda x: AC @ x)]:
        k = [0]; spla.gmres(spla.LinearOperator((n, n), matvec=op), b, rtol=1e-8, restart=200, maxiter=20,
                            callback=lambda _: k.__setitem__(0, k[0]+1), callback_type='pr_norm'); rec[f'gmres_{name}'] = k[0]
    print(json.dumps(rec), flush=True)
    with open('results/ac_sparse.jsonl', 'a') as fh: fh.write(json.dumps(rec) + '\n')
