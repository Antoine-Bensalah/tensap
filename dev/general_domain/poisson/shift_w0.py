"""Complex-weight BPX: scan of w0 on the shifted system, and the same C applied directly to Helmholtz."""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import bpx_sparse as bs
from shift_sparse import gmres_its, SHIFT
from shift_variants import make
for m in map(int, sys.argv[1:]):
    _, _, geo = bs.assemble(bs.tri_cells([bs.T], m), bs.z, bs.z, bs.onwall)
    A = geo['Acell'].tocsr(); area = np.asarray(geo['area']); n = A.shape[0]
    b = np.random.default_rng(0).standard_normal(n) + 0j
    for k in [30.0, 60.0, 120.0]:
        Ak = (A - SHIFT*k**2*sp.diags(area)).tocsc(); H = (A - k**2*sp.diags(area)).tocsc()
        rec = dict(m=m, k=k)
        for w0 in [0.08, 0.15, 0.3]:
            Cop = spla.LinearOperator((n, n), matvec=make(A, area, m, k, 'complex', w0), dtype=complex)
            rec[f'shift_w{w0}'] = gmres_its(Ak, Cop, b)[0]
        Cop = spla.LinearOperator((n, n), matvec=make(A, area, m, k, 'complex', 0.15), dtype=complex)
        rec['helm_C'] = gmres_its(H, Cop, b, maxit=1500)[0]
        print(json.dumps(rec), flush=True)
        with open('results/shift_w0.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
