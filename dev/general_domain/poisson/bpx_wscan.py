"""kappa(C A_s) of the P1 auxiliary BPX as a function of the level weight w (sparse prototype)."""
import sys, json, warnings; warnings.filterwarnings('ignore')
import bpx_sparse as bs
import numpy as np
for m in map(int, sys.argv[1:]):
    _, _, geo = bs.assemble(bs.tri_cells([bs.T], m), bs.z, bs.z, bs.onwall); A = geo['Acell'].tocsr()
    As = (0.5*(A+A.T)).tocsr(); Dinv = 1/As.diagonal(); b = np.random.default_rng(0).standard_normal(4**m)
    P1 = [bs.p1_prolong(m, l) for l in range(1, m)]
    for w in [0.05, 0.07, 0.1, 0.13, 0.15, 0.2, 0.3, 0.5, 1.0]:
        it, kap = bs.pcg_kappa(As, lambda r: Dinv*r + w*sum(P @ (P.T @ r) for P in P1), b)
        rec = dict(m=m, w=w, pcg=it, kappa=kap); print(json.dumps(rec), flush=True)
        with open('results/bpx_wscan.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
