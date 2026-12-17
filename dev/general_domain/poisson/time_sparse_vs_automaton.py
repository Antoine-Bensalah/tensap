"""Assembly time: sparse diamond FV + two-sided TT-SVD compression vs automaton cores + rounding."""
import json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np
from redtri import tri_cells
from fvdiamond import assemble
from ttsparse import compress
import automaton as au
d = np.load('results/automaton_diamond_T.npz'); a1, M1, b1, T = d['alpha'], d['M'], d['beta'], d['T']
z = lambda X: 0*X[:, 0]; onwall = lambda X: np.ones(len(X), bool)
for m in range(4, 12):
    rec = dict(m=m)
    t0 = time.time(); _, _, geo = assemble(tri_cells([T], m), z, z, onwall); t1 = time.time()
    cores, inf = compress(geo["Acell"], [4]*m, 1e-8); t2 = time.time()
    rec.update(t_sparse_assemble=round(t1-t0, 3), t_compress=round(t2-t1, 3), ranks_svd=inf['ranks'])
    t0 = time.time(); rc = au.tt_round(au.cores_from_automaton(a1, M1, b1, m)); rec['t_automaton'] = round(time.time()-t0, 3)
    rec['ranks_auto'] = au.ranks(rc)
    print(json.dumps(rec), flush=True)
    with open('results/automaton_timing.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
