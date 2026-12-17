"""m-independent automaton (Moore-minimised) of the diamond operator on one red-refined triangle:
size, check against the sparse assembly, ranks after TT rounding, build time up to large m."""
import sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np
from redtri import tri_cells
from fvdiamond import assemble
from ttsparse import tt_matvec_check
import automaton as au
T = np.array([[0.1, 0.1], [0.9, 0.25], [0.3, 0.85]])
z = lambda X: 0*X[:, 0]; onwall = lambda X: np.ones(len(X), bool)
_, _, geo = assemble(tri_cells([T], 5), z, z, onwall)
tab, spread = au.coefficient_table(geo['Acell'], 5)
al, M, be, st = au.stationary_automaton(tab)
a1, M1, b1 = au.moore_minimize(al, M, be)
print('states', len(st), 'moore', len(b1), 'table keys', len(tab), flush=True)
np.savez('results/automaton_diamond_T.npz', alpha=a1, M=M1, beta=b1, T=T)
for m in list(range(3, 10)) + [12, 16, 20, 30]:
    t0 = time.time(); cores = au.cores_from_automaton(a1, M1, b1, m); rc = au.tt_round(cores); t1 = time.time()
    rec = dict(m=m, raw=len(b1), rounded=au.ranks(rc), t_build_round=round(t1-t0, 3))
    if m <= 9:
        _, _, geo = assemble(tri_cells([T], m), z, z, onwall)
        rec['err_raw'] = float(tt_matvec_check(cores, geo['Acell'], [4]*m))
        rec['err_rounded'] = float(tt_matvec_check(rc, geo['Acell'], [4]*m))
    print(json.dumps(rec), flush=True)
    with open('results/automaton.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
