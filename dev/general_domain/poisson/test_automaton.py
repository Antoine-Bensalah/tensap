"""Step 1 of direct TT assembly: automaton cores of the diamond FV operator on one red-refined triangle,
checked against the sparse assembly (fvdiamond) entry by entry."""
import sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np
from redtri import tri_cells, red_refine
from fvdiamond import assemble
import automaton as au
T = np.array([[0.1, 0.1], [0.9, 0.25], [0.3, 0.85]])
z = lambda X: 0*X[:, 0]; onwall = lambda X: np.ones(len(X), bool)
# 1) lattice vs geometry
m = 4; o, v, dist = au.cell_lattice(m); tri = red_refine(T, m)
A0, E1, E2 = T[0], T[1]-T[0], T[2]-T[0]
geo_anchor = A0 + (v[:, :1]*E1 + v[:, 1:]*E2)/2**m
print('anchor check', np.abs(geo_anchor - tri[:, 0]).max())
mtab = int(sys.argv[1]) if len(sys.argv) > 1 else 5
A, _, geo = assemble(tri_cells([T], mtab), z, z, onwall)
tab, spread = au.coefficient_table(geo['Acell'], mtab)
print('table', len(tab), 'keys, spread', spread)
for m in range(2, 9):
    t0 = time.time(); cores = au.tt_cores(m, tab); t1 = time.time()
    r_raw = au.ranks(cores); rc = au.tt_round(cores); r_rd = au.ranks(rc)
    A, _, geo = assemble(tri_cells([T], m), z, z, onwall); Ac = geo['Acell']
    if m <= 6:
        err = np.abs(au.tt_full(cores) - Ac.toarray()).max()/abs(Ac).max()
    else:
        from ttsparse import tt_matvec_check
        err = tt_matvec_check(cores, Ac, [4]*m)
    print(json.dumps(dict(m=m, raw=r_raw, rounded=r_rd, err=float(err), t_build=round(t1-t0, 3))), flush=True)
