"""Check the automaton TT-matrix of the P1 auxiliary BPX against the sparse construction (bpx_sparse)."""
import sys, json, time, types, warnings; warnings.filterwarnings('ignore')
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                     unary_union=None, MultiPolygon=None))
import numpy as np
from redtri import tri_cells
from fvdiamond import assemble
from ttsparse import tt_matvec_check
import automaton as au, bpx_tt as bt, bpx_sparse as bs
T = bs.T; z = bs.z; onwall = bs.onwall
_, _, geo = assemble(tri_cells([T], 5), z, z, onwall); tab, _ = au.coefficient_table(geo['Acell'], 5)
w = 0.3
for m in range(2, 10):
    t0 = time.time(); Cc = bt.bpx_cores(m, tab, w); t1 = time.time()
    _, _, geo = assemble(tri_cells([T], m), z, z, onwall); A = geo['Acell'].tocsr()
    Cs = bs.sp.diags(1/A.diagonal()) + w*sum(P @ P.T for P in [bs.p1_prolong(m, l) for l in range(1, m)])
    err = float(np.abs(au.tt_full(Cc) - Cs.toarray()).max()/abs(Cs).max()) if m <= 6 else \
          float(tt_matvec_check(Cc, Cs.tocsr(), [4]*m))
    print(json.dumps(dict(m=m, ranks=au.ranks(Cc), err=err, t=round(t1-t0, 2))), flush=True)
