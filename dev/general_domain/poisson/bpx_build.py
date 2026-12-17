"""Build and save the minimised stationary automata of C (P1 auxiliary BPX) and of C A."""
import sys, time, types, warnings; warnings.filterwarnings('ignore')
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                     unary_union=None, MultiPolygon=None))
import numpy as np, automaton as au, bpx_tt as bt, bpx_sparse as bs
from redtri import tri_cells
from fvdiamond import assemble
W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
_, _, geo = assemble(tri_cells([bs.T], 5), bs.z, bs.z, bs.onwall); tab, _ = au.coefficient_table(geo['Acell'], 5)
t = time.time(); a, M, b = bt.bpx_automaton(tab, W); print('C states', len(a), round(time.time()-t, 1), flush=True)
for m in [3, 5, 6]:
    Cc = au.tt_full(au.cores_from_automaton(a, M, b, m)); Cr = au.tt_full(bt.bpx_cores(m, tab, W))
    print('check m', m, np.abs(Cc-Cr).max()/np.abs(Cr).max(), flush=True)
d = np.load('results/automaton_diamond_T.npz'); A = (d['alpha'], d['M'], d['beta'])
t = time.time(); P = bt.minimize_product((a, M, b), A); print('CA states', len(P[0]), round(time.time()-t, 1), flush=True)
for m in [3, 5]:
    err = np.abs(au.tt_full(au.cores_from_automaton(*P, m)) -
                 au.tt_full(au.cores_from_automaton(a, M, b, m)) @ au.tt_full(au.cores_from_automaton(*A, m))).max()
    print('check CA m', m, err, flush=True)
np.savez(f'results/bpx_automaton_w{W}.npz', aC=a, MC=M, bC=b, aCA=P[0], MCA=P[1], bCA=P[2])
