"""R4.1 (light): TT rank of the diamond FV operator (Dirichlet on all walls) on the cabin with one l0 per object
vs a global l0. Sparse assembly (fvdiamond) + two-sided TT-SVD (ttsparse). Usage:
    r41_rank.py --mode local|global --rows 1 2 4 7 --m 8 [9] [--delta 1e-6] [--geom coarse|full]"""
import argparse, json, os, sys, time, types, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'poisson'))
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                     unary_union=None, MultiPolygon=None))
import numpy as np
import cabine_geom as cg, r41_mesh as rm
from fvdiamond import assemble
import ttsparse

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='local'); ap.add_argument('--rows', type=int, nargs='+', default=[1])
ap.add_argument('--m', type=int, nargs='+', default=[8]); ap.add_argument('--delta', type=float, default=1e-6)
ap.add_argument('--geom', default='coarse'); ap.add_argument('--pitch', type=float, default=cg.PITCH)
a = ap.parse_args()
z = lambda X: 0*X[:, 0]; onwall = lambda X: np.ones(len(X), bool)
for rows in a.rows:
    polys, meta = (cg.cabin_coarse(nrow=rows, pitch=a.pitch) if a.geom == 'coarse' else cg.cabin(nrow=rows, pitch=a.pitch))
    geo = rm.Geometry(polys, cg.BOX); lev = rm.object_levels(geo)
    need = lev if a.mode == 'local' else np.full_like(lev, lev.max())
    t0 = time.time(); leaves = rm.conforming_tree(geo, need, m_check=int(need.max()) + 1); t_tree = time.time() - t0
    for m in a.m:
        rec = dict(mode=a.mode, geom=a.geom, rows=rows, pitch=a.pitch, m=m, delta=a.delta, lmax=int(need.max()),
                   leaves=len(leaves), cut_leaves=sum(len(l[4]) > 0 for l in leaves), t_tree=round(t_tree, 1))
        t0 = time.time()
        c, r, idx, q, lid = rm.fine_cells(geo, leaves, m)
        Q = int(q.max()) + 1; nroot = len(rm.lt.roots(cg.BOX))
        gid = (r*4**m + idx)*Q + q
        cells = dict(corners=np.concatenate([c, c[:, 2:3]], 1), gid=gid, modes=[nroot] + [4]*m + [Q], N=nroot*4**m*Q)
        A, _, info = assemble(cells, z, z, onwall)
        rec.update(cells=int(len(c)), Q=Q, N=int(cells['N']), t_assemble=round(time.time()-t0, 1))
        t0 = time.time()
        cores, _cinfo = ttsparse.compress(A, cells["modes"], delta=a.delta)
        R = [1] + [int(x.shape[3]) for x in cores]
        rec.update(ranks=R, max_rank=max(R), t_compress=round(time.time()-t0, 1),
                   check=float(ttsparse.tt_matvec_check(cores, A, cells['modes'])))
        print(json.dumps(rec), flush=True)
        with open(os.path.join(HERE, 'r41_rank.jsonl'), 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
