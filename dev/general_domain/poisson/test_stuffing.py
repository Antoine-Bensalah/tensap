"""Operator rank / error on the stuffing triangulation for faceted smooth obstacles.
Usage: python test_stuffing.py <shape> <l0> <m...>   (shape: cstar<N>, disk<N>, naca<N>, star)"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, shapely, scipy.sparse.linalg as spla
from shapely.geometry import Polygon
os.environ.setdefault('STAR_C', '0.52,0.53')
import shapes, structtri
from fvdiamond import assemble
from ttsparse import compress, tt_svd_vector
shape, l0 = sys.argv[1], int(sys.argv[2]); P = shapes.get(shape); Dl = Polygon(P).exterior
alpha = float(os.environ.get('ALPHA', 0.4))
if shape == 'star':
    pieces, Q, info = structtri.build(P, l0, alpha)
else:
    pieces, Q, info = structtri.build_stuffing(P, l0, alpha, float(os.environ.get('CORNER', 25)))
h0 = 2.0**-l0
onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 0.3*h0           # chords: sagitta O(h0^2 kappa)
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
print(shape, info, flush=True)
for m in map(int, sys.argv[3:]):
    cells = structtri.cells(pieces, Q, l0, m); n = len(cells['gid'])
    rec = dict(info, shape=shape, m=m, cells=n)
    A, b, geo = assemble(cells, f, g, onwall); ar = geo['area']
    u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen'])
    rec['L2'] = float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)))
    for dl in [float(t) for t in os.environ.get('TOLS', '1e-4,1e-8').split(',')]:
        cores, inf = compress(A, cells['modes'], dl); rec['A_'+str(dl)] = max(inf['ranks']); rec['Aranks_'+str(dl)] = inf['ranks']
    xs = np.zeros(cells['N']); xs[cells['gid']] = u*np.sqrt(ar)
    rec['x_1e-05'] = max(c.shape[2] for c in tt_svd_vector(xs, cells['modes'], 1e-5))
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith('Aranks')}), flush=True)
    with open('results/'+os.environ.get('OUTTAG', 'stuffing')+'.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
