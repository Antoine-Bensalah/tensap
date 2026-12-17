"""Sampled-scheme operator ranks + accuracy for a star centred at (CX, CY) (env), l0=3."""
import os, numpy as np, time, shapely, warnings, sys, json, scipy.sparse.linalg as spla; warnings.filterwarnings('ignore')
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvsampled import assemble
from ttsparse import compress
c = (float(os.environ.get('CX', 0.5)), float(os.environ.get('CY', 0.5)))
P = star_polygon(c=c); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
f = lambda X: 8*np.exp(X[:,0])*np.sin(3*X[:,1]); g = lambda X: np.exp(X[:,0])*np.sin(3*X[:,1])
l0 = 3; mesh = build_mesh(P, l0)
out = os.environ.get('OUT', 'results/scan_shift.jsonl')
for L in map(int, sys.argv[1:]):
    A, b, geo = assemble(P, l0, L-l0, f, g, onwall, mesh); rec = dict(c=c, l0=l0, L=L, Q=mesh[1], patches=len(mesh[0]))
    if os.environ.get('SKIP_SOLVE'): u = g(geo['cen'])
    else: u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs'])
    ue = g(geo['cen']); ar = geo['area']
    rec['L2'] = float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)))
    for dl in map(float, os.environ.get('DELTAS', '1e-4 1e-6 1e-8').split()):
        t = time.time(); cores, inf = compress(A, geo['modes'], dl)
        rec[str(dl)] = int(max(inf['ranks'])); rec['ranks_'+str(dl)] = [int(r) for r in inf['ranks']]; rec['t'+str(dl)] = round(time.time()-t)
    print(json.dumps(rec), flush=True)
    with open(out, 'a') as fh: fh.write(json.dumps(rec)+'\n')
