"""Compare cut-cell decompositions (env CUT_RULE, QUAD_AMAX): kappa, operator TT rank, L2 error (sampled scheme, pb 1)."""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, shapely, scipy.sparse.linalg as spla
from collections import Counter
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvsampled import assemble
from ttsparse import compress
P = star_polygon(); Dl = Polygon(P).exterior; onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 1e-9
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1]); aff = lambda X: 1+2*X[:, 0]-3*X[:, 1]
z = lambda X: 0*X[:, 0]
mesh = build_mesh(P, 3); tag = dict(rule=os.environ.get('CUT_RULE', 'duffy'), amax=os.environ.get('QUAD_AMAX', '170'),
                                    Q=mesh[1], kinds=dict(Counter(p['kind'] for p in mesh[0])))
for L in map(int, sys.argv[1:]):
    rec = dict(tag, L=L)
    A, b, geo = assemble(P, 3, L-3, z, aff, onwall, mesh); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs'])
    rec['affine_maxerr'] = float(np.abs(u-aff(geo['cen'])).max())
    A, b, geo = assemble(P, 3, L-3, f, g, onwall, mesh); Ac = geo['Acell'].tocsc(); ar = geo['area']
    u = spla.spsolve(Ac, geo['rhs']); ue = g(geo['cen']); rec['L2'] = float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)))
    if L <= 8:
        smax = spla.svds(Ac, k=1, return_singular_vectors=False)[0]; lu = spla.splu(Ac)
        op = spla.LinearOperator(Ac.shape, matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans='T'))
        smin = 1/spla.svds(op, k=1, return_singular_vectors=False)[0]; rec.update(smax=float(smax), smin=float(smin), kappa=float(smax/smin))
    rec['min_area_x4L'] = float(ar.min()*4**L)
    for dl in [1e-4, 1e-8]:
        cores, inf = compress(A, geo['modes'], dl); rec['A_'+str(dl)] = int(max(inf['ranks']))
    print(json.dumps(rec), flush=True)
    with open('results/scan_cut.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
