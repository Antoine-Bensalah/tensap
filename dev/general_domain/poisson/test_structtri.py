"""Structured triangulation + snapping + cutting, red refinement, diamond FV, problem 1.
Usage: test_structtri.py <l0> <alpha> <m ...> ; env AMEN=1 runs AMEn."""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, shapely, scipy.sparse.linalg as spla, torch, torchtt as tntt
from shapely.geometry import Polygon
from mesh2 import star_polygon
from structtri import build, cells as mkcells
from fvdiamond import assemble
from ttsparse import compress, tt_svd_vector
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
P = star_polygon(); Dl = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 1e-9
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
aff = lambda X: 1+2*X[:, 0]-3*X[:, 1]; z = lambda X: 0*X[:, 0]
l0, alpha = int(sys.argv[1]), float(sys.argv[2]); pieces, Q, info = build(P, l0, alpha); print(info, flush=True)
for m in map(int, sys.argv[3:]):
    cells = mkcells(pieces, Q, l0, m); n = len(cells['gid']); rec = dict(info, m=m, L=l0+m, cells=n)
    A, b, geo = assemble(cells, z, aff, onwall); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs'])
    rec['affine_maxerr'] = float(np.abs(u-aff(geo['cen'])).max())
    A, b, geo = assemble(cells, f, g, onwall); ar = geo['area']; Ac = geo['Acell'].tocsc()
    u = spla.spsolve(Ac, geo['rhs']); ue = g(geo['cen']); rec['L2'] = float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)))
    if n < 3e5:
        smax = spla.svds(Ac, k=1, return_singular_vectors=False)[0]; lu = spla.splu(Ac)
        op = spla.LinearOperator(Ac.shape, matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans='T'))
        rec.update(kappa=float(smax/(1/spla.svds(op, k=1, return_singular_vectors=False)[0])), smax=float(smax))
    for dl in [1e-4, 1e-8]:
        cores, inf = compress(A, cells['modes'], dl); rec['A_'+str(dl)] = max(inf['ranks']); rec['Aranks_'+str(dl)] = inf['ranks']
    xs = np.zeros(cells['N']); xs[cells['gid']] = u*np.sqrt(ar)
    rec['x_1e-05'] = max(c.shape[2] for c in tt_svd_vector(xs, cells['modes'], 1e-5))
    if os.environ.get('AMEN'):
        At = tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores]); bt = tntt.TT(torch.tensor(b.reshape(cells['modes'])), eps=1e-12)
        t0 = time.time(); xt = tntt.solvers.amen_solve(At, bt, eps=1e-8, nswp=40, preconditioner='c', verbose=False); rec['t_amen'] = round(time.time()-t0, 1)
        xa = xt.full().numpy().reshape(-1)[cells['gid']]; rec['amen_maxrank'] = max(xt.R)
        rec['amen_vs_sparse'] = float(np.sqrt(np.sum(ar*(xa-u)**2)/np.sum(ar*u**2)))
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith('Aranks')}), flush=True)
    with open('results/structtri.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
