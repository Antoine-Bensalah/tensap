"""AMEn on the sampled scheme (problem 1, manufactured solution)."""
import functools, json as _j
import numpy as np, time, torch, shapely, scipy.sparse.linalg as spla, warnings, sys, json, os
warnings.filterwarnings('ignore')
import torchtt as tntt
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvsampled import assemble
from ttsparse import compress, tt_svd_vector
json.dumps = functools.partial(_j.dumps, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
DELTA_OP = float(os.environ.get('DELTA_OP', 1e-8)); EPS = float(os.environ.get('EPS_AMEN', 1e-8))
mesh = build_mesh(P, 3)
for L in map(int, sys.argv[1:]):
    rec = dict(scheme='sampled', problem='smooth', c=list(map(float, P.mean(0).round(4))), l0=3, L=L, delta_op=DELTA_OP, eps_amen=EPS); T = {}
    A, b, geo = assemble(P, 3, L-3, f, g, onwall, mesh); modes = geo['modes']; gid = geo['gid']; ar = geo['area']
    t = time.time(); xc = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); T['sparse'] = time.time()-t
    ue = g(geo['cen']); err = lambda u, v: float(np.sqrt(np.sum(ar*(u-v)**2)/np.sum(ar*v**2)))
    rec['err_sparse_L2'] = err(xc, ue)
    xs = np.zeros(geo['info']['N']); xs[gid] = xc*np.sqrt(ar)
    rec['x_ranks'] = {str(dl): max(c.shape[2] for c in tt_svd_vector(xs, modes, dl)) for dl in [1e-3, 1e-5]}
    t = time.time(); cores, inf = compress(A, modes, DELTA_OP); T['compress'] = time.time()-t; rec['A_maxrank'] = max(inf['ranks']); rec['A_ranks'] = inf['ranks']
    At = tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores]); bt = tntt.TT(torch.tensor(b.reshape(modes)), eps=1e-12)
    t = time.time(); xt = tntt.solvers.amen_solve(At, bt, eps=EPS, nswp=40, preconditioner='c', verbose=False); T['amen'] = time.time()-t
    xa = xt.full().numpy().reshape(-1)[gid]
    rec.update(x_amen_maxrank=max(xt.R), x_amen_params=int(sum(c.numel() for c in xt.cores)),
               err_amen_vs_sparse=err(xa, xc), err_amen_L2=err(xa, ue), T=T, amen_ranks=list(map(int, xt.R)))
    print(json.dumps(rec), flush=True)
    with open('results/battery_sampled.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
