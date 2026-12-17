"""Jacobi (symmetric diagonal) scaling of the sampled operator: condition number and AMEn on D^-1/2 A D^-1/2."""
import functools, json as _j, sys, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch, shapely, scipy.sparse as sp, scipy.sparse.linalg as spla, torchtt as tntt
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvsampled import assemble
from ttsparse import compress, tt_svd_vector
dumps = functools.partial(_j.dumps, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
P = star_polygon(); Dl = Polygon(P).exterior; onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 1e-9
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
mesh = build_mesh(P, 3)
def kappa(M):
    M = M.tocsc(); smax = spla.svds(M, k=1, return_singular_vectors=False)[0]; lu = spla.splu(M)
    op = spla.LinearOperator(M.shape, matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans='T'))
    return smax, 1/spla.svds(op, k=1, return_singular_vectors=False)[0]
for L in map(int, sys.argv[1:]):
    A, b, geo = assemble(P, 3, L-3, f, g, onwall, mesh); modes = geo['modes']
    d = np.abs(A.diagonal()); s = 1/np.sqrt(d); S = sp.diags(s); As = (S@A@S).tocsr(); bs = s*b
    x = spla.spsolve(A.tocsc(), b)
    smax, smin = kappa(geo['Acell']); smax2, smin2 = kappa(As)
    drank = {str(e): max(c.shape[2] for c in tt_svd_vector(s, modes, e)) for e in [1e-6, 1e-10]}
    cores, inf = compress(As, modes, 1e-8)
    At = tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores]); bt = tntt.TT(torch.tensor(bs.reshape(modes)), eps=1e-12)
    t = time.time(); yt = tntt.solvers.amen_solve(At, bt, eps=1e-8, nswp=40, preconditioner='c', verbose=False); ta = time.time()-t
    xa = s*yt.full().numpy().reshape(-1)
    rec = dict(L=L, kappa=smax/smin, smax=smax, smin=smin, kappa_jac=smax2/smin2, smax_jac=smax2, smin_jac=smin2,
               D_rank=drank, A_jac_maxrank=max(inf['ranks']), amen_maxrank=max(yt.R),
               amen_err=float(np.linalg.norm(xa-x)/np.linalg.norm(x)), t_amen=round(ta, 1))
    print(dumps(rec), flush=True)
    with open('results/diag_jacobi.jsonl', 'a') as fh: fh.write(dumps(rec)+'\n')
