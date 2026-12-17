"""Is AMEn limited by conditioning? For the sampled scheme (problem 1), solve (A + sigma I) x = b by AMEn
and compare its iterate ranks / accuracy with the TT-SVD ranks of the exact (sparse) solution."""
import functools, json as _j, os, sys, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch, shapely, scipy.sparse as sp, scipy.sparse.linalg as spla, torchtt as tntt
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvsampled import assemble
from ttsparse import compress, tt_svd_vector
json = _j; dumps = functools.partial(_j.dumps, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
mesh = build_mesh(P, 3); EPS = 1e-8
for L in map(int, sys.argv[1:]):
    A, b, geo = assemble(P, 3, L-3, f, g, onwall, mesh); modes = geo['modes']; N = A.shape[0]
    ev = spla.eigsh(A.T@A if False else (A+A.T)/2, k=1, which='LA', return_eigenvectors=False)[0]
    for sigma in [0.0, 1e-2, 1.0]:
        As = (A + sigma*sp.identity(N)).tocsr()
        t = time.time(); x = spla.spsolve(As.tocsc(), b); ts = time.time()-t
        xr = {str(d): max(c.shape[2] for c in tt_svd_vector(x, modes, d)) for d in [1e-6, 1e-8]}
        cores, inf = compress(As, modes, 1e-8)
        At = tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores]); bt = tntt.TT(torch.tensor(b.reshape(modes)), eps=1e-12)
        t = time.time(); xt = tntt.solvers.amen_solve(At, bt, eps=EPS, nswp=40, preconditioner='c', verbose=False); ta = time.time()-t
        xa = xt.full().numpy().reshape(-1)
        rec = dict(L=L, sigma=sigma, lam_max_sym=float(ev), x_tt_ranks=xr, A_maxrank=max(inf['ranks']),
                   amen_maxrank=max(xt.R), amen_ranks=list(map(int, xt.R)),
                   amen_err=float(np.linalg.norm(xa-x)/np.linalg.norm(x)),
                   amen_res=float(np.linalg.norm(As@xa-b)/np.linalg.norm(b)), t_amen=round(ta, 1))
        print(dumps(rec), flush=True)
        with open('results/diag_cond.jsonl', 'a') as fh: fh.write(dumps(rec)+'\n')
