"""Step 3b: coarse gmsh triangulation of B \\ D + red refinement, diamond FV, problem 1.
Layout: (coarse triangle in Morton order of centroids, as k binary digits | m quaternary digits)."""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, shapely, scipy.sparse.linalg as spla, gmsh, torch, torchtt as tntt
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
from shapely.geometry import Polygon
from mesh2 import star_polygon
from redtri import red_refine
from fvdiamond import assemble
from ttsparse import compress, tt_svd_vector
P = star_polygon(); Dl = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 1e-9
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])

def coarse(h):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0); gmsh.model.add('c'); occ = gmsh.model.occ
    sq = occ.addRectangle(0, 0, 0, 1, 1); pts = [occ.addPoint(x, y, 0) for x, y in P]
    ln = [occ.addLine(pts[i], pts[(i+1) % len(pts)]) for i in range(len(pts))]
    st = occ.addPlaneSurface([occ.addCurveLoop(ln)]); occ.cut([(2, sq)], [(2, st)]); occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMax', h); gmsh.option.setNumber('Mesh.MeshSizeMin', h)
    gmsh.option.setNumber('Mesh.Algorithm', int(os.environ.get('GMSH_ALGO', 6)))
    gmsh.model.mesh.generate(2)
    tags, X, _ = gmsh.model.mesh.getNodes(); X = X.reshape(-1, 3)[:, :2]; pos = {t: i for i, t in enumerate(tags)}
    et, _, en = gmsh.model.mesh.getElements(2); tri = np.array([pos[t] for t in en[list(et).index(2)]]).reshape(-1, 3)
    gmsh.finalize()
    T = X[tri]; e1, e2 = T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]; a = e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]; T[a < 0] = T[a < 0][:, [0, 2, 1]]
    return T

def morton(c, bits=16):
    q = np.clip((c*2**bits).astype(np.int64), 0, 2**bits-1); key = np.zeros(len(c), np.int64)
    for b in range(bits-1, -1, -1): key = key*4 + 2*((q[:, 0] >> b) & 1) + ((q[:, 1] >> b) & 1)
    return np.argsort(key)

h = float(sys.argv[1]); T = coarse(h); T = T[morton(T.mean(1))]; nT = len(T); k = int(np.ceil(np.log2(nT)))
ang = []
for t in T:
    for j in range(3):
        u, v = t[j-1]-t[j], t[(j+1) % 3]-t[j]; ang.append(np.degrees(np.arccos(u@v/np.linalg.norm(u)/np.linalg.norm(v))))
print(f'h={h}: {nT} coarse triangles, k={k}, angles [{min(ang):.0f}, {max(ang):.0f}]', flush=True)
for m in map(int, sys.argv[2:]):
    C = np.concatenate([red_refine(t, m) for t in T]); C = np.concatenate([C, C[:, 2:3]], 1)
    cells = dict(corners=C, gid=np.arange(len(C)), modes=[2]*k + [4]*m, N=2**k*4**m)
    rec = dict(h=h, nT=nT, k=k, m=m, cells=len(C), min_angle=min(ang), max_angle=max(ang))
    A, b, geo = assemble(cells, f, g, onwall); ar = geo['area']; Ac = geo['Acell'].tocsc()
    u = spla.spsolve(Ac, geo['rhs']); ue = g(geo['cen']); rec['L2'] = float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)))
    if len(C) < 3e5:
        smax = spla.svds(Ac, k=1, return_singular_vectors=False)[0]; lu = spla.splu(Ac)
        op = spla.LinearOperator(Ac.shape, matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans='T'))
        smin = 1/spla.svds(op, k=1, return_singular_vectors=False)[0]; rec.update(kappa=float(smax/smin), smax=float(smax))
    for dl in [1e-4, 1e-8]:
        t0 = time.time(); cores, inf = compress(A, cells['modes'], dl); rec['A_'+str(dl)] = max(inf['ranks']); rec['Aranks_'+str(dl)] = inf['ranks']
    xs = np.zeros(cells['N']); xs[:len(C)] = u*np.sqrt(ar)
    rec['x_1e-05'] = max(c.shape[2] for c in tt_svd_vector(xs, cells['modes'], 1e-5))
    if os.environ.get('AMEN'):
        At = tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores]); bt = tntt.TT(torch.tensor(b.reshape(cells['modes'])), eps=1e-12)
        t0 = time.time(); xt = tntt.solvers.amen_solve(At, bt, eps=1e-8, nswp=40, preconditioner='c', verbose=False); rec['t_amen'] = round(time.time()-t0, 1)
        xa = xt.full().numpy().reshape(-1)[:len(C)]; rec['amen_maxrank'] = max(xt.R)
        rec['amen_vs_sparse'] = float(np.sqrt(np.sum(ar*(xa-u)**2)/np.sum(ar*u**2))); rec['amen_L2'] = float(np.sqrt(np.sum(ar*(xa-ue)**2)/np.sum(ar*ue**2)))
    print(json.dumps({kk: v for kk, v in rec.items() if not kk.startswith('Aranks')}), flush=True)
    with open('results/redtri3.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
