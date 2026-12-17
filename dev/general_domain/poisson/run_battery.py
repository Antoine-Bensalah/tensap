"""Battery: FV (diamond) on octree+psi_c mesh, sparse direct solve, TT-matrix compression, AMEn.
Usage: python run_battery.py <problem: smooth|capacity> <l0> <L ...>
Saves results/<problem>_l0<l0>_L<L>.npz and appends a JSON line to results/battery_<problem>.jsonl"""
import functools, json as _j
import numpy as np, time, torch, shapely, scipy.sparse.linalg as spla, warnings, sys, json, os
warnings.filterwarnings('ignore')
import torchtt as tntt
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvdiamond import build_cells, assemble, wall_flux
from ttsparse import compress, tt_svd_vector
json.dumps = functools.partial(_j.dumps, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
torch.set_default_dtype(torch.float64); torch.set_num_threads(int(os.environ.get("NT", 4)))
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
problem, l0 = sys.argv[1], int(sys.argv[2]); Ls = [int(a) for a in sys.argv[3:]]
DELTA_OP = float(os.environ.get('DELTA_OP', 1e-8)); EPS_AMEN = float(os.environ.get('EPS_AMEN', 1e-8))
if problem == 'smooth':
    f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1]); uex = g
else:
    f = lambda X: 0*X[:, 0]
    g = lambda X: np.where(np.minimum.reduce([X[:, 0], 1-X[:, 0], X[:, 1], 1-X[:, 1]]) < 1e-9, 0.0, 1.0); uex = None
ref = None
if problem == 'capacity':
    R = np.load('results/ref_capacity.npz', allow_pickle=True); ref = dict(cap=float(R['capacity']))
mesh = build_mesh(P, l0)
deltas_x = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
for L in Ls:
    m = L - l0; rec = dict(problem=problem, l0=l0, L=L, delta_op=DELTA_OP, eps_amen=EPS_AMEN); T = {}
    t = time.time(); cells = build_cells(P, l0, m, mesh); A, b, geo = assemble(cells, f, g, onwall)
    modes = cells['modes']; T['assemble'] = time.time()-t; rec['info'] = geo['info']; rec['modes'] = modes
    t = time.time(); xc = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); T['sparse'] = time.time()-t
    cen, area, gid = geo['cen'], geo['area'], geo['gid']
    def err(u, ue): return float(np.sqrt(np.sum(area*(u-ue)**2)/np.sum(area*ue**2)))
    if uex is not None:
        ue = uex(cen); rec['err_sparse_L2'] = err(xc, ue); rec['err_sparse_max'] = float(np.abs(xc-ue).max())
    else:
        ue = np.load(f'results/ref_capacity_at_l0{l0}_L{L}.npz')['u'] if os.path.exists(f'results/ref_capacity_at_l0{l0}_L{L}.npz') else None
        if ue is not None: rec['err_sparse_L2'] = err(xc, ue)
        rec['cap_sparse'] = -wall_flux(geo, xc); rec['cap_ref'] = ref['cap']
    # ranks of the discrete solution (tensor layout, values weighted by sqrt(area) -> L2 norm)
    xs = np.zeros(cells['N']); xs[gid] = xc*np.sqrt(area)
    rec['x_ranks'] = {}
    for dl in deltas_x:
        cs = tt_svd_vector(xs, modes, dl); rk = [1]+[c.shape[2] for c in cs]
        rec['x_ranks'][str(dl)] = dict(maxrank=max(rk), params=int(sum(c.size for c in cs)), ranks=rk)
    print(json.dumps(dict(L=L, T=T, err=rec.get('err_sparse_L2'), cap=rec.get('cap_sparse'),
                          xr={k: v['maxrank'] for k, v in rec['x_ranks'].items()})), flush=True)
    if os.environ.get('SKIP_TT'):
        np.savez_compressed(f'results/{problem}_l0{l0}_L{L}.npz', cen=cen, area=area, gid=gid, u_sparse=xc, u_ref=(ue if ue is not None else np.zeros(0)), modes=np.array(modes))
        with open(f'results/battery_{problem}.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
        continue
    # TT-matrix + AMEn
    t = time.time(); cores, inf = compress(A, modes, DELTA_OP); T['compress'] = time.time()-t
    rec['A_ranks'] = inf['ranks']; rec['A_maxrank'] = max(inf['ranks'])
    rec['A_params'] = int(sum(c.size for c in cores))
    print(f'  A maxrank {rec["A_maxrank"]} ({T["compress"]:.0f}s)', flush=True)
    At = tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores])
    bt = tntt.TT(torch.tensor(b.reshape(modes)), eps=1e-12); rec['b_maxrank'] = max(bt.R)
    t = time.time()
    xt = tntt.solvers.amen_solve(At, bt, eps=EPS_AMEN, nswp=40, preconditioner='c', verbose=False)
    T['amen'] = time.time()-t
    xa = xt.full().numpy().reshape(-1)[gid]
    rec['x_amen_ranks'] = list(map(int, xt.R)); rec['x_amen_maxrank'] = max(xt.R)
    rec['x_amen_params'] = int(sum(c.numel() for c in xt.cores))
    rec['err_amen_vs_sparse'] = err(xa, xc)
    if ue is not None: rec['err_amen_L2'] = err(xa, ue)
    if problem == 'capacity': rec['cap_amen'] = -wall_flux(geo, xa)
    rec['T'] = T
    print(json.dumps({k: v for k, v in rec.items() if k not in ('x_ranks', 'A_ranks', 'x_amen_ranks', 'info', 'modes')}), flush=True)
    np.savez_compressed(f'results/{problem}_l0{l0}_L{L}.npz', cen=cen, area=area, gid=gid, u_sparse=xc, u_amen=xa,
                        u_ref=(ue if ue is not None else np.zeros(0)), modes=np.array(modes),
                        patches=np.array([(p['i'], p['j'], p['q']) for p in cells['patches']]),
                        patch_corners=np.array([p['Q'] for p in cells['patches']]),
                        x_tt_cores=np.array([c.numpy() for c in xt.cores], dtype=object), allow_pickle=True)
    with open(f'results/battery_{problem}.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
