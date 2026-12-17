"""E0 / E1: tensap against torchTT on the same QTT Poisson problems.

Problem: diamond finite volumes on the hierarchical triangulation, operator from the offline/online assembly
(as in helmholtz/cabine/bpx_hier_solve.py), GEOM=small (cavity + 3 obstacles) or cabin; sparse reference solve.
E0: both backends wrap the same numpy cores; A x on random TT vectors is compared with the sparse product.
E1: AMEn without global preconditioner (local block Jacobi 'c' in both), same eps; time, ranks, error vs sparse.
Usage: python bench_backends.py m [--eps 1e-8] [--backends tensap torchtt] [--nswp 30]
Results appended to bench_backends.jsonl next to this file."""
import argparse, json, os, sys, time, types, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); GD = os.path.join(HERE, '..')
CAB = os.path.join(GD, 'helmholtz', 'cabine'); POIS = os.path.join(GD, 'poisson')
for p in (HERE, CAB, POIS):
    sys.path.insert(0, p)
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                     unary_union=None, MultiPolygon=None, distance=None, points=None))
import numpy as np, scipy.sparse.linalg as spla
import bpx_hier_sparse as bh
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge, structtri
from fvdiamond import assemble
os.chdir(cwd)
import ttbackend as tb

ap = argparse.ArgumentParser()
ap.add_argument('m', type=int); ap.add_argument('--eps', type=float, default=1e-8)
ap.add_argument('--nswp', type=int, default=30); ap.add_argument('--kick', type=int, default=4)
ap.add_argument('--backends', nargs='+', default=['tensap', 'torchtt'])
ap.add_argument('--threads', type=int, default=0)
a = ap.parse_args()
if a.threads:
    try:
        import torch; torch.set_num_threads(a.threads)
    except ImportError:
        pass
GEOM = os.environ.get('GEOM', 'small'); m = a.m
base = dict(geom=GEOM, m=m, eps=a.eps, host=os.uname().nodename, threads=a.threads)

# --- operator (numpy cores) and sparse reference, shared by both backends ---
polys = bh.geometry(GEOM); geo, pieces, Q, l0 = bh.mesh(polys, 'q')
nslot = 2*4**l0*Q; modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m; N = int(np.prod(modes))
t = time.time(); os.chdir(POIS); gm = ge.generator_model()
tabs, empty, _ = ge.generate_tables(gm, pieces, Q, l0)
train = {(g, ('geo', s), t_): v for (g, s, t_), v in tabs.items()}
off = oa.offline(train); ftt, _ = oa.fine_tt(off, m); os.chdir(cwd)
Ac, _ = oa.online(off, ftt, tabs, empty, nslot, l0, Q, m, coarse='dag'); Ac = oa.round_tail(Ac, 1e-10)
base.update(t_operator=round(time.time() - t, 1), rank_A=max(c.shape[3] for c in Ac), N=N, l0=l0, Q=Q)
print(f'{GEOM} m={m}: N={N}, operator rank {base["rank_A"]} ({base["t_operator"]} s)', flush=True)

z = lambda X: np.zeros(len(X)); sx, sy = 4.0/8, 2.2/8; sig = 0.3/8
f = lambda X: np.exp(-((X[:, 0]-sx)**2 + (X[:, 1]-sy)**2)/(2*sig**2))
cells = structtri.cells(pieces, Q, l0, m); act = cells['gid']
As, b, _ = assemble(cells, f, z, lambda X: np.ones(len(X), bool)); As = As.tocsr()
t = time.time(); us = spla.spsolve(As[act][:, act].tocsc(), b[act]); base['t_sparse'] = round(time.time() - t, 1); print('sparse ref', base['t_sparse'], 's', flush=True)
base['cells'] = int(len(act))
bfull = np.zeros(N); bfull[act] = b[act]


def rel_err(xf):
    return float(np.linalg.norm(xf[act] - us)/np.linalg.norm(us))


def rel_res(xf):
    return float(np.linalg.norm(As[act][:, act] @ xf[act] - b[act])/np.linalg.norm(b[act]))


rng = np.random.default_rng(0)
xr_cores = [rng.standard_normal((1 if k == 0 else 4, n, 1 if k == len(modes) - 1 else 4)) for k, n in enumerate(modes)]
xr_full = None
out = os.path.join(HERE, 'bench_backends.jsonl')
for bk in a.backends:
    rec = dict(base, backend=bk)
    A = tb.operator(Ac, bk); xr = tb.vector(xr_cores, bk)
    if xr_full is None:
        xr_full = tb.to_full(xr)
    # E0: exact product against the sparse matrix (restricted to the active rows)
    print(bk, 'E0 start', time.strftime('%X'), flush=True)
    t = time.time(); y = tb.matvec(A, xr, backend=bk); rec['t_matvec_exact'] = round(time.time() - t, 3)
    yf = tb.to_full(y); ys = As @ xr_full
    rec['E0_matvec_err'] = float(np.linalg.norm(yf[act] - ys[act])/np.linalg.norm(ys[act]))
    t = time.time(); yr = tb.round(y, 1e-10, backend=bk); rec['t_round'] = round(time.time() - t, 3)
    rec['rank_Ax_rounded'] = max(tb.ranks(yr))
    # E1: AMEn
    print(bk, 'E0 done', rec['E0_matvec_err'], 'E1 start', time.strftime('%X'), flush=True)
    B = tb.from_full(bfull, modes, 1e-12, bk); rec['rank_b'] = max(tb.ranks(B))
    crit = (lambda x: rel_res(tb.to_full(x))) if bk == 'tensap' else None
    x, info = tb.amen_solve(A, B, eps=a.eps, nswp=a.nswp, kickrank=a.kick, backend=bk, error_criterion=crit, verbose=bool(int(os.environ.get('VERBOSE', '0'))))
    xf = tb.to_full(x)
    rec.update(t_amen=round(info['time'], 1), rank_x=max(info['ranks']), err=rel_err(xf), res=rel_res(xf),
               cpp=info.get('cpp'), sweeps=info.get('sweeps'), flag=info.get('flag'), local=info.get('local'))
    print(json.dumps(rec, default=float), flush=True)
    with open(out, 'a') as fh:
        fh.write(json.dumps(rec, default=float) + '\n')
