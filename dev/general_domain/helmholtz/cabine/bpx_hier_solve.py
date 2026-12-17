"""Poisson on a hierarchical triangulation solved in TT with the hierarchical BPX: operator A from the online
assembly, C = D^-1 + w * aux (bpx_hier_tt), AMEn on C A x = C b. Small geometry (GEOM=small) or the cabin.
Reports ranks of A, C, CA, AMEn time/ranks and the error against the sparse solve.
Usage: python bpx_hier_solve.py m [w]"""
import os, sys, time, json, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import types
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None, unary_union=None, MultiPolygon=None, distance=None, points=None))
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import bpx_hier_sparse as bh, bpx_hier_tt as bt
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge, structtri
from fvdiamond import assemble
os.chdir(cwd)
import torch, torchtt as tntt

m = int(sys.argv[1]); w = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
GEOM = os.environ.get('GEOM', 'small'); rec = dict(geom=GEOM, m=m, w=w)
polys = bh.geometry(GEOM); geo, pieces, Q, l0 = bh.mesh(polys, 'q')
nslot = 2*4**l0*Q; cm = [2] + [4]*l0 + ([Q] if Q > 1 else []); modes = cm + [4]*m
print(f'{GEOM}: {len(pieces)} pieces, l0={l0}, Q={Q}', flush=True)
print('stage # operator', time.strftime('%X'), flush=True)
# operator
t = time.time(); os.chdir(POIS); gm = ge.generator_model(); train = {}
for sh, l in ([] if os.environ.get('NODISK', '1') == '1' else [('disk256', 4), ('disk256', 5)]):   # disk training needs shapely
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    train.update({(g, (sh, l, s), t_): v for (g, s, t_), v in tb.items()})
os.chdir(cwd)
tabs, empty, nslot_ = ge.generate_tables(gm, pieces, Q, l0)
train.update({(g, ('cabin', s), t_): v for (g, s, t_), v in tabs.items()})
os.chdir(POIS); off = oa.offline(train); ftt, _ = oa.fine_tt(off, m); os.chdir(cwd)
Ac, _ = oa.online(off, ftt, tabs, empty, nslot, l0, Q, m, coarse='dag'); Ac = oa.round_tail(Ac, 1e-10)
rec['t_A'] = time.time() - t; rec['rank_A'] = max(c.shape[3] for c in Ac)
print('stage # sparse reference', time.strftime('%X'), flush=True)
# sparse reference (also gives the sign and the diagonal)
z = lambda X: np.zeros(len(X)); sx, sy = 4.0/8, 2.2/8; sig = 0.3/8
f = lambda X: np.exp(-((X[:, 0]-sx)**2 + (X[:, 1]-sy)**2)/(2*sig**2))
cells = structtri.cells(pieces, Q, l0, m); gid = cells['gid']
As, b, _ = assemble(cells, f, z, lambda X: np.ones(len(X), bool)); As = As.tocsr()
N = int(np.prod(modes)); act = gid
us = spla.spsolve(As[act][:, act].tocsc(), b[act])
print('stage # BPX:', time.strftime('%X'), flush=True)
# BPX: D^-1 (dense here, small m) + w * aux
groups = bt.topology(pieces, Q); F = bt.fine_blocks(groups, m)
t = time.time(); aux = bt.tt_aux(groups, F, nslot, cm, m); rec['t_aux'] = time.time() - t; rec['rank_aux'] = max(c.shape[3] for c in aux)
dfull = np.ones(N); dfull[act] = As.diagonal()[act]
Dinv = tntt.TT(torch.tensor((1.0/dfull).reshape(modes)), eps=1e-12); rec['rank_Dinv'] = max(Dinv.R)
DinvM = tntt.diag(Dinv)
print('stage A = tntt.TT([torch', time.strftime('%X'), flush=True)
A = tntt.TT([torch.tensor(c) for c in Ac]); AUX = tntt.TT([torch.tensor(c) for c in aux])
mask = np.zeros(N); mask[act] = 1.0; P = tntt.diag(tntt.TT(torch.tensor(mask.reshape(modes)), eps=1e-14))
sc = float(np.abs(As.diagonal()[act]).mean())                  # aux weight relative to the diagonal scale
print('stage C = (DinvM', time.strftime('%X'), flush=True)
C = (DinvM + w*(P @ AUX @ P)).round(1e-10); rec['rank_C'] = max(C.R)
print('stage CA', time.strftime('%X'), flush=True)
if os.environ.get('MVCHECK'):
    xr = tntt.randn(A.N, [1]+[8]*(len(A.N)-1)+[1]); xf_ = xr.full().reshape(-1).numpy(); As_r = sp.csr_matrix((N, N)); 
    Af = sp.lil_matrix((N, N)); Af = As.tocsr()
    ex = Af @ xf_
    for e_ in (1e-6, 1e-10):
        t = time.time(); y = tntt.amen_mv(A, xr, eps=e_, nswp=40, kickrank=8); print('amen_mv eps', e_, 'rel err', np.linalg.norm(y.full().reshape(-1).numpy() - ex)/np.linalg.norm(ex), 'rank', max(y.R), round(time.time()-t, 1), 's', flush=True)
    sys.exit(0)
if os.environ.get('ZIPUP'):
    import zipup
    Cc = [c.numpy() for c in C.cores]; t = time.time()
    for e_ in (1e-4, 1e-6, 1e-8):
        CA_ = zipup.zipup_mm(Cc, Ac, eps=e_); CA_ = oa.round_tail(CA_, e_)
        rk = [1] + [c.shape[3] for c in CA_]
        CAt = tntt.TT([torch.tensor(c) for c in CA_])
        xr = tntt.randn(A.N, [1]+[4]*(len(A.N)-1)+[1]); y1 = tntt.amen_mv(CAt, xr, eps=1e-12, nswp=40); y2 = tntt.amen_mv(C, tntt.amen_mv(A, xr, eps=1e-12, nswp=40), eps=1e-12, nswp=40)
        rec[f'rank_CA_{e_:g}'] = max(rk); rec[f'CA_err_{e_:g}'] = float((y1 - y2).norm()/y2.norm())
        print(f'zip-up eps {e_:g}: rank C.A {max(rk)} profile {rk} product error {rec[f"CA_err_{e_:g}"]:.1e} ({time.time()-t:.0f} s)', flush=True)
    rec['rank_C'] = max(C.R); print(json.dumps(rec, default=float), flush=True)
    with open(os.path.join(HERE, 'bpx_hier_solve.jsonl'), 'a') as fh: fh.write(json.dumps(rec, default=float) + '\n')
    sys.exit(0)
if os.environ.get('GMRES', '1') == '1':
    from tt_gmres import gmres_tt
    tr = float(os.environ.get('TRUNC', '1e-8'))
    op = lambda v: tntt.amen_mv(C, tntt.amen_mv(A, v, eps=tr, nswp=40, kickrank=8), eps=tr, nswp=40, kickrank=8)
    bfull = np.zeros(N); bfull[act] = b[act]; B = tntt.TT(torch.tensor(bfull.reshape(modes)), eps=1e-12)
    CB = tntt.amen_mv(C, B, eps=1e-12, nswp=40)
    t = time.time(); x, hist = gmres_tt(op, CB, tol=float(os.environ.get('TOL', '1e-6')), restart=40, maxit=400, trunc=tr)
    rec['t_gmres'] = time.time() - t; rec['gmres_its'] = len(hist) - 1; rec['rank_x'] = max(x.R)
    rec['err'] = float(np.linalg.norm(x.full().reshape(-1).numpy()[act] - us)/np.linalg.norm(us))
    rec['rank_C'] = max(C.R); print(json.dumps(rec, default=float), flush=True)
    with open(os.path.join(HERE, 'bpx_hier_solve.jsonl'), 'a') as fh: fh.write(json.dumps(rec, default=float) + '\n')
    sys.exit(0)
t = time.time(); CA = tntt.amen_mm(C, A, eps=float(os.environ.get("MMEPS", "1e-6")), rmax=int(os.environ.get("MMRMAX", "1500")), nswp=10); rec['t_CA'] = time.time() - t; rec['rank_CA'] = max(CA.R)
print('stage bfull = np.zeros(N)', time.strftime('%X'), flush=True)
bfull = np.zeros(N); bfull[act] = b[act]; B = tntt.TT(torch.tensor(bfull.reshape(modes)), eps=1e-12)
CB = tntt.amen_mv(C, B, eps=1e-10)
xr = tntt.randn(A.N, [1]+[4]*(len(A.N)-1)+[1]); y1 = tntt.amen_mv(CA, xr, eps=1e-12); y2 = tntt.amen_mv(C, tntt.amen_mv(A, xr, eps=1e-12), eps=1e-12)
rec['CA_rel_err'] = float((y1 - y2).norm()/y2.norm()); print('CA product check', rec['CA_rel_err'], flush=True)
if os.environ.get('CHECKONLY'): sys.exit(0)
print('ranks A, C, CA:', rec['rank_A'], rec['rank_C'], rec['rank_CA'], flush=True)
print('stage solve', time.strftime('%X'), flush=True)
t = time.time()
x = tntt.solvers.amen_solve(CA, CB, eps=1e-8, nswp=30, preconditioner='c', verbose=False, kickrank=4)
rec['t_amen'] = time.time() - t; rec['rank_x'] = max(x.R)
xf = x.full().reshape(-1).numpy()
rec['err'] = float(np.linalg.norm(xf[act] - us)/np.linalg.norm(us))
# same without preconditioner for comparison
t = time.time(); x0 = tntt.solvers.amen_solve(A, B, eps=1e-8, nswp=30, preconditioner='c', verbose=False, kickrank=4)
rec['t_amen_noprec'] = time.time() - t; rec['err_noprec'] = float(np.linalg.norm(x0.full().reshape(-1).numpy()[act] - us)/np.linalg.norm(us))
print(json.dumps(rec, default=float), flush=True)
with open(os.path.join(HERE, 'bpx_hier_solve.jsonl'), 'a') as fh: fh.write(json.dumps(rec, default=float) + '\n')
