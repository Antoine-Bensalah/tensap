"""Step (a): Poisson on the cabin solved in QTT. -Delta u = f (Gaussian source in the aisle), u = 0 on metal and
fuselage, quality local-l0 mesh (qmesh), operator from the offline/online assembly, AMEn (torchTT) with the local
'c' preconditioner only. Reference: sparse diamond FV on the same cells (small m). The right-hand side is compressed
from the dense vector (fine for small m; a closed-form QTT right-hand side is the next step).
Usage: python cabin_poisson_qtt.py --m 2 [--rows 1] [--eps 1e-6]"""
import argparse, json, os, sys, time, types, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import cabine_geom as cg, r41_mesh as rm
import qmesh as qm
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge, structtri
from fvdiamond import assemble
os.chdir(cwd)
import torch, torchtt as tntt

ap = argparse.ArgumentParser()
ap.add_argument('--m', type=int, default=2); ap.add_argument('--rows', type=int, default=1)
ap.add_argument('--eps', type=float, default=1e-6); ap.add_argument('--nswp', type=int, default=20)
ap.add_argument('--opround', type=float, default=1e-10); ap.add_argument('--reround', type=float, default=0); ap.add_argument('--verbose', type=int, default=1); ap.add_argument('--tag', default='')
a = ap.parse_args(); T0 = time.time(); log = {}

polys, meta = cg.cabin_coarse(nrow=a.rows)
geo = rm.Geometry(polys, (8.0, 8.0)); lev = rm.object_levels(geo)
t = time.time(); rm.SNAP = 0.0; leaves, _, qinfo = qm.mesh(geo, lev, quality=False, verbose=False); log['t_mesh'] = time.time() - t
l0 = max(L[1] for L in leaves)
c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)]
print(f'mesh: {len(leaves)} leaves, l0={l0}, Q={Q}, {len(pieces)} pieces ({log["t_mesh"]:.0f} s)', flush=True)

# operator: offline basis (disk tables + this geometry), fine TT, online coarse part
cache = os.path.join(HERE, f'cabin_poisson_cache_m{a.m}_r{a.rows}.pkl')
import pickle
if os.path.exists(cache):
    cores, log['t_operator'] = pickle.load(open(cache, 'rb'))
else:
  os.chdir(POIS); gm = ge.generator_model(); train = {}
  for sh, l in [('disk256', 4), ('disk256', 5)]:
      pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
      train.update({(g, (sh, l, s), t_): v for (g, s, t_), v in tb.items()})
  os.chdir(cwd)
  t = time.time(); tabs, empty, nslot = ge.generate_tables(gm, pieces, Q, l0)
  train.update({(g, ('cabin', s), t_): v for (g, s, t_), v in tabs.items()})
  os.chdir(POIS); off = oa.offline(train); ftt, _ = oa.fine_tt(off, a.m); os.chdir(cwd)
  cores, inf = oa.online(off, ftt, tabs, empty, nslot, l0, Q, a.m, coarse='dag')
  cores = oa.round_tail(cores, a.opround); log['t_operator'] = time.time() - t
  pickle.dump((cores, log['t_operator']), open(cache, 'wb'))
if a.reround > 0:
    cores = oa.round_tail(cores, a.reround)
modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*a.m
log['op_ranks'] = [1] + [c.shape[3] for c in cores]
print(f'operator: max rank {max(log["op_ranks"])} at {a.opround:g} ({log["t_operator"]:.0f} s)', flush=True)

# sparse reference on the same cells
sx, sy = np.array(meta['source'])/8.0; sig = 0.15/8.0
f = lambda X: np.exp(-((X[:, 0]-sx)**2 + (X[:, 1]-sy)**2)/(2*sig**2))/(2*np.pi*sig**2)
z = lambda X: np.zeros(len(X))
cache2 = os.path.join(HERE, f'cabin_poisson_sparse_m{a.m}_r{a.rows}.npz')
if os.path.exists(cache2):
    d_ = np.load(cache2); act, bs, us = d_['act'], d_['bs'], d_['us']; log['op_entry_err'] = float(d_['err']); log['N_cells'] = len(act)
    cells = dict(corners=d_['corners'], gid=act)
else:
    cells = structtri.cells(pieces, Q, l0, a.m)
    t = time.time(); A, b, g = assemble(cells, f, z, lambda X: np.ones(len(X), bool)); A = A.tocsr()
    act = np.unique(cells['gid']); As = A[act][:, act]; bs = b[act]
    us = spla.spsolve(As.tocsc(), bs); log['t_sparse'] = time.time() - t; log['N_cells'] = len(act)
    print(f'sparse: {len(act)} cells, {log["t_sparse"]:.0f} s', flush=True)
    # check of the TT operator against the sparse matrix on a sample of entries
    Ac = A.tocoo(); rng = np.random.default_rng(0); sel = rng.choice(Ac.nnz, min(20000, Ac.nnz), replace=False)
    e = oa.tt_entries(cores, modes, Ac.row[sel].astype(np.int64), Ac.col[sel].astype(np.int64))
    log['op_entry_err'] = float(np.max(np.abs(e - Ac.data[sel]))/np.abs(Ac.data).max())
    print('operator vs sparse, max entry error', log['op_entry_err'], flush=True)
    np.savez(cache2, act=act, bs=bs, us=us, err=log['op_entry_err'], corners=cells['corners'][np.argsort(cells['gid'])])
    cells = dict(corners=cells['corners'][np.argsort(cells['gid'])], gid=act)

# QTT right-hand side (dense -> TT) and AMEn
N = int(np.prod(modes)); bfull = np.zeros(N); bfull[act] = bs
t = time.time(); B = tntt.TT(torch.tensor(bfull.reshape(modes)), eps=1e-12); log['rhs_ranks'] = list(B.R)
Att = tntt.TT([torch.tensor(c) for c in cores])
x = tntt.solvers.amen_solve(Att, B, eps=a.eps, nswp=a.nswp, preconditioner='c', verbose=bool(a.verbose), kickrank=4)
log['t_amen'] = time.time() - t; log['sol_ranks'] = list(x.R)
xf = x.full().reshape(-1).numpy()
res = float("nan"); log["residual"] = res
u = xf[act]; log['err_rel'] = float(np.linalg.norm(u - us)/np.linalg.norm(us)); log['outside_max'] = float(np.abs(np.delete(xf, act)).max() if N > len(act) else 0)
print(f'AMEn: {log["t_amen"]:.0f} s, solution max rank {max(log["sol_ranks"])}, residual {res:.1e}, '
      f'error vs sparse {log["err_rel"]:.1e}', flush=True)
np.savez_compressed(os.path.join(HERE, f'cabin_poisson_qtt_m{a.m}_r{a.rows}{a.tag}.npz'), corners=cells['corners'][:, :3]*8.0,
                    u_qtt=u, u_ref=us)
log.update(m=a.m, rows=a.rows, l0=l0, Q=Q, leaves=len(leaves), pieces=len(pieces), eps=a.eps, t_total=time.time()-T0)
with open(os.path.join(HERE, 'cabin_poisson_qtt.jsonl'), 'a') as fh: fh.write(json.dumps(log, default=float) + '\n')
print(json.dumps({k: v for k, v in log.items() if 'ranks' not in k}, default=float), flush=True)
