"""Small-geometry version of diag_op.py (fast): rectangular cavity with a few polygonal obstacles.
Checks the online QTT operator against the sparse matrix for both meshers, and the generated tables
against the tables read on the sparse assembly (oa.block_tables)."""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np
import cabine_geom as cg, r41_mesh as rm
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge, structtri
from fvdiamond import assemble
os.chdir(cwd)
mesher = sys.argv[1]; m = int(sys.argv[2]) if len(sys.argv) > 2 else 2
o = np.array([0.0123, 0.0071])
polys = [cg.rect(0.6, 0.6, 6.5, 3.2) + o, cg.rect(2.0, 1.3, 0.5, 0.5) + o, cg.rect(3.4, 2.2, 0.6, 0.4) + o,
         cg.ngon(5.0, 1.6, 0.35, 3, np.pi/2) + o]
polys[0] = polys[0] if rm.area(polys[0]) > 0 else polys[0][::-1]
geo = rm.Geometry(polys, (8.0, 8.0)); lev = rm.object_levels(geo); rm.SNAP = 0.0
print('object levels', lev, flush=True)
if mesher == 'q':
    import qmesh as qm
    leaves, _, _ = qm.mesh(geo, lev, quality=False, verbose=False)
else:
    leaves = rm.conforming_tree(geo, lev, m_check=int(lev.max()) + 1)
l0 = max(L[1] for L in leaves)
c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)]
print(mesher, 'leaves', len(leaves), 'pieces', len(pieces), 'l0', l0, 'Q', Q, flush=True)
os.chdir(POIS); gm = ge.generator_model(); train = {}
for sh, l in [('disk256', 4), ('disk256', 5)]:
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    train.update({(g, (sh, l, s), t_): v for (g, s, t_), v in tb.items()})
os.chdir(cwd)
tabs, empty, nslot = ge.generate_tables(gm, pieces, Q, l0)
# reference tables read on the sparse assembly (level MT)
one = lambda Y: np.ones(len(Y), bool)
t = time.time(); ref, _, _ = oa.block_tables(pieces, Q, one, l0); print('block_tables', round(time.time()-t, 1), 's', flush=True)
miss_gen = [k for k in ref if k not in tabs]; miss_ref = [k for k in tabs if k not in ref]
gerr = {}
for k in ref:
    if k not in tabs: continue
    a_, b_ = ref[k], tabs[k]; keys = set(a_) | set(b_)
    d = max(abs(a_.get(kk, 0) - b_.get(kk, 0)) for kk in keys); nrm = max(abs(v) for v in a_.values())
    g = str(k[0][0]); gerr[g] = max(gerr.get(g, 0), d/nrm)
print('blocks only in reference:', len(miss_gen), [str(k[0]) for k in miss_gen[:5]], ' only generated:', len(miss_ref), flush=True)
print('generated vs reference tables, max rel. error by group type:', gerr, flush=True)
train.update({(g, ('cabin', s), t_): v for (g, s, t_), v in tabs.items()})
os.chdir(POIS); off = oa.offline(train); ftt, _ = oa.fine_tt(off, m); os.chdir(cwd)
cores, inf = oa.online(off, ftt, tabs, empty, nslot, l0, Q, m, coarse='dag')
modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m
z = lambda X: np.zeros(len(X))
A, _, _ = assemble(structtri.cells(pieces, Q, l0, m), z, z, one); Ac = A.tocoo()
e = oa.tt_entries(cores, modes, Ac.row.astype(np.int64), Ac.col.astype(np.int64)) - Ac.data
print('online TT vs sparse: max rel entry error', np.abs(e).max()/np.abs(Ac.data).max(), 'proj_err', inf.get('proj_err'), flush=True)
