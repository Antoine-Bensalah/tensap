"""Diagnosis of the cabin QTT operator: entries of the online TT vs the sparse diamond matrix (m small), errors
aggregated by block (s, t), then for the worst blocks: generated table vs table read on a local sparse patch, and
projection error of the generated table on the offline basis.
Usage: python diag_op.py --mesher q|r41 [--m 2] [--rows 1]"""
import argparse, json, os, sys, time, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np
import cabine_geom as cg, r41_mesh as rm
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge, structtri
from fvdiamond import assemble
os.chdir(cwd)

ap = argparse.ArgumentParser()
ap.add_argument('--mesher', default='q'); ap.add_argument('--m', type=int, default=2); ap.add_argument('--rows', type=int, default=1)
ap.add_argument('--top', type=int, default=25)
a = ap.parse_args(); out = dict(mesher=a.mesher, m=a.m, rows=a.rows)

polys, meta = cg.cabin_coarse(nrow=a.rows)
geo = rm.Geometry(polys, (8.0, 8.0)); lev = rm.object_levels(geo); rm.SNAP = 0.0
if a.mesher == 'q':
    import qmesh as qm
    leaves, _, _ = qm.mesh(geo, lev, quality=False, verbose=False)
else:
    leaves = rm.conforming_tree(geo, lev, m_check=int(lev.max()) + 1)
l0 = max(L[1] for L in leaves)
c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)]
cut = np.array([len(leaves[j][4]) > 0 for j in lid])
out.update(l0=l0, Q=Q, pieces=len(pieces))
print('mesh', len(leaves), 'leaves', len(pieces), 'pieces', flush=True)

os.chdir(POIS); gm = ge.generator_model(); train = {}
for sh, l in [('disk256', 4), ('disk256', 5)]:
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    train.update({(g, (sh, l, s), t_): v for (g, s, t_), v in tb.items()})
os.chdir(cwd)
tabs, empty, nslot = ge.generate_tables(gm, pieces, Q, l0)
train.update({(g, ('cabin', s), t_): v for (g, s, t_), v in tabs.items()})
os.chdir(POIS); off = oa.offline(train); os.chdir(cwd)
# projection error of every generated table on the basis of its group
perr = {}
for (g, s, t), tab in tabs.items():
    keys, V = off['basis'][g]; ki = {k: i for i, k in enumerate(keys)}; x = np.zeros(len(keys)); miss = 0
    for k, v in tab.items():
        if k in ki: x[ki[k]] = v
        else: miss += 1
    c = np.linalg.lstsq(V.T, x, rcond=None)[0]
    perr[(g, s, t)] = (float(np.linalg.norm(x - V.T @ c)/max(np.linalg.norm(x), 1e-300)), miss)
pe = np.array([v[0] for v in perr.values()]); out['proj_err_max'] = float(pe.max()); out['proj_err_n_above_1e-6'] = int(np.sum(pe > 1e-6))
out['missing_keys'] = int(sum(v[1] for v in perr.values()))
print('projection: max', pe.max(), 'blocks > 1e-6:', np.sum(pe > 1e-6), 'missing keys', out['missing_keys'], flush=True)

os.chdir(POIS); ftt, _ = oa.fine_tt(off, a.m); os.chdir(cwd)
t = time.time(); cores, inf = oa.online(off, ftt, tabs, empty, nslot, l0, Q, a.m, coarse='dag'); out['t_online'] = time.time() - t
modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*a.m
z = lambda X: np.zeros(len(X))
cells = structtri.cells(pieces, Q, l0, a.m)
A, _, _ = assemble(cells, z, z, lambda X: np.ones(len(X), bool)); Ac = A.tocoo()
e = oa.tt_entries(cores, modes, Ac.row.astype(np.int64), Ac.col.astype(np.int64)) - Ac.data
scale = np.abs(Ac.data).max(); out['entry_err_max'] = float(np.abs(e).max()/scale)
M4 = 4**a.m; S, T_ = Ac.row // M4, Ac.col // M4
bad = np.abs(e) > 1e-6*scale; out['entries_bad_frac'] = float(bad.mean())
blk = {}
for s, t_, err in zip(S[bad], T_[bad], np.abs(e[bad])):
    blk[(int(s), int(t_))] = max(blk.get((int(s), int(t_)), 0.0), float(err/scale))
out['blocks_bad'] = len(blk)
print('entries: max err', out['entry_err_max'], 'bad entries', bad.sum(), 'bad blocks', len(blk), flush=True)
# categorise the bad blocks
geomT = {c*Q + qq: (T, k) for k, (c, qq, T) in enumerate(pieces)}
grp = {}
for (g, s, t), _ in tabs.items(): grp[(s, t)] = g
cat = {}
for (s, t_), err in blk.items():
    g = grp.get((s, t_), ('none',))
    k = geomT[s][1] if s in geomT else None
    key = (str(g[0]) if g else 'none', 'cut' if (k is not None and cut[k]) else 'uncut', 'proj>1e-6' if perr.get((g, s, t_), (0,))[0] > 1e-6 else 'proj ok')
    cat[str(key)] = cat.get(str(key), 0) + 1
out['bad_block_categories'] = cat
print('categories', json.dumps(cat), flush=True)
# worst blocks: local patch assembly
worst = sorted(blk.items(), key=lambda kv: -kv[1])[:a.top]; rep = []
for (s, t_), err in worst:
    if s not in geomT:
        rep.append(dict(s=s, t=t_, err=err, note='row slot without piece')); continue
    T, k = geomT[s]; hs = np.linalg.norm(T[0]-T[1])
    g = grp.get((s, t_))
    rep.append(dict(s=s, t=t_, err=err, group=str(g), cut=bool(cut[k]), proj_err=perr.get((g, s, t_), (None,))[0],
                    angles=[float(x) for x in np.sort(np.degrees([np.arccos(np.clip((T[(i+1) % 3]-T[i]) @ (T[(i+2) % 3]-T[i]) /
                            np.linalg.norm(T[(i+1) % 3]-T[i])/np.linalg.norm(T[(i+2) % 3]-T[i]), -1, 1)) for i in range(3)]))],
                    T=(T*8).round(5).tolist()))
out['worst'] = rep
with open(os.path.join(HERE, 'diag_op.jsonl'), 'a') as fh: fh.write(json.dumps(out) + '\n')
print(json.dumps({k: v for k, v in out.items() if k != 'worst'}), flush=True)
for r_ in rep[:10]: print(r_, flush=True)
