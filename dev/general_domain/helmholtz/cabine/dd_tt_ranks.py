"""TT ranks of the operators restricted to the regular part and to the boundary part (with delta layers of
overlap), assembled directly by the online assembly on the corresponding subset of blocks (the other slots carry
the identity), compared with the full operator. Usage: GEOM=cabin|medium python dd_tt_ranks.py m [delta]"""
import os, sys, time, json, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np
import bpx_hier_sparse as bh, dd_sparse as dd
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge
os.chdir(cwd)
m = int(sys.argv[1]); delta = int(sys.argv[2]) if len(sys.argv) > 2 else 2; GEOM = os.environ.get('GEOM', 'medium')
polys = bh.geometry(GEOM); geo, pieces, Q, l0 = bh.mesh(polys, 'q'); nslot = 2*4**l0*Q
reg = dd.classify(pieces, Q, l0); Adj = dd.piece_adjacency(pieces)
slot = np.array([c*Q + q for c, q, _ in pieces])
os.chdir(POIS); gm = ge.generator_model(); train = {}
for sh, l in [('disk256', 4), ('disk256', 5)]:
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    train.update({(g, (sh, l, s), t_): v for (g, s, t_), v in tb.items()})
os.chdir(cwd)
tabs, empty, _ = ge.generate_tables(gm, pieces, Q, l0)
train.update({(g, ('cabin', s), t_): v for (g, s, t_), v in tabs.items()})
os.chdir(POIS); off = oa.offline(train); ftt, _ = oa.fine_tt(off, m); os.chdir(cwd)
rec = dict(geom=GEOM, m=m, delta=delta, pieces=len(pieces), n_reg=int(reg.sum()))
for name, core in [('reg', reg), ('bord', ~reg)]:
    ext = dd.grow(core, Adj, delta); keep = set(slot[ext].tolist())
    sub = {k: v for k, v in tabs.items() if k[1] in keep and k[2] in keep}
    emp = sorted(set(range(nslot)) - keep)
    t = time.time(); cores, _ = oa.online(off, ftt, sub, emp, nslot, l0, Q, m, coarse='dag')
    cr = oa.round_tail(cores, 1e-8)
    rec[f'{name}_pieces'] = int(ext.sum()); rec[f'{name}_rank'] = max(c.shape[3] for c in cr)
    rec[f'{name}_ranks'] = [1] + [c.shape[3] for c in cr]; rec[f't_{name}'] = time.time() - t
    print(name, rec[f'{name}_pieces'], 'pieces, max rank', rec[f'{name}_rank'], rec[f'{name}_ranks'], flush=True)
with open(os.path.join(HERE, 'dd_tt_ranks.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
