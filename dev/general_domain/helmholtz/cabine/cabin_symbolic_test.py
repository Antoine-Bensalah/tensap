"""Symbolic tables on the cabin (v3 quality mesh, 1 row, local l0): the case where the disk-trained offline basis left
a 35% projection residual (thread "Générer les tables par voie symbolique certifiée", 2026-11-26).
Compares, for the same cabin pieces:
  * tables: fitted generator (generator_explicit, TABLES=gen) vs symbolic (symbolic_tables, TABLES=symbolic);
  * offline bases: disk-trained (as r41_online before enrichment) vs symbolic (column spaces of the exact L_g, no
    training) -> projection residual of the cabin tables, per group;
  * optionally (--m ...) the full online assembly with the symbolic tables and basis (coarse='dag') and its ranks,
    to compare with r41_online.jsonl (enriched basis: max rank 1e-8 = 444 at m=8).
Leaves are read from qmesh_v3_cabin_r1.pkl when present (output of qmesh.mesh), otherwise recomputed.
Usage: python cabin_symbolic_test.py [--m 4 8]    Output: cabin_symbolic_test.jsonl"""
import argparse, json, os, sys, time, pickle, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np
import cabine_geom as cg, r41_mesh as rm
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge, symbolic_tables as st
os.chdir(cwd)
ap = argparse.ArgumentParser(); ap.add_argument('--m', type=int, nargs='*', default=[]); ap.add_argument('--rows', type=int, default=1)
a = ap.parse_args()


def proj_residuals(off, tabs):
    """max relative residual of the projection of every table on the offline basis of its group."""
    out = {}; missing = 0
    for (g, s, t), tab in tabs.items():
        if g not in off['basis']: out[str(g)] = float('inf'); continue
        keys, V = off['basis'][g]; ki = {k: i for i, k in enumerate(keys)}
        x = np.zeros(len(keys)); extra = 0.0
        for k, v in tab.items():
            if k in ki: x[ki[k]] = v
            else: extra += v*v; missing += 1
        c, *_ = np.linalg.lstsq(V.T, x, rcond=None)
        r = np.sqrt(np.sum((x - V.T @ c)**2) + extra)/max(np.sqrt(np.sum(x**2) + extra), 1e-300)
        gk = str(g[:2]) if g[0] == 'e' else str(g[:1])
        out[gk] = max(out.get(gk, 0.0), float(r))
    return out, missing


def compare(T1, T2):
    worst = {}
    for k, x in T1.items():
        y = T2[k]; keys = set(x) | set(y); n = max(abs(v) for v in x.values())
        gk = str(k[0][:2]) if k[0][0] == 'e' else str(k[0][:1])
        worst[gk] = max(worst.get(gk, 0.0), max(abs(x.get(q, 0.0) - y.get(q, 0.0)) for q in keys)/n)
    return worst, len(set(T1) ^ set(T2))


polys, meta = cg.cabin_coarse(nrow=a.rows, pitch=cg.PITCH)
geo = rm.Geometry(polys, (8.0, 8.0)); lev = rm.object_levels(geo)
pk = os.path.join(HERE, f'qmesh_v3_cabin_r{a.rows}.pkl')
t0 = time.time()
if os.path.exists(pk): leaves = pickle.load(open(pk, 'rb'))[0]
else:
    import qmesh as qm
    rm.SNAP = 0.0; leaves, _, _ = qm.mesh(geo, lev, quality=True)
l0 = max(l[1] for l in leaves)
c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)]
rec = dict(rows=a.rows, l0=l0, Q=Q, leaves=len(leaves), pieces=len(pieces), t_mesh=round(time.time()-t0, 1))
print('mesh', rec, flush=True)

os.chdir(POIS)
gm = ge.generator_model(); sm = st.symbolic_model()
t0 = time.time(); Tg, empty, nslot = ge.generate_tables(gm, pieces, Q, l0); rec['t_tables_gen'] = round(time.time()-t0, 1)
t0 = time.time(); Ts, _, _ = st.generate_tables_symbolic(sm, pieces, Q, l0); rec['t_tables_symbolic'] = round(time.time()-t0, 1)
rec['blocks'] = len(Ts); rec['sym_vs_gen'], rec['blocks_differing'] = compare(Tg, Ts)
print('tables', json.dumps({k: rec[k] for k in ('t_tables_gen', 't_tables_symbolic', 'blocks', 'sym_vs_gen', 'blocks_differing')}), flush=True)
# disk-trained basis (as r41_online before the enrichment)
train_tabs = {}
for sh, l in [('disk256', 4), ('disk256', 5)]:
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    train_tabs.update({(g, (sh, l, s), t): v for (g, s, t), v in tb.items()})
off_disk = oa.offline(train_tabs)
off_sym = oa.offline(st.offline_tables(sm))
rec['proj_disk_basis'], rec['missing_keys_disk'] = proj_residuals(off_disk, Ts)
rec['proj_symbolic_basis'], rec['missing_keys_symbolic'] = proj_residuals(off_sym, Ts)
rec['terms_disk'], rec['terms_symbolic'] = off_disk['R'], off_sym['R']
print('projection', json.dumps({k: rec[k] for k in ('proj_disk_basis', 'proj_symbolic_basis', 'missing_keys_disk', 'missing_keys_symbolic', 'terms_disk', 'terms_symbolic')}), flush=True)
for m in a.m:
    ftt, finf = oa.fine_tt(off_sym, m)
    t0 = time.time(); cores, inf = oa.online(off_sym, ftt, Ts, empty, nslot, l0, Q, m, coarse='dag'); t_on = time.time()-t0
    cr = oa.round_tail(cores, 1e-8); cr4 = oa.round_tail(cores, 1e-4)
    rr = dict(m=m, t_online=round(t_on, 1), max_rank_exact=max(c.shape[3] for c in cores),
              max_rank_1e8=max(c.shape[3] for c in cr), max_rank_1e4=max(c.shape[3] for c in cr4),
              ranks_1e8=[1] + [c.shape[3] for c in cr], proj_err_online=inf.get('proj_err'))
    rec.setdefault('online', []).append(rr); print('online', json.dumps(rr), flush=True)
os.chdir(cwd)
with open(os.path.join(HERE, 'cabin_symbolic_test.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
