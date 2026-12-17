"""R4.1 through the offline/online assembly (poisson/online_assembly.py + generator_explicit.py, used read-only):
TT rank of the diamond operator on the cabin, one l0 per object (local) vs a global l0.

The cabin is scaled into the unit square (box 8 m x 8 m, upper half empty) so that the two root triangles are those
of structtri. Leaves of the local tree are extended down to the deepest leaf level l0 (uncut leaves -> standard
sub-triangles, cut leaves -> red refinement of their pieces), which gives the conforming single-l0 piece list
(c, q, T) expected by the online assembly. Usage:
    PYTHONPATH=<shapely> python r41_online.py --mode local|global --rows 1 2 --m 4 8 12 15 [--geom coarse|full]"""
import argparse, json, os, sys, time, types, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np
import cabine_geom as cg, r41_mesh as rm
cwd = os.getcwd(); os.chdir(POIS)                    # online_assembly / generator read results/ relatively
import online_assembly as oa, generator_explicit as ge
os.chdir(cwd)

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='local'); ap.add_argument('--rows', type=int, nargs='+', default=[1])
ap.add_argument('--m', type=int, nargs='+', default=[4, 8]); ap.add_argument('--geom', default='coarse')
ap.add_argument('--pitch', type=float, default=cg.PITCH); ap.add_argument('--snap', type=float, default=0.0); ap.add_argument('--nodesnap', type=float, default=0.0); ap.add_argument('--check', type=int, default=0); ap.add_argument('--mesher', default='r41')
a = ap.parse_args()


def angles(T):
    out = []
    for i in range(3):
        u, v = T[(i+1) % 3]-T[i], T[(i+2) % 3]-T[i]
        out.append(np.degrees(np.arccos(np.clip(u @ v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1))))
    return out


# offline part (geometry independent): training tables from the generator, as in online_assembly.__main__
os.chdir(POIS)
train = [tuple([x.split(':')[0], int(x.split(':')[1])]) for x in os.environ.get('TRAIN', 'disk256:4,disk256:5').split(',')]
gm = ge.generator_model(); train_tabs = {}
for sh, l in train:
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    train_tabs.update({(g, (sh, l, s), t): v for (g, s, t), v in tb.items()})
os.chdir(cwd)
disk_tabs = dict(train_tabs)
rm.SNAP = a.snap
for rows in a.rows:
    polys, meta = (cg.cabin_coarse(nrow=rows, pitch=a.pitch) if a.geom == 'coarse' else cg.cabin(nrow=rows, pitch=a.pitch))
    geo = rm.Geometry(polys, (8.0, 8.0)); lev = rm.object_levels(geo)   # box 8 m x 8 m, scaled to the unit square below
    need = lev if a.mode == 'local' else np.full_like(lev, lev.max())
    t0 = time.time(); nmoved = 0
    if a.mesher == 'q':                                   # quality mesher (geometry exact, rm.SNAP must be 0)
        import qmesh as qm
        rm.SNAP = 0.0; leaves, _, qinfo = qm.mesh(geo, need, quality=True); nmoved = qinfo['nmoved']
    else:
        leaves = rm.conforming_tree(geo, need, m_check=int(need.max()) + 1)
    l0 = max(l[1] for l in leaves)
    if a.nodesnap > 0 and a.mesher != 'q':
        leaves, nmoved = rm.snap_nodes(geo, leaves, a.nodesnap)
    c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0)
    Q = int(q.max()) + 1
    pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)]
    ang = np.array([angles(T) for _, _, T in pieces])
    t_mesh = time.time() - t0
    t0 = time.time(); tabs, empty, nslot = ge.generate_tables(gm, pieces, Q, l0); t_tab = time.time() - t0
    # offline basis enriched with this geometry's generated tables (disk-only bases miss some edge groups)
    train_tabs = dict(disk_tabs); train_tabs.update({(g, ('cabin', s), t): v for (g, s, t), v in tabs.items()})
    os.chdir(POIS); t0 = time.time(); off = oa.offline(train_tabs); t_off = time.time() - t0; os.chdir(cwd)
    ftts = {}
    for m in a.m:
        rec = dict(mesher=a.mesher, mode=a.mode, geom=a.geom, snap=a.snap, nodesnap=a.nodesnap, nmoved=nmoved, rows=rows, pitch=a.pitch, l0=l0, Q=Q, m=m, leaves=len(leaves),
                   pieces=len(pieces), min_angle=float(ang.min()), max_angle=float(ang.max()),
                   frac_bad_angles=float(np.mean((ang.min(1) < 15) | (ang.max(1) > 148))),
                   t_mesh=round(t_mesh, 1), t_tables=round(t_tab, 1), t_offline=round(t_off, 1))
        if m not in ftts:
            os.chdir(POIS); ftts[m] = oa.fine_tt(off, m); os.chdir(cwd)
        ftt, finf = ftts[m]
        t0 = time.time(); cores, inf = oa.online(off, ftt, tabs, empty, nslot, l0, Q, m, coarse='dag'); rec['t_online'] = round(time.time()-t0, 1)
        cr = oa.round_tail(cores, 1e-8); cr4 = oa.round_tail(cores, 1e-4)
        rec.update(max_rank_exact=max(c.shape[3] for c in cores), max_rank_1e8=max(c.shape[3] for c in cr),
                   max_rank_1e4=max(c.shape[3] for c in cr4), ranks_1e8=[1] + [c.shape[3] for c in cr])
        if m <= a.check:                               # sparse check of a sample of entries (small m only)
            import structtri, scipy.sparse as sp
            from fvdiamond import assemble
            cells = structtri.cells(pieces, Q, l0, m); z = lambda Y: np.zeros(len(Y))
            A, _, _ = assemble(cells, z, z, lambda Y: np.ones(len(Y), bool)); A = A.tocoo()
            modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m
            rng = np.random.default_rng(0); sel = rng.choice(A.nnz, min(20000, A.nnz), replace=False)
            e = oa.tt_entries(cores, modes, A.row[sel].astype(np.int64), A.col[sel].astype(np.int64))
            rec['max_entry_err_rel'] = float(np.max(np.abs(e - A.data[sel]))/np.abs(A.data).max())
        print(json.dumps({k: v for k, v in rec.items() if k != 'ranks_1e8'}), flush=True)
        with open(os.path.join(HERE, 'r41_online.jsonl'), 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
