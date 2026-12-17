"""TT rank of the diamond operator on the metamaterial test case, as a function of the patch size, through the
offline/online assembly (poisson/online_assembly.py + generator_explicit.py, read-only), as r41_online.py does for
the cabin.

Rank-study geometry: the online assembly works in the unit square (two root triangles), so the study uses the box
[0, 1]^2 with the SAME cell (resonator + square blocks, C4 rotations) at lattice unit u = 2^-8 (cell a = 1/16), an
n x n-cell patch with lower-left corner (0.25, 0.25), and optionally the three generic details (scaled). The test
geometry of meta_geom.py (box [0, 2] x [0, 1], u = 2^-9) differs only by one dyadic level and a wider air region.
Usage: python meta_rank.py --n 1 2 4 8 --m 4 [--details] [--check 3]"""
import argparse, json, os, sys, time, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, os.path.join(HERE, '..', 'cabine')); sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np, resource
MEM = lambda tag: print(f'[mem] {tag}: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB', flush=True)
import meta_mesh                                     # installs the strict cut test (leaf_tree) before r41/qmesh
import r41_mesh as rm, qmesh as qm, meta_geom as mg
cwd = os.getcwd(); os.chdir(POIS)
import online_assembly as oa, generator_explicit as ge
os.chdir(cwd)

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, nargs='+', default=[1, 2, 4, 8]); ap.add_argument('--m', type=int, nargs='+', default=[4])
ap.add_argument('--details', action='store_true'); ap.add_argument('--check', type=int, default=0)
ap.add_argument('--out', default='meta_rank.jsonl')
a = ap.parse_args()

LEV = int(os.environ.get('LEV', 8)); mg.U = 2.0**-LEV; mg.A_CELL = 16*mg.U


def study_geometry(n, details):
    outer = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    P, K = mg.patch_polys(n, n, 0.25, 0.25) if n > 0 else ([], [])
    D = []
    if details:                                       # same shapes as meta_geom.details (plate thicker), right part
        D = [mg.ngon(0.8637, 0.8029, 0.012, 3, 0.37), mg.ngon(0.9021, 0.1513, 0.010, 6, 0.11),
             mg.plate(0.8489, 0.4477, 0.05, 0.012, 0.52)]
    return [outer] + P + D, ['outer'] + K + ['detail']*len(D)


def angles(T):
    out = []
    for i in range(3):
        u, v = T[(i+1) % 3]-T[i], T[(i+2) % 3]-T[i]
        out.append(np.degrees(np.arccos(np.clip(u @ v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1))))
    return out


os.chdir(POIS)
train = [tuple([x.split(':')[0], int(x.split(':')[1])]) for x in os.environ.get('TRAIN', 'disk256:4,disk256:5').split(',')]
gm = ge.generator_model(); disk_tabs = {}
for sh, l in train:
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    disk_tabs.update({(g, (sh, l, s), t): v for (g, s, t), v in tb.items()})
os.chdir(cwd)
rm.SNAP = 0.0
for n in a.n:
    polys, kinds = study_geometry(n, a.details)
    geo = rm.Geometry(polys, (1.0, 1.0))
    need = np.full(len(polys), -1, int)
    for k, kd in enumerate(kinds):
        if kd in ('res', 'sq'): need[k] = LEV
    idx_d = [k for k, kd in enumerate(kinds) if kd == 'detail']
    if idx_d:
        ld = rm.object_levels(rm.Geometry([polys[0]] + [polys[k] for k in idx_d], (1.0, 1.0)))
        for j, k in enumerate(idx_d): need[k] = ld[j + 1]
    t0 = time.time(); leaves, _, qinfo = qm.mesh(geo, need, quality=True, verbose=False)
    l0 = max(L[1] for L in leaves)
    c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0)
    Q = int(q.max()) + 1
    pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)) for rr, ii, qq, T in zip(r, idx, q, c4)]
    ang = np.array([angles(T) for _, _, T in pieces]); t_mesh = time.time() - t0; MEM('mesh')
    t0 = time.time(); tabs, empty, nslot = ge.generate_tables(gm, pieces, Q, l0); t_tab = time.time() - t0; MEM('tables')
    train_tabs = dict(disk_tabs); train_tabs.update({(g, ('meta', s), t): v for (g, s, t), v in tabs.items()})
    os.chdir(POIS); t0 = time.time(); off = oa.offline(train_tabs); t_off = time.time() - t0; os.chdir(cwd); MEM('offline')
    for m in a.m:
        rec = dict(n=n, details=a.details, cells=n*n, resonators=sum(k == 'res' for k in kinds), l0=l0, Q=Q, m=m,
                   leaves=len(leaves), cut_leaves=int(sum(len(L[4]) > 0 for L in leaves)), pieces=len(pieces),
                   min_angle=float(ang.min()), max_angle=float(ang.max()), t_mesh=round(t_mesh, 1),
                   t_tables=round(t_tab, 1), t_offline=round(t_off, 1))
        os.chdir(POIS); ftt, finf = oa.fine_tt(off, m); os.chdir(cwd); MEM('fine')
        t0 = time.time(); cores, inf = oa.online(off, ftt, tabs, empty, nslot, l0, Q, m, coarse='dag'); rec['t_online'] = round(time.time()-t0, 1); MEM('online')
        cr = oa.round_tail(cores, 1e-8); cr4 = oa.round_tail(cores, 1e-4)
        rec.update(max_rank_exact=max(c.shape[3] for c in cores), max_rank_1e8=max(c.shape[3] for c in cr),
                   max_rank_1e4=max(c.shape[3] for c in cr4), ranks_1e8=[1] + [c.shape[3] for c in cr],
                   ranks_1e4=[1] + [c.shape[3] for c in cr4])
        if m <= a.check:
            import structtri
            from fvdiamond import assemble
            cells = structtri.cells(pieces, Q, l0, m); z = lambda Y: np.zeros(len(Y))
            A, _, _ = assemble(cells, z, z, lambda Y: np.ones(len(Y), bool)); A = A.tocoo()
            modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m
            rng = np.random.default_rng(0); sel = rng.choice(A.nnz, min(20000, A.nnz), replace=False)
            e = oa.tt_entries(cores, modes, A.row[sel].astype(np.int64), A.col[sel].astype(np.int64))
            rec['max_entry_err_rel'] = float(np.max(np.abs(e - A.data[sel]))/np.abs(A.data).max())
        print(json.dumps({k: v for k, v in rec.items() if not k.startswith('ranks')}), flush=True)
        with open(os.path.join(HERE, a.out), 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
