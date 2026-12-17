"""coarse_dag.online_dag vs online_assembly.online (sparse TT-SVD) on the curved star, l0 = 4, m = 4."""
import pickle, time, numpy as np, structtri
import online_assembly as oa, generator_explicit as ge, coarse_dag as cd
from fvdiamond import assemble
d = pickle.load(open('results/offline_gen_disk2564_disk2565_bigdisk2564_bigdisk2565.pkl', 'rb'))
off, ftt = d['off'], d['ftt'][4]; gm = ge.generator_model()
for shape, l0 in [('cstar256', 4), ('cstar256', 5)]:
    pieces, Q, onwall = oa.geometry(shape, l0); tabs, empty, nslot = ge.generate_tables(gm, pieces, Q, l0)
    t = time.time(); c1, i1 = oa.online(off, ftt, tabs, empty, nslot, l0, Q, 4); t1 = time.time() - t
    t = time.time(); c2, i2 = cd.online_dag(off, ftt, tabs, empty, nslot, l0, Q, 4, verbose=True); t2 = time.time() - t
    modes = [2] + [4]*l0 + [Q] + [4]*4
    cells = structtri.cells(pieces, Q, l0, 4); z = lambda Y: np.zeros(len(Y))
    A, _, _ = assemble(cells, z, z, onwall); A = A.tocoo()
    rng = np.random.default_rng(0); sel = rng.choice(A.nnz, 30000, replace=False)
    I, J = A.row[sel].astype(np.int64), A.col[sel].astype(np.int64); sc = np.abs(A.data).max()
    e1 = np.abs(oa.tt_entries(c1, modes, I, J) - A.data[sel]).max()/sc; e2 = np.abs(oa.tt_entries(c2, modes, I, J) - A.data[sel]).max()/sc
    r1 = max(c.shape[3] for c in oa.round_tail(c1, 1e-8)); r2 = max(c.shape[3] for c in oa.round_tail(c2, 1e-8))
    print(shape, l0, f'sparse: {t1:.1f}s err {e1:.2e} rank {r1} | dag: {t2:.1f}s err {e2:.2e} rank {r2}', i2['dag_nodes'], i2['coarse_ranks'], flush=True)
