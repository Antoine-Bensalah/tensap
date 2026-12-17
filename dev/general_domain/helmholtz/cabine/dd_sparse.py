"""Domain decomposition prototype (sparse, before TT): regular part / boundary part of a hierarchical triangulation.
  Omega_reg : pieces that are exactly the lattice triangle of their slot (q = 0, undeformed): one automaton in TT
  Omega_bord: the other pieces (cut, snapped, deformed)
Overlap: delta layers of pieces (vertex adjacency) added to each side. Preconditioners for GMRES on A x = b:
  ras  : restricted additive Schwarz   M^-1 = sum_i R~_i^T A_i^-1 R_i
  mult : multiplicative Schwarz (one sweep reg -> bord), applied as a preconditioner
Local solves exact (sparse LU) here; in the TT version, A_reg^-1 is AMEn on the box automaton with the mask and
A_bord^-1 is a set of small local problems. Iterations against m (fine levels) and delta.
Usage: python dd_sparse.py m1 m2 ... [env GEOM=small|cabin, DELTA=1,2, KAPPA2=0 (Helmholtz k^2, Robin later)]"""
import os, sys, time, json, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import bpx_hier_sparse as bh, r41_mesh as rm, leaf_tree as lt
cwd = os.getcwd(); os.chdir(POIS)
import structtri
from fvdiamond import assemble
os.chdir(cwd)


def classify(pieces, Q, l0):
    """True for regular pieces (exactly the lattice triangle of their slot, q = 0)."""
    roots = [np.asarray(T, float)/8.0 for T in lt.roots((8.0, 8.0))]
    lat = np.concatenate([rm.refine_tri(R, l0) for R in roots])
    reg = np.array([q == 0 and np.allclose(T, lat[c], atol=1e-12) for c, q, T in pieces])
    return reg


def piece_adjacency(pieces):
    kv = lambda x: (round(x[0]*2**32), round(x[1]*2**32)); fan = {}
    for k, (_, _, T) in enumerate(pieces):
        for i in range(3): fan.setdefault(kv(T[i]), set()).add(k)
    rows, cols = [], []
    for s in fan.values():
        s = list(s); rows += [a for a in s for b in s]; cols += [b for a in s for b in s]
    n = len(pieces); return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).astype(bool).astype(float)


def grow(mask, Adj, delta):
    m_ = mask.astype(float)
    for _ in range(delta): m_ = (Adj @ m_ > 0).astype(float)
    return m_ > 0


def gmres_count(A, M, b, tol=1e-8, maxiter=int(os.environ.get('MAXIT', '500'))):
    n = [0]
    x, info = spla.gmres(A, b, M=spla.LinearOperator(A.shape, matvec=M), rtol=tol, restart=200, maxiter=maxiter,
                         callback=lambda _: n.__setitem__(0, n[0] + 1), callback_type='pr_norm')
    if info: print('   gmres not converged: true rel res', np.linalg.norm(b - A @ x)/np.linalg.norm(b), flush=True)
    return n[0] if not info else -n[0], x


if __name__ == '__main__':
    ms = [int(x) for x in sys.argv[1:]]; GEOM = os.environ.get('GEOM', 'small')
    deltas = [int(x) for x in os.environ.get('DELTA', '1,2').split(',')]; k2 = float(os.environ.get('KAPPA2', '0'))
    polys = bh.geometry(GEOM); geo, pieces, Q, l0 = bh.mesh(polys, 'q')
    reg = classify(pieces, Q, l0); Adj = piece_adjacency(pieces)
    print(f'{GEOM}: {len(pieces)} pieces, {reg.sum()} regular, {(~reg).sum()} boundary, l0={l0}', flush=True)
    z = lambda X: np.zeros(len(X))
    for m in ms:
        cells = structtri.cells(pieces, Q, l0, m); gid = cells['gid']
        A, b, g = assemble(cells, lambda X: np.ones(len(X)), z, lambda X: np.ones(len(X), bool)); A = A.tocsr()[gid][:, gid]
        if k2:
            area = 0.5*np.abs(np.cross(cells['corners'][:, 1]-cells['corners'][:, 0], cells['corners'][:, 2]-cells['corners'][:, 0]))
            A = (A - k2*sp.diags(area)).tocsr()
        b = b[gid]; M4 = 4**m; piece_of = np.repeat(np.arange(len(pieces)), M4)
        rec = dict(geom=GEOM, m=m, cells=A.shape[0], n_reg=int(reg.sum()), n_bord=int((~reg).sum()), k2=k2)
        t = time.time()
        if not os.environ.get('SKIPBASE'):
            it0, _ = gmres_count(A, lambda r: r, b, maxiter=40); rec['none_its'] = it0
            Dinv = 1.0/A.diagonal(); rec['jac_its'], _ = gmres_count(A, lambda r: Dinv*r, b, maxiter=40)
        for d in deltas:
            sub = []
            for core in (reg, ~reg):
                ext = grow(core, Adj, d)
                idx = np.nonzero(ext[piece_of])[0]; own = np.nonzero(core[piece_of])[0]
                lu = spla.splu(A[idx][:, idx].tocsc()); keep = np.isin(idx, own)
                sub.append((idx, lu, keep))
            rec[f'size_reg_d{d}'] = len(sub[0][0]); rec[f'size_bord_d{d}'] = len(sub[1][0])

            def ras(r, sub=sub):
                y = np.zeros(len(r))
                for idx, lu, keep in sub:
                    v = lu.solve(r[idx]); y[idx[keep]] += v[keep]
                return y

            def mult(r, sub=sub):
                y = np.zeros(len(r))
                for idx, lu, keep in sub:
                    res = r - A @ y; v = lu.solve(res[idx]); y[idx] += v
                return y
            rec[f'ras_d{d}'], x = gmres_count(A, ras, b); rec[f'mult_d{d}'], _ = gmres_count(A, mult, b)
        if os.environ.get('BOX', '1') == '1':                      # fictitious box solver for the regular part
            import leaf_tree as lt_
            roots = [np.asarray(T, float)/8.0 for T in lt_.roots((8.0, 8.0))]
            lat = np.concatenate([rm.refine_tri(R, l0) for R in roots])
            bpieces = [(c, 0, lat[c]) for c in range(len(lat))]
            bcells = structtri.cells(bpieces, 1, l0, m)
            Ab, _, _ = assemble(bcells, z, z, lambda X: np.ones(len(X), bool)); Ab = Ab.tocsr()
            if k2:
                ar = 0.5*np.abs(np.cross(bcells['corners'][:, 1]-bcells['corners'][:, 0], bcells['corners'][:, 2]-bcells['corners'][:, 0]))
                Ab = (Ab - k2*sp.diags(ar)).tocsr()
            lub = spla.splu(Ab.tocsc())
            # regular cells of our system <-> box cells (slot c, same fine digits)
            regcells = np.nonzero(reg[piece_of])[0]
            cpc = np.array([c for c, q, T in pieces]); boxidx = cpc[piece_of[regcells]]*M4 + (regcells % M4)
            for d in deltas:
                ext = grow(~reg, Adj, d); idx = np.nonzero(ext[piece_of])[0]; lu2 = spla.splu(A[idx][:, idx].tocsc())
                own2 = np.isin(idx, np.nonzero((~reg)[piece_of])[0])
                def box_ras(r, idx=idx, lu2=lu2, own2=own2):
                    y = np.zeros(len(r)); rb = np.zeros(Ab.shape[0]); rb[boxidx] = r[regcells]
                    y[regcells] = lub.solve(rb)[boxidx]
                    v = lu2.solve(r[idx]); y[idx[own2]] += v[own2]; return y
                def box_mult(r, idx=idx, lu2=lu2):
                    y = np.zeros(len(r)); rb = np.zeros(Ab.shape[0]); rb[boxidx] = r[regcells]
                    y[regcells] = lub.solve(rb)[boxidx]
                    res = r - A @ y; y[idx] += lu2.solve(res[idx]); return y
                rec[f'boxras_d{d}'], _ = gmres_count(A, box_ras, b); rec[f'boxmult_d{d}'], _ = gmres_count(A, box_mult, b)
            # two-level variant: global box solve + many small local patch solves (one per boundary piece, RAS)
            if os.environ.get('PATCH', '1') == '1':
                pd = int(os.environ.get('PATCHDELTA', '1')); patches = []
                cells_of = lambda k: np.arange(k*M4, (k+1)*M4)
                for k in np.nonzero(~reg)[0]:
                    e = np.zeros(len(pieces), bool); e[k] = True; e = grow(e, Adj, pd)
                    idx = np.concatenate([cells_of(j) for j in np.nonzero(e)[0]])
                    patches.append((idx, spla.splu(A[idx][:, idx].tocsc()), np.isin(idx, cells_of(k))))
                def patch_mult(r):
                    y = np.zeros(len(r)); rb = np.zeros(Ab.shape[0]); rb[boxidx] = r[regcells]
                    y[regcells] = lub.solve(rb)[boxidx]
                    res = r - A @ y
                    for idx, lu_, own in patches:
                        v = lu_.solve(res[idx]); y[idx[own]] += v[own]
                    return y
                def patch_sym(r):                                   # box, patches, box again
                    y = patch_mult(r); res = r - A @ y; rb = np.zeros(Ab.shape[0]); rb[boxidx] = res[regcells]
                    y[regcells] += lub.solve(rb)[boxidx]; return y
                rec[f'boxpatch_pd{pd}'], _ = gmres_count(A, patch_mult, b); rec[f'boxpatch_sym_pd{pd}'], _ = gmres_count(A, patch_sym, b)
        rec['t'] = time.time() - t
        print(json.dumps(rec), flush=True)
        with open(os.path.join(HERE, 'dd_sparse.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
