"""Conditioning of the boundary band alone (boundary pieces + delta layers, Dirichlet truncation as in dd_sparse):
kappa(C A_band) for C = Jacobi and C = hierarchical P1 BPX restricted to the band (fine levels of the pieces,
global hats across pieces, vertices on the band boundary removed). Usage: GEOM=medium python band_kappa.py m1 m2 .."""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); POIS = os.path.join(HERE, '..', '..', 'poisson')
sys.path.insert(0, HERE); sys.path.insert(0, POIS)
import types
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None, unary_union=None, MultiPolygon=None, distance=None, points=None))
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import bpx_hier_sparse as bh, dd_sparse as dd
cwd = os.getcwd(); os.chdir(POIS)
import structtri
from fvdiamond import assemble
from bpx_sparse import pcg_kappa
os.chdir(cwd)
GEOM = os.environ.get('GEOM', 'medium'); delta = int(os.environ.get('DELTA', '2')); w = float(os.environ.get('W', '0.05'))
polys = bh.geometry(GEOM); geo, pieces, Q, l0 = bh.mesh(polys, 'q')
reg = dd.classify(pieces, Q, l0); Adj = dd.piece_adjacency(pieces); band = dd.grow(~reg, Adj, delta)
bp = [pieces[k] for k in np.nonzero(band)[0]]
print(f'{GEOM}: {len(pieces)} pieces, band {len(bp)} pieces', flush=True)
z = lambda X: np.zeros(len(X))
for m in [int(x) for x in sys.argv[1:]]:
    cells = structtri.cells(pieces, Q, l0, m); gid = cells['gid']
    A, _, _ = assemble(cells, z, z, lambda X: np.ones(len(X), bool)); A = A.tocsr()[gid][:, gid]
    M4 = 4**m; idx = np.nonzero(band[np.repeat(np.arange(len(pieces)), M4)])[0]
    Ab = A[idx][:, idx]; As = (0.5*(Ab + Ab.T)).tocsr()
    cen = cells['corners'][idx, :3].mean(1); cbp = [cen[k*M4:(k+1)*M4] for k in range(len(bp))]
    Ql = bh.piece_levels(bp, m, cbp)
    rng = np.random.default_rng(0); b = rng.standard_normal(As.shape[0]); Dinv = 1/As.diagonal()
    rec = dict(geom=GEOM, m=m, band_cells=len(idx), delta=delta)
    lo = spla.eigsh(As, 1, which='SA', return_eigenvectors=False)[0]; rec['As_min_eig'] = float(lo)
    rec['jac_gmres'], _ = dd.gmres_count(Ab, lambda r: (1/Ab.diagonal())*r, b, maxiter=10)
    rec['bpx_gmres'], _ = dd.gmres_count(Ab, lambda r: (1/Ab.diagonal())*r + w*sum(P @ (P.T @ r) for P in Ql), b, maxiter=10)
    rec['jac_its'], rec['jac_kappa'] = pcg_kappa(As, lambda r: Dinv*r, b, tol=1e-8, maxit=4000)
    rec['bpx_its'], rec['bpx_kappa'] = pcg_kappa(As, lambda r: Dinv*r + w*sum(P @ (P.T @ r) for P in Ql), b, tol=1e-8, maxit=4000)
    # band-level coarse hats: P1 hats of the box lattice at levels 1..l0, restricted to the band cells
    Qb = bh.box_levels(cen, l0, lambda xy: geo.in_air(xy*8.0))
    rec['bpx_box_gmres'], _ = dd.gmres_count(Ab, lambda r: (1/Ab.diagonal())*r + w*sum(P @ (P.T @ r) for P in Ql + Qb), b, maxiter=10)
    rec['bpx_box_its'], rec['bpx_box_kappa'] = pcg_kappa(As, lambda r: Dinv*r + w*sum(P @ (P.T @ r) for P in Ql + Qb), b, tol=1e-8, maxit=4000)
    print(json.dumps(rec), flush=True)
    with open(os.path.join(HERE, 'band_kappa.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
