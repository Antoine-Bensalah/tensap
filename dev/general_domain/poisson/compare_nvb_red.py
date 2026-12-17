"""Red refinement (base 4) vs newest-vertex bisection (base 2) on the same Poisson problems as test_stuffing.py
(u = exp(x) sin(3y), Dirichlet on box and wall). For each: L2 error, stencil (nnz per row), operator TT ranks at 1e-4
and 1e-8, solution rank at 1e-5, number of similarity classes of the fine cells. Red ranks are given both with
quaternary modes and with the same binary modes as NVB (every base-4 digit split into 2 bits).
Usage: python compare_nvb_red.py <box|shape> <l0> <m...>  -> results/compare_nvb_red.jsonl"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, shapely, scipy.sparse.linalg as spla
from shapely.geometry import Polygon
os.environ.setdefault('STAR_C', '0.52,0.53')
import shapes, structtri, nvbtri, redsfc
from redtri import red_refine
from fvdiamond import assemble
from ttsparse import compress, tt_svd_vector

shape, l0 = sys.argv[1], int(sys.argv[2]); h0 = 2.0**-l0
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
if shape == 'box':
    onwall = lambda X: np.zeros(len(X), bool)
    red = ([(c, 0, T) for c, T in enumerate(np.concatenate([red_refine(r, l0) for r in nvbtri.ROOTS]))], 1, dict(Q=1))
    nvb = nvbtri.box(l0)
    sfc = redsfc.box(l0)
else:
    P = shapes.get(shape); Dl = Polygon(P).exterior
    onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 0.3*h0
    red = structtri.build_stuffing(P, l0, 0.4)
    nvb = nvbtri.build_stuffing(P, l0, 0.4)
    sfc = redsfc.build_stuffing(P, l0, 0.4)


def sim_classes(F):
    """similarity classes (rotation/reflection/scaling) of the fine triangles, by sorted normalised edge lengths."""
    L = np.sort(np.linalg.norm(F[:, [1, 2, 0]] - F, axis=2), 1); L /= L[:, -1:]
    return len(np.unique(np.round(L, 6), axis=0))


for m in map(int, sys.argv[3:]):
    for scheme, (pieces, Q, info) in [x for x in [('red', red), ('nvb', nvb), ('redsfc', sfc)] if x[0] in os.environ.get('SCHEMES', 'red,nvb').split(',')]:
        t0 = time.time()
        cells = dict(red=structtri.cells, nvb=nvbtri.cells, redsfc=redsfc.cells)[scheme](pieces, Q, l0, m)
        A, b, geo = assemble(cells, f, g, onwall); ar = geo['area']
        u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen'])
        Ac = geo['Acell'].tocsr(); Ac.data[np.abs(Ac.data) < 1e-12*np.abs(Ac.data).max()] = 0; Ac.eliminate_zeros(); nr = np.diff(Ac.indptr)
        fine = np.concatenate([c[:, :3] for c in cells['fine']]) if 'fine' in cells else cells['corners'][:, :3]
        rec = dict(shape=shape, l0=l0, m=m, scheme=scheme, Q=Q, pieces=len(pieces), cells=len(u),
                   L2=float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2))),
                   nnz_row_mean=float(nr.mean()), nnz_row_max=int(nr.max()),
                   nnz_row_median=float(np.median(nr)), classes=sim_classes(fine))
        bmodes = nvbtri.binary_modes(l0, Q, m)
        mode_sets = [('bin', bmodes)] + ([('quat', cells['modes'])] if scheme != 'nvb' else [])
        xs = np.zeros(cells['N']); xs[cells['gid']] = u*np.sqrt(ar)
        for tag, md in mode_sets:
            for dl in [1e-4, 1e-8]:
                _, inf = compress(A, md, dl)
                rec[f'A_{tag}_{dl:g}'] = max(inf['ranks']); rec[f'Aranks_{tag}_{dl:g}'] = inf['ranks']
            xr = [c.shape[2] for c in tt_svd_vector(xs, md, 1e-5)]
            rec[f'x_{tag}_1e-05'] = max(xr); rec[f'xranks_{tag}_1e-05'] = [1] + xr
        rec['time'] = time.time() - t0
        print(json.dumps({k: v for k, v in rec.items() if 'ranks' not in k}), flush=True)
        with open('results/compare_nvb_red.jsonl', 'a') as fh: fh.write(json.dumps(rec) + '\n')
