"""Mask of the fluid region (cell centroid outside D) on the hierarchical triangle lattice (box = T0 u T1,
red refinement, path index) vs the quad grid in Morton order: TT ranks / parameters and geometric error.
Usage: python mask_tri_vs_quad.py  -> results/mask_tri_vs_quad.jsonl"""
import os, json, numpy as np, shapely
os.environ.setdefault('STAR_C', '0.52,0.53')
from shapely.geometry import Polygon
import shapes
from box_automaton import box_lattice
from ttsparse import tt_svd_vector
def params(c): return int(sum(x.size for x in c))
def morton_centroids(L):
    n = 4**L; idx = np.arange(n); a = np.zeros(n, int); b = np.zeros(n, int)
    for k in range(L):
        d = (idx >> (2*(L-1-k))) & 3; a = 2*a + (d >> 1); b = 2*b + (d & 1)
    return (np.stack([a, b], 1) + 0.5)/2**L
def tri_centroids(L):
    o, v, _ = box_lattice(L); return (v + o[:, None]/3.0)/2**L
out = open('results/mask_tri_vs_quad.jsonl', 'a')
for shp in ['disk1024', 'cstar1024']:
    D = Polygon(shapes.get(shp))
    for L in range(5, 11):
        for kind, X, modes in [('quad', morton_centroids(L), [4]*L), ('tri', tri_centroids(L), [2] + [4]*L)]:
            chi = (~shapely.contains_xy(D, X[:, 0], X[:, 1])).astype(float)
            area_err = abs((1 - chi.mean()) - D.area)          # each cell has area 1/ncells
            g = np.exp(X[:, 0])*np.sin(3*X[:, 1])*chi
            rec = dict(shape=shp, kind=kind, L=L, cells=len(chi), area_err=area_err)
            for nm, vec in [('mask', chi), ('gmask', g)]:
                for tol in [1e-2, 1e-3]:
                    c = tt_svd_vector(vec, modes, tol)
                    rec[f'{nm}_r{tol}'] = max(x.shape[2] for x in c); rec[f'{nm}_p{tol}'] = params(c)
            print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + '\n')
