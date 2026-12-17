"""DOLFINx reference runs: convergence series (smooth + capacity) and a very fine capacity reference,
evaluated at the FV cell centroids (octree+psi_c, l0=3,4) and on Morton grids for rank comparisons."""
import numpy as np, json, time, warnings; warnings.filterwarnings('ignore')
from matplotlib.path import Path
from dolfinx_ref import make_mesh, solve, evaluate, P
from mesh2 import build_mesh
from fvdiamond import build_cells
log = open('results/dolfinx_series.jsonl', 'a')
def rec(d): print(json.dumps(d), flush=True); log.write(json.dumps(d)+'\n'); log.flush()
# 3) very fine reference: P3, graded
best = None
for h, ht in [(0.005, 1e-7)]:
    t = time.time(); msh = make_mesh(h, ht, r_grad=0.15); uh, o = solve(msh, 'capacity', 3)
    rec(dict(problem='capacity', mesh='reference', deg=3, h=h, h_tip=ht, **o, t=time.time()-t)); best = (uh, o)
uh, o = best
np.savez('results/ref_capacity.npz', capacity=o['capacity'], ndofs=o['ndofs'])
for l0, Ls in [(3, range(10, 11)), (4, range(7, 11))]:
    mesh = build_mesh(P, l0)
    for L in Ls:
        C4 = build_cells(P, l0, L-l0, mesh)['corners']; x, y = C4[..., 0], C4[..., 1]
        xs, ys = np.roll(x, -1, 1), np.roll(y, -1, 1); cr = x*ys-xs*y; ar = 0.5*cr.sum(1)
        cen = np.stack([((x+xs)*cr).sum(1), ((y+ys)*cr).sum(1)], 1)/(6*ar[:, None])
        t = time.time(); u = evaluate(uh, cen); np.savez(f'results/ref_capacity_at_l0{l0}_L{L}.npz', u=u)
        print('eval', l0, L, len(cen), f'{time.time()-t:.0f}s', flush=True)
# Morton grids (u = 1 inside D: continuous extension), for rank comparison
inside_path = Path(P)
for L in range(6, 12):
    N = 2**L; s = (np.arange(N)+0.5)/N; X, Y = np.meshgrid(s, s, indexing='ij'); pts = np.c_[X.ravel(), Y.ravel()]
    ins = inside_path.contains_points(pts); u = np.ones(len(pts)); t = time.time()
    # points in the fluid but within a cell straddling the wall may fall outside the FE mesh only if inside D
    u[~ins] = evaluate(uh, pts[~ins])
    np.savez(f'results/ref_capacity_morton_L{L}.npz', u=u.reshape(N, N), inside=ins.reshape(N, N))
    print('morton', L, f'{time.time()-t:.0f}s', flush=True)
