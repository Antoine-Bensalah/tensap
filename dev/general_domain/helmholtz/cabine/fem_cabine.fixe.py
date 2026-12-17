"""FEM calibration on the simplified cabin: DOLFINx (complex PETSc) Lagrange Pp, MUMPS LU.

  -Lap u - k^2 u = f   in the air (fuselage interior minus the metal polygons)
  u = 0              on the metal (seats, legs, details, galley)
  du/dn - i k u = 0  on the fuselage wall (absorbing lining: makes the closed cavity well posed)
  f = Gaussian source of width sigma = lam/8 in the aisle (Wi-Fi access point)

Mesh (gmsh): size h = lam/n in the bulk, graded to h_min near the metal (distance field). Output (json line):
dofs, timings, peak memory, and the solution sampled at fixed probe points (npz) for error estimates against a
reference run. Usage: fem_cabine.py --lam 0.125 --n 10 --p 2 [--hmin 0.004] [--rows 7] [--tag name]"""
import argparse, json, os, resource, sys, time
import numpy as np
from mpi4py import MPI
import gmsh, ufl
from dolfinx import fem, geometry
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import LinearProblem
from petsc4py import PETSc

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cabine_geom as cg

ap = argparse.ArgumentParser()
ap.add_argument('--lam', type=float, default=0.125); ap.add_argument('--n', type=float, default=10)
ap.add_argument('--p', type=int, default=2); ap.add_argument('--hmin', type=float, default=0.004)
ap.add_argument('--rows', type=int, default=7); ap.add_argument('--tag', default='')
ap.add_argument('--nprobe', type=int, default=20000)
ap.add_argument('--save_field', action='store_true', help='save P1 interpolation of the field at the mesh vertices')
ap.add_argument('--hc', type=float, default=0.0, help='mesh size at metal corners (geometric grading), 0 = off')
ap.add_argument('--rc', type=float, default=0.02, help='radius of the corner grading')
a = ap.parse_args()
k = 2*np.pi/a.lam; h = a.lam/a.n
rec = dict(lam=a.lam, k=k, n=a.n, p=a.p, h=h, hmin=a.hmin, hc=a.hc, rows=a.rows, L_over_lam=cg.CAB['L']/a.lam)


def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r/1e9 if sys.platform == 'darwin' else r/1e6


# ---------------------------------------------------------------- geometry and mesh
t0 = time.time()
polys, meta = cg.cabin(delta=1e-3, nrow=a.rows)
gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0); gmsh.model.add('cabin')
occ = gmsh.model.occ


def surf(P):
    pts = [occ.addPoint(x, y, 0) for x, y in P]
    ln = [occ.addLine(pts[i], pts[(i+1) % len(pts)]) for i in range(len(pts))]
    return occ.addPlaneSurface([occ.addCurveLoop(ln)])


outer = surf(polys[0]); holes = [surf(P) for P in polys[1:]]
out, _ = occ.cut([(2, outer)], [(2, s) for s in holes]); occ.synchronize()
air = [s[1] for s in out]
gmsh.model.addPhysicalGroup(2, air, 1)
bnd = [b[1] for b in gmsh.model.getBoundary([(2, s) for s in air], oriented=False)]
# fuselage curves: those whose midpoint lies on the outer polygon (distance ~ 0)
P0 = polys[0]


def dist_to_poly(x, P):
    A, B = P, np.roll(P, -1, 0); d = B - A; t = np.clip(((x - A)*d).sum(1)/(d*d).sum(1), 0, 1)
    return np.min(np.linalg.norm(A + t[:, None]*d - x, axis=1))


fus, metal = [], []
for c in bnd:
    lo, hi = gmsh.model.getParametrizationBounds(1, c)
    x = np.array(gmsh.model.getValue(1, c, [0.5*(lo[0]+hi[0])])[:2])
    (fus if dist_to_poly(x, P0) < 1e-6 else metal).append(c)
gmsh.model.addPhysicalGroup(1, fus, 2); gmsh.model.addPhysicalGroup(1, metal, 3)
fd = gmsh.model.mesh.field
d = fd.add('Distance'); fd.setNumbers(d, 'CurvesList', metal); fd.setNumber(d, 'Sampling', 200)
th = fd.add('Threshold'); fd.setNumber(th, 'InField', d)
fd.setNumber(th, 'SizeMin', min(a.hmin, h)); fd.setNumber(th, 'SizeMax', h)
fd.setNumber(th, 'DistMin', 0.0); fd.setNumber(th, 'DistMax', max(4*h, 0.05))
if a.hc > 0:   # corner grading: size hc at the metal polygon vertices, growing linearly to hmin over rc
    cpts = [t for (dim, t) in gmsh.model.getBoundary([(1, c) for c in metal], combined=False, oriented=False)]
    dp = fd.add('Distance'); fd.setNumbers(dp, 'PointsList', sorted(set(cpts)))
    tc = fd.add('Threshold'); fd.setNumber(tc, 'InField', dp)
    fd.setNumber(tc, 'SizeMin', a.hc); fd.setNumber(tc, 'SizeMax', h)
    fd.setNumber(tc, 'DistMin', 0.0); fd.setNumber(tc, 'DistMax', a.rc*h/max(a.hmin, 1e-9))
    mn = fd.add('Min'); fd.setNumbers(mn, 'FieldsList', [th, tc]); fd.setAsBackgroundMesh(mn)
else:
    fd.setAsBackgroundMesh(th)
for opt in ('Mesh.MeshSizeExtendFromBoundary', 'Mesh.MeshSizeFromPoints', 'Mesh.MeshSizeFromCurvature'):
    gmsh.option.setNumber(opt, 0)
gmsh.option.setNumber('Mesh.Algorithm', 6)
gmsh.model.mesh.generate(2)
md = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2); msh, ft = md.mesh, md.facet_tags
gmsh.finalize()
rec['t_mesh'] = round(time.time()-t0, 1); rec['cells'] = int(msh.topology.index_map(2).size_local)

# ---------------------------------------------------------------- problem
t0 = time.time()
V = fem.functionspace(msh, ('Lagrange', a.p))
rec['dofs'] = int(V.dofmap.index_map.size_global)
fdim = 1; msh.topology.create_connectivity(fdim, 2)
metal_facets = ft.find(3)
bc = fem.dirichletbc(PETSc.ScalarType(0), fem.locate_dofs_topological(V, fdim, metal_facets), V)
ds = ufl.Measure('ds', domain=msh, subdomain_data=ft)
x = ufl.SpatialCoordinate(msh); x0 = meta['source']; sig = a.lam/8
f = ufl.exp(-((x[0]-x0[0])**2 + (x[1]-x0[1])**2)/(2*sig**2))/(2*np.pi*sig**2)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
A = ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx - k**2*ufl.inner(u, v)*ufl.dx - 1j*k*ufl.inner(u, v)*ds(2)
L = ufl.inner(f, v)*ufl.dx
prob = LinearProblem(A, L, bcs=[bc], petsc_options={'ksp_type': 'preonly', 'pc_type': 'lu',
                                                   'pc_factor_mat_solver_type': 'mumps'},
                     petsc_options_prefix='cab')
t1 = time.time(); uh = prob.solve(); rec['t_solve'] = round(time.time()-t1, 1)
rec['t_total_solve'] = round(time.time()-t0, 1); rec['peak_gb'] = round(peak_gb(), 2)

# ---------------------------------------------------------------- probes (fixed, reproducible)
rng = np.random.default_rng(1)
pts = []
while len(pts) < a.nprobe:
    q = rng.uniform([cg.CAB['x0'], cg.CAB['y0']], [cg.CAB['x0']+cg.CAB['L'], cg.CAB['y0']+cg.CAB['W']], (4*a.nprobe, 2))
    pts += list(q)
pts = np.array(pts)
P3 = np.zeros((len(pts), 3)); P3[:, :2] = pts
tree = geometry.bb_tree(msh, 2)
cand = geometry.compute_collisions_points(tree, P3)
coll = geometry.compute_colliding_cells(msh, cand, P3)
inside = np.array([len(coll.links(i)) > 0 for i in range(len(pts))])
keep = np.nonzero(inside)[0][:a.nprobe]
cells = [coll.links(i)[0] for i in keep]
vals = uh.eval(P3[keep], np.array(cells, dtype=np.int32)).ravel()
tag = a.tag or f"p{a.p}_n{a.n:g}_lam{a.lam:g}_r{a.rows}"
np.savez(os.path.join(HERE, 'fem_runs', f'{tag}.npz'), pts=pts[keep], vals=vals)
rec['tag'] = tag
if a.save_field:
    X = msh.geometry.x[:, :2]; cells = msh.geometry.dofmap
    V1 = fem.functionspace(msh, ('Lagrange', 1)); u1 = fem.Function(V1); u1.interpolate(uh)
    np.savez_compressed(os.path.join(HERE, 'fem_runs', f'{tag}_field.npz'), X=V1.tabulate_dof_coordinates()[:, :2],
                        tri=V1.dofmap.list, u=u1.x.array, lam=a.lam, src=np.array(meta['source']))
print(json.dumps(rec), flush=True)
with open(os.path.join(HERE, 'fem_runs', 'fem_cabine.jsonl'), 'a') as fh:
    fh.write(json.dumps(rec)+'\n')
