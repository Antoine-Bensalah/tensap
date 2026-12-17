"""Reference finite element solutions (DOLFINx 0.9 + gmsh) on Omega = (0,1)^2 minus the star.

Problem 'smooth'   : -Lap u = 8 e^x sin 3y, u = e^x sin 3y on the whole boundary (exact solution known).
Problem 'capacity' : -Lap u = 0, u = 1 on the star boundary, u = 0 on the box boundary.
Mesh: gmsh triangles of size h, graded towards the 5 star tips (re-entrant corners of Omega) as
h_tip + (h - h_tip) * min(1, dist/r_grad).
"""
import numpy as np
from mpi4py import MPI
import gmsh, ufl
from dolfinx import fem, mesh as dmesh, geometry
from dolfinx.io import gmshio
from dolfinx.fem.petsc import LinearProblem
import sys
sys.path.insert(0, '.')
from mesh2 import star_polygon

P = star_polygon()
TIPS = P[::2] if np.linalg.norm(P[0]-0.5) > np.linalg.norm(P[1]-0.5) else P[1::2]


def make_mesh(h, h_tip=None, r_grad=0.1, order=1):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.add('star')
    occ = gmsh.model.occ
    sq = occ.addRectangle(0, 0, 0, 1, 1)
    pts = [occ.addPoint(x, y, 0) for x, y in P]
    lines = [occ.addLine(pts[i], pts[(i+1) % len(pts)]) for i in range(len(pts))]
    star = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    out, _ = occ.cut([(2, sq)], [(2, star)])
    occ.synchronize()
    surf = [s[1] for s in out]
    gmsh.model.addPhysicalGroup(2, surf, 1)
    bnd = gmsh.model.getBoundary([(2, s) for s in surf], oriented=False)
    gmsh.model.addPhysicalGroup(1, [b[1] for b in bnd], 1)
    if h_tip is not None:
        tip_pts = []
        for dim, tag in gmsh.model.getEntities(0):
            x = gmsh.model.getValue(0, tag, [])
            if np.min(np.linalg.norm(TIPS - x[:2], axis=1)) < 1e-9: tip_pts.append(tag)
        fd = gmsh.model.mesh.field.add('Distance'); gmsh.model.mesh.field.setNumbers(fd, 'PointsList', tip_pts)
        ft = gmsh.model.mesh.field.add('Threshold')
        gmsh.model.mesh.field.setNumber(ft, 'InField', fd)
        gmsh.model.mesh.field.setNumber(ft, 'SizeMin', h_tip); gmsh.model.mesh.field.setNumber(ft, 'SizeMax', h)
        gmsh.model.mesh.field.setNumber(ft, 'DistMin', 0.0); gmsh.model.mesh.field.setNumber(ft, 'DistMax', r_grad)
        gmsh.model.mesh.field.setAsBackgroundMesh(ft)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
        gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
    else:
        gmsh.option.setNumber('Mesh.MeshSizeMax', h); gmsh.option.setNumber('Mesh.MeshSizeMin', h)
    gmsh.model.mesh.generate(2)
    if order > 1: gmsh.model.mesh.setOrder(order)
    msh, _, _ = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=2)
    gmsh.finalize()
    return msh


def solve(msh, problem, degree):
    V = fem.functionspace(msh, ('Lagrange', degree))
    x = ufl.SpatialCoordinate(msh)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx
    msh.topology.create_connectivity(1, 2)
    bf = dmesh.exterior_facet_indices(msh.topology)
    dofs = fem.locate_dofs_topological(V, 1, bf)
    ug = fem.Function(V)
    if problem == 'smooth':
        f = 8*ufl.exp(x[0])*ufl.sin(3*x[1]); L = f*v*ufl.dx
        ug.interpolate(lambda X: np.exp(X[0])*np.sin(3*X[1]))
    else:
        L = fem.Constant(msh, 0.0)*v*ufl.dx
        ug.interpolate(lambda X: np.where(np.minimum.reduce([X[0], 1-X[0], X[1], 1-X[1]]) < 1e-9, 0.0, 1.0))
    bc = fem.dirichletbc(ug, dofs)
    pb = LinearProblem(a, L, bcs=[bc], petsc_options={'ksp_type': 'preonly', 'pc_type': 'lu',
                                                      'pc_factor_mat_solver_type': 'mumps'})
    uh = pb.solve()
    out = dict(ndofs=V.dofmap.index_map.size_global, cells=msh.topology.index_map(2).size_global)
    if problem == 'smooth':
        ue = ufl.exp(x[0])*ufl.sin(3*x[1])
        dxq = ufl.dx(metadata={'quadrature_degree': 2*degree+4})
        e2 = fem.assemble_scalar(fem.form((uh-ue)**2*dxq)); n2 = fem.assemble_scalar(fem.form(ue**2*dxq))
        g2 = fem.assemble_scalar(fem.form(ufl.inner(ufl.grad(uh-ue), ufl.grad(uh-ue))*dxq))
        gn = fem.assemble_scalar(fem.form(ufl.inner(ufl.grad(ue), ufl.grad(ue))*dxq))
        out.update(L2rel=float(np.sqrt(e2/n2)), H1rel=float(np.sqrt(g2/gn)))
    else:
        out['capacity'] = float(fem.assemble_scalar(fem.form(ufl.inner(ufl.grad(uh), ufl.grad(uh))*ufl.dx)))
    return uh, out


def evaluate(uh, X, chunk=200000):
    """Point values of uh at points X (n,2)."""
    msh = uh.function_space.mesh
    tree = geometry.bb_tree(msh, 2)
    vals = np.empty(len(X))
    for s in range(0, len(X), chunk):
        pts = np.c_[X[s:s+chunk], np.zeros(len(X[s:s+chunk]))]
        cand = geometry.compute_collisions_points(tree, pts)
        col = geometry.compute_colliding_cells(msh, cand, pts)
        cells = np.array([col.links(i)[0] if len(col.links(i)) else -1 for i in range(len(pts))])
        miss = np.nonzero(cells < 0)[0]
        if len(miss):   # round-off at the wall: use the closest cell (tiny extrapolation)
            mid = geometry.create_midpoint_tree(msh, 2, np.arange(msh.topology.index_map(2).size_local, dtype=np.int32))
            cells[miss] = geometry.compute_closest_entity(tree, mid, msh, pts[miss])
            assert (cells >= 0).all(), 'point outside the FE mesh'
        vals[s:s+chunk] = uh.eval(pts, cells).ravel()
    return vals
