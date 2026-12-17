"""Cell-centred 'diamond' finite volumes for -div(grad u) = f with Dirichlet data, on the
conforming octree + psi_c mesh (mesh2.py), cells ordered in the tensor layout
(coarse interleaved bits | q | fine interleaved bits).

Flux through a face [A,B] between cells P and N: the gradient on the diamond P-A-N-B is the
unique vector matching u_N-u_P along PN and u_B-u_A along AB (exact for affine u). Vertex values
u_A: least-squares affine fit on the cells around A (interior vertices) or Dirichlet data
(boundary vertices). Boundary faces: gradient of the affine interpolant on the triangle P-A-B.
The scheme is exact for affine u; it is consistent on any mapped cell, unlike two-point fluxes.
Empty tensor slots (inside D, or unused q) get identity rows.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from mesh2 import build_mesh, patch_grid
from operator2 import interleave_perm


def build_cells(P, l0, m, mesh=None):
    pa, Q, ty = mesh if mesh is not None else build_mesh(P, l0)
    N0, M = 2**l0, 2**m
    pos, modes = interleave_perm(l0, Q, m)
    corners, gids = [], []
    a, b = np.meshgrid(np.arange(M), np.arange(M), indexing='ij')
    for p in pa:
        X, _, _ = patch_grid(p['Q'], m)
        c = np.stack([X[:-1, :-1], X[1:, :-1], X[1:, 1:], X[:-1, 1:]], axis=2)   # (M,M,4,2), ccw
        corners.append(c.reshape(-1, 4, 2))
        lin = (((p['i']*N0 + p['j'])*Q + p['q'])*M + a)*M + b
        gids.append(pos[lin.ravel()])
    return dict(corners=np.concatenate(corners), gid=np.concatenate(gids), modes=modes,
                N=int(np.prod(modes)), l0=l0, m=m, Q=Q, patches=pa)


def _vertex_ids(pts):
    key = np.round(pts*1e8).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    reps = pts[first]
    # merge representatives split by rounding (rare)
    pairs = cKDTree(reps).query_pairs(1e-10, output_type='ndarray')
    if len(pairs):
        parent = np.arange(len(reps))
        def find(x):
            while parent[x] != x: x = parent[x]
            return x
        for i, j in pairs:
            ri, rj = find(i), find(j)
            if ri != rj: parent[max(ri, rj)] = min(ri, rj)
        root = np.array([find(i) for i in range(len(reps))])
        _, root_inv = np.unique(root, return_inverse=True)
        inv = root_inv[inv.ravel()]
        reps = np.array([reps[root == r][0] for r in np.unique(root)])
    return inv.ravel(), reps


KNN = None


def assemble(cells, f, g, onwall, kappa=None):
    """Return sparse A (N x N, tensor ordering), rhs (N), and geometry (centroids, areas, gid)."""
    C4 = cells['corners']; nc = len(C4)
    # centroid / area of each (possibly degenerate) quadrilateral
    x, y = C4[..., 0], C4[..., 1]
    xs, ys = np.roll(x, -1, 1), np.roll(y, -1, 1)
    cr = x*ys - xs*y
    area = 0.5*cr.sum(1)
    cen = np.stack([((x+xs)*cr).sum(1), ((y+ys)*cr).sum(1)], 1)/(6*area[:, None])
    assert area.min() > 0, 'non-positive cell area'
    vid, V = _vertex_ids(C4.reshape(-1, 2)); vid = vid.reshape(nc, 4); nv = len(V)
    # faces
    e0 = vid.reshape(-1); e1 = np.roll(vid, -1, 1).reshape(-1); ec = np.repeat(np.arange(nc), 4)
    keep = e0 != e1
    e0, e1, ec = e0[keep], e1[keep], ec[keep]
    lo, hi = np.minimum(e0, e1), np.maximum(e0, e1)
    fk = lo*nv + hi
    uf, finv, fcnt = np.unique(fk, return_inverse=True, return_counts=True)
    assert fcnt.max() <= 2, 'face shared by more than two cells'
    order = np.argsort(finv, kind='stable'); fs = finv[order]
    start = np.searchsorted(fs, np.arange(len(uf)))
    fA, fB = uf // nv, uf % nv
    c1 = ec[order][start]
    two = fcnt == 2
    c2 = np.full(len(uf), -1); c2[two] = ec[order][start[two]+1]
    # boundary vertices / check boundary faces
    bf = ~two
    mid = 0.5*(V[fA[bf]] + V[fB[bf]])
    outer = np.minimum.reduce([mid[:, 0], 1-mid[:, 0], mid[:, 1], 1-mid[:, 1]]) < 1e-9
    wall = onwall(mid)
    assert np.all(outer | wall), f'{np.sum(~(outer | wall))} boundary faces not on the boundary'
    isb = np.zeros(nv, bool); isb[fA[bf]] = True; isb[fB[bf]] = True
    gv = np.where(isb, g(V), 0.0)
    # vertex interpolation (LS affine fit on incident cells) for interior vertices
    inc_v = vid.reshape(-1); inc_c = np.repeat(np.arange(nc), 4)
    pk = np.unique(inc_v.astype(np.int64)*nc + inc_c)
    inc_v, inc_c = pk // nc, pk % nc
    sel = ~isb[inc_v]; inc_v, inc_c = inc_v[sel], inc_c[sel]
    if KNN:   # keep only the KNN nearest cells around each vertex (local stencil at collapsed vertices)
        dd = np.linalg.norm(cen[inc_c] - V[inc_v], axis=1)
        o = np.lexsort((dd, inc_v)); inc_v, inc_c = inc_v[o], inc_c[o]
        first = np.r_[0, np.nonzero(np.diff(inc_v))[0]+1]
        rank_in = np.arange(len(inc_v)) - np.repeat(first, np.diff(np.r_[first, len(inc_v)]))
        keep = rank_in < KNN; inc_v, inc_c = inc_v[keep], inc_c[keep]
    dx = cen[inc_c] - V[inc_v]
    phi = np.stack([np.ones(len(dx)), dx[:, 0], dx[:, 1]], 1)
    MtM = np.zeros((nv, 3, 3)); np.add.at(MtM, inc_v, phi[:, :, None]*phi[:, None, :])
    iv = np.unique(inc_v)
    Minv = np.zeros_like(MtM); Minv[iv] = np.linalg.pinv(MtM[iv])
    w = np.einsum('ij,ij->i', Minv[inc_v][:, 0, :], phi)
    Wv = sp.csr_matrix((w, (inc_v, inc_c)), shape=(nv, nc))
    # interior faces
    P_, N_ = c1[two], c2[two]; A_, B_ = fA[two], fB[two]
    xP, xN, xA, xB = cen[P_], cen[N_], V[A_], V[B_]
    d = xN - xP; e = xB - xA
    nf = np.stack([e[:, 1], -e[:, 0]], 1)
    sgn = np.sign(np.einsum('ij,ij->i', nf, 0.5*(xA+xB) - xP)); nf *= sgn[:, None]
    eperp = np.stack([-e[:, 1], e[:, 0]], 1); dperp = np.stack([-d[:, 1], d[:, 0]], 1)
    den = np.einsum('ij,ij->i', eperp, d)
    kf = np.ones(len(P_)) if kappa is None else kappa(0.5*(xA+xB))
    a = kf*np.einsum('ij,ij->i', eperp, nf)/den
    b = kf*np.einsum('ij,ij->i', dperp, nf)/den
    K = sp.coo_matrix((np.r_[a, -a, a, -a], (np.r_[P_, P_, N_, N_], np.r_[P_, N_, N_, P_])), shape=(nc, nc))
    Cm = sp.coo_matrix((np.r_[b, -b, -b, b], (np.r_[P_, P_, N_, N_], np.r_[B_, A_, B_, A_])), shape=(nc, nv)).tocsr()
    # boundary faces
    Pb, Ab, Bb = c1[bf], fA[bf], fB[bf]
    xP, xA, xB = cen[Pb], V[Ab], V[Bb]
    e = xB - xA; nf = np.stack([e[:, 1], -e[:, 0]], 1)
    sgn = np.sign(np.einsum('ij,ij->i', nf, 0.5*(xA+xB) - xP)); nf *= sgn[:, None]
    Mt = np.stack([xA - xP, xB - xP], 1)                       # rows A-P, B-P
    Mi = np.linalg.inv(Mt)                                     # grad = Mi @ [gA-uP, gB-uP]
    kb = np.ones(len(Pb)) if kappa is None else kappa(0.5*(xA+xB))
    coefP = kb*np.einsum('ij,ij->i', np.einsum('nij,j->ni', Mi, np.ones(2)), nf)
    rhsb = kb*np.einsum('ij,ij->i', np.einsum('nij,nj->ni', Mi, np.stack([gv[Ab], gv[Bb]], 1)), nf)
    Kb = sp.coo_matrix((coefP, (Pb, Pb)), shape=(nc, nc))
    Acell = (K + Kb).tocsr() + Cm @ Wv
    rhs = f(cen)*area - Cm @ gv + np.bincount(Pb, rhsb, minlength=nc)
    # tensor layout
    gid = cells['gid']; N = cells['N']
    Ac = Acell.tocoo()
    empty = np.ones(N, bool); empty[gid] = False
    ei = np.nonzero(empty)[0]
    A = sp.coo_matrix((np.r_[Ac.data, np.ones(len(ei))], (np.r_[gid[Ac.row], ei], np.r_[gid[Ac.col], ei])), shape=(N, N)).tocsr()
    b_full = np.zeros(N); b_full[gid] = rhs
    info = dict(cells=nc, vertices=nv, faces=len(uf), interior_faces=int(two.sum()), boundary_faces=int(bf.sum()),
                wall_faces=int(wall.sum()), N=N, nnz=A.nnz, empty=len(ei))
    return A, b_full, dict(cen=cen, area=area, gid=gid, Acell=Acell, rhs=rhs, info=info,
                           wall_face=(Pb[wall], Ab[wall], Bb[wall], coefP[wall], rhsb[wall]), V=V)


def wall_flux(geo, ucell):
    """Total flux -int grad u . n_out(cell) over wall faces, i.e. outward flux of the fluid into D
    with sign such that capacity = sum over wall faces of grad u . n_D."""
    Pb, Ab, Bb, coefP, rhsb = geo['wall_face']
    return float(np.sum(coefP*ucell[Pb] - rhsb))
