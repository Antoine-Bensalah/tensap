"""Conforming P1 twin on the same hierarchical structured triangulation as the diamond scheme (lead 2 of the
2026-11-25 review). New code, beside the existing cell-centred chain (nothing there is modified).

Unknowns live on the VERTICES of the fine mesh (pieces red-refined m times). Vertex layout of the TT index
(analogue of the cell layout  root | l0 digits | q | m digits):

    index = ( l0 Morton digits of the coarse square cell (I, J) | z | m Morton digits of the fine offset )

  * z = 0  : vertices of the uniform grid of level L = l0 + m (every fine vertex of an uncut, possibly snapped,
             coarse triangle is such a grid vertex: snapping moves vertices but keeps the topology); global grid
             coordinates (i, j) in [0, 2^L)^2, split into coarse (i >> m, j >> m) and fine (i & (2^m-1), ...) bits;
  * z = 1 + u Q + q : vertices of cut piece q of the coarse triangle (I, J, u) (u = 0 lower-left / 1 upper-right
             triangle of the square cell) that are not grid vertices; fine digits = Morton of the reference lattice
             coordinates (a, b) of the vertex in that piece (a, b < 2^m: the two missing corners of a piece are
             always grid or wall vertices).
Shared vertices are identified by coordinates (first owner wins, grid first). Unused indices and Dirichlet
vertices carry an identity row (A stays SPD on the whole index space).

Single triangle ('tri'): layout = m Morton digits of (a-1, b-1) (interior vertices), Dirichlet boundary.

Element stiffness: K_T = 1/2 Ghat^T Mhat Ghat with Mhat = det J (J^T J)^{-1}, the same for every fine triangle of
a piece (red refinement = translations / point reflections, and K_T is scale invariant in 2D)."""
import os, sys, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

GHAT = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])           # reference gradients of the 3 hats


def mhat(T):
    J = np.stack([T[1]-T[0], T[2]-T[0]], 1); dJ = np.linalg.det(J)
    return dJ*np.linalg.inv(J.T @ J)


def k_elem(T):
    """P1 stiffness of triangle T = 1/2 Ghat^T Mhat Ghat (linear in Mhat)."""
    return 0.5*GHAT.T @ mhat(T) @ GHAT


def morton(i, j, nb):
    """digit k (most significant first) = 2 bit_k(i) + bit_k(j); returns the integer index in base 4."""
    idx = np.zeros(np.shape(i), np.int64)
    for k in range(nb):
        sh = nb-1-k; idx = idx*4 + 2*((i >> sh) & 1) + ((j >> sh) & 1)
    return idx


def lattice(m):
    """reference lattice (a, b), a, b >= 0, a+b <= 2^m, and the fine triangles (up and down) as index triples."""
    N = 2**m; a, b = np.meshgrid(np.arange(N+1), np.arange(N+1), indexing='ij'); ok = a+b <= N
    a, b = a[ok], b[ok]; lid = -np.ones((N+1, N+1), int); lid[a, b] = np.arange(len(a))
    A, B = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); A, B = A.ravel(), B.ravel()
    up = (A+B) <= N-1; dn = (A+B) <= N-2
    tri_up = np.stack([lid[A[up], B[up]], lid[A[up]+1, B[up]], lid[A[up], B[up]+1]], 1)
    tri_dn = np.stack([lid[A[dn]+1, B[dn]+1], lid[A[dn], B[dn]+1], lid[A[dn]+1, B[dn]]], 1)   # point reflection
    return a, b, lid, np.concatenate([tri_up, tri_dn])


class P1Mesh:
    """fine P1 mesh + vertex layout. kind = 'tri' (one triangle T) or a shape name (structtri.build_stuffing)."""

    def __init__(self, kind, l0, m, T=None, alpha=0.4):
        self.kind, self.l0, self.m = kind, l0, m
        a, b, lid, tris = lattice(m); N = 2**m
        if kind == 'tri':
            T = np.asarray(T, float); X = T[0] + np.outer(a, T[1]-T[0])/N + np.outer(b, T[2]-T[0])/N
            self.X = X; self.tris = tris; self.ptri = np.zeros(len(tris), int); self.pieces = [(0, 0, T)]
            dirich = (a == 0) | (b == 0) | (a+b == N)
            idx = np.where(dirich, -1, morton(np.maximum(a-1, 0), np.maximum(b-1, 0), m))
            self.modes = [4]*m; self.Q = 1; self._finish(idx, dirich); return
        import shapely, structtri, shapes
        from shapely.geometry import Polygon
        P = shapes.get(kind); W = Polygon(P).exterior; h0 = 2.0**-l0
        pieces, Q, info = structtri.build_stuffing(P, l0, alpha); self.info = info
        chk = lambda mid: (shapely.distance(shapely.points(mid), W) < 0.3*h0) | (mid.min(1) < 1e-12) | (mid.max(1) > 1-1e-12)
        self._from_pieces(pieces, Q, l0, m, chk)

    @classmethod
    def from_pieces(cls, pieces, Q, l0, m, check=None, info=None):
        """generic constructor: pieces = [(c, q, T)] in the unit box, c = slot of the level-l0 red triangle
        (root * 4^l0 + red path index, as structtri.cells / r41_mesh.fine_cells), q = piece number in the slot.
        check(mid) -> bool array: optional test that boundary-edge midpoints lie on the box / walls."""
        self = cls.__new__(cls); self.kind, self.l0, self.m = 'pieces', l0, m; self.info = info or {}
        self._from_pieces(pieces, Q, l0, m, check); return self

    def _from_pieces(self, pieces, Q, l0, m, check):
        from redtri import red_refine
        a, b, lid, tris = lattice(m); N = 2**m; N0 = 2**l0; L = l0+m; h0 = 1.0/N0
        roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
        coarse = np.concatenate([red_refine(r, l0) for r in roots])
        Z = 1 + 2*Q; self.modes = [4]*l0 + [Z] + [4]*m; self.Q = Q
        cnt = {}
        for c, q, T in pieces: cnt[c] = cnt.get(c, 0) + 1
        import itertools
        perms = list(itertools.permutations(range(3)))
        uncut, Ts = [], []
        for c, q, T in pieces:            # uncut = sole piece of its slot whose vertices match the slot's (moved) nodes
            T = np.asarray(T, float); best = None
            if cnt[c] == 1:
                for p in perms:
                    d = np.linalg.norm(T[list(p)] - coarse[c], axis=1).max()
                    if best is None or d < best[0]: best = (d, p)
            if best is not None and best[0] < 0.8*h0: uncut.append(True); Ts.append(T[list(best[1])])
            else: uncut.append(False); Ts.append(T)
        # consistency: a coarse node has one position; candidates disagreeing with the majority are cut pieces
        for _ in range(5):
            pos = {}
            for i, (c, q, T) in enumerate(pieces):
                if not uncut[i]: continue
                for k in range(3):
                    key = tuple(np.round(coarse[c][k]*N0).astype(int)); pos.setdefault(key, []).append((i, Ts[i][k]))
            changed = False
            for key, lst in pos.items():
                P_ = np.array([p for _, p in lst]); kk = np.round(P_*2.0**(L+12)).astype(np.int64)
                u_, inv_, cn_ = np.unique(kk, axis=0, return_inverse=True, return_counts=True)
                maj = np.argmax(cn_)
                for (i, _), w in zip(lst, inv_.ravel()):
                    if w != maj and uncut[i]: uncut[i] = False; Ts[i] = np.asarray(pieces[i][2], float); changed = True
            if not changed: break
        order = [i for i in range(len(pieces)) if uncut[i]] + [i for i in range(len(pieces)) if not uncut[i]]
        self.pieces = [(pieces[i][0], pieces[i][1], Ts[i]) for i in order]; uncut = np.array([uncut[i] for i in order])
        Pn = len(order); C = np.array([p[0] for p in self.pieces]); Qs = np.array([p[1] for p in self.pieces])
        TT = np.stack([p[2] for p in self.pieces])                                        # (P, 3, 2)
        Xp = TT[:, None, 0] + a[None, :, None]/N*(TT[:, None, 1]-TT[:, None, 0]) + b[None, :, None]/N*(TT[:, None, 2]-TT[:, None, 0])
        C0 = coarse[C]
        U = C0[:, None, 0] + a[None, :, None]/N*(C0[:, None, 1]-C0[:, None, 0]) + b[None, :, None]/N*(C0[:, None, 2]-C0[:, None, 0])
        gi = np.round(U*2**L).astype(np.int64)
        inb = (gi[..., 0] < 2**L) & (gi[..., 1] < 2**L)
        g_grid = np.where(inb, morton(gi[..., 0] >> m, gi[..., 1] >> m, l0)*Z*4**m + morton(gi[..., 0] & (N-1), gi[..., 1] & (N-1), m), -1)
        cen = C0.mean(1)*N0; I, J = np.floor(cen[:, 0]).astype(np.int64), np.floor(cen[:, 1]).astype(np.int64)
        u = ((cen[:, 0]-I + cen[:, 1]-J) > 1).astype(np.int64); zz = 1 + u*Q + Qs
        inl = (a < N) & (b < N)
        g_cut = np.where(inl[None], ((morton(I, J, l0)*Z + zz)*4**m)[:, None] + morton(np.minimum(a, N-1), np.minimum(b, N-1), m)[None], -1)
        gidx = np.where(uncut[:, None], g_grid, g_cut).ravel()
        key = np.round(Xp.reshape(-1, 2)*2.0**(L+12)).astype(np.int64)
        uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
        nv = len(uk); order_v = np.argsort(first); rank_v = np.empty(nv, np.int64); rank_v[order_v] = np.arange(nv)
        vid = rank_v[inv]                                      # vertex ids in order of first appearance
        X = np.zeros((nv, 2)); X[vid] = Xp.reshape(-1, 2)
        idx = -np.ones(nv, np.int64)
        occ = np.arange(len(vid)); okg = gidx >= 0              # first occurrence with a valid index wins
        o2 = occ[okg][::-1]; idx[vid[o2]] = gidx[o2]
        self.X = X; self.tris = vid.reshape(Pn, -1)[:, tris].reshape(-1, 3); self.ptri = np.repeat(np.arange(Pn), len(tris))
        e = np.sort(np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]]), 1)
        ue, ce = np.unique(e, axis=0, return_counts=True); be = ue[ce == 1]
        if (ce > 2).any(): raise RuntimeError('edge shared by more than two triangles')
        if check is not None:
            mid = 0.5*(self.X[be[:, 0]] + self.X[be[:, 1]]); ok = check(mid)
            if not ok.all(): raise RuntimeError(f'{(~ok).sum()} boundary edges inside the domain: hanging nodes')
        self.bnd_length = float(np.linalg.norm(self.X[be[:, 0]] - self.X[be[:, 1]], axis=1).sum())
        dirich = np.zeros(nv, bool); dirich[be.ravel()] = True
        self.n_uncut = int(uncut.sum()); self.vidx_all = idx.copy()
        dup = np.bincount(idx[idx >= 0]); self._dup = (idx, X)
        if np.any(dup > 1) and not getattr(type(self), "_debug", False): raise RuntimeError("two vertices share one TT index")
        bad = (~dirich) & (idx < 0)
        if bad.any(): raise RuntimeError(f'{bad.sum()} free vertices without TT index')
        self._finish(np.where(dirich, -1, idx), dirich)

    @staticmethod
    def _key(c, coarse, N0):
        vid = np.round(coarse[c]*N0).astype(int); return vid[:, 0]*(N0+1) + vid[:, 1]

    def _finish(self, idx, dirich):
        self.dirich = dirich; self.idx = idx; self.free = np.nonzero(~dirich)[0]
        self.Ntt = int(np.prod(self.modes)); self.nv = len(self.X)

    # ---------------------------------------------------------------- assembly
    def stiffness(self):
        """vertex stiffness (all vertices), K_T computed once per piece."""
        Ke = np.stack([k_elem(np.asarray(T, float)) for _, _, T in self.pieces])[self.ptri]   # (nt, 3, 3)
        r = np.repeat(self.tris, 3, 1).ravel(); c = np.tile(self.tris, (1, 3)).ravel()
        return sp.csr_matrix((Ke.ravel(), (r, c)), shape=(self.nv, self.nv))

    def lumped_mass(self):
        T = self.X[self.tris]; ar = 0.5*np.abs((T[:, 1, 0]-T[:, 0, 0])*(T[:, 2, 1]-T[:, 0, 1])-(T[:, 1, 1]-T[:, 0, 1])*(T[:, 2, 0]-T[:, 0, 0]))
        return np.bincount(self.tris.ravel(), np.repeat(ar/3, 3), self.nv)

    def to_tt(self, Afree, fill=1.0):
        """embed a free x free matrix into the TT index space (identity on unused indices)."""
        g = self.idx[self.free]; Ac = Afree.tocoo()
        used = np.zeros(self.Ntt, bool); used[g] = True; un = np.nonzero(~used)[0]
        r = np.concatenate([g[Ac.row], un]); c = np.concatenate([g[Ac.col], un])
        v = np.concatenate([Ac.data, np.full(len(un), fill)])
        return sp.csr_matrix((v, (r, c)), shape=(self.Ntt, self.Ntt))

    def vec_to_tt(self, x):
        y = np.zeros(self.Ntt); y[self.idx[self.free]] = x; return y

    # ---------------------------------------------------------------- hierarchy (per piece, levels 0..m)
    def prolongation(self, k):
        """P_k: (free fine vertices) x (free level-k vertices), P1 interpolation on the level-k mesh of every piece.
        Level-k vertices are the fine vertices at lattice multiples of 2^(m-k)."""
        m = self.m; N = 2**m; s = 2**(m-k); a, b, lid, tris = lattice(m)
        rows, cols, vals = [], [], []
        loc_all = self._piece_vertex_maps()
        A0, B0 = a//s, b//s; al, be = (a % s)/s, (b % s)/s; up = al+be <= 1 + 1e-14
        cand = [(np.where(up, A0, A0+1), np.where(up, B0, B0+1), np.where(up, 1-al-be, al+be-1)),
                (A0+1, B0, np.where(up, al, 1-be)), (A0, B0+1, np.where(up, be, 1-al))]
        for loc in loc_all:
            for ca, cb, w in cand:
                ok = w > 1e-14
                ok[ok] &= (ca[ok]*s + cb[ok]*s <= N)
                rows.append(loc[np.arange(len(a))[ok]]); cols.append(loc[lid[ca[ok]*s, cb[ok]*s]]); vals.append(w[ok])
        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
        key = np.unique(np.stack([r, c], 1), axis=0, return_index=True)[1]
        P = sp.csr_matrix((v[key], (r[key], c[key])), shape=(self.nv, self.nv))
        lev = np.unique(c); fr = ~self.dirich
        lev = lev[fr[lev]]
        return P[self.free][:, lev], lev

    def _piece_vertex_maps(self):
        a, b, lid, tris = lattice(self.m); nloc = len(a); out = []
        for ps in range(len(self.pieces)):
            sel = self.ptri == ps; loc = np.empty(nloc, int); loc[tris] = self.tris[sel]; out.append(loc)
        return out
