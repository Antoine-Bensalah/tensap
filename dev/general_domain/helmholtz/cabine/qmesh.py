"""Quality local-l0 hierarchical triangulation (successor of the meshing part of r41_mesh.py, which is kept
unchanged for the reproducibility of the first R4.1 runs). The geometry is never modified: only lattice nodes move.

Rules, on top of the leaf tree of r41_mesh (one l0 per object, conformity by refinement requests):
  1. buffer: a triangle whose dilation (factor BUF about its centroid) meets object p is refined to level l_p, so
     that every lattice node close to an object is surrounded by six leaves of the same level and can be moved;
  2. corner attachment: every sharp polygon corner (turning angle > 25 deg) is attached to the nearest movable
     node within ALPHA_V*h, which is moved onto it (as in the single-l0 construction, step 1);
  3. node snapping: the remaining movable nodes within ALPHA_E*h of the polygons are projected onto them;
     every move is accepted only if all the leaves around the node keep angles in [THETA_MIN, THETA_MAX];
  4. quality triangulation of the air part of every cut leaf: among all triangulations of each sub-polygon
     (no point added on the leaf boundary), the one that maximises the smallest angle (dynamic programming);
  5. quality criterion: a leaf whose pieces still have an angle outside [THETA_MIN, THETA_MAX] is refined once
     more (up to MAX_EXTRA levels below its object level) and the whole construction is redone.
quality_report() checks angles, orientation, conformity (every interior edge shared by two pieces, every boundary
edge on a polygon edge) and coverage (pieces exactly tile the air)."""
import numpy as np
import leaf_tree as lt
import r41_mesh as rm

BUF, ALPHA_V, ALPHA_E = 3.0, 0.5, 0.35
THETA_MIN, THETA_MAX, MAX_EXTRA = 15.0, 148.0, 2
RAISE_AFTER = 12
IMPROVE = True          # greedy repair of the remaining bad pieces (node moves only, geometry exact)        # conformity: point requests first, then raise whole objects if it creeps
_cross = rm._cross


def angles(T):
    T = np.asarray(T, float); out = []
    for i in range(3):
        u, v = T[(i+1) % 3]-T[i], T[(i+2) % 3]-T[i]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        out.append(0.0 if nu*nv == 0 else np.degrees(np.arccos(np.clip(u @ v/(nu*nv), -1, 1))))
    return np.array(out)


def good(T, tmin=None, tmax=None):
    a = angles(T); return a.min() >= (THETA_MIN if tmin is None else tmin) and a.max() <= (THETA_MAX if tmax is None else tmax)


# ---------------------------------------------------------------- 4. max-min-angle triangulation of a small polygon
def _proper_cross(a, b, c, d):
    o1, o2 = _cross(b-a, c-a), _cross(b-a, d-a); o3, o4 = _cross(d-c, a-c), _cross(d-c, b-c)
    eps = 1e-14*max(1.0, np.abs([o1, o2, o3, o4]).max())
    return (o1*o2 < -eps) and (o3*o4 < -eps)


def best_triangulation(P):
    """Triangulation of the simple polygon P (list of points) maximising the minimum angle; CCW triangles."""
    P = [np.asarray(p, float) for p in P]
    if rm.area(P) < 0:
        P = P[::-1]
    Q = []
    for p in P:
        if not Q or np.linalg.norm(p - Q[-1]) > 1e-14:
            Q.append(p)
    if len(Q) > 1 and np.linalg.norm(Q[0]-Q[-1]) < 1e-14:
        Q.pop()
    P = Q; n = len(P)
    if n < 3:
        return []
    if n == 3:
        return [np.array(P)] if rm.area(P) > 0 else []
    A0 = abs(rm.area(P))
    from matplotlib.path import Path
    path = Path(np.array(P))

    def diag_ok(i, j):
        if (j - i) % n in (1, n-1):
            return True
        a, b = P[i], P[j]
        for k in range(n):
            c, d = P[k], P[(k+1) % n]
            if k in (i, j) or (k+1) % n in (i, j):
                continue
            if _proper_cross(a, b, c, d):
                return False
        mid = 0.5*(a+b)
        # the diagonal must not pass through another vertex and its midpoint must be inside
        for k in range(n):
            if k in (i, j):
                continue
            if abs(_cross(b-a, P[k]-a)) < 1e-12*np.linalg.norm(b-a)**2 and 0 < (P[k]-a) @ (b-a) < (b-a) @ (b-a):
                return False
        return path.contains_point(mid, radius=-1e-12) or path.contains_point(mid, radius=1e-12)
    ok = {(i, j): diag_ok(i, j) for i in range(n) for j in range(i+1, n)}
    best = {}; arg = {}
    for gap in range(2, n):
        for i in range(n - gap):
            j = i + gap
            if not ok[(i, j)] and not (i == 0 and j == n-1):
                best[(i, j)] = -1.0; continue
            bv, bk = -1.0, None
            for k in range(i+1, j):
                t = np.array([P[i], P[k], P[j]])
                if rm.area(t) <= 1e-12*A0:
                    continue
                if (k - i > 1 and best.get((i, k), -1) < 0) or (j - k > 1 and best.get((k, j), -1) < 0):
                    continue
                v = angles(t).min()
                if k - i > 1:
                    v = min(v, best[(i, k)])
                if j - k > 1:
                    v = min(v, best[(k, j)])
                if v > bv:
                    bv, bk = v, k
            best[(i, j)] = bv; arg[(i, j)] = bk
    if best.get((0, n-1), -1) < 0:
        return rm._earclip(P)                       # should not happen for a simple polygon
    out = []

    def collect(i, j):
        if j - i < 2:
            return
        k = arg[(i, j)]; out.append(np.array([P[i], P[k], P[j]])); collect(i, k); collect(k, j)
    collect(0, n-1)
    return out


rm._earclip = best_triangulation                    # used by Geometry.air_pieces


# ---------------------------------------------------------------- 1. tree with a buffer around the objects
def build_tree(geo, need_obj, requests, buf=BUF):
    V, S = geo.V, geo.S; leaves = []
    RP = np.array([r[0] for r in requests]) if requests else np.zeros((0, 2)); RL = np.array([r[1] for r in requests], int)
    A_, B_ = V[S[:, 0]], V[S[:, 1]]

    def rec(T, lev, root, path, sid, bid, rid):
        c = T.mean(0); Tb = c + buf*(T - c)
        if len(bid):
            bid = bid[lt.segs_hit_tri(A_[bid], B_[bid], Tb)]
        sid = bid[lt.segs_hit_tri(A_[bid], B_[bid], T)] if len(bid) else bid
        if len(rid):
            rid = rid[lt.points_in_tri(RP[rid], T, eps=1e-9)]
        src = sid if len(sid) else bid                  # buffer only for leaves not cut themselves
        need = max([need_obj[geo.owner[s]] for s in src] + [RL[r] for r in rid] + [-1])
        ok_rule = len(sid) <= 1 or (len(sid) == 2 and len(set(S[sid[0]]) & set(S[sid[1]])) == 1)
        if lev >= need and ok_rule:
            leaves.append((T, lev, root, path, sid)); return
        for d, ch in enumerate(lt.children(T)):
            rec(ch, lev+1, root, path + [d], sid, bid, rid)
    for r, T in enumerate(lt.roots(geo.box)):
        rec(T, 0, r, [], None, np.arange(len(S)), np.arange(len(RP)))
    return leaves


def _containing(leaves, X):
    """index of a leaf containing each point (closed triangles; the coarsest one if several)."""
    T = np.array([L[0] for L in leaves]); lev = np.array([L[1] for L in leaves]); out = []
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    for x in X:
        o = lambda P, Q: (Q[:, 0]-P[:, 0])*(x[1]-P[:, 1]) - (Q[:, 1]-P[:, 1])*(x[0]-P[:, 0])
        s = np.sign((B[:, 0]-A[:, 0])*(C[:, 1]-A[:, 1]) - (B[:, 1]-A[:, 1])*(C[:, 0]-A[:, 0]))
        ins = (s*o(A, B) >= -1e-12) & (s*o(B, C) >= -1e-12) & (s*o(C, A) >= -1e-12)
        idx = np.nonzero(ins)[0]
        out.append(idx[np.argmin(lev[idx])] if len(idx) else -1)
    return out


def conforming_tree(geo, need_obj, requests, m_check=None, maxit=40):
    """Conformity by refinement. A non-conforming face next to a cut leaf raises the level of the objects that cut
    it (all their leaves move together, so their cut points match), otherwise a point request is added."""
    requests = list(requests); need = need_obj.copy()
    old = rm.SNAP; rm.SNAP = 0.0
    try:
        for it in range(maxit):
            leaves = build_tree(geo, need, requests)
            corners, _, _, _, lid = rm.fine_cells(geo, leaves, max(L[1] for L in leaves))
            bad = rm.nonconforming_faces(geo, corners, lid, leaves)
            if not bad:
                return leaves, requests, need
            for (x, l), j in zip(bad, _containing(leaves, [b[0] for b in bad])):
                sid = leaves[j][4] if j >= 0 else []
                if len(sid) and it >= RAISE_AFTER:
                    for s_ in sid:
                        need[geo.owner[s_]] = max(need[geo.owner[s_]], l)
                else:
                    requests.append((x, l))
    finally:
        rm.SNAP = old
    raise RuntimeError('non-conforming faces remain')


# ---------------------------------------------------------------- 2-3. corner attachment and node snapping
def sharp_corners(geo, deg=25.0):
    out = []; off = 0
    for P in geo.polys:
        n = len(P)
        for i in range(n):
            a, b = P[i] - P[i-1], P[(i+1) % n] - P[i]
            t = np.degrees(abs(np.arctan2(_cross(a, b), a @ b)))
            if t > deg:
                out.append(off + i)
        off += n
    return np.array(out, int)


def snap(geo, leaves, alpha_v=ALPHA_V, alpha_e=ALPHA_E):
    V, S = geo.V, geo.S
    key = lambda p: (int(round(p[0]*2**24)), int(round(p[1]*2**24)))
    Ts = [np.array(L[0], float) for L in leaves]
    star = {}
    for j, L in enumerate(leaves):
        for k in range(3):
            star.setdefault(key(L[0][k]), []).append((j, k))
    movable = {}
    for kk, inc in star.items():
        if len(inc) == 6 and len({leaves[j][1] for j, _ in inc}) == 1:
            j0, k0 = inc[0]; T0 = leaves[j0][0]
            movable[kk] = (np.array(T0[k0], float), min(np.linalg.norm(T0[i]-T0[(i+1) % 3]) for i in range(3)))
    keys = list(movable); P0 = np.array([movable[k][0] for k in keys]) if keys else np.zeros((0, 2))
    H = np.array([movable[k][1] for k in keys]) if keys else np.zeros(0)
    moved = {}

    def try_move(kk, x):
        inc = star[kk]; new = []
        for j, k in inc:
            T2 = Ts[j].copy(); T2[k] = x
            if rm.area(T2)*rm.area(leaves[j][0]) <= 0 or not good(T2):
                return False
            new.append((j, T2))
        for j, T2 in new:
            Ts[j] = T2
        moved[kk] = x; return True
    # corner attachment: nearest movable node first, then the next ones
    for v in sharp_corners(geo):
        if not len(keys):
            break
        d = np.linalg.norm(P0 - V[v], axis=1); order = np.argsort(d)
        for i in order[:4]:
            if d[i] > alpha_v*H[i]:
                break
            if keys[i] in moved:
                continue
            if try_move(keys[i], V[v].copy()):
                break
    # projection of the other movable nodes
    A, B = V[S[:, 0]], V[S[:, 1]]; dd = B - A; l2 = np.einsum('kd,kd->k', dd, dd)
    for i, kk in enumerate(keys):
        if kk in moved:
            continue
        p, h = P0[i], H[i]; tol = alpha_e*h
        dv = np.linalg.norm(V - p, axis=1); iv = int(np.argmin(dv))
        if dv[iv] < tol and try_move(kk, V[iv].copy()):
            continue
        t = np.clip(((p - A)*dd).sum(1)/l2, 0, 1); Pr = A + t[:, None]*dd; ds = np.linalg.norm(Pr - p, axis=1)
        ie = int(np.argmin(ds))
        if ds[ie] < tol:
            try_move(kk, Pr[ie])
    new = [(Ts[j], l, root, path, cut_segments(geo, Ts[j])) for j, (T, l, root, path, sid) in enumerate(leaves)]
    return new, len(moved)


def cut_segments(geo, T2):
    """polygon edges that really cut the leaf T2 (a segment touching only a corner does not cut)."""
    V, S = geo.V, geo.S; A, B = V[S[:, 0]], V[S[:, 1]]
    lo, hi = T2.min(0) - 1e-12, T2.max(0) + 1e-12
    cand = np.nonzero(~((np.maximum(A[:, 0], B[:, 0]) < lo[0]) | (np.minimum(A[:, 0], B[:, 0]) > hi[0]) |
                        (np.maximum(A[:, 1], B[:, 1]) < lo[1]) | (np.minimum(A[:, 1], B[:, 1]) > hi[1])))[0]
    hit = cand[lt.segs_hit_tri(A[cand], B[cand], T2)] if len(cand) else cand
    keep = []
    for s_ in hit:
        a_, b_ = A[s_], B[s_]; sc = np.linalg.norm(b_ - a_)
        side = [_cross(b_ - a_, T2[i] - a_) for i in range(3)]
        strict = {np.sign(x) for x in side if abs(x) > 1e-11*sc*np.linalg.norm(T2[0]-T2[1])}
        inside = lt.points_in_tri(np.array([a_, b_]), T2, eps=-1e-12).any()
        if len(strict) == 2 or inside:
            keep.append(s_)
    return np.array(keep, int)


def improve(geo, tree, leaves, radius=0.75, passes=3, verbose=True):
    """Greedy repair of the remaining bad pieces: for each bad leaf, try to move each of its movable corners to the
    nearest polygon vertex or to its projection on the nearest polygon edge (up to radius*h), or back to its lattice
    position, and keep the move that maximises the smallest angle of all the pieces around the node."""
    V, S = geo.V, geo.S; A, B = V[S[:, 0]], V[S[:, 1]]; dd_ = B - A; l2 = np.einsum('kd,kd->k', dd_, dd_)
    key = lambda p: (int(round(p[0]*2**24)), int(round(p[1]*2**24)))
    star = {}
    for j, L in enumerate(tree):
        for k in range(3): star.setdefault(key(L[0][k]), []).append((j, k))
    leaves = [list(L) for L in leaves]
    def pieces_leaf(j, T2, sid):
        if len(sid) == 0:
            return [T2] if geo.in_air(T2.mean(0)[None])[0] else []
        return geo.air_pieces(T2, sid)
    def score(js, Ts):
        mn = 180.0
        for j in js:
            T2 = Ts[j]
            if rm.area(T2)*rm.area(tree[j][0]) <= 0: return -1.0
            sid = cut_segments(geo, T2)
            if len(sid) > 2 or (len(sid) == 2 and len(set(S[sid[0]]) & set(S[sid[1]])) != 1): return -1.0   # leaf rule
            for t in pieces_leaf(j, T2, sid):
                mn = min(mn, angles(t).min())
        return mn
    taken = {}                                              # polygon points occupied by a moved node
    for j, L in enumerate(leaves):
        for k in range(3):
            if not np.allclose(L[0][k], tree[j][0][k]): taken[key(L[0][k])] = key(tree[j][0][k])
    old = rm.SNAP; rm.SNAP = 0.0; nimp = 0
    try:
        for ps in range(passes):
            bad = [j for j, L in enumerate(leaves) if any(not good(t) for t in pieces_leaf(j, L[0], L[4]))]
            if verbose: print(f'  improve pass {ps}: {len(bad)} bad leaves', flush=True)
            changed = False
            for j in bad:
                for k in range(3):
                    kk = key(tree[j][0][k]); inc = star[kk]
                    if len(inc) != 6 or len({tree[i][1] for i, _ in inc}) != 1: continue
                    js = [i for i, _ in inc]; x0 = tree[j][0][k]; cur = leaves[j][0][k]
                    h = min(np.linalg.norm(tree[j][0][i]-tree[j][0][(i+1) % 3]) for i in range(3))
                    cands = [x0.copy()]
                    dv = np.linalg.norm(V - x0, axis=1); iv = int(np.argmin(dv))
                    if dv[iv] < radius*h: cands.append(V[iv].copy())
                    t_ = np.clip(((x0 - A)*dd_).sum(1)/l2, 0, 1); Pr = A + t_[:, None]*dd_; ds = np.linalg.norm(Pr - x0, axis=1)
                    for ie in np.argsort(ds)[:2]:
                        if ds[ie] < radius*h: cands.append(Pr[ie].copy())
                    base = {i: leaves[i][0] for i in js}; best, bx = score(js, base), None
                    for x in cands:
                        if np.allclose(x, cur): continue
                        if any(np.linalg.norm(x - leaves[i][0][c]) < 1e-9*h for i in js for c in range(3) if not np.allclose(leaves[i][0][c], cur)):
                            continue                       # another node of the star already sits there
                        if key(x) in taken and taken[key(x)] != kk:
                            continue                       # a node elsewhere already sits on this polygon point
                        Ts = {}
                        for i, kc in inc:
                            T2 = leaves[i][0].copy(); T2[kc] = x; Ts[i] = T2
                        sc = score(js, Ts)
                        if sc > best + 1e-9: best, bx = sc, Ts
                    if bx is not None:
                        newx = bx[j][k]; taken.pop(key(cur), None); taken[key(newx)] = kk
                        for i in js:
                            leaves[i][0] = bx[i]; leaves[i][4] = cut_segments(geo, bx[i])
                        nimp += 1; changed = True
            if not changed: break
    finally:
        rm.SNAP = old
    return [tuple(L) for L in leaves], nimp


# ---------------------------------------------------------------- pieces, quality loop, report
def pieces_of(geo, leaves):
    old = rm.SNAP; rm.SNAP = 0.0
    try:
        out = []
        for j, (T, l, root, path, sid) in enumerate(leaves):
            if len(sid) == 0:
                out.append([T] if geo.in_air(T.mean(0)[None])[0] else [])
            else:
                out.append(geo.air_pieces(T, sid))
        return out
    finally:
        rm.SNAP = old


def mesh(geo, need_obj, m_check=None, snap_on=True, quality=True, max_extra=MAX_EXTRA, maxit=4, verbose=True):
    """Returns (leaves after snapping, pieces per leaf, info). quality=True: around the corners of the leaves that
    still carry a bad piece, the star is made uniform (all leaves refined to the deepest level of the star) so that
    the node becomes movable, then snapping and repair are redone."""
    requests = []
    key = lambda p: (int(round(p[0]*2**24)), int(round(p[1]*2**24)))
    for it in range(maxit):
        tree, requests, need_eff = conforming_tree(geo, need_obj, requests)
        leaves, nmoved = snap(geo, tree) if snap_on else (tree, 0)
        if snap_on and IMPROVE:
            leaves, nimp = improve(geo, tree, leaves, verbose=False)
        P = pieces_of(geo, leaves)
        bad = [j for j, ps in enumerate(P) if any(not good(t) for t in ps)]
        if verbose:
            print(f'  pass {it}: {len(leaves)} leaves, {nmoved} nodes moved, {len(bad)} bad leaves', flush=True)
        if not quality or not bad:
            break
        star = {}
        for j, L in enumerate(tree):
            for k in range(3): star.setdefault(key(L[0][k]), []).append(L[1])
        newreq = []
        for j in bad:
            for k in range(3):
                levs = star[key(tree[j][0][k])]
                if len(set(levs)) > 1:
                    newreq.append((tree[j][0][k].copy(), max(levs)))
        if not newreq:
            break
        requests += newreq
    return leaves, P, dict(nmoved=nmoved, passes=it + 1, requests=len(requests), l0=max(L[1] for L in leaves),
                           need=need_eff)


def quality_report(geo, leaves, P, air_area=None):
    tris = [t for ps in P for t in ps]
    ang = np.array([angles(t) for t in tris]); ar = np.array([rm.area(t) for t in tris])
    rep = dict(pieces=len(tris), leaves=len(leaves), min_angle=float(ang.min()), max_angle=float(ang.max()),
               frac_bad=float(np.mean((ang.min(1) < THETA_MIN) | (ang.max(1) > THETA_MAX))),
               frac_below_20=float(np.mean(ang.min(1) < 20)), clockwise=int(np.sum(ar <= 0)))
    # conformity on the piece level: hanging nodes between leaves of different levels are allowed (the fine mesh
    # matches by midpoints), so we check it on the common fine level of the two leaves, as rm.nonconforming_faces
    lev = np.array([leaves[j][1] for j, ps in enumerate(P) for _ in ps]); m = int(lev.max())
    corners = np.concatenate([rm.refine_tri(np.asarray(t), m - l) for t, l in zip(tris, lev)])
    E = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    key = np.sort(np.round(E*1e8).astype(np.int64).reshape(-1, 2, 2), axis=1).reshape(-1, 4)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    c = cnt[inv.ravel()]
    rep['edges_shared_more_than_2'] = int(np.sum(c > 2))
    bmid = E[c == 1].mean(1)
    V, S = geo.V, geo.S; A, B = V[S[:, 0]], V[S[:, 1]]; d = B - A; on = np.zeros(len(bmid), bool)
    for i0 in range(0, len(bmid), 4000):
        M = bmid[i0:i0+4000, None, :]
        t = np.clip(np.einsum('nkd,kd->nk', M - A, d)/np.einsum('kd,kd->k', d, d), 0, 1)
        on[i0:i0+4000] = np.linalg.norm(A + t[..., None]*d - M, axis=2).min(1) < 1e-9
    rep['boundary_faces_off_polygon'] = int(np.sum(~on))
    rep['area_pieces'] = float(ar.sum())
    if air_area is not None:
        rep['area_air'] = float(air_area); rep['area_rel_err'] = float(abs(ar.sum() - air_area)/air_area)
    return rep, ang
