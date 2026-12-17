import numpy as np

# ---------- polygons ----------
def area_centroid(P):
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2
    if abs(A) < 1e-300:
        return 0.0, P.mean(0)
    cx = ((x + x1) * cr).sum() / (6 * A); cy = ((y + y1) * cr).sum() / (6 * A)
    return abs(A), np.array([cx, cy])

def clip(P, n, c, keep_le):
    """Keep part of convex polygon P with n.x <= c (keep_le) or n.x > c."""
    s = P @ n - c
    if not keep_le: s = -s
    out = []
    m = len(P)
    for i in range(m):
        a, b = P[i], P[(i + 1) % m]; sa, sb = s[i], s[(i + 1) % m]
        if sa <= 0: out.append(a)
        if (sa < 0 < sb) or (sb < 0 < sa):
            t = sa / (sa - sb); out.append(a + t * (b - a))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))

def split(P, n, c):
    return clip(P, n, c, True), clip(P, n, c, False)

def midpoint_cut(P):
    lo, hi = P.min(0), P.max(0)
    ax = 0 if (hi[0] - lo[0]) >= (hi[1] - lo[1]) * (1 - 1e-12) else 1
    n = np.zeros(2); n[ax] = 1.0
    if len(P) == 4 and all(np.allclose(np.sort(P[:, q]), [lo[q]] * 2 + [hi[q]] * 2) for q in (0, 1)):
        return n, 0.5 * (lo[ax] + hi[ax])  # axis-aligned rectangle: midpoint = half area
    A = area_centroid(P)[0]; a, b = lo[ax], hi[ax]
    for _ in range(60):  # cut at half area
        m = 0.5 * (a + b); P0 = clip(P, n, m, True)
        if (area_centroid(P0)[0] if len(P0) else 0) < A / 2: a = m
        else: b = m
    return n, 0.5 * (a + b)

# ---------- tree ----------
def build_tree(L, choose_cut):
    """Full binary tree of depth L on [0,1]^2. choose_cut(P) -> (n,c,oriented) or None.
    Returns heap arrays (normals, offsets), leaf areas, centroids, number of oriented cuts."""
    Nn = 2 ** L
    nrm = np.zeros((Nn, 2)); off = np.zeros(Nn)
    cells = [np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])]
    n_orient = 0
    for d in range(L):
        new = []
        for k, P in enumerate(cells):
            idx = 2 ** d + k
            A, _ = area_centroid(P)
            res = choose_cut(P)
            ok = False
            if res is not None:
                n, c = res
                P0, P1 = split(P, n, c)
                a0 = area_centroid(P0)[0] if len(P0) else 0; a1 = area_centroid(P1)[0] if len(P1) else 0
                ok = min(a0, a1) > 1e-6 * A
                if ok: n_orient += 1
            if not ok:
                n, c = midpoint_cut(P); P0, P1 = split(P, n, c)
            nrm[idx] = n; off[idx] = c
            new += [P0, P1]
        cells = new
    ac = [area_centroid(P) for P in cells]
    areas = np.array([a for a, _ in ac]); cents = np.array([g for _, g in ac])
    return nrm, off, areas, cents, n_orient

def locate(nrm, off, L, X):
    idx = np.ones(len(X), dtype=np.int64)
    for _ in range(L):
        side = (np.einsum('ij,ij->i', X, nrm[idx]) > off[idx]).astype(np.int64)
        idx = 2 * idx + side
    return idx - 2 ** L

# ---------- TT ----------
def tt_svd(v, L, eps):
    """TT-SVD of a vector of size 2^L, relative Frobenius tolerance eps. Returns ranks, reconstruction."""
    nrm = np.linalg.norm(v); delta = eps * nrm / np.sqrt(max(L - 1, 1))
    C = v.reshape(1, -1); r = 1; ranks = []; cores = []
    for k in range(L - 1):
        C = C.reshape(r * 2, -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]  # tail[j] = norm of s[j:]
        rn = max(1, int((tail > delta).sum())) if eps > 0 else max(1, int((s > 1e-12 * s[0]).sum()))
        cores.append(U[:, :rn].reshape(r, 2, rn)); C = s[:rn, None] * Vt[:rn]; r = rn; ranks.append(rn)
    cores.append(C.reshape(r, 2, 1))
    R = cores[0].reshape(2, -1)
    for G in cores[1:]:
        R = (R @ G.reshape(G.shape[0], -1)).reshape(-1, G.shape[2])
    nparam = sum(G.size for G in cores)
    return ranks, R.reshape(-1), nparam

def morton_perm(L):
    h = L // 2
    return [a for k in range(h) for a in (k, h + k)]
