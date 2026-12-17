import numpy as np, sys, json, time
from core import *

def inside_mask(P, X):
    # convex CCW polygon
    m = len(P); ok = np.ones(len(X), bool)
    for i in range(m):
        a, b = P[i], P[(i + 1) % m]
        ok &= (b[0]-a[0])*(X[:,1]-a[1]) - (b[1]-a[1])*(X[:,0]-a[0]) >= -1e-14
    return ok

# ---------- case definitions ----------
def make_voronoi(rng, k=6):
    S = rng.uniform(0.1, 0.9, (k, 2)); vals = rng.permutation(np.linspace(0.2, 1.0, k))
    lab = lambda X: np.argmin(((X[:, None, :] - S[None]) ** 2).sum(-1), 1)
    f = lambda X: vals[lab(X)]
    def cut(P):
        _, g = area_centroid(P)
        Q = P + 1e-6 * (g - P)
        L_ = np.unique(lab(Q))
        if len(L_) == 1: return None
        best, bb = None, -1
        for a in range(len(L_)):
            for b in range(a + 1, len(L_)):
                i, j = L_[a], L_[b]
                n = S[j] - S[i]; c = (S[j] @ S[j] - S[i] @ S[i]) / 2
                P0, P1 = split(P, n, c)
                if len(P0) == 0 or len(P1) == 0: continue
                m = min(area_centroid(P0)[0], area_centroid(P1)[0])
                if m > bb: best, bb = (n, c), m
        return best
    return f, cut

def make_curved(rng, shape, gname):
    c0 = np.array([0.5, 0.5]) + rng.uniform(-0.05, 0.05, 2); th0 = rng.uniform(0, 2 * np.pi)
    if shape == 'disk':
        phi = lambda X: np.sqrt(((X - c0) ** 2).sum(-1)) - 0.35
    else:
        def phi(X):
            D = X - c0; rho = np.sqrt((D ** 2).sum(-1)); th = np.arctan2(D[:, 1], D[:, 0])
            return rho - (0.3 + 0.08 * np.cos(5 * (th - th0)))
    g = (lambda X: np.ones(len(X))) if gname == 'one' else (lambda X: np.exp(X[:, 0]) * np.cos(3 * X[:, 1]))
    f = lambda X: g(X) * (phi(X) < 0)
    t = np.linspace(0, 1, 33)[:-1]
    def cut(P):
        m = len(P)
        B = np.concatenate([P[i] + t[:, None] * (P[(i+1) % m] - P[i]) for i in range(m)])
        lo, hi = P.min(0), P.max(0)
        G = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 14)[1:-1], np.linspace(lo[1], hi[1], 14)[1:-1]), -1).reshape(-1, 2)
        G = G[inside_mask(P, G)]
        s = phi(np.concatenate([B, G]))
        if s.min() >= 0 or s.max() < 0: return None
        sb = phi(B); nb = len(B); pts = []
        for i in range(nb):
            a, b = B[i], B[(i + 1) % nb]; fa, fb = sb[i], sb[(i + 1) % nb]
            if abs(fa) < 1e-13: pts.append(a); continue
            if fa * fb < 0:
                for _ in range(50):
                    mid = 0.5 * (a + b); fm = phi(mid[None])[0]
                    if fa * fm <= 0: b, fb = mid, fm
                    else: a, fa = mid, fm
                pts.append(0.5 * (a + b))
        if len(pts) < 2: return None
        pts = np.array(pts); best, bl = None, 0
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            l = np.linalg.norm(b - a)
            if l > bl: bl, best = l, (a, b)
        if bl < 1e-12: return None
        a, b = best; d = b - a; n = np.array([-d[1], d[0]]) / bl
        return n, n @ a
    return f, cut

# ---------- evaluation ----------
EPS = [1e-2, 1e-3]
def evaluate(f, cut, L, X, fX):
    out = {}
    nf = np.sqrt(np.mean(fX ** 2))
    # grid methods
    N = 2 ** (L // 2)
    t = (np.arange(N) + 0.5) / N
    Gx, Gy = np.meshgrid(t, t, indexing='ij')
    F = f(np.stack([Gx.ravel(), Gy.ravel()], 1)).reshape(N, N)
    ix = np.minimum((X[:, 0] * N).astype(int), N - 1); iy = np.minimum((X[:, 1] * N).astype(int), N - 1)
    disc = np.sqrt(np.mean((fX - F[ix, iy]) ** 2)) / nf
    for name, perm in [('morton', morton_perm(L)), ('separe', list(range(L)))]:
        T = F.reshape([2] * L).transpose(perm).reshape(-1)
        r0, _, p0 = tt_svd(T, L, 1e-8)
        res = {'disc': disc, 'rank_exact': max(r0), 'np_exact': p0}
        for e in EPS:
            r, R, p = tt_svd(T, L, e)
            Fr = R.reshape([2] * L).transpose(np.argsort(perm)).reshape(N, N)
            res[f'rank_{e}'] = max(r); res[f'np_{e}'] = p
            res[f'err_{e}'] = np.sqrt(np.mean((fX - Fr[ix, iy]) ** 2)) / nf
        out[name] = res
    # oriented tree
    nrm, off, areas, cents, no = build_tree(L, cut)
    v = f(cents); w = np.sqrt(areas)
    leaf = locate(nrm, off, L, X)
    res = {'disc': np.sqrt(np.mean((fX - v[leaf]) ** 2)) / nf, 'n_orient': no}
    r0, _, p0 = tt_svd(v * w, L, 1e-8)
    res.update(rank_exact=max(r0), np_exact=p0 + 2 * no)
    for e in EPS:
        r, R, p = tt_svd(v * w, L, e)
        vr = R / w
        res[f'rank_{e}'] = max(r); res[f'np_{e}'] = p + 2 * no
        res[f'err_{e}'] = np.sqrt(np.mean((fX - vr[leaf]) ** 2)) / nf
    out['oriente'] = res
    return out

if __name__ == '__main__':
    case = sys.argv[1]; Ls = [int(a) for a in sys.argv[2].split(',')]; nreal = int(sys.argv[3])
    results = []
    Xrng = np.random.default_rng(0); X = Xrng.uniform(0, 1, (200000, 2))
    for s in range(nreal):
        rng = np.random.default_rng(100 + s)
        if case == 'voronoi': f, cut = make_voronoi(rng)
        else:
            shape, gname = case.split('_'); f, cut = make_curved(rng, shape, gname)
        fX = f(X)
        for L in Ls:
            t0 = time.time(); o = evaluate(f, cut, L, X, fX)
            results.append({'case': case, 'real': s, 'L': L, **{f'{m}.{k}': v for m, d in o.items() for k, v in d.items()}})
            print(case, s, L, f'{time.time()-t0:.1f}s', {m: (d['rank_exact'], d['rank_0.01'], round(d['err_0.01'], 4)) for m, d in o.items()}, flush=True)
    json.dump(results, open(f'res_{case}.json', 'w'), default=float)
