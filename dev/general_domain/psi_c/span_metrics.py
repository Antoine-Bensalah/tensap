"""Dimension of the span of the metrics G_c of mapped cut cells (polygonal obstacle).

For each box of level l0 crossed by exactly one polygon edge (no vertex inside),
the fluid piece (box minus obstacle) is split into 1-3 quadrilaterals, each sent to
the reference square by a bilinear map (wall side -> t=0). We sample
g11, g12, g22 (G = |det J| J^-1 J^-T) and |det J| (normalised by box area) on an
n x n reference grid and compute the numerical rank of the family over all quads.
"""
import numpy as np, json, sys

def naca(n=40, t=0.12, chord=0.6, x0=0.2, y0=0.5, alpha=0.2):
    b = np.linspace(0, np.pi, n//2+1)
    x = 0.5*(1-np.cos(b))
    yt = 5*t*(0.2969*np.sqrt(x)-0.1260*x-0.3516*x**2+0.2843*x**3-0.1036*x**4)
    up = np.c_[x[::-1], yt[::-1]]; lo = np.c_[x[1:-1], -yt[1:-1]]
    P = np.r_[up, lo]*chord
    c, s = np.cos(alpha), np.sin(alpha)
    P = P @ np.array([[c, -s], [s, c]]).T + [x0, y0]
    return P

def star(n=12, r0=0.25, amp=0.08, seed=0):
    rng = np.random.default_rng(seed)
    th = np.sort(rng.uniform(0, 2*np.pi, n))
    r = r0 + amp*rng.uniform(-1, 1, n)
    return np.c_[0.5+r*np.cos(th), 0.5+r*np.sin(th)]

def ccw(P):
    a = 0.5*np.sum(P[:,0]*np.roll(P[:,1],-1)-np.roll(P[:,0],-1)*P[:,1])
    return P if a > 0 else P[::-1]

def seg_box(p, q, lo, hi):
    # Liang-Barsky: does segment pq intersect the open box?
    d = q-p; t0, t1 = 0.0, 1.0
    for k in range(2):
        if abs(d[k]) < 1e-15:
            if p[k] <= lo[k] or p[k] >= hi[k]: return False
        else:
            a, b = (lo[k]-p[k])/d[k], (hi[k]-p[k])/d[k]
            a, b = min(a,b), max(a,b)
            t0, t1 = max(t0,a), min(t1,b)
            if t0 >= t1: return False
    return True

def clip_halfplane(poly, p, n):
    # keep points x with (x-p).n >= 0
    out = []
    m = len(poly)
    for i in range(m):
        a, b = poly[i], poly[(i+1)%m]
        fa, fb = (a-p)@n, (b-p)@n
        if fa >= 0: out.append(a)
        if fa*fb < 0:
            out.append(a + (b-a)*fa/(fa-fb))
    return np.array(out)

def on_wall(x, p, n, tol=1e-9):
    return abs((x-p)@n) < tol

def quads_of_piece(poly, p, n):
    """Split fluid piece into quads with wall side first when present."""
    m = len(poly)
    # rotate so that poly[0], poly[1] is the wall edge
    for s in range(m):
        if on_wall(poly[s], p, n) and on_wall(poly[(s+1)%m], p, n):
            poly = np.roll(poly, -s, axis=0); break
    if m == 4:
        return [poly]
    if m == 3:
        g = poly.mean(0); mid = lambda i, j: 0.5*(poly[i]+poly[j])
        return [np.array([poly[0], mid(0,1), g, mid(2,0)]),
                np.array([mid(0,1), poly[1], mid(1,2), g]),
                np.array([g, mid(1,2), poly[2], mid(2,0)])]
    if m == 5:
        A, B = poly[0], poly[1]; M = 0.5*(A+B)
        # poly = A, B, c1, c2, c3 ; c2 is the corner opposite the removed one
        return [np.array([M, B, poly[2], poly[3]]), np.array([A, M, poly[3], poly[4]])]
    return None

def metrics(Q, n):
    s = (np.arange(n)+0.5)/n
    S, T = np.meshgrid(s, s, indexing='ij')
    q0, q1, q2, q3 = Q
    dxs = (1-T)[...,None]*(q1-q0) + T[...,None]*(q2-q3)
    dxt = (1-S)[...,None]*(q3-q0) + S[...,None]*(q2-q1)
    J11, J21 = dxs[...,0], dxs[...,1]; J12, J22 = dxt[...,0], dxt[...,1]
    det = J11*J22-J12*J21
    ad = np.abs(det)
    # G = |det| J^-1 J^-T = (1/|det|) adj(J) adj(J)^T
    a11, a12, a21, a22 = J22, -J12, -J21, J11
    g11 = (a11**2+a12**2)/ad; g12 = (a11*a21+a12*a22)/ad; g22 = (a21**2+a22**2)/ad
    return g11.ravel(), g12.ravel(), g22.ravel(), ad.ravel(), det.min()*det.max() > 0

def collect(P, l0, n=32, tau=0.0):
    P = ccw(P); N = 2**l0; h = 1.0/N
    E = [(P[i], P[(i+1)%len(P)]) for i in range(len(P))]
    rows = {k: [] for k in ['g11','g12','g22','det']}
    stats = dict(cut=0, vertex=0, quads=0, slivers=0, folded=0, ncase={3:0,4:0,5:0})
    for i in range(N):
        for j in range(N):
            lo = np.array([i*h, j*h]); hi = lo+h
            hits = [e for e in E if seg_box(e[0], e[1], lo, hi)]
            if not hits: continue
            vin = [v for v in P if np.all(v > lo) and np.all(v < hi)]
            if vin or len(hits) > 1:
                stats['vertex'] += 1; continue
            p, q = hits[0]; d = q-p
            nrm = np.array([d[1], -d[0]]); nrm /= np.linalg.norm(nrm)  # outward (right of CCW edge)
            box = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
            piece = clip_halfplane(box, p, nrm)
            if len(piece) < 3: continue
            area = 0.5*abs(np.sum(piece[:,0]*np.roll(piece[:,1],-1)-np.roll(piece[:,0],-1)*piece[:,1]))/h**2
            stats['cut'] += 1
            if area < tau:
                stats['slivers'] += 1; continue
            stats['ncase'][len(piece)] = stats['ncase'].get(len(piece),0)+1
            for Q in quads_of_piece((piece-lo)/h, (p-lo)/h, nrm):
                g11, g12, g22, det, ok = metrics(Q, n)
                if not ok: stats['folded'] += 1; continue
                for k, v in zip(['g11','g12','g22','det'], [g11,g12,g22,det]): rows[k].append(v)
                stats['quads'] += 1
    return rows, stats

def numrank(M, tols=(1e-2, 1e-3, 1e-6)):
    if len(M) == 0: return [0]*len(tols)
    s = np.linalg.svd(np.array(M), compute_uv=False)
    tot = np.sqrt(np.cumsum(s[::-1]**2))[::-1]  # tail norms
    nrm = np.linalg.norm(s)
    return [int(np.sum(tot > t*nrm)) for t in tols]

if __name__ == '__main__':
    out = []
    for name, P in [('naca40', naca(40)), ('naca200', naca(200)), ('star12', star(12))]:
        for tau in [0.0, 0.05]:
            for l0 in [4, 5, 6, 7, 8]:
                rows, st = collect(P, l0, tau=tau)
                r = {k: numrank(rows[k]) for k in rows}
                allc = [np.concatenate(v) for v in zip(*[rows[k] for k in rows])] if st['quads'] else []
                rec = dict(poly=name, tau=tau, l0=l0, **{k: v for k, v in st.items() if k != 'ncase'},
                           cases={str(k): v for k, v in st['ncase'].items()},
                           rank_g11=r['g11'], rank_g12=r['g12'], rank_g22=r['g22'], rank_det=r['det'],
                           rank_all=numrank(allc))
                out.append(rec)
                print(name, 'tau', tau, 'l0', l0, 'cut', st['cut'], 'vtx', st['vertex'], 'quads', st['quads'],
                      'slv', st['slivers'], 'fold', st['folded'], 'g11', r['g11'], 'g12', r['g12'], 'g22', r['g22'], 'det', r['det'], 'all', rec['rank_all'], flush=True)
    json.dump(out, open('span_metrics.json', 'w'), indent=1)
