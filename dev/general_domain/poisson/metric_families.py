"""Span of the pulled-back metrics per family of cut patches, and per-patch QTT rank of the
metric vs the number of fine levels m. Families: bilinear quads, Duffy with min angle >= 20 deg,
Duffy with min angle < 20 deg ('flat'). Metric fields: |det J|/h^2, G = |det J| J^-1 J^-T."""
import numpy as np, json, sys
from mesh2 import star_polygon, build_mesh
from ttsparse import tt_svd_vector

def fields(Qd, m, h):
    q0, q1, q2, q3 = Qd; M = 2**m; s = (np.arange(M)+0.5)/M; S, T = np.meshgrid(s, s, indexing='ij')
    S, T = S[..., None], T[..., None]
    Xs = (1-T)*(q1-q0) + T*(q2-q3); Xt = (1-S)*(q3-q0) + S*(q2-q1)
    a, c = Xs[..., 0], Xs[..., 1]; b, d = Xt[..., 0], Xt[..., 1]
    det = a*d - b*c; ad = np.abs(det)
    # G = |det| J^-1 J^-T, J = [[a,b],[c,d]] -> J^-1 = [[d,-b],[-c,a]]/det
    g11 = (d*d + b*b)/ad; g12 = -(d*c + b*a)/ad; g22 = (c*c + a*a)/ad
    return [ad/h**2, g11, g12, g22]

def min_angle(Qd):
    pts = []
    for c in Qd:
        if not any(np.linalg.norm(c-p) < 1e-12 for p in pts): pts.append(c)
    pts = np.array(pts); n = len(pts); ang = []
    for i in range(n):
        u = pts[i-1]-pts[i]; v = pts[(i+1) % n]-pts[i]
        ang.append(np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1))))
    return min(ang)

def interleave(F, m):
    return F.reshape((2,)*m + (2,)*m).transpose([k for i in range(m) for k in (i, m+i)]).ravel()

P = star_polygon(); out = {}
for l0 in [3, 4]:
    pa, Q, _ = build_mesh(P, l0); h = 1/2**l0
    cut = [p for p in pa if not (p['kind'] == 'quad' and np.allclose(np.ptp(p['Q'], 0), h))]
    fam = {'quad': [], 'duffy_ok': [], 'duffy_flat': []}
    for p in cut:
        k = 'quad' if p['kind'] == 'quad' else ('duffy_flat' if min_angle(p['Q']) < 20 else 'duffy_ok')
        fam[k].append(p)
    res = {k: dict(n=len(v)) for k, v in fam.items()}
    # 1) span of the (normalised) metric fields, m = 5 (32x32 reference grid)
    for k, v in list(fam.items()) + [('all', cut), ('quad+duffy_ok', fam['quad']+fam['duffy_ok'])]:
        rows = []
        for p in v:
            for f in fields(p['Q'], 5, h): rows.append(f.ravel()/np.linalg.norm(f))
        sv = np.linalg.svd(np.array(rows), compute_uv=False); sv /= sv[0]
        res.setdefault(k, {})['span_dim'] = {str(t): int(np.sum(sv > t)) for t in [1e-2, 1e-3, 1e-4, 1e-6]}
        res[k]['n_fields'] = len(rows)
    # 2) per-patch QTT rank of the metric fields vs m (max over the 4 fields), worst and median per family
    for k, v in fam.items():
        res[k]['qtt_rank_vs_m'] = {}
        for m in [4, 6, 8, 10]:
            rk = {1e-4: [], 1e-8: []}
            for p in v:
                for dl in rk:
                    rk[dl].append(max(max(c.shape[2] for c in tt_svd_vector(interleave(f, m), [2]*(2*m), dl)) for f in fields(p['Q'], m, h)))
            res[k]['qtt_rank_vs_m'][m] = {str(dl): dict(max=int(max(r)), median=float(np.median(r))) for dl, r in rk.items()} if v else {}
            print(l0, k, m, res[k]['qtt_rank_vs_m'][m], flush=True)
    out[l0] = res
    print(l0, json.dumps({k: (r.get('n'), r['span_dim']) for k, r in res.items()}), flush=True)
json.dump(out, open('results/metric_families.json', 'w'), indent=1)
