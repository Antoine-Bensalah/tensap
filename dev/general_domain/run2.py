import numpy as np, sys, json, time
from core import *
from run import make_curved
X = np.random.default_rng(0).uniform(0, 1, (200000, 2))
x0 = np.array([-0.4, -0.3]); a = 0.3; d = np.array([np.cos(a), np.sin(a)])
G = {'exp': lambda P: np.exp(P[:, 0]) * np.cos(3 * P[:, 1]),
     'pw20': lambda P: np.cos(20 * P @ d), 'pw60': lambda P: np.cos(60 * P @ d),
     'cyl20': lambda P: np.cos(20 * np.linalg.norm(P - x0, axis=1)),
     'cyl60': lambda P: np.cos(60 * np.linalg.norm(P - x0, axis=1))}
EPS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6]
shape = sys.argv[1]; Ls = [int(v) for v in sys.argv[2].split(',')]
rng = np.random.default_rng(100)
_, cut = make_curved(np.random.default_rng(100), shape if shape != 'square' else 'disk', 'one')
if shape != 'square':
    # recover phi via a g=1 instance
    f1, _ = make_curved(np.random.default_rng(100), shape, 'one'); mask = lambda P: f1(P)
else:
    cut = lambda P: None; mask = lambda P: np.ones(len(P))
out = []
for L in Ls:
    t0 = time.time()
    N = 2 ** (L // 2); t = (np.arange(N) + .5) / N
    Gx, Gy = np.meshgrid(t, t, indexing='ij'); Pc = np.stack([Gx.ravel(), Gy.ravel()], 1)
    ix = np.minimum((X[:, 0] * N).astype(int), N - 1); iy = np.minimum((X[:, 1] * N).astype(int), N - 1)
    meths = ['morton', 'separe']
    if shape != 'square':
        nrm, off, areas, cents, no = build_tree(L, cut); leaf = locate(nrm, off, L, X); meths.append('oriente')
    for gname, g in G.items():
        f = lambda P: g(P) * mask(P)
        fX = f(X); nf = np.sqrt(np.mean(fX ** 2))
        F = f(Pc).reshape(N, N)
        for m in meths:
            if m == 'oriente':
                w = np.sqrt(areas); T = f(cents) * w; extra = 2 * no
                back = lambda R: (R / w)[leaf]
            else:
                perm = morton_perm(L) if m == 'morton' else list(range(L))
                T = F.reshape([2] * L).transpose(perm).reshape(-1); extra = 0
                back = lambda R, perm=perm: R.reshape([2] * L).transpose(np.argsort(perm)).reshape(N, N)[ix, iy]
            disc = np.sqrt(np.mean((fX - back(T)) ** 2)) / nf
            for e in EPS:
                r, R, p = tt_svd(T, L, e)
                err = np.sqrt(np.mean((fX - back(R)) ** 2)) / nf
                out.append(dict(shape=shape, L=L, g=gname, m=m, eps=e, rank=max(r), np=p + extra, err=err, disc=disc))
    print(shape, L, f'{time.time()-t0:.0f}s', flush=True)
    json.dump(out, open(f'res2_{shape}.json', 'w'))
