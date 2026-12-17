import numpy as np, json, itertools
from core import tt_svd
L = 16; h = L // 2; N = 2 ** h; EPS = 1e-3
t = (np.arange(N) + .5) / N; X, Y = np.meshgrid(t, t, indexing='ij')
th = np.pi / 6; c, s = np.cos(th), np.sin(th)
U = (X - .5) * c + (Y - .5) * s; V = -(X - .5) * s + (Y - .5) * c
FUN = {'disque': ((X - .52) ** 2 + (Y - .47) ** 2 < .35 ** 2),
       'ellipse_30deg': ((U / .4) ** 2 + (V / .15) ** 2 < 1),
       'demi-plan_pente_0.37': (Y > .37 * X + .1)}
def unf(F, nx, ny):
    A = F.reshape([2] * h + [2] * h)
    rows = list(range(nx)) + list(range(h, h + ny)); cols = [i for i in range(2 * h) if i not in rows]
    return A.transpose(rows + cols).reshape(2 ** (nx + ny), -1)
def seq_to_perm(seq):  # seq of 'x'/'y' -> axis permutation of the 2h bits
    ix = iy = 0; p = []
    for a in seq:
        if a == 'x': p.append(ix); ix += 1
        else: p.append(h + iy); iy += 1
    return p
res = {}
for name, F in FUN.items():
    F = F.astype(float) / N; nF = np.linalg.norm(F); delta = EPS * nF / np.sqrt(L - 1)
    R = np.zeros((h + 1, h + 1), int)
    for nx in range(h + 1):
        for ny in range(h + 1):
            if 0 < nx + ny < L:
                sv = np.linalg.svd(unf(F, nx, ny), compute_uv=False)
                tail = np.sqrt(np.cumsum(sv[::-1] ** 2))[::-1]; R[nx, ny] = max(1, (tail > delta).sum())
            else: R[nx, ny] = 1
    # DP: minimise sum of core sizes r_prev*2*r_next along monotone lattice paths
    best = {(0, 0): (0, '')}
    for k in range(1, L + 1):
        for nx in range(max(0, k - h), min(h, k) + 1):
            ny = k - nx; cands = []
            if nx > 0 and (nx - 1, ny) in best: cands.append((best[(nx-1, ny)][0] + 2 * R[nx-1, ny] * R[nx, ny], best[(nx-1, ny)][1] + 'x'))
            if ny > 0 and (nx, ny - 1) in best: cands.append((best[(nx, ny-1)][0] + 2 * R[nx, ny-1] * R[nx, ny], best[(nx, ny-1)][1] + 'y'))
            best[(nx, ny)] = min(cands)
    seqs = {'Morton': 'xy' * h, 'bits séparés': 'x' * h + 'y' * h, 'optimal (DP)': best[(h, h)][1]}
    rng = np.random.default_rng(0)
    for i in range(30):
        q = np.array(list('x' * h + 'y' * h)); rng.shuffle(q); seqs[f'aléatoire {i}'] = ''.join(q)
    out = {}
    for k, sq in seqs.items():
        T = F.reshape([2] * L).transpose(seq_to_perm(sq)).reshape(-1)
        r, Rr, p = tt_svd(T, L, EPS)
        out[k] = dict(seq=sq, ranks=r, np=p, err=float(np.linalg.norm(Rr - T) / nF))
    res[name] = dict(R=R.tolist(), orders=out)
    print(name, {k: (v['seq'] if not k.startswith('al') else '', max(v['ranks']), v['np']) for k, v in out.items() if not k.startswith('al')},
          'random np min/med/max', np.min([v['np'] for k, v in out.items() if k.startswith('al')]), np.median([v['np'] for k, v in out.items() if k.startswith('al')]), np.max([v['np'] for k, v in out.items() if k.startswith('al')]))
json.dump(res, open('order.json', 'w'))
