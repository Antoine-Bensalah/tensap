"""Complex-shifted Laplacian A_k = A - (1 - i/2) k^2 M in QTT on one red-refined triangle: operator by automaton,
BPX with complex level weights by automaton, AMEn (complex) on C_k A_k u = C_k b.
Level weights (no sparse assembly): w_l = w0 / (1 - alpha k^2 |T| 4^-l / e_(m-l)), with |T| 4^-l = int hat^2
and e_j the energy of a level-l hat sampled on j finer levels (measured once, bpx_sparse). Reference: sparse LU
(m <= REF_MAX). Usage: shift_tt.py k m1 m2 ...   (env EPS, W0, EPS_OP, REF_MAX)"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch, torchtt as tntt
import automaton as au, bpx_tt as bt

EPS = float(os.environ.get('EPS', 1e-8)); W0 = float(os.environ.get('W0', 0.15))
EPS_OP = float(os.environ.get('EPS_OP', 1e-10)); REF_MAX = int(os.environ.get('REF_MAX', 9))
ALPHA = 1 - 0.5j
E_J = {1: 2.322, 2: 2.902, 3: 3.192, 4: 3.349, 5: 3.422}            # energy of sampled hats, j = m - l
d = np.load('results/automaton_diamond_T.npz'); a1, M1, b1, T = d['alpha'], d['M'], d['beta'], d['T']
E = np.stack([T[1]-T[0], T[2]-T[0]], 1); AREA = 0.5*abs(np.linalg.det(E))
TC = lambda cores: tntt.TT([torch.tensor(np.ascontiguousarray(c), dtype=torch.complex128) for c in cores])


def real_parts(X):
    """Real and imaginary parts of a complex TT (vector or matrix) as real TTs, by the 2x2 real block form of
    each core entry (a + ib -> [[a, -b], [b, a]]): ranks doubled, exact, then rounded."""
    out = []
    for part in (0, 1):
        cores = []; d = len(X.cores)
        for k, G in enumerate(X.cores):
            R, I = G.real, G.imag
            top = torch.cat([R, -I], -1); bot = torch.cat([I, R], -1)          # rows: [R -I], [I R]
            Bk = torch.cat([top, bot], 0)                                       # (2r, ..., 2r')
            if k == 0:
                Bk = Bk[part:part+1] if part == 0 else bot[:1]                  # row block 'part' of the 1x1 entry
                if part == 0:
                    Bk = top[:1]
            if k == d-1:
                Bk = Bk[..., :1]                                                # column block 0
            cores.append(Bk.contiguous())
        out.append(tntt.TT(cores).round(1e-14))
    return out


def realify_op(B, eps):
    """Real 2x2 block form [[Br, -Bi], [Bi, Br]] with the real/imaginary index as a first mode of size 2.
    torchTT's AMEn does not handle complex nonsymmetric systems (checked on m = 5 against a dense solve)."""
    Br, Bi = real_parts(B)
    I2 = tntt.TT(torch.eye(2, dtype=torch.float64), [(2, 2)])
    J = tntt.TT(torch.tensor([[0., -1.], [1., 0.]], dtype=torch.float64), [(2, 2)])
    return (tntt.kron(I2, Br) + tntt.kron(J, Bi)).round(eps)


def realify_vec(x):
    xr, xi = real_parts(x)
    e0 = tntt.TT(torch.tensor([1., 0.], dtype=torch.float64)); e1 = tntt.TT(torch.tensor([0., 1.], dtype=torch.float64))
    return (tntt.kron(e0, xr) + tntt.kron(e1, xi)).round(1e-14)


def complexify(y):
    """Inverse of realify_vec: first core index 0 -> real part, 1 -> imaginary part."""
    c0 = y.cores[0]; rest = [c.to(torch.complex128) for c in y.cores[1:]]
    first = (c0[:, 0, :] + 1j*c0[:, 1, :]).to(torch.complex128)            # (1, r1)
    rest[0] = torch.einsum('ab,bic->aic', first, rest[0])
    return tntt.TT(rest)


def diag_table():
    m = 5; o, v, dist = au.cell_lattice(m)
    D = au.tt_full(au.cores_from_automaton(a1, M1, b1, m)).diagonal()
    return {(0, 0, int(o[i]), int(o[i])) + au._cap(dist[i]): float(D[i]) for i in range(4**m)}


def shifted_bpx(m, k, tabD):
    shift = ALPHA*k**2*AREA/4**m                                   # mass of one fine cell times alpha k^2
    tab = {s: 1.0/(v - shift) for s, v in tabD.items()}
    re = au.tt_cores(m, {s: z.real for s, z in tab.items()}); im = au.tt_cores(m, {s: z.imag for s, z in tab.items()})
    Dc = [c.astype(complex) for c in re]; Dc[-1] = Dc[-1] + 1j*im[-1]   # same automaton, table in the last core
    wl = lambda l: W0/(1 - ALPHA*k**2*AREA*4.0**-l/E_J.get(m-l, 3.45))
    return TC(bt.tt_add(Dc, bt.aux_cores(m, wl)))


if __name__ == '__main__':
    k = float(sys.argv[1]); tabD = diag_table()
    for m in map(int, sys.argv[2:]):
        rec = dict(k=k, m=m, cells=4.0**m, eps=EPS, kh=k*2.0**-m)
        t0 = time.time()
        A = TC(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
        Ak = (A - (ALPHA*k**2*AREA/4**m)*tntt.TT([c.to(torch.complex128) for c in tntt.eye([4]*m).cores])).round(1e-13)
        # right-hand side: a localised smooth source (Gaussian-like product of barycentric coordinates)
        lam = [(1.0, -1.0, -1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        f = TC(au.affine_cell_tt(m, *lam[0]))
        for j in (1, 2):
            f = (f*TC(au.affine_cell_tt(m, *lam[j]))).round(1e-14)
        b = (AREA/4**m)*f
        C = shifted_bpx(m, k, tabD).round(1e-12)
        B = (C @ Ak).round(EPS_OP); rhs = (C @ b).round(1e-14)
        rec.update(C_ranks=max(C.R), CA_ranks=max(B.R), t_build=round(time.time()-t0, 2))
        t0 = time.time()
        Br = realify_op(B, EPS_OP); rr = realify_vec(rhs); rec['Breal_ranks'] = max(Br.R)
        y = tntt.solvers.amen_solve(Br, rr, eps=EPS, nswp=40, preconditioner='c', verbose=False)
        x = complexify(y)
        rec.update(t_amen=round(time.time()-t0, 2), x_rank=max(x.R),
                   residual=float((Ak @ x - b).norm()/b.norm()), prec_residual=float((B @ x - rhs).norm()/rhs.norm()))
        if m <= REF_MAX:   # sparse reference of the same discrete problem
            import types
            for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
                sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                                 unary_union=None, MultiPolygon=None))
            import scipy.sparse as sp, scipy.sparse.linalg as spla
            from redtri import tri_cells
            from fvdiamond import assemble
            _, _, geo = assemble(tri_cells([T], m), lambda X: 0*X[:, 0], lambda X: 0*X[:, 0], lambda X: np.ones(len(X), bool))
            As = (geo['Acell'] - ALPHA*k**2*sp.diags(geo['area'])).tocsc()
            uref = spla.spsolve(As, b.full().reshape(-1).numpy())
            xs = x.full().reshape(-1).numpy()
            rec['err_vs_sparse'] = float(np.linalg.norm(xs-uref)/np.linalg.norm(uref))
        print(json.dumps(rec), flush=True)
        with open('results/shift_tt.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
