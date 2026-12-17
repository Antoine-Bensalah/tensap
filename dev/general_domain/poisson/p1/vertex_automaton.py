"""Vertex automaton for the P1 twin: closed-form TT of the grid part of A (no sparse matrix, no SVD of A).

Grid part = contributions of the uncut pieces (vertices with z = 0 of the vertex layout, see p1mesh.py):
    A_grid = sum_{t in {up, dn}} sum_{i,j in roles} T_{t,i}^T diag(w_{t,ij}) T_{t,j},
  * T_{t,i}: anchor of a fine triangle -> its i-th vertex = shift by o_{t,i} on the global 2^L grid in Morton digits
    (o_up = (0,0),(1,0),(0,1); o_dn = (1,1),(0,1),(1,0)); a carry automaton with 4 states (one carry bit per axis);
  * w_{t,ij}(anchor) = sum_k Khat^(k)_{ij} M_k(s(anchor)) 1[anchor triangle in an uncut piece]  (Proposition: K_T is
    linear in Mhat), = sum_{k,u} Khat^(k)_{ij} F_{k,u}(coarse) (x) mask_{t,u}(fine), u = lower / upper triangle of the
    coarse square; the fine masks (a+b <= N-1 for up, a+b <= N-2 for down) are 2-state carry automata.
Everything is exact and m-independent: the fine cores do not depend on m or on the geometry; the geometry only enters
the coarse fields F_{k,u} (one value per coarse triangle).
The cut pieces (z >= 1) and the Dirichlet rows are added as a correction Delta = A_tt - P A_grid P (sparse, supported
on the cut slots and boundary vertices) for the measurements of this first version.
Usage: python vertex_automaton.py cstar256 4 2 3 4  |  python vertex_automaton.py cabin 8 1 2   (verification)
       python vertex_automaton.py cstar256 4 --large 8 12 16 20                         (closed form only)"""
import os, sys, json, time, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torchtt as tntt
from p1mesh import P1Mesh, GHAT, mhat, morton
torch.set_default_dtype(torch.float64)
KREF = [0.5*GHAT.T @ E @ GHAT for E in (np.array([[1., 0], [0, 0]]), np.array([[0., 1], [1, 0]]), np.array([[0., 0], [0, 1]]))]
OFF = {'up': [(0, 0), (1, 0), (0, 1)], 'dn': [(1, 1), (0, 1), (1, 0)]}


def shift_cores(nd, di, dj, zpos=None, Z=1):
    """TT-matrix cores (r, out, in, r') of x -> x + (di, dj) on nd Morton digits (most significant first), zero on overflow.
    Rank state = (carry_i, carry_j) entering the digit from the right. Optional z core (identity on z=0 only) after
    digit zpos-1."""
    cores = []
    for k in range(nd):
        G = np.zeros((4, 4, 4, 4))                        # (carry out to the left, out digit, in digit, carry in from right)
        for ci in range(2):
            for cj in range(2):
                for d in range(4):
                    xi, xj = d >> 1, d & 1; si, sj = xi+ci, xj+cj
                    G[2*(si >> 1)+(sj >> 1), 2*(si & 1)+(sj & 1), d, 2*ci+cj] = 1.0
        cores.append(G)
    cores[0] = cores[0][:1]                               # no overflow at the most significant digit
    start = np.zeros(4); start[2*di+dj] = 1.0
    cores[-1] = np.einsum('aoib,b->aoi', cores[-1], start)[..., None]
    if zpos is not None:
        Gz = np.zeros((4, Z, Z, 4))
        for s in range(4): Gz[s, 0, 0, s] = 1.0
        if zpos == 0: Gz = Gz[:1]
        cores.insert(zpos, Gz)
    return cores


def mask_cores(m, extra):
    """TT vector (r, n, r') over m fine Morton digits of 1[a + b + extra <= N-1], N = 2^m (carry automaton)."""
    cores = []
    for k in range(m):
        G = np.zeros((2, 4, 2))                            # (carry out, digit, carry in)
        for c in range(2):
            for d in range(4):
                s = (d >> 1) + (d & 1) + c
                G[s >> 1, d, c] = 1.0
        cores.append(G)
    cores[0] = cores[0][:1]                                # final carry must be 0
    start = np.zeros(2); start[extra] = 1.0
    cores[-1] = np.einsum('adb,b->ad', cores[-1], start)[..., None]
    return cores


def tt_matrix(cores): return tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores])
def tt_vector(cores): return tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores])


def coarse_fields(M):
    """F[k][u]: vector over 4^l0 Morton coarse squares of M_k(piece) on the uncut coarse triangle (I, J, u), else 0."""
    from redtri import red_refine
    l0 = M.l0; N0 = 2**l0
    F = np.zeros((3, 2, 4**l0))
    roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
    coarse = np.concatenate([red_refine(r, l0) for r in roots])
    for ps in range(M.n_uncut):
        c, q, T = M.pieces[ps]; cen = coarse[c].mean(0)*N0
        I, J = int(cen[0]), int(cen[1]); u = int(cen[0]-I + cen[1]-J > 1)
        Mh = mhat(T); F[:, u, morton(np.array(I), np.array(J), l0)] = [Mh[0, 0], Mh[0, 1], Mh[1, 1]]
    return F


def grid_operator(M, F, m=None, eps=1e-12, zlayout=True):
    """closed-form A_grid (torchtt TT-matrix) on the vertex layout (coarse | z | fine) for any m."""
    m = M.m if m is None else m; l0 = M.l0; L = l0+m; Z = M.modes[l0] if zlayout else 1
    zpos = l0 if zlayout else None
    from ttsparse import tt_svd_vector
    Fcores = {(k, u): tt_svd_vector(F[k, u], [4]*l0, 1e-14) if np.any(F[k, u]) else None for k in range(3) for u in range(2)}
    A = None
    for t, extra0 in (('up', 0), ('dn', 1)):
        S = [tt_matrix(shift_cores(L, *o, zpos=zpos, Z=Z)) for o in OFF[t]]
        mk = {0: mask_cores(m, extra0)}
        one = [np.ones((1, 4, 1))]*m
        for ij in [(i, j) for i in range(3) for j in range(3)]:
            w = None
            for k in range(3):
                for u in range(2):
                    if Fcores[(k, u)] is None or KREF[k][ij] == 0: continue
                    fine = mk[0] if u == 0 else None
                    cores = [C.copy() for C in Fcores[(k, u)]]
                    zc = [np.zeros((1, Z, 1))] if zlayout else []
                    if zlayout: zc[0][0, 0, 0] = 1.0
                    vec = tt_vector(cores + zc + (fine if u == 0 else one)) * KREF[k][ij]
                    if u == 1:                               # upper triangle: 1 - mask
                        vec = vec - tt_vector(cores + zc + mk[0]) * KREF[k][ij]
                    w = vec if w is None else (w + vec).round(eps)
            if w is None: continue
            term = S[ij[0]] @ tntt.diag(w) @ S[ij[1]].t()
            A = term.round(eps) if A is None else (A + term).round(eps)
    return A


def main_verify(kind, l0, ms):
    for m in ms:
        t0 = time.time()
        if kind == 'cabin':
            from cabin_pieces import cabin_pieces
            pieces, Q, l0c = cabin_pieces(1); M = P1Mesh.from_pieces(pieces, Q, l0c, m)
        else:
            M = P1Mesh(kind, l0, m)
        modes = M.modes; t_mesh = time.time()-t0
        F = coarse_fields(M)
        t1 = time.time(); Ag = grid_operator(M, F); t_auto = time.time()-t1
        # sparse reference of the uncut contributions, on the TT index (all grid vertices, Dirichlet included)
        Ke = np.stack([0.5*GHAT.T @ mhat(np.asarray(T, float)) @ GHAT for _, _, T in M.pieces])[M.ptri]
        sel = M.ptri < M.n_uncut
        tr = M.tris[sel]; Ks = Ke[sel]
        g = M.vidx_all
        r = g[np.repeat(tr, 3, 1).ravel()]; c = g[np.tile(tr, (1, 3)).ravel()]; ok = (r >= 0) & (c >= 0)
        Aref = sp.csr_matrix((Ks.ravel()[ok], (r[ok], c[ok])), shape=(M.Ntt, M.Ntt))
        rng = np.random.default_rng(0); errs = []
        for _ in range(2):
            xt = tntt.randn(modes, [1]*(len(modes)+1)); x = xt.full().numpy().reshape(-1)
            y = (Ag @ xt).full().numpy().reshape(-1)
            errs.append(float(np.linalg.norm(y - Aref @ x)/np.linalg.norm(Aref @ x)))
        rec = dict(kind=kind, l0=M.l0, m=m, rank_grid=int(max(Ag.R)), ranks_grid=[int(v) for v in Ag.R], err_vs_assembly=max(errs),
                   uncut=M.n_uncut, pieces=len(M.pieces), t_mesh=round(t_mesh, 1), t_automaton=round(t_auto, 1))
        # full operator: A_tt = P A_grid P + (I - P) + Delta_cut  (P = free indicator, Delta_cut = cut-piece part, sparse)
        from ttsparse import compress
        Kf = M.stiffness(); Att = M.to_tt(Kf[M.free][:, M.free].tocsr())
        P = np.zeros(M.Ntt); P[M.idx[M.free]] = 1.0; Pd = sp.diags(P)
        Dcut = (Att - Pd @ Aref @ Pd - sp.diags(1.0 - P)).tocsr(); Dcut.data[abs(Dcut.data) < 1e-15] = 0; Dcut.eliminate_zeros()
        rec['nnz_cut'] = int(Dcut.nnz); rec['nnz_A'] = int(Att.nnz)
        t2 = time.time(); print('grid ok', rec, flush=True)
        Pt = tt_matrix(compress(Pd.tocsr(), modes, 1e-14)[0]); rec['rank_P'] = int(max(Pt.R))
        Dt = tt_matrix(compress(Dcut, modes, 1e-14)[0]); rec['rank_cut'] = int(max(Dt.R))
        I = tntt.eye(modes); print('P, cut', rec['rank_P'], rec['rank_cut'], flush=True)
        PAP = tntt.amen_mm(tntt.amen_mm(Pt, Ag, eps=1e-12, nswp=40, kickrank=20), Pt, eps=1e-12, nswp=40, kickrank=20)
        At = (PAP + I - Pt + Dt).round(1e-12)
        rec['t_assemble_tt'] = round(time.time()-t2, 1)
        for tol in (1e-8, 1e-4): rec[f'rank_A_{tol:.0e}'] = int(max(At.round(tol).R))
        errs = []
        for _ in range(2):
            xt = tntt.randn(modes, [1]*(len(modes)+1)); x = xt.full().numpy().reshape(-1)
            y = (At @ xt).full().numpy().reshape(-1)
            errs.append(float(np.linalg.norm(y - Att @ x)/np.linalg.norm(Att @ x)))
        rec['err_A_vs_assembly'] = max(errs)
        print(json.dumps(rec), flush=True)
        with open('results/p1_vertex_automaton.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')


def main_large(kind, l0, ms):
    M = P1Mesh(kind, l0, 2); F = coarse_fields(M)
    for m in ms:
        t1 = time.time(); Ag = grid_operator(M, F, m=m)
        rec = dict(kind=kind, l0=l0, m=m, L=l0+m, rank_grid=int(max(Ag.R)), ranks_grid=[int(v) for v in Ag.R], t=round(time.time()-t1, 1))
        print(json.dumps(rec), flush=True)
        with open('results/p1_vertex_automaton_large.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')


if __name__ == '__main__':
    kind, l0 = sys.argv[1], int(sys.argv[2])
    if '--large' in sys.argv: main_large(kind, l0, [int(v) for v in sys.argv[sys.argv.index('--large')+1:]])
    else: main_verify(kind, l0, [int(v) for v in sys.argv[3:]])
