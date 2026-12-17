"""Certified symbolic generator of the coefficient tables (lead 1 of the 2026-11-25 review; report in
antoine_notes/general_domain/generateur_symbolique/).

Instead of reading the tables on a level-4 assembly (online_assembly.block_tables, TABLES=assembly) or of fitting the
linear maps L_g by least squares on jittered meshes (generator_explicit.py, TABLES=gen), the maps L_g are computed
EXACTLY, in rational arithmetic, by a symbolic assembly of the diamond scheme on the reference lattice:
  * the local scalars of a piece (Mhat, wall flags, a_j, b_j, w^s_j, w^t_j, omega) are kept as symbols;
  * the reference quantities (interior diamond coefficients as linear forms in Mhat, interior least-squares weights,
    boundary-face coefficients) are exact fractions;
  * the set of final states is closed by iterating the transition map on level sets, S_{m+1} = Delta(S_m), until a
    fixed point (no fixed m0); every state of the fixed point is checked to be realised, with the same symbolic value,
    at two consecutive levels.
A table entry is a polynomial (degree <= 2) in the symbols with rational coefficients: tau(kappa) = sum_n L[kappa, n] Phi_n.
The local scalars psi(s) are those of generator_explicit.local_scalars (closed-form, O(1) per piece), so the online
format is the one of generator_explicit.generate_tables / online_assembly.block_tables.

Usage (offline, once):  python symbolic_tables.py            -> results/symbolic_L.pkl + results/symbolic_certificate.json
Online: generate_tables_symbolic(model, pieces, Q, l0)  (TABLES=symbolic in online_assembly.py)
"""
import os, json, pickle, itertools
from fractions import Fraction as Fr
import numpy as np

CAP, DMAX = 3, 3
T_OFF = [(0, 0), (1, 0), (0, 1), (1, 1)]
S_ORI = [1, 1, 1, -1]
VV = {0: (1, 1), 1: (0, 1), 2: (1, 0)}          # anchor of the virtual (o=-1) triangle across edge j (level 0)


# ------------------------------------------------------------------ polynomials with rational coefficients
class Poly(dict):
    """{monomial (sorted tuple of symbol names): Fraction}"""
    def __add__(self, o):
        r = Poly(self)
        for k, v in o.items():
            r[k] = r.get(k, 0) + v
            if r[k] == 0: del r[k]
        return r
    def __neg__(self): return Poly({k: -v for k, v in self.items()})
    def __sub__(self, o): return self + (-o)
    def __mul__(self, o):
        if not isinstance(o, Poly): return Poly({k: v*o for k, v in self.items() if v*o != 0})
        r = Poly()
        for k1, v1 in self.items():
            for k2, v2 in o.items():
                k = tuple(sorted(k1 + k2)); r[k] = r.get(k, 0) + v1*v2
                if r[k] == 0: del r[k]
        return r
    __rmul__ = __mul__


def sym(name): return Poly({(name,): Fr(1)})
def const(c): return Poly({(): Fr(c)}) if c != 0 else Poly()


MH = [sym('M0'), sym('M1'), sym('M2')]          # Mhat = [[M0, M1], [M1, M2]] (generator_explicit.mhat order)


def quad_adj(x, y):
    """x^T adj(Mhat) y as a linear form (adj(Mhat) = [[M2, -M1], [-M1, M0]])."""
    return MH[2]*(x[0]*y[0]) + MH[1]*(-(x[0]*y[1] + x[1]*y[0])) + MH[0]*(x[1]*y[1])


def quad_M(x, y):
    """x^T Mhat y as a linear form."""
    return MH[0]*(x[0]*y[0]) + MH[1]*(x[0]*y[1] + x[1]*y[0]) + MH[2]*(x[1]*y[1])


rot = lambda v: (-v[1], v[0])                     # R v = v^perp
dot = lambda u, v: u[0]*v[0] + u[1]*v[1]
sub = lambda u, v: (u[0]-v[0], u[1]-v[1])


def interior_face(xP, xN, A, B):
    """diamond coefficients (a, b) of fvdiamond for the face [A, B] between P and N, pulled back to the reference
    frame: a = eps e^T adj(M) e / (Re.d), b = eps d^T adj(M) e / (Re.d), eps = sign(Re.(mid - xP))."""
    e = sub(B, A); d = sub(xN, xP); Re = rot(e); mid = ((A[0]+B[0])/2, (A[1]+B[1])/2)
    eps = 1 if dot(Re, sub(mid, xP)) > 0 else -1; den = dot(Re, d)
    return quad_adj(e, e)*Fr(eps, 1)*(1/den), quad_adj(d, e)*Fr(eps, 1)*(1/den)


def wall_face(xP, A, B):
    """boundary-face coefficient coefP of fvdiamond: (Mi 1).nf = eps g^T Mhat R e, g = [A-P; B-P]^{-1} 1."""
    e = sub(B, A); Re = rot(e); mid = ((A[0]+B[0])/2, (A[1]+B[1])/2)
    eps = 1 if dot(Re, sub(mid, xP)) > 0 else -1
    r1, r2 = sub(A, xP), sub(B, xP); det = r1[0]*r2[1] - r1[1]*r2[0]
    g = ((r2[1] - r1[1])/det, (r1[0] - r2[0])/det)          # inverse of rows [r1; r2] applied to (1, 1)
    return quad_M(g, Re)*Fr(eps, 1)


def ls_weights(V, C):
    """exact LS affine weights at V on the points C (list of pairs of Fractions)."""
    rows = [(Fr(1), c[0]-V[0], c[1]-V[1]) for c in C]
    G = [[sum(r[i]*r[j] for r in rows) for j in range(3)] for i in range(3)]
    # first row of G^{-1} (Cramer)
    det = (G[0][0]*(G[1][1]*G[2][2]-G[1][2]*G[2][1]) - G[0][1]*(G[1][0]*G[2][2]-G[1][2]*G[2][0])
           + G[0][2]*(G[1][0]*G[2][1]-G[1][1]*G[2][0]))
    inv0 = [(G[1][1]*G[2][2]-G[1][2]*G[2][1])/det, -(G[0][1]*G[2][2]-G[0][2]*G[2][1])/det,
            (G[0][1]*G[1][2]-G[0][2]*G[1][1])/det]
    return [sum(inv0[i]*r[i] for i in range(3)) for r in rows]


# ------------------------------------------------------------------ reference lattice at level m
def cell_vertices(o, v):
    x, y = v
    return [(x, y), (x+o, y), (x, y+o)]


def centroid(o, v):
    return (v[0] + Fr(o, 3), v[1] + Fr(o, 3))


def region(o, v, N):
    """'s' (reference triangle), ('t', j) (virtual triangle across e_j) or None, from the centroid."""
    cx, cy = centroid(o, v)
    if cx > 0 and cy > 0 and cx + cy < N: return 's'
    if cx < N and cy < N and cx + cy > N: return ('t', 0)
    if cx < 0 and cy < N and cx + cy > 0: return ('t', 1)
    if cy < 0 and cx < N and cx + cy > 0: return ('t', 2)
    return None


def build_symbolic(m):
    """symbolic tables at level m: {group: {key: Poly}} with groups 'd', ('e', j), ('v', c); and for the
    certificate the list of (key, Poly) of every assembled entry (to check that the value depends only on the key)."""
    N = 2**m
    corners = {0: (0, 0), 1: (N, 0), 2: (0, N)}
    on_edge = lambda V: [j for j, f in ((0, V[0]+V[1] == N), (1, V[0] == 0), (2, V[1] == 0)) if f]
    s_cells = [(o, (x, y)) for x in range(-1, N+2) for y in range(-1, N+2) for o in (1, -1) if region(o, (x, y), N) == 's']
    t_cells = [(o, (x, y)) for x in range(-N-1, 2*N+2) for y in range(-N-1, 2*N+2) for o in (1, -1)
               if isinstance(region(o, (x, y), N), tuple)]
    allc = {c: region(*c, N) for c in s_cells + t_cells}
    fan = {}; emap = {}
    for c in allc:
        X = cell_vertices(*c)
        for V in X: fan.setdefault(V, []).append(c)
        for A_, B_ in ((X[0], X[1]), (X[1], X[2]), (X[2], X[0])): emap.setdefault(frozenset((A_, B_)), []).append(c)
    # vertex weights: V -> list of (column id, Poly). Column ids: cell (o, v) or ('v', c) (other piece at corner c)
    W = {}
    for V in {V for c in s_cells for V in cell_vertices(*c)}:
        ej = on_edge(V); cs = [c for c in fan[V] if allc[c] == 's']
        if V in corners.values():
            cc = [k for k, x in corners.items() if x == V][0]
            lst = [(cs[0], sym(f'om{cc}'))]
            for j in ej:
                tc = [c for c in fan[V] if allc[c] == ('t', j)]; assert len(tc) == 1
                lst.append((tc[0], sym(f'omt{cc}')))          # corner cell of the neighbour across e_j
            lst.append((('v', cc), sym(f'omv{cc}')))         # corner cell of a piece sharing only x_c
            W[V] = lst
        elif ej:
            j = ej[0]; c1 = corners[(j+1) % 3]
            ts = [c for c in fan[V] if allc[c] == ('t', j)]; assert len(cs) == 3 and len(ts) == 3
            def label(c, side_o):
                if c[0] != side_o: return 2                    # middle cell of the fan
                other = [X for X in cell_vertices(*c) if X != V and on_edge(X) and j in on_edge(X)][0]
                closer = (abs(other[0]-c1[0]) + abs(other[1]-c1[1])) < (abs(V[0]-c1[0]) + abs(V[1]-c1[1]))
                return 0 if closer else 1
            W[V] = [(c, sym(f'ws{j}{label(c, 1)}')) for c in cs] + [(c, sym(f'wt{j}{label(c, -1)}')) for c in ts]
        else:
            assert len(cs) == 6
            w = ls_weights(V, [centroid(*c) for c in cs]); W[V] = [(c, const(x)) for c, x in zip(cs, w)]
    rows = {}
    for P in s_cells:
        oP, vP = P; xP = centroid(*P); row = {}
        def add(col, val):
            r = row.get(col, Poly()) + val
            if r: row[col] = r
            elif col in row: del row[col]
        X0, X1, X2 = cell_vertices(*P)
        for A, B in ((X0, X1), (X1, X2), (X2, X0)):
            ea, eb = set(on_edge(A)), set(on_edge(B)); common = ea & eb
            # neighbour cell across [A, B]
            Nb = [c for c in emap[frozenset((A, B))] if c != P]
            assert len(Nb) == 1, (P, A, B, Nb)
            Nc = Nb[0]
            if common:                                          # face on the coarse edge e_j
                j = common.pop(); c1 = corners[(j+1) % 3]
                dA = abs(A[0]-c1[0]) + abs(A[1]-c1[1]); dB = abs(B[0]-c1[0]) + abs(B[1]-c1[1])
                if dA > dB: A, B = B, A                         # orientation (j+1)%3 -> (j+2)%3 (flux_ab)
                aj, bj = sym(f'a{j}'), sym(f'b{j}')
                add(P, aj); add(Nc, -aj)
                for col, w in W[B]: add(col, bj*w)
                for col, w in W[A]: add(col, -(bj*w))
                add(P, sym(f'W{j}')*wall_face(xP, A, B))      # Dirichlet wall (a_j = b_j = w = 0 then)
            else:
                a, b = interior_face(xP, centroid(*Nc), A, B)
                add(P, a); add(Nc, -a)
                for col, w in W[B]: add(col, b*w)
                for col, w in W[A]: add(col, -(b*w))
        rows[P] = row
    cap = lambda d: tuple(int(x) if x < CAP else CAP for x in d)
    tabs = {'d': {}, ('e', 0): {}, ('e', 1): {}, ('e', 2): {}, ('v', 0): {}, ('v', 1): {}, ('v', 2): {}}
    conflicts = 0; occurrences = 0
    for P, row in rows.items():
        oP, vP = P; dist = cap((vP[0], vP[1], N - vP[0] - vP[1]))
        for col, val in row.items():
            if col[0] == 'v':
                g, key = ('v', col[1]), 0
            else:
                oN, vN = col; g = 'd' if allc[col] == 's' else ('e', allc[col][1])
                key = (vN[0]-vP[0], vN[1]-vP[1], oP, oN) + dist
            occurrences += 1
            if key in tabs[g]:
                if tabs[g][key] != val: conflicts += 1
            else:
                tabs[g][key] = val
    return tabs, dict(m=m, cells=len(s_cells), occurrences=occurrences, conflicts=conflicts)


# ------------------------------------------------------------------ closure of the final states
def step(state, p, n):
    dx, dy, oP, oN, d0, d1, d2 = state
    nd = (2*dx + oN*T_OFF[n][0] - oP*T_OFF[p][0], 2*dy + oN*T_OFF[n][1] - oP*T_OFF[p][1])
    if max(abs(nd[0]), abs(nd[1])) >= DMAX: return None
    t = T_OFF[p]; dist = []
    for k, dk in enumerate((d0, d1, d2)):
        if dk >= CAP: dist.append(CAP); continue
        dist.append(2*dk + oP*t[k] if k < 2 else 2*dk - oP*(t[0]+t[1]))
    return (nd[0], nd[1], oP*S_ORI[p], oN*S_ORI[n]) + tuple(min(x, CAP) for x in dist)


def level_sets(root, mmax=12):
    """S_0 = {root}, S_{m+1} = Delta(S_m); returns the list and the first m* with S_{m*+1} = S_{m*}."""
    S = [{root}]
    for m in range(mmax):
        nxt = {t for s in S[-1] for p in range(4) for n in range(4) if (t := step(s, p, n)) is not None}
        S.append(nxt)
        if nxt == S[-2]: return S, m
    raise RuntimeError('no fixed point of the level sets')


ROOTS = {'d': (0, 0, 1, 1, 0, 0, 1), ('e', 0): VV[0] + (1, -1, 0, 0, 1), ('e', 1): VV[1] + (1, -1, 0, 0, 1),
         ('e', 2): VV[2] + (1, -1, 0, 0, 1)}


# ------------------------------------------------------------------ L matrices and certified ranks
def to_matrix(tab):
    keys = sorted(tab, key=str); monos = sorted({mo for p in tab.values() for mo in p})
    L = [[tab[k].get(mo, Fr(0)) for mo in monos] for k in keys]
    return keys, monos, L


def exact_rank(rows):
    """rank over Q (fraction-free Gaussian elimination on Fractions)."""
    M = [list(r) for r in rows]; rank = 0; ncol = len(M[0]) if M else 0
    for c in range(ncol):
        piv = next((i for i in range(rank, len(M)) if M[i][c] != 0), None)
        if piv is None: continue
        M[rank], M[piv] = M[piv], M[rank]
        for i in range(len(M)):
            if i != rank and M[i][c] != 0:
                f = M[i][c]/M[rank][c]; M[i] = [x - f*y for x, y in zip(M[i], M[rank])]
        rank += 1
    return rank


def build_model(m=None, check_levels=True):
    out = {}; cert = {}
    for g, root in ROOTS.items():
        S, mstar = level_sets(root); cert[str(g)] = dict(level_set_sizes=[len(x) for x in S], m_star=mstar)
    mm = m or max(4, max(c['m_star'] for c in cert.values()))
    tabs, info = build_symbolic(mm); cert['assembly'] = info
    if check_levels:
        tabs2, info2 = build_symbolic(mm+1); cert['assembly_next'] = info2
        cert['same_tables_next_level'] = {str(g): tabs[g] == tabs2[g] for g in tabs}
    for g in tabs:
        if g in ROOTS:
            Sfix = ROOTS and level_sets(ROOTS[g])[0][-1]
            keys = set(tabs[g]); cert[str(g)]['keys'] = len(keys)
            cert[str(g)]['keys_not_in_fixed_point'] = len(keys - Sfix)
        keys, monos, L = to_matrix(tabs[g])
        out[g] = dict(keys=keys, monos=monos, L=L, Lf=np.array([[float(x) for x in r] for r in L]))
        cert.setdefault(str(g), {})['monomials'] = len(monos)
        cert[str(g)]['rank_L'] = exact_rank(list(map(list, zip(*L)))) if L else 0
    return out, cert


# ------------------------------------------------------------------ online: tables of a geometry
def symbol_values(Ls, j_edge=None, t=None, corner=None, p=None):
    """values of the symbols for the piece s (Ls = generator_explicit.local_scalars), for a block with the neighbour t
    across e_j (edge group) or the piece p sharing the corner c (vertex group)."""
    val = {'M0': Ls['M'][0], 'M1': Ls['M'][1], 'M2': Ls['M'][2]}
    for j in range(3):
        val[f'W{j}'] = Ls['wall'][j]; val[f'a{j}'] = Ls['a'][j]; val[f'b{j}'] = Ls['b'][j]
        for l in range(3): val[f'ws{j}{l}'] = Ls['ws'][j][l]; val[f'wt{j}{l}'] = Ls['wt'][j][l]
    for c in range(3):
        val[f'om{c}'] = Ls['om'][c]
        val[f'omt{c}'] = Ls['omt'].get(c, {}).get(t, 0.0) if t is not None else 0.0
        val[f'omv{c}'] = Ls['omt'].get(c, {}).get(p, 0.0) if p is not None else 0.0
    return val


def evaluate(model_g, val):
    phi = np.array([np.prod([val[x] for x in mo]) if mo else 1.0 for mo in model_g['monos']])
    return model_g['Lf'] @ phi


def generate_tables_symbolic(model, pieces, Q, l0, drop=1e-13):
    """same output as generator_explicit.generate_tables, with the exact symbolic L instead of the fitted one."""
    import generator_explicit as ge, online_assembly as oa
    geomT, vfan, nb, bvert, kv = adj = ge.adjacency(pieces, Q); tabs = {}
    def put(gk, g, vals):
        thr = drop*np.abs(vals).max() if len(vals) else 0
        tabs[gk] = {k: float(x) for k, x in zip(model[g]['keys'], vals) if abs(x) > thr}
    for s in geomT:
        L = ge.local_scalars(s, *adj)
        put((('d',), s, s), 'd', evaluate(model['d'], symbol_values(L)))
        for j in range(3):
            t = nb[(s, j)]
            if t is None: continue
            jj, vv, sigma = oa.edge_virtual(geomT[s], geomT[t]); assert jj == j
            put((('e', j, sigma), s, t), ('e', j), evaluate(model[('e', j)], symbol_values(L, t=t)))
        for c in range(3):
            if kv(geomT[s][c]) in bvert: continue
            edge_nb = {nb[(s, j)] for j in range(3)}
            for p, i in vfan[kv(geomT[s][c])]:
                if p == s or p in edge_nb: continue
                tabs[(('v', c, i), s, p)] = {0: float(evaluate(model[('v', c)], symbol_values(L, p=p))[0])}
    nslot = 2*4**l0*Q
    return tabs, sorted(set(range(nslot)) - set(geomT)), nslot


def symbolic_model(cache='results/symbolic_L.pkl'):
    if os.path.exists(cache): return pickle.load(open(cache, 'rb'))
    model, cert = build_model()
    os.makedirs(os.path.dirname(cache), exist_ok=True); pickle.dump(model, open(cache, 'wb'))
    return model


if __name__ == '__main__':
    import time
    t0 = time.time(); model, cert = build_model(); cert['time'] = time.time() - t0
    os.makedirs('results', exist_ok=True)
    pickle.dump(model, open('results/symbolic_L.pkl', 'wb'))
    json.dump(cert, open('results/symbolic_certificate.json', 'w'), indent=1)
    print(json.dumps(cert, indent=1))


def offline_tables(model):
    """'training' tables for online_assembly.offline without any geometry: for every group (with every cyclic
    relabelling sigma for the edge groups, every corner pair for the vertex groups) the columns of L_g, i.e. the
    tables of the monomials; their span is exactly the span of all possible tables of the group."""
    out = {}
    sigmas = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    for g, mg in model.items():
        L = mg['Lf']
        if g == 'd': labels = [('d',)]
        elif g[0] == 'e': labels = [('e', g[1], sg) for sg in sigmas]
        else: labels = [('v', g[1], i) for i in range(3)]
        for lab in labels:
            for n in range(L.shape[1]):
                col = {k: float(x) for k, x in zip(mg['keys'], L[:, n]) if x != 0}
                if col: out[(lab, ('symbolic', n), None)] = col
    return out
