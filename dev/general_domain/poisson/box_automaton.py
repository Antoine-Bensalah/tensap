"""Explicit QTT of the diamond FV operator on the whole box B = T0 u T1, red-refined uniformly to level L.

T1 = -T0 + (1,1) is the 'down' cell (o=-1) of anchor (1,1) at level 0, i.e. exactly what a red refinement
would produce: the box refined to level L is ONE lattice of cells (o, v), and the global index
(b | d_1 ... d_L) is the path from the root pair. The automaton of automaton.py therefore applies
unchanged, the carry simply continuing through the coarse digits and the root bit b. Only two things
differ from the single-triangle case:
  * the initial states come from the root pair (b_P, b_N) instead of a single root;
  * the boundary is the square: the state carries the capped distances of P to the 4 lines
    x = 0, y = 0, x = 2^k, y = 2^k (instead of the 3 edges of a triangle).
"""
import numpy as np
from automaton import T_OFF, S_ORI, CAP, DMAX, tt_round, ranks, tt_full

ROOTS = [(1, (0, 0)), (-1, (1, 1))]                 # (orientation, anchor) of T0 and T1 at level 0


def _cap(d):
    return tuple(int(x) if x < CAP else CAP for x in d)


def _dist_child(dist, o, t):
    """distances of the child anchor to x=0, y=0, x=top, y=top (vectorised over the last axis of t)."""
    return (2*dist[0] + o*t[0], 2*dist[1] + o*t[1], 2*dist[2] - o*t[0], 2*dist[3] - o*t[1])


def box_lattice(L):
    """(2*4^L,) orientations, anchors and (.,4) boundary distances of the level-L cells, path order."""
    o = np.array([r[0] for r in ROOTS]); v = np.array([r[1] for r in ROOTS])
    dist = np.array([[0, 0, 1, 1], [1, 1, 0, 0]])
    for _ in range(L):
        oc = (o[:, None]*S_ORI[None]).reshape(-1)
        vc = (2*v[:, None, :] + o[:, None, None]*T_OFF[None]).reshape(-1, 2)
        dc = np.empty((len(o), 4, 4), int)
        dc[..., 0] = 2*dist[:, None, 0] + o[:, None]*T_OFF[None, :, 0]
        dc[..., 1] = 2*dist[:, None, 1] + o[:, None]*T_OFF[None, :, 1]
        dc[..., 2] = 2*dist[:, None, 2] - o[:, None]*T_OFF[None, :, 0]
        dc[..., 3] = 2*dist[:, None, 3] - o[:, None]*T_OFF[None, :, 1]
        o, v, dist = oc, vc, dc.reshape(-1, 4)
    return o, v, dist


def root_state(bP, bN):
    (oP, vP), (oN, vN) = ROOTS[bP], ROOTS[bN]
    dist = (0, 0, 1, 1) if bP == 0 else (1, 1, 0, 0)
    return (vN[0]-vP[0], vN[1]-vP[1], oP, oN) + _cap(dist)


def step(state, p, n):
    dx, dy, oP, oN = state[:4]; dist = state[4:]
    nd = (2*dx + oN*T_OFF[n, 0] - oP*T_OFF[p, 0], 2*dy + oN*T_OFF[n, 1] - oP*T_OFF[p, 1])
    if max(abs(nd[0]), abs(nd[1])) >= DMAX:
        return None
    t = T_OFF[p]
    new = [CAP if d >= CAP else x for d, x in zip(dist, _dist_child(dist, oP, t))]
    return (nd[0], nd[1], oP*S_ORI[p], oN*S_ORI[n]) + _cap(new)


def table_from_sparse(A, L):
    """Coefficient of every nonzero of the box matrix (path order, level L), keyed by the final state."""
    o, v, dist = box_lattice(L)
    A = A.tocoo(); tab = {}; spread = 0.0
    for i, j, a in zip(A.row, A.col, A.data):
        key = (int(v[j, 0]-v[i, 0]), int(v[j, 1]-v[i, 1]), int(o[i]), int(o[j])) + _cap(dist[i])
        if key in tab:
            spread = max(spread, abs(tab[key]-a))
        else:
            tab[key] = a
    return tab, spread


def box_cores(L, table, insert_q=None):
    """TT-matrix cores (r, i, j, r'): root bit (2x2), then L quaternary digits; the coefficient table sits in
    the last core. insert_q=(pos, Q): insert after digit pos a mode of size Q acting as e_0 e_0^T (regular
    cells live in slot q=0 of the (c | q | fine) layout)."""
    levels = [[]]; idx0 = {}; trans = []
    for bP in range(2):
        for bN in range(2):
            s = root_state(bP, bN)
            if s not in idx0: idx0[s] = len(idx0)
            trans.append((0, 0, bP, bN, idx0[s]))
    levels = [[None], list(idx0)]
    for k in range(1, L+1):
        idx = {}
        for si, s in enumerate(levels[k]):
            for p in range(4):
                for n in range(4):
                    t = step(s, p, n)
                    if t is None: continue
                    if t not in idx: idx[t] = len(idx)
                    trans.append((k, si, p, n, idx[t]))
        levels.append(list(idx))
    d = L+1
    # prune states that cannot reach a nonzero coefficient
    alive = [None]*(d+1); alive[d] = {i for i, s in enumerate(levels[d]) if table.get(s, 0.0) != 0.0}
    for k in range(d-1, -1, -1):
        alive[k] = {s for (kk, s, p, n, t) in trans if kk == k and t in alive[k+1]}
    ren = [{s: r for r, s in enumerate(sorted(a))} for a in alive]
    sizes = [2] + [4]*L
    cores = [np.zeros((len(ren[k]), sizes[k], sizes[k], len(ren[k+1]) if k < d-1 else 1)) for k in range(d)]
    for (k, s, p, n, t) in trans:
        if s not in ren[k] or t not in ren[k+1]: continue
        if k < d-1:
            cores[k][ren[k][s], p, n, ren[k+1][t]] = 1.0
        else:
            cores[k][ren[k][s], p, n, 0] = table.get(levels[d][t], 0.0)
    if insert_q is not None:
        pos, Q = insert_q                                   # after core index pos (0 = root bit)
        r = cores[pos].shape[3]; C = np.zeros((r, Q, Q, r)); C[:, 0, 0, :] = np.eye(r)
        cores.insert(pos+1, C)
    return cores


def box_sparse(l0, m):
    """Sparse diamond matrix on the box without obstacle (Dirichlet on the box), layout (b | l0 | m)."""
    import structtri
    from redtri import red_refine
    from fvdiamond import assemble
    roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
    coarse = np.concatenate([red_refine(r, l0) for r in roots])
    pieces = [(c, 0, T) for c, T in enumerate(coarse)]
    cells = structtri.cells(pieces, 1, l0, m)
    z = lambda X: np.zeros(len(X))
    A, b, geo = assemble(cells, z, z, lambda X: np.zeros(len(X), bool))
    return A, cells


if __name__ == '__main__':
    import time, json
    A5, _ = box_sparse(2, 3)                 # level L = 5
    tab, spread = table_from_sparse(A5, 5)
    print('table entries', len(tab), 'spread', spread)
    np.save('results/box_table.npy', np.array([list(k)+[v] for k, v in tab.items()]))
    out = []
    for L in [3, 4, 5, 6]:
        t0 = time.time(); C = tt_round(box_cores(L, tab), 1e-13); tb = time.time()-t0
        As, _ = box_sparse(min(2, L-1), L-min(2, L-1))
        Ad = tt_full(C); err = np.abs(Ad - As.toarray()).max()/np.abs(As.data).max()
        rec = dict(L=L, ranks=ranks(C), err=float(err), t=tb); out.append(rec); print(json.dumps(rec), flush=True)
    for L in [8, 12, 20, 30]:
        t0 = time.time(); C = tt_round(box_cores(L, tab), 1e-13)
        print(json.dumps(dict(L=L, ranks=ranks(C), t=time.time()-t0)), flush=True)
