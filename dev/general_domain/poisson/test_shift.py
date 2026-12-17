"""Neighbour across edge e_j (opposite vertex j) on the red refinement: explicit rank-2 TT-matrix
(Kazeev-like carry automaton), checked against the geometric adjacency."""
import numpy as np, json
import automaton as au
from redtri import red_refine
def shift_cores(j, m):
    other = {d: 3 - j - d for d in range(3) if d != j}              # d -> l, {j, d, l} = {0, 1, 2}
    C = np.zeros((2, 4, 4, 2))                                       # state 0: no carry, 1: carry (from finer)
    for d in range(4):
        C[0, d, d, 0] = 1                                            # no carry: digit unchanged
    C[0, j, 3, 1] = C[0, 3, j, 1] = 1                                # carry absorbed: 3 <-> j (row digit, col digit)
    for d, l in other.items():
        C[1, d, l, 1] = 1                                            # carry propagates: d -> l
    cores = [C[:1]] + [C]*(m-2) + [C[:, :, :, 1:]]
    return cores
if __name__ == '__main__':
    T = np.array([[0.1, 0.1], [0.9, 0.25], [0.3, 0.85]])
    for m in [2, 3, 4, 5]:
        tri = red_refine(T, m); n = len(tri); out = {}
        for j in range(3):
            S = au.tt_full(shift_cores(j, m))
            # geometric: edge opposite vertex j of each cell
            e = [(1, 2), (2, 0), (0, 1)][j]
            key = lambda t: tuple(sorted([tuple(np.round(t[e[0]], 12)), tuple(np.round(t[e[1]], 12))]))
            G = np.zeros((n, n)); edges = {}
            for i in range(n): edges.setdefault(key(tri[i]), []).append(i)
            for v in edges.values():
                if len(v) == 2: G[v[0], v[1]] = G[v[1], v[0]] = 1
            out[j] = float(np.abs(S - G).max())
        print(m, out)
