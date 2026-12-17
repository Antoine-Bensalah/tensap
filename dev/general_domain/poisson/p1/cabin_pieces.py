"""Pieces of the v3 cabin mesh (helmholtz/cabine/qmesh_v3_cabin_r<rows>.pkl) in the unit box, for the P1 twin."""
import os, sys, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CAB = os.path.join(HERE, '..', '..', 'helmholtz', 'cabine')
sys.path.insert(0, CAB)


def cabin_pieces(rows=1):
    import cabine_geom as cg, r41_mesh as rm
    polys, meta = cg.cabin_coarse(nrow=rows, pitch=cg.PITCH); geo = rm.Geometry(polys, (8.0, 8.0))
    leaves = pickle.load(open(os.path.join(CAB, f'qmesh_v3_cabin_r{rows}.pkl'), 'rb'))[0]
    l0 = max(l[1] for l in leaves)
    c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
    return [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)], Q, l0
