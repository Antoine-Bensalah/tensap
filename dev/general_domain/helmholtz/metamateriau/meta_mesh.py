"""Quality local-l0 hierarchical triangulation of the metamaterial test case (qmesh construction, unchanged).

Two adaptations, both outside qmesh.py:
  * strict cut test: a polygon edge that only touches a leaf (along one of its edges or at a corner) does not cut
    it. Needed because the patch edges lie exactly on lattice lines; with the closed test of leaf_tree, a leaf
    touching two parallel walls would be refined forever. For generic (off-lattice) polygons nothing changes.
  * object levels: l_p = LEV_U (= 9) for the lattice-aligned patch objects (no leaf is cut at this level), and the
    free local-l0 level for the generic details (rm.object_levels on the details alone).
Output: meta_mesh_<tag>.pkl (leaves, pieces, info, report, geometry) and meta_mesh_<tag>.npz (flat arrays)."""
import os, sys, time, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'cabine')); sys.path.insert(0, HERE)
import numpy as np
import leaf_tree as lt
_closed = lt.segs_hit_tri
lt.segs_hit_tri = lambda P0, P1, T, eps=-1e-12: _closed(P0, P1, T, eps=eps)     # strict: touching is not cutting
import r41_mesh as rm
import qmesh as qm
import meta_geom as mg


def build(nx=mg.NX, ny=mg.NY, with_details=True, buf=qm.BUF, verbose=True):
    polys, kinds, meta = mg.geometry(nx, ny, with_details)
    geo = rm.Geometry(polys, meta['box'])
    need = np.full(len(polys), -1, int)
    for k, kd in enumerate(kinds):
        if kd in ('res', 'sq'):
            need[k] = meta['lev_u']
    idx_d = [k for k, kd in enumerate(kinds) if kd == 'detail']
    if idx_d:
        gd = rm.Geometry([polys[0]] + [polys[k] for k in idx_d], meta['box'])
        ld = rm.object_levels(gd)
        for j, k in enumerate(idx_d):
            need[k] = ld[j + 1]
    qm.build_tree.__defaults__ = (buf,)
    t0 = time.time()
    leaves, P, info = qm.mesh(geo, need, quality=True, verbose=verbose)
    t1 = time.time()
    sh = lambda Q: 0.5*abs(np.sum(Q[:, 0]*np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1)*Q[:, 1]))
    air = sh(polys[0]) - sum(sh(Q) for Q in polys[1:])
    rep, ang = qm.quality_report(geo, leaves, P, air)
    rep.update(time_mesh_s=t1 - t0, need_details=[int(need[k]) for k in idx_d], nmoved=info['nmoved'],
               levels={int(l): int(c) for l, c in zip(*np.unique([L[1] for L in leaves], return_counts=True))},
               cut_leaves=int(sum(len(L[4]) > 0 for L in leaves)))
    return geo, polys, kinds, meta, leaves, P, info, rep


def save(tag, polys, kinds, meta, leaves, P, info, rep):
    pickle.dump(dict(polys=polys, kinds=kinds, meta=meta, leaves=leaves, pieces=P, info=info, report=rep),
                open(os.path.join(HERE, f'meta_mesh_{tag}.pkl'), 'wb'))
    tri, lev, leaf, root, path = [], [], [], [], []
    for j, ((T, l, r, pth, sid), ps) in enumerate(zip(leaves, P)):
        code = 0
        for d in pth:
            code = 4*code + d
        for t in ps:
            tri.append(t); lev.append(l); leaf.append(j); root.append(r); path.append(code)
    np.savez_compressed(os.path.join(HERE, f'meta_mesh_{tag}.npz'), triangles=np.array(tri), level=np.array(lev),
                        leaf=np.array(leaf), root=np.array(root), path=np.array(path, dtype=np.int64),
                        kinds=np.array(kinds), meta=json.dumps(meta))


if __name__ == '__main__':
    nx, ny = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (mg.NX, mg.NY)
    tag = os.environ.get('TAG', f'{nx}x{ny}')
    geo, polys, kinds, meta, leaves, P, info, rep = build(nx, ny)
    print(json.dumps(rep))
    save(tag, polys, kinds, meta, leaves, P, info, rep)
