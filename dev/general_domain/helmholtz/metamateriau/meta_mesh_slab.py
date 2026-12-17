"""Variant 'slab': the metamaterial patch becomes a screen 8 cells thick crossing the whole height of the box
(through the PML layers), so that the wave cannot go around it. Same cells, same mesher as meta_mesh.py.
Usage: python meta_mesh_slab.py  ->  meta_mesh_slab.pkl / .npz"""
import json
import meta_mesh as mm, meta_geom as mg
mg.PATCH_Y0 = 0.0
mg.patch_polys.__defaults__ = (mg.NX, mg.NY, mg.PATCH_X0, 0.0)
if __name__ == '__main__':
    geo, polys, kinds, meta, leaves, P, info, rep = mm.build(8, 32)
    meta['variant'] = 'slab'
    print(json.dumps(rep))
    mm.save('slab', polys, kinds, meta, leaves, P, info, rep)
