# Metamaterial test case (2D Helmholtz, sound-hard obstacles)

- `meta_geom.py`: geometry. Box [0,2]x[0,1], lattice unit u = 2^-9, cell a = 16u. Patch of 8x16 cells (64 Helmholtz resonators + square blocks, checkerboard of 2x2 blocks, C4 rotations), PML 0.125 (coefficient zone), 3 small off-lattice details.
- `meta_mesh.py`: qmesh construction (unchanged, imported from ../cabine) + strict cut test (an edge touching a leaf does not cut it) + object levels (l = 9 for the aligned patch, free local l0 for details). `python meta_mesh.py 8 16` -> `meta_mesh_8x16.pkl` (leaves, pieces, report, geometry) and `meta_mesh_8x16.npz` (flat arrays: triangles, level, leaf, root, path code in base 4).
- `fig_meta_geom.py`, `fig_meta_mesh.py [tag]`: figures (LANG_FIG=en for English).
- 8x16 run (container, 7.6 min): 66430 leaves (61832 at level 9), 56286 pieces, 42 cut leaves (all at details, none in the patch), min angle 20.0 deg, 0 bad pieces, conformity and coverage checks pass.

## First results (2026-11-24 evening)
- `meta_rank.py`: operator TT rank through the online assembly (study box [0,1]^2, u = 2^-8, LEV env). Validated vs sparse to 4e-10. Max rank at 1e-8: 39 / 49 / 50 / 50 for patches 1x1 / 2x2 / 4x4 / 8x8 (`meta_rank.jsonl`). At u = 2^-7 (`meta_rank_lev7.jsonl`): patch 4x4 -> 50, 3 generic details alone -> 201, patch + details -> 208. Memory ~9 GB at l0 = 8.
- `meta_helm.py`: sparse reference, P1 + PML, sound-hard walls, plane wave at 20 deg, hanging nodes constrained, PARDISO (pip pypardiso; SuperLU is very slow). Sweeps in `meta_helm_<tag>.jsonl`: resonances at k ~ 12.3-12.8 and 13.9-14.3 (lambda ~ 15-16 a), low transmission (~0.25) above; shift < 1.5 % with one extra refinement.
- `meta_solrank.py`: QTT rank of the solutions (TT-SVD, assembly ordering, level 10): 51-60 at 1e-4, ~120 at 1e-6, for k = 10 ... 20, resonance included (plane wave alone: 37 / 50).
- `meta_mesh_slab.py`: 'slab' variant, an 8-cell screen over the full height (122696 leaves at level 9, 25 min of meshing). Band of low transmission at k = 13-16.3 (|u| behind ~0.23), clear standing wave in front of the screen.
- Figures: `meta_rangs_operateur`, `meta_balayage(_slab)`, `meta_champs(_slab)` (+ _en).
