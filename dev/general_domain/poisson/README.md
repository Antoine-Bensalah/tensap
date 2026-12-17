# Poisson sur B \ D (étoile) : octree + psi_c, volumes finis diamant, TT + AMEn, référence DOLFINx

Environnement : micromamba (conda-forge) fenics-dolfinx 0.9, gmsh, python-gmsh, pytorch-cpu, scipy, shapely ;
torchtt 0.6 via `pip install --no-build-isolation --no-deps torchtt`.

- `mesh2.py`, `operator2.py` : maillage conforme et ordre tensoriel (copiés de psi_c/v2).
- `fvdiamond.py` : schéma VF diamant (exact pour les affines), assemblage dans l'ordre tensoriel.
- `ttsparse.py` : TT-SVD à deux côtés d'une matrice creuse (TT-matrice), TT-SVD de vecteurs.
- `dolfinx_ref.py` : maillage gmsh (gradué vers les pointes) et solveurs P1..P3.
- `ref_runs.py` / `ref_eval.py` : séries DOLFINx et référence capacitaire évaluée aux centres VF et sur grilles Morton.
- `run_battery.py <smooth|capacity> <l0> <L...>` : solveur creux, rangs de la solution, compression de l'opérateur, AMEn
  (variables d'env. DELTA_OP, EPS_AMEN, SKIP_TT=1 pour sauter TT/AMEn).
- `morton_ranks.py`, `diag_oprank.py`, `diag_kind.py` : comparaisons de rangs et diagnostic de l'opérateur.
- `fig_poisson.py` : figures `poisson_champs.png`, `poisson_convergence.png`, `poisson_cout.png`.

Résultats (`results/`) :
- `battery_<pb>.jsonl` : une ligne par (pb, l0, L) — erreurs, capacités, rangs (opérateur, solution, AMEn), temps.
- `<pb>_l03_L<L>.npz` : centres `cen`, aires `area`, index tensoriel `gid`, solutions `u_sparse`, `u_amen`, référence `u_ref`,
  coins des carreaux `patch_corners` et (i, j, q) `patches`, cœurs TT de la solution AMEn `x_tt_cores`.
- `dolfinx_series.jsonl`, `ref_capacity.npz` (capacité de référence), `ref_capacity_at_l0*_L*.npz`, `ref_capacity_morton_L*.npz`.
