"""Produce English versions (*_en.png) of the figures used in the article: copy each figure script with its French
labels replaced (ordered substring replacements) and output names suffixed by _en, then run the copy."""
import os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [
    # fig_ou_rang
    ("(a) masque sur grille cartésienne : chaque cellule coupée voit la paroi à une position différente",
     "(a) mask on a Cartesian grid: each cut cell sees the boundary at a different position"),
    ("(b) le masque domine le rang", "(b) the mask dominates the rank"),
    ("(c) la parade : suivre la paroi\\nau niveau grossier seulement", "(c) the remedy: follow the boundary\\nat the coarse level only"),
    ("lien (ordre de Morton, ", "bond (Morton order, "),
    ("paroi : triangles\\ncoupés au niveau", "boundary: triangles\\ncut at level"),
    ("rang TT à", "TT rank at"),
    ("sous $\\\\ell_0$ : raffinement rouge,\\ntous les enfants sont semblables", "below $\\\\ell_0$: red refinement,\\nall children are similar"),
    ("niveau {k} : {ncut} cellules coupées,\\n{len(pats)} motifs distincts", "level {k}: {ncut} cut cells,\\n{len(pats)} distinct patterns"),
    ("onde plane $g$ (sans masque) : rang max", "plane wave $g$ (no mask): max rank"),
    ("masque $\\\\chi_\\\\Omega$ (disque) : rang max", "mask $\\\\chi_\\\\Omega$ (disk): max rank"),
    (" : rang max", ": max rank"),
    # fig_helm
    ("Laplacien décalé préconditionné\\npar le BPX (creux)", "shifted Laplacian preconditioned\\nby BPX (sparse)"),
    ("rangs : itérés AMEn et solution", "ranks: AMEn iterates and solution"),
    ("écart au creux :", "difference to sparse:"),
    ("itérations GMRES", "GMRES iterations"),
    ("poids réels", "real weights"), ("poids complexes", "complex weights"),
    ("solution exacte à", "exact solution at"), ("rang AMEn", "AMEn rank"),
    ("rang TT maximal", "maximal TT rank"), (", rang {", ", rank {"),
    # fig_cabine_simple
    ("(a) Cabine simplifiée (métal seul, polygones) : 14 bancs triples, pieds et détails de 1 à 2 cm",
     "(a) Simplified cabin (metal only, polygons): 14 triple benches, legs and details of 1 to 2 cm"),
    ("arbre à $\\\\ell_0$ local : {len(leaves)} feuilles, niveaux 2 à 13", "local-$\\\\ell_0$ tree: {len(leaves)} leaves, levels 2 to 13"),
    ("feuille vide (congruente)", "empty leaf (congruent)"), ("feuille coupée par une arête", "leaf cut by one edge"),
    ("feuille « coin » (1 sommet)", "corner leaf"), ("métal (Dirichlet)", "metal (Dirichlet)"),
    ("(b) coin arrondi : ", "(b) rounded corner: "), (" côtés ($\\\\delta=1$ mm),\\nparoi droite = 1 côté", " sides ($\\\\delta=1$ mm),\\nstraight wall = 1 side"),
    ("(c) un siège : feuilles fines\\nautour des pieds et détails", "(c) one seat: fine leaves\\naround legs and details"),
    ("$\\\\ell_0$ local, pas dyadique", "local $\\\\ell_0$, dyadic pitch"), ("$\\\\ell_0$ local, pas 0,79 m", "local $\\\\ell_0$, pitch 0.79 m"),
    ("global ($h_0=", "global ($h_0="),
    ("nombre de rangées (6 sièges chacune)", "number of rows (6 seats each)"),
    ("motifs coupés distincts", "distinct cut patterns"), ("(d) proxy du rang : motifs distincts", "(d) rank proxy: distinct patterns"),
    # fig_fem
    ("Calibration FEM à 26 $\\lambda$ ($\\lambda=25$ cm) : erreur en fonction du coût", "FEM calibration at 26 $\\lambda$ ($\\lambda=25$ cm): error vs cost"),
    ("raffinement du volume seul ($h_{\\\\min}=4$ mm)", "bulk refinement only ($h_{\\\\min}=4$ mm)"),
    ("gradué uniforme le long des arêtes (4 → 1 mm)", "uniform grading along edges (4 → 1 mm)"),
    ("gradué géométrique aux coins (0,5 et 0,1 mm)", "geometric grading at corners (0.5 and 0.1 mm)"),
    ("même maillage que la référence P4 :\\nécart P3/P4, sous-estime l’erreur", "same mesh as the P4 reference:\\nP3/P4 gap, underestimates the error"),
    ("cible $10^{-3}$", "target $10^{-3}$"), ("nombre d’inconnues", "number of unknowns"),
    ("erreur relative (sondes)", "relative error (probes)"), ("mémoire maximale (Go)", "peak memory (GB)"),
    ("mémoire (MUMPS, Mac 16 Go)", "memory (MUMPS, 16 GB laptop)"), ("'inconnues'", "'unknowns'"),
    ("maillage complet (P2, gradué aux coins)", "full mesh (P2, graded at corners)"), ("'un siège'", "'one seat'"),
    ("un pied (2,5 cm) : gradué aux sommets", "one leg (2.5 cm): graded at vertices"),
    ("fontsize=6.3*FS, loc='upper right', ncol=1)", "fontsize=6*FS, loc='lower left', ncol=1)"),
    # fig_field (heatmap)
    ("Helmholtz dans la cabine, ", "Helmholtz in the cabin, "), (" : '\n", ": '\n"),
    ("partie réelle (FEM P2, gradué aux coins)", "real part (P2 FEM, graded at corners)"),
    ("amplitude : ombres derrière les bancs, interférences dans l’allée", "amplitude: shadows behind the benches, interference in the aisle"),
    # fig_bpx (section 3) and fig_bpx2 (spectrum)
    ("AMEn sans préconditionneur", "AMEn without preconditioner"), ("AMEn sur $CA$ (BPX P1)", "AMEn on $CA$ (P1 BPX)"),
    ("'précision'", "'accuracy'"), ("erreur $L^2$ relative", "relative $L^2$ error"), ("'coût'", "'cost'"),
    ("temps (s)", "time (s)"), ("construction $C$, $CA$", "construction of $C$, $CA$"), ("'rangs'", "'ranks'"),
    ("solution, sans", "solution, without"), ("$CA$ arrondi", "rounded $CA$"),
    ("spectre de $CA_s$, $m=6$ (4 096 cellules)", "spectrum of $CA_s$, $m=6$ (4,096 cells)"),
    ("rang de la valeur propre (normalisé)", "eigenvalue index (normalised)"), ("'histogramme'", "'histogram'"),
    ("'nombre'", "'count'"),
]


def run(script, outdir_fix=True, args=()):
    src = open(script).read()
    for fr, en in PAIRS:
        src = src.replace(fr, en)
    src = re.sub(r"\.png'", "_en.png'", src); src = re.sub(r'\.png"', '_en.png"', src)
    d = os.path.dirname(os.path.abspath(script))
    tmp = os.path.join(d, '_en_' + os.path.basename(script))
    open(tmp, 'w').write(src)
    left = [l for l in src.split('\n') if re.search(r"['\"][^'\"]*[éèàçêù][^'\"]*['\"]", l) and ('label' in l or 'title' in l or 'text' in l)]
    print(os.path.basename(script), 'remaining French labels:', len(left))
    for l in left[:8]:
        print('   ', l.strip()[:140])
    env = dict(os.environ, OMP_NUM_THREADS='1', KMP_DUPLICATE_LIB_OK='TRUE')
    r = subprocess.run([sys.executable, '-W', 'ignore', tmp, *args], cwd=d, env=env, capture_output=True, text=True)
    print('   ->', (r.stdout.strip().split('\n') or [''])[-1][:200], r.stderr.strip().split('\n')[-1][:200] if r.returncode else '')
    os.remove(tmp)


if __name__ == '__main__':
    for spec in sys.argv[1:]:
        parts = spec.split(':'); run(os.path.join(HERE, parts[0]), args=parts[1:])
