"""Additional numerical illustrations for the BPX fragment: mesh + path numbering, spectrum of C A_s vs Jacobi,
AMEn solution and error map (m = 8, BPX), rank profiles, AMEn residual per sweep with and without BPX."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')); import figstyle
import os, json, types, time, warnings; warnings.filterwarnings('ignore')
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    _sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                      unary_union=None, MultiPolygon=None))
import numpy as np, matplotlib, torch, torchtt as tntt, scipy.linalg as sla
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from redtri import red_refine
import automaton as au, bpx_tt as bt, bpx_sparse as bs
OUT = 'figs_bpx'; os.makedirs(OUT, exist_ok=True)
rd = lambda fn: [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
T = bs.T
d = np.load('results/automaton_diamond_T.npz'); a1, M1, b1 = d['alpha'], d['M'], d['beta']
TT_ = lambda cores: tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores])
which = _sys.argv[1:] or ['mesh', 'spec', 'sol', 'ranks', 'conv']

# ------------------------------------------------------------------ 1. mesh, numbering, a coarse hat
if 'mesh' in which:
    FS = figstyle.setup(13)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    ax = axs[0]; m = 2; tri = red_refine(T, m)
    ax.add_collection(PolyCollection(tri, facecolors='none', edgecolors='k', linewidths=0.8))
    for i, t in enumerate(tri):
        ax.text(*t.mean(0), ''.join(str((i >> 2*(m-1-k)) & 3) for k in range(m)), ha='center', va='center', fontsize=8*FS)
    ax.set_title('chemin en base 4 ($m=2$)\ncellule = 2 chiffres', fontsize=9*FS)
    ax = axs[1]; m = 5; tri = red_refine(T, m)
    ax.add_collection(PolyCollection(tri, facecolors='none', edgecolors='0.5', linewidths=0.25))
    ax.add_collection(PolyCollection(red_refine(T, 2), facecolors='none', edgecolors='k', linewidths=1.2))
    ax.set_title('$m=5$ (1 024 cellules)\net triangulation du niveau 2', fontsize=9*FS)
    ax = axs[2]; Q = bs.p1_prolong(m, 3).tocsc(); j = Q.shape[1]//2
    ax.add_collection(PolyCollection(tri, array=Q[:, j].toarray().ravel(), cmap='viridis', edgecolors='none'))
    ax.add_collection(PolyCollection(red_refine(T, 3), facecolors='none', edgecolors='w', linewidths=0.6))
    ax.set_title('colonne de $Q_3$ : chapeau du niveau 3\néchantillonné aux centres fins', fontsize=9*FS)
    for ax in axs:
        ax.set_xlim(0.08, 0.92); ax.set_ylim(0.08, 0.87); ax.set_aspect('equal'); ax.axis('off')
    fig.tight_layout(); fig.savefig(f'{OUT}/bpx_maillage.png', dpi=200); plt.close(fig); print('mesh ok')

# ------------------------------------------------------------------ 2. spectrum (m = 6)
if 'spec' in which:
    m = 6
    _, _, geo = bs.assemble(bs.tri_cells([T], m), bs.z, bs.z, bs.onwall); A = geo['Acell'].tocsr()
    As = (0.5*(A + A.T)).toarray(); Dinv = 1/np.diag(As)
    P1 = [bs.p1_prolong(m, l) for l in range(1, m)]
    C = np.diag(Dinv) + 0.15*sum((P @ P.T).toarray() for P in P1)
    Cp0 = sum((lambda P, w: (P.multiply(w[None, :]) @ P.T).toarray())(P, 1/np.asarray((P.T @ A @ P).diagonal()).ravel())
              for P in [bs.p0_prolong(m, l) for l in range(m+1)])
    ev = {lab: np.sort(sla.eigvalsh(As, np.linalg.inv(M))) for lab, M in
          [('Jacobi', np.diag(Dinv)), ('BPX P0', Cp0), ('BPX P1, $w=0{,}15$', C)]}
    np.savez(f'{OUT}/spectre_m6.npz', **{k.split(',')[0].replace(' ', '_'): v for k, v in ev.items()})
    FS = figstyle.setup(13)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for (lab, e), c in zip(ev.items(), ['tab:gray', 'tab:orange', 'tab:green']):
        e = e/e.max()
        axs[0].semilogy(np.linspace(0, 1, len(e)), e, c=c, label=f'{lab} : $\\kappa={e.max()/e.min():.3g}$')
        axs[1].hist(np.log10(e), bins=60, color=c, alpha=0.55, label=lab)
    axs[0].set_xlabel('rang de la valeur propre (normalisé)'); axs[0].set_ylabel(r'$\lambda/\lambda_{\max}$')
    axs[0].legend(frameon=False, fontsize=7*FS); axs[0].set_title('spectre de $CA_s$, $m=6$ (4 096 cellules)', fontsize=9*FS)
    axs[1].set_xlabel(r'$\log_{10}(\lambda/\lambda_{\max})$'); axs[1].set_ylabel('nombre')
    axs[1].legend(frameon=False, fontsize=7*FS); axs[1].set_title('histogramme', fontsize=9*FS)
    fig.tight_layout(); fig.savefig(f'{OUT}/bpx_spectre.png', dpi=200); plt.close(fig); print('spec ok')

# ------------------------------------------------------------------ 3. solution and error map (m = 8, BPX)
if 'sol' in which:
    _sys.argv = ['x', 'bpx2']
    import importlib; bsol = importlib.import_module('bpx_solve')
    m = 8; tabD = bsol.diag_table(); CA_ = bt.bpx_automaton(tabD, 0.15)
    A = TT_(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
    b = (bsol.area/4**m)*TT_(au.affine_cell_tt(m, *bsol.fc))
    C = TT_(au.cores_from_automaton(*CA_, m)); B = (C @ A).round(1e-10); rhs = (C @ b).round(1e-14)
    x = tntt.solvers.amen_solve(B, rhs, eps=1e-9, nswp=40, preconditioner='c', verbose=False)
    lam = bsol.lam
    ue = (TT_(au.affine_cell_tt(m, *lam[0]))*TT_(au.affine_cell_tt(m, *lam[1]))).round(1e-14)
    ue = (ue*TT_(au.affine_cell_tt(m, *lam[2]))).round(1e-14)
    xs, us = x.full().reshape(-1).numpy(), ue.full().reshape(-1).numpy(); tri = red_refine(T, m)
    recs = [r for r in rd('results/bpx_solve.jsonl') if r['mode'] in ('bpx', 'bpx2')]
    best = {}
    for r in recs:
        best[r['m']] = r
    FS = figstyle.setup(13)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for ax, v, lab, cm in [(axs[0], xs, '$u_h$ (AMEn + BPX, $m=8$)', 'viridis'),
                           (axs[1], (xs-us)/np.abs(us).max(), 'erreur $(u_h-u)/\\|u\\|_\\infty$', 'RdBu_r')]:
        lim = np.abs(v).max() if cm == 'RdBu_r' else None
        pc = PolyCollection(tri, array=v, cmap=cm, edgecolors='none')
        if lim:
            pc.set_clim(-lim, lim)
        ax.add_collection(pc); fig.colorbar(pc, ax=ax, fraction=0.045, pad=0.02)
        ax.set_xlim(0.08, 0.92); ax.set_ylim(0.08, 0.87); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(lab, fontsize=9*FS)
    ms = sorted(best); ax = axs[2]
    ax.semilogy(ms, [best[k]['L2_rel'] for k in ms], 'o-', c='tab:blue', label='erreur $L^2$ relative')
    ax.semilogy(ms, [best[k]['prec_residual'] for k in ms], 's--', c='tab:purple', label='résidu préconditionné')
    mm = np.array(ms); ax.semilogy(mm, 1.5*4.0**-mm, 'k:', label='$h^2$'); ax.semilogy(mm, 1e-16*4.0**mm, 'r--', lw=1, label=r'$\varepsilon_{\rm mach}4^m$')
    ax.set_xlabel('$m$'); ax.legend(frameon=False, fontsize=6.5*FS); ax.set_title('erreur et résidu en fonction de $m$', fontsize=9*FS)
    fig.tight_layout(); fig.savefig(f'{OUT}/bpx_solution.png', dpi=200); plt.close(fig); print('sol ok', float(np.linalg.norm(xs-us)/np.linalg.norm(us)))

# ------------------------------------------------------------------ 4. rank profiles
if 'ranks' in which:
    recs = {r['m']: r for r in rd('results/bpx_solve.jsonl') if r['mode'] == 'bpx'}
    FS = figstyle.setup(13)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, key, lab in zip(axs, ['C_ranks', 'CA_ranks', 'x_ranks'], ['$C$ (BPX, arrondi $10^{-12}$)', '$CA$ (arrondi $10^{-10}$)', 'solution $u_h$']):
        for m, c in zip([8, 12, 14], ['tab:blue', 'tab:orange', 'tab:red']):
            if m in recs:
                R = recs[m][key]; ax.plot(range(len(R)), R, 'o-', ms=3, c=c, label=f'$m={m}$')
        ax.set_xlabel('position du cœur (lien)'); ax.set_title(lab, fontsize=9*FS); ax.legend(frameon=False, fontsize=7*FS)
    axs[0].set_ylabel('rang TT')
    fig.tight_layout(); fig.savefig(f'{OUT}/bpx_rangs_profils.png', dpi=200); plt.close(fig); print('ranks ok')

# ------------------------------------------------------------------ 5. AMEn residual per sweep
if 'conv' in which:
    _sys.argv = ['x', 'bpx2']
    import importlib; bsol = importlib.import_module('bpx_solve')
    out = {}
    for m in [10, 12]:
        A = TT_(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
        b = (bsol.area/4**m)*TT_(au.affine_cell_tt(m, *bsol.fc))
        tabD = bsol.diag_table(); C = TT_(au.cores_from_automaton(*bt.bpx_automaton(tabD, 0.15), m))
        B = (C @ A).round(1e-10); rhs = (C @ b).round(1e-14)
        for lab, (Op, r) in [('sans', (A, b)), ('BPX', (B, rhs))]:
            x = None; hist = []
            for s in range(12):
                x = tntt.solvers.amen_solve(Op, r, x0=x, eps=1e-9, nswp=1, preconditioner='c', verbose=False)
                hist.append((float((A @ x - b).norm()/b.norm()), float((Op @ x - r).norm()/r.norm()), max(x.R)))
            out[f'{lab}_{m}'] = hist; print(m, lab, hist[-1], flush=True)
    json.dump(out, open(f'{OUT}/amen_hist.json', 'w'))
    FS = figstyle.setup(13)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for (key, h), c, ls in zip(out.items(), ['tab:gray', 'tab:blue', 'tab:gray', 'tab:blue'], ['--', '--', '-', '-']):
        axs[0].semilogy(range(1, len(h)+1), [x[1] for x in h], ls, c=c, marker='o', ms=3, label=key.replace('_', ', $m=')+'$')
        axs[1].plot(range(1, len(h)+1), [x[2] for x in h], ls, c=c, marker='o', ms=3)
    axs[0].set_xlabel('balayage AMEn'); axs[0].set_ylabel('résidu relatif du système résolu'); axs[0].legend(frameon=False, fontsize=7*FS)
    axs[1].set_xlabel('balayage AMEn'); axs[1].set_ylabel('rang maximal de l’itéré')
    fig.tight_layout(); fig.savefig(f'{OUT}/bpx_amen_balayages.png', dpi=200); plt.close(fig); print('conv ok')
