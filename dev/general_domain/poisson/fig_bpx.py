"""Figures for T2 (P1 auxiliary-space BPX, sparse prototype and automaton TT version)."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle
import os, json, types, numpy as np, matplotlib, warnings; warnings.filterwarnings('ignore')
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    _sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                      unary_union=None, MultiPolygon=None))
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from redtri import red_refine
import bpx_sparse as bs
rd = lambda fn: [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
OUT = 'figs_bpx'; os.makedirs(OUT, exist_ok=True)
T = bs.T
C3 = dict(jac='tab:gray', p0='tab:orange', p1='tab:blue', none='tab:gray', bpx='tab:blue')


def last_by(recs, key):
    out = {}
    for r in recs:
        out[key(r)] = r
    return [out[k] for k in sorted(out)]


# --- 1. the idea: level-l hats sampled at the fine cell centroids -------------------------------------
FS = _figstyle.setup(13)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
m = 6; tri = red_refine(T, m)
for ax, l in zip(axs[:3], [2, 3, 4]):
    Q = bs.p1_prolong(m, l).tocsc(); nl = 2**l
    j = Q.shape[1]//2 if l > 2 else 0
    vals = Q[:, j].toarray().ravel() + (Q[:, j+1].toarray().ravel()*0 if l > 2 else 0)
    ax.add_collection(PolyCollection(tri, array=vals, cmap='viridis', edgecolors='none'))
    ax.add_collection(PolyCollection(red_refine(T, l), facecolors='none', edgecolors='w', linewidths=0.8))
    ax.set_xlim(0.08, 0.92); ax.set_ylim(0.08, 0.87); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(fr'$Q_{l}$ (niveau {l})', fontsize=10*FS)
ax = axs[3]
for l, ls in [(2, '-'), (3, '--'), (4, ':')]:
    pass
ax.axis('off')
ax.text(0.0, 0.5, r'$C = D^{-1} + w\sum_{\ell=1}^{m-1} Q_\ell Q_\ell^{\top}$' '\n\n'
        'grossier : automate des paires\nde cellules qui se touchent\n\n'
        'fin : coordonnées barycentriques\naffines en les chiffres (16 états)\n\n'
        r'rang TT de $C$ : 31 pour tout $m$', fontsize=8*FS, va='center')
fig.tight_layout(); fig.savefig(f'{OUT}/bpx_idee.png', dpi=200); plt.close(fig)

# --- 2. conditioning (sparse prototype) ---------------------------------------------------------------
sp_ = last_by(rd('results/bpx_sparse.jsonl'), lambda r: r['m'])
ws = rd('results/bpx_wscan.jsonl')
FS = _figstyle.setup(13)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.8))
ax = axs[0]; ms = np.array([r['m'] for r in sp_])
best = {r['m']: r['kappa'] for r in ws if abs(r['w']-0.15) < 1e-9}
for k, lab in [('jac', 'Jacobi'), ('p0', 'BPX P0'), ('p1', 'BPX P1, poids par niveau')]:
    ax.semilogy(ms, [r[k]['kappa'] for r in sp_], 'o-', c=C3[k], label=lab)
if best:
    mb = sorted(best); ax.semilogy(mb, [best[x] for x in mb], 's-', c='tab:green', label='BPX P1, $w=0{,}15$')
ax.semilogy(ms, 0.5*4.0**ms, 'k:', lw=1, label='$4^m$'); ax.semilogy(ms, 2.0*2.0**ms, 'k--', lw=1, label='$2^m$')
ax.set_xlabel('$m$ (niveaux)'); ax.set_ylabel(r'$\kappa(CA_s)$'); ax.set_title('conditionnement')
h, lb = ax.get_legend_handles_labels()
ax = axs[1]
for k, lab in [('jac', 'Jacobi'), ('p0', 'BPX P0'), ('p1', 'BPX P1')]:
    ax.semilogy(ms, [r[k]['pcg'] for r in sp_], 'o-', c=C3[k], label=lab)
bi = {r['m']: r['pcg'] for r in ws if abs(r['w']-0.15) < 1e-9}
if bi:
    mb = sorted(bi); ax.semilogy(mb, [bi[x] for x in mb], 's-', c='tab:green', label='BPX P1, $w=0{,}15$')
ax.set_xlabel('$m$'); ax.set_ylabel(r'itérations PCG ($10^{-10}$)'); ax.set_title('itérations')
ax = axs[2]
for mm, c in zip(sorted({r['m'] for r in ws}), plt.cm.viridis(np.linspace(0, 0.9, 8))):
    rr = sorted([r for r in ws if r['m'] == mm], key=lambda r: r['w'])
    ax.semilogx([r['w'] for r in rr], [r['kappa'] for r in rr], 'o-', c=c, label=f'$m={mm}$')
ax.set_xlabel('poids $w$ des niveaux grossiers'); ax.set_ylabel(r'$\kappa(CA_s)$')
ax.legend(frameon=False, ncol=2, fontsize=6*FS, loc='upper center'); ax.set_ylim(5, 75)
ax.set_title('choix du poids')
for a in axs[:2]:
    a.set_xticks(range(3, 10))
fig.legend(h, lb, loc='lower center', ncol=6, frameon=False, fontsize=6.5*FS)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f'{OUT}/bpx_conditionnement.png', dpi=200); plt.close(fig)

# --- 3. TT solve: AMEn with and without BPX ------------------------------------------------------------
base = last_by(rd('results/automaton_solve.jsonl'), lambda r: r['m'])
bp = last_by([r for r in rd('results/bpx_solve.jsonl') if r['mode'] == 'bpx'], lambda r: r['m'])
if bp:
    FS = _figstyle.setup(13)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    ax = axs[0]
    for recs, k, lab in [(base, 'none', 'AMEn sans préconditionneur'), (bp, 'bpx', 'AMEn sur $CA$ (BPX P1)')]:
        ax.semilogy([r['m'] for r in recs], [r['L2_rel'] for r in recs], 'o-', c=C3[k], label=lab)
    mm = np.arange(4, max(r['m'] for r in bp)+1); ax.semilogy(mm, 1.5*4.0**-mm, 'k:', lw=1, label='$h^2$')
    ax.semilogy(mm, 1e-16*4.0**mm, 'r--', lw=1, label=r'$\varepsilon_{\rm mach}\,4^m$')
    ax.set_xlabel('$m$'); ax.set_ylabel('erreur $L^2$ relative'); ax.legend(frameon=False, fontsize=6*FS, loc='lower left'); ax.set_title('précision')
    ax = axs[1]
    for recs, k in [(base, 'none'), (bp, 'bpx')]:
        ax.semilogy([r['m'] for r in recs], [r['t_amen'] for r in recs], 'o-', c=C3[k])
    ax.semilogy([r['m'] for r in bp], [r['t_build'] for r in bp], 's--', c='tab:green', label='construction $C$, $CA$')
    ax.set_xlabel('$m$'); ax.set_ylabel('temps (s)'); ax.legend(frameon=False, fontsize=6*FS, loc='upper left'); ax.set_title('coût')
    ax = axs[2]
    for recs, k, lab in [(base, 'none', 'solution, sans'), (bp, 'bpx', 'solution, BPX')]:
        ax.plot([r['m'] for r in recs], [max(r['x_ranks']) for r in recs], 'o-', c=C3[k], label=lab)
    ax.plot([r['m'] for r in bp], [max(r['C_ranks']) for r in bp], 's--', c='tab:green', label='$C$')
    ax.plot([r['m'] for r in bp], [max(r['CA_ranks']) for r in bp], '^--', c='tab:purple', label='$CA$ arrondi')
    ax.set_xlabel('$m$'); ax.set_ylabel('rang TT maximal'); ax.legend(frameon=False, fontsize=6*FS); ax.set_title('rangs')
    fig.tight_layout(); fig.savefig(f'{OUT}/bpx_amen.png', dpi=200); plt.close(fig)
print('ok')
