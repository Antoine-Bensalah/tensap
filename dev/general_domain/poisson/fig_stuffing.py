"""Rank vs number of facets and rank vs coarse level (saturation test) for the stuffing triangulation."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle; _FS = 1.0
import os, json, re, numpy as np, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); import matplotlib.pyplot as plt
rd = lambda fn: [json.loads(l) for l in open(fn) if l.startswith('{')]
OUT = 'figs_hier'; os.makedirs(OUT, exist_ok=True)
S = rd('results/stuffing.jsonl'); U = rd('results/satur.jsonl') if os.path.exists('results/satur.jsonl') else []
fam = lambda s: re.match(r'[a-z]+', s).group(0); nf = lambda s: int(re.search(r'\d+', s).group(0))
NAME = dict(cstar='étoile courbe', disk='disque', bigdisk='grand disque')

_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axs[0]; cols = {4: 'tab:blue', 5: 'tab:orange', 6: 'tab:green'}
for f, mk in [('cstar', 'o-'), ('disk', 's--')]:
    for l0 in [4, 5, 6]:
        R = sorted([r for r in S if fam(r['shape']) == f and r['l0'] == l0], key=lambda r: nf(r['shape']))
        if R:
            ax.semilogx([nf(r['shape']) for r in R], [r['A_1e-08'] for r in R], mk, c=cols[l0],
                        label=f'{NAME[f]}, $\\ell_0={l0}$')
ax.set_xlabel('nombre de facettes $N$'); ax.set_ylabel('rang max de l\'opérateur ($10^{-8}$)')
ax.set_title('rang indépendant du nombre de facettes', fontsize=11*_FS); ax.set_ylim(0, None)
ax.legend(fontsize=7.5*_FS, frameon=False, ncol=2, loc='lower center')
ax = axs[1]
if U:
    tc = {'0.01': 'tab:purple', '0.0001': 'tab:blue', '1e-06': 'tab:orange', '1e-08': 'tab:green'}
    for f, mk in [('disk', 'o-'), ('bigdisk', 's--'), ('cstar', '^:')]:
        R = sorted([r for r in U if fam(r['shape']) == f], key=lambda r: r['l0'])
        if not R: continue
        for t, c in tc.items():
            k = 'A_' + t
            if k in R[0]:
                ax.semilogy([r['l0'] for r in R], [r[k] for r in R], mk, c=c, label=f'$\\varepsilon=10^{{{int(np.log10(float(t)))}}}$' if f == 'disk' else None)
    R = sorted([r for r in U if fam(r['shape']) == 'disk'], key=lambda r: r['l0'])
    if R:
        w = np.array([r['snapped'] + r['cut'] for r in R], float)
        ax.semilogy([r['l0'] for r in R], w*R[0]['A_1e-08']/w[0], 'k-', lw=2.5, alpha=0.25, label='loi en périmètre')
    ax.set_xlabel('$\\ell_0$ (taille grossière $h_0=2^{-\\ell_0}$)'); ax.set_ylabel('rang max')
    ax.set_title('rang en fonction de $\\ell_0$', fontsize=11*_FS)
    ax.text(0.98, 0.03, '○ disque   □ grand disque   △ étoile courbe', transform=ax.transAxes, ha='right', fontsize=8*_FS)
    ax.legend(fontsize=7.5*_FS, frameon=False, loc='upper left')
    ax.set_xticks(sorted({r['l0'] for r in U}))
fig.tight_layout(); fig.savefig(f'{OUT}/stuffing_rangs.png', dpi=170); plt.close(fig)
print('ok')
