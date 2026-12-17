"""Figure of the symbolic generator report: (a) sizes of the level sets S_m of the automata (fixed point m*),
(b) singular values of the families of generated tables (cliff at rank L_g), (c) table errors per geometry.
Input: results/symbolic_certificate.json, results/symbolic_certificate_sv.npz, results/compare_symbolic.json.
Output: figs_symbolic/symbolic_generator.png"""
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15, 'legend.fontsize': 12,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13})
cert = json.load(open('results/symbolic_certificate.json')); sv = np.load('results/symbolic_certificate_sv.npz')
cmp_ = json.load(open('results/compare_symbolic.json'))
fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
for g, lab, mk in [('d', 'diagonal', 'o'), ("('e', 0)", 'arête $j=0$', 's'), ("('e', 1)", 'arêtes $j=1,2$', '^')]:
    S = cert[g]['level_set_sizes'] + [cert[g]['level_set_sizes'][-1]]*2
    ax[0].plot(range(len(S)), S, mk+'-', ms=8, lw=2, label=lab)
ax[0].axvline(4, color='0.5', ls='--'); ax[0].text(4.1, 60, '$m^\\ast=4$', fontsize=14, color='0.3')
ax[0].set_yscale('log'); ax[0].set_xlabel('niveau $m$'); ax[0].set_ylabel('$|S_m|$ (états)')
ax[0].set_title('(a) ensembles de niveau $S_{m+1}=\\Delta(S_m)$'); ax[0].legend(loc='lower right'); ax[0].grid(alpha=.3)
for k, lab, c in [('d', 'diagonal (rang $L_d=27$)', 'C0'), ('e0', 'arête 0 (rang $L_e=9$)', 'C1'), ('e1', 'arête 1', 'C2')]:
    s = sv[k][:40]; ax[1].semilogy(np.arange(1, len(s)+1), np.maximum(s, 1e-17), 'o-', ms=5, color=c, label=lab)
for r in (9, 27): ax[1].axvline(r+0.5, color='0.5', ls=':')
ax[1].set_xlabel('indice $k$'); ax[1].set_ylabel('$\\sigma_k/\\sigma_1$'); ax[1].set_ylim(1e-17, 3)
ax[1].set_title('(b) tables générées (7 géométries)'); ax[1].legend(loc='lower left'); ax[1].grid(alpha=.3)
names = ['jitter_0.2_seed10', 'holed_0.2_seed12', 'holed_0.3_seed13_l0=4', 'cstar256_4', 'disk256_5']
labels = ['carré perturbé\n$\\ell_0=3$', 'carré troué\n$\\ell_0=3$', 'carré troué\n$\\ell_0=4$', 'étoile\n$\\ell_0=4$', 'disque\n$\\ell_0=5$']
x = np.arange(len(names)); w = 0.27
noV = lambda d: max(v for g, v in d['per_group'].items() if g != 'v')
ax[2].bar(x-w, [noV(cmp_[n]['sym_vs_assembly']) for n in names], w, label='symbolique / assemblage')
ax[2].bar(x, [noV(cmp_[n]['gen_vs_assembly']) for n in names], w, label='ajusté (gen) / assemblage')
ax[2].bar(x+w, [noV(cmp_[n]['sym_vs_gen']) for n in names], w, label='symbolique / ajusté')
ax[2].set_yscale('log'); ax[2].set_xticks(x); ax[2].set_xticklabels(labels, fontsize=11)
ax[2].set_ylabel('écart relatif max par bloc'); ax[2].set_title('(c) tables diagonales et d\'arête'); ax[2].legend(fontsize=11, loc='upper left')
ax[2].grid(alpha=.3, axis='y'); ax[2].set_ylim(1e-11, 1e-6)
plt.tight_layout(); os.makedirs('figs_symbolic', exist_ok=True); plt.savefig('figs_symbolic/symbolic_generator.png', dpi=150)
