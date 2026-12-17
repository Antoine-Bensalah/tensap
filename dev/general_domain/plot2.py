import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
C={'morton':'#2a78d6','separe':'#eb6834','oriente':'#1baf7a'}
LAB={'morton':'Morton','separe':'bits séparés','oriente':'coupes orientées'}
TIT={'voronoi':'Cas 1 : Voronoï constant','disk_one':'Cas 2 : disque, g = 1','star_one':'Cas 2 : étoile, g = 1','star_g':'Cas 2 : étoile, g = eˣcos 3y'}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e3dd','grid.linewidth':0.6})
L=16; FL=1e-12
# ---- figure A : compression at L=16
fig,ax=plt.subplots(3,4,figsize=(13,9),constrained_layout=True)
for j,c in enumerate(TIT):
    A=json.load(open(f'ana_{c}_{L}.json')); R=json.load(open(f'res_{c}.json'))
    for m in C:
        sw=A[m]['sweep']
        ax[0,j].loglog([s['np'] for s in sw],[max(s['err'],FL) for s in sw],'-o',color=C[m],lw=2,ms=4,label=LAB[m])
        disc=[r[f'{m}.disc'] for r in R if r['L']==L and r['real']==0][0]
        if disc>1e-10: ax[0,j].axhline(disc,color=C[m],lw=1,ls='--')
        s3=min(sw,key=lambda s:abs(np.log(s['eps']/1e-3)))
        ax[1,j].plot(range(1,L),s3['ranks'],'-o',color=C[m],lw=2,ms=4)
        sv=np.array(A[m]['sv'][L//2-1]); sv=sv/sv[0]
        ax[2,j].semilogy(np.arange(1,len(sv)+1),np.maximum(sv,FL),'-',color=C[m],lw=2)
    ax[0,j].set_title(TIT[c]); ax[0,j].set_xlabel('paramètres stockés'); ax[1,j].set_xlabel('k (coupure entre bits k et k+1)')
    ax[2,j].set_xlabel('indice i'); ax[2,j].set_xlim(0,200); ax[2,j].set_ylim(1e-10,2)
ax[0,0].set_ylabel('erreur de compression\n(relative, L² des feuilles)'); ax[1,0].set_ylabel('rang r_k (ε = 10⁻³)'); ax[2,0].set_ylabel('σ_i / σ_1, dépliement médian (k = 8)')
ax[0,0].legend(frameon=False,loc='lower left')
for a in ax[0]:
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
fig.suptitle('Compression à L = 16 bits (balayage ε de 10⁻¹ à 10⁻⁸, tirage 0). Tirets horizontaux : erreur de discrétisation')
fig.savefig('/mnt/project-files/qtt_domaines/compression_L16.png',dpi=160)
# ---- figure B : versus L
Ls=[8,10,12,14,16]
fig,ax=plt.subplots(2,4,figsize=(13,6.2),constrained_layout=True)
for j,c in enumerate(TIT):
    R=json.load(open(f'res_{c}.json'))
    for m in C:
        g=lambda k:np.array([np.mean([r[f'{m}.{k}'] for r in R if r['L']==L_]) for L_ in Ls])
        d=g('disc')
        if d.max()>1e-10:
            ax[0,j].semilogy(Ls,d,'-o',color=C[m],lw=2,ms=5,label=LAB[m] if j==1 else None)
        ax[1,j].semilogy(Ls,g('np_0.001')/2.0**np.array(Ls),'-o',color=C[m],lw=2,ms=5,label=LAB[m] if j==0 else None)
    if c=='voronoi': ax[0,j].text(0.05,0.08,'coupes orientées : erreur nulle',transform=ax[0,j].transAxes)
    ax[0,j].set_title(TIT[c]); ax[1,j].set_xlabel('L (nombre de bits)')
    for a in ax[:,j]: a.set_xticks(Ls)
    # reference slopes for disc error
    ax[0,j].semilogy(Ls,0.6*0.5**(np.array(Ls)/4),':',color='#8b8a85',lw=1)
    ax[0,j].semilogy(Ls,0.9*0.5**(np.array(Ls)/2),'-.',color='#8b8a85',lw=1)
ax[0,0].set_ylabel('erreur de discrétisation\n(L² relative, sans compression)'); ax[1,0].set_ylabel('taux de compression\nparamètres / 2^L (ε = 10⁻³)')
ax[0,1].legend(frameon=False); ax[1,0].legend(frameon=False)
ax[0,0].text(0.98,0.97,'pointillés : h^{1/2}\ntirets-points : h\n(h = 2^{-L/2})',transform=ax[0,0].transAxes,ha='right',va='top',color='#5f5e5a')
fig.savefig('/mnt/project-files/qtt_domaines/erreur_vs_L.png',dpi=160)
