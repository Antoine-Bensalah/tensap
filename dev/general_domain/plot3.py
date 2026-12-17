import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '.')); import figstyle as _figstyle; _FS = 1.0
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=sum([json.load(open(f'res2_{s}.json')) for s in ['star','disk','square']],[])
C={'morton':'#2a78d6','separe':'#eb6834','oriente':'#1baf7a'}
LAB={'morton':'Morton','separe':'bits séparés','oriente':'coupes orientées'}
GT={'exp':'g = eˣcos 3y','pw20':'onde plane, k = 20','pw60':'onde plane, k = 60','cyl20':'onde cylindrique, k = 20','cyl60':'onde cylindrique, k = 60'}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e3dd','grid.linewidth':0.6})
def front(rows):
    rows=sorted(rows,key=lambda r:r['np']); out=[]; best=9
    for r in rows:
        if r['err']<best*0.97: out.append((r['np'],r['err'])); best=r['err']
    return np.array(out)
_FS = _figstyle.setup(15, target=7.5)
fig,ax=plt.subplots(2,5,figsize=(15,7.0),constrained_layout=True,sharey=True)
for i,s in enumerate(['star','disk']):
    for j,g in enumerate(GT):
        a=ax[i,j]
        fr=front([r for r in D if r['shape']=='square' and r['g']==g and r['m']=='morton'])
        a.loglog(fr[:,0],fr[:,1],'--',color='#5f5e5a',lw=1.5,label='g seul sur le carré (Morton)')
        for m in C:
            fr=front([r for r in D if r['shape']==s and r['g']==g and r['m']==m])
            a.loglog(fr[:,0],fr[:,1],'-o',color=C[m],lw=2,ms=3,label=LAB[m])
        a.set_title(f"{'étoile' if s=='star' else 'disque'}\n{GT[g]}")
        if i==1: a.set_xlabel('paramètres stockés')
        a.set_xlim(30,4e5); a.set_ylim(5e-4,1.2)
    ax[i,0].set_ylabel('erreur L² relative')
ax[0,0].legend(frameon=False,loc='lower center',bbox_to_anchor=(0.62,0.0),fontsize=8*_FS)
fig.suptitle("Front de Pareto erreur / paramètres (prolongement par 0)")
fig.savefig('/mnt/project-files/qtt_domaines/pareto_g_oscillant.png',dpi=160)
