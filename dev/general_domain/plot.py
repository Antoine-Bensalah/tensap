import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '.')); import figstyle as _figstyle; _FS = 1.0
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from core import *
from run import make_voronoi, make_curved
C={'morton':'#2a78d6','separe':'#eb6834','oriente':'#1baf7a'}
LAB={'morton':'Morton','separe':'bits séparés','oriente':'coupes orientées'}
TIT={'voronoi':'Cas 1 : Voronoï constant','disk_one':'Cas 2 : disque, g = 1','star_one':'Cas 2 : étoile, g = 1','star_g':'Cas 2 : étoile, g = eˣcos 3y'}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e3dd','grid.linewidth':0.6})
_FS = _figstyle.setup(13, target=7.5)
fig,ax=plt.subplots(2,4,figsize=(13,6.2),constrained_layout=True)
Ls=[8,10,12,14,16]
for j,c in enumerate(TIT):
    R=json.load(open(f'res_{c}.json'))
    for m in C:
        mean=lambda k:[np.mean([r[f'{m}.{k}'] for r in R if r['L']==L]) for L in Ls]
        ax[0,j].plot(Ls,mean('rank_0.001'),'-o',color=C[m],lw=2,ms=5,label=LAB[m])
        e=np.array(mean('err_0.001')); p=np.array(mean('np_0.001'))
        if c=='voronoi' and m=='oriente':
            ax[1,j].annotate('erreur nulle\n(~120 paramètres)',xy=(0.05,0.12),xycoords='axes fraction',color='#1b1b1a')
            continue
        ax[1,j].loglog(p,e,'-o',color=C[m],lw=2,ms=5,label=LAB[m])
    ax[0,j].set_title(TIT[c]); ax[0,j].set_xlabel('L (nombre de bits)'); ax[0,j].set_xticks(Ls)
    ax[1,j].set_xlabel('paramètres stockés')
ax[0,0].set_ylabel('rang max (ε = 10⁻³)'); ax[1,0].set_ylabel('erreur L² relative')
ax[0,0].legend(frameon=False)
fig.savefig('/mnt/project-files/qtt_domaines/rangs_et_erreurs.png',dpi=160)

# partitions
_FS = _figstyle.setup(9, target=7.5)
fig,ax=plt.subplots(2,2,figsize=(9,9.4),constrained_layout=True); ax=ax.ravel()
def leaves(L,cut):
    cells=[np.array([[0.,0],[1,0],[1,1],[0,1]])]
    for d in range(L):
        new=[]
        for P in cells:
            res=cut(P); ok=False
            if res is not None:
                P0,P1=split(P,*res); A=area_centroid(P)[0]
                ok=len(P0) and len(P1) and min(area_centroid(P0)[0],area_centroid(P1)[0])>1e-6*A
            if not ok: P0,P1=split(P,*midpoint_cut(P))
            new+=[P0,P1]
        cells=new
    return cells
for k,(name,(f,cut)) in enumerate([('Voronoï',make_voronoi(np.random.default_rng(100))),('étoile',make_curved(np.random.default_rng(100),'star','one'))]):
    for q,(meth,cc) in enumerate([('Morton',lambda P:None),('coupes orientées',cut)]):
        a=ax[2*k+q]; cells=leaves(10,cc)
        vals=np.array([f(area_centroid(P)[1][None])[0] for P in cells])
        a.add_collection(PolyCollection(cells,array=vals,cmap='Blues',edgecolors='#ffffff',linewidths=0.3))
        a.set_aspect('equal'); a.set_xlim(0,1); a.set_ylim(0,1); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(f'{name}, {meth}, L = 10')
fig.savefig('/mnt/project-files/qtt_domaines/partitions.png',dpi=160)
