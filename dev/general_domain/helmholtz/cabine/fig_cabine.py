"""Proposed 2D demonstration case: Wi-Fi field in an aircraft cabin (plan view), with the scales that make it
hard for FEM/BEM and favourable to QTT. Pure illustration (no computation)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, FancyBboxPatch, Circle
from matplotlib.lines import Line2D

LAM = 0.125                       # 2.4 GHz
L, W = 6.4, 3.5                   # cabin interior (m)
X0, Y0 = 0.8, 0.25                # cabin origin in the dyadic box [0, 8] x [0, 4]
PITCH, NROW = 0.8, 7
SEAT_W, AISLE = 0.5, 0.5
METAL, BODY, WALL = '#4a4a4a', '#d9822b', '#1f3b5c'


def seat(ax, x, y, s=1.0, lw=1.0, detail=False):
    """One seat seen from above at (x, y) = rear-left corner: backrest bar, two armrests, 4 legs, passenger."""
    t = 0.02                                       # 2 cm metal tubes
    ax.add_patch(Rectangle((x, y), 0.06, SEAT_W, color=METAL, lw=0))                 # backrest (6 cm)
    for yy in (y, y+SEAT_W-t):
        ax.add_patch(Rectangle((x, yy), 0.45, t, color=METAL, lw=0))                # armrests
    for dx in (0.08, 0.40):
        for dy in (0.05, SEAT_W-0.075):
            ax.add_patch(Rectangle((x+dx, y+dy), 0.025, 0.025, color='k', lw=0))    # legs 2.5 cm
    ax.add_patch(Ellipse((x+0.25, y+SEAT_W/2), 0.30, 0.40, color=BODY, alpha=0.85, lw=0))  # passenger
    if detail:
        ax.add_patch(Circle((x+0.33, y+SEAT_W/2), 0.012, color='0.15'))              # e.g. phone / buckle


FS = figstyle.setup(13)
fig = plt.figure(figsize=(13, 7.2))
gs = fig.add_gridspec(2, 3, width_ratios=[2.25, 1, 0.05], height_ratios=[1, 0.62], hspace=0.28, wspace=0.12)
ax = fig.add_subplot(gs[0, 0])

# dyadic box and a coarse level of the quadtree (alignment of the seat pitch)
ax.add_patch(Rectangle((0, 0), 8, 4, fill=False, ec='0.6', ls='--', lw=0.8))
for xg in np.arange(0, 8.01, 0.5):
    ax.plot([xg, xg], [0, 4], c='0.88', lw=0.5, zorder=0)
for yg in np.arange(0, 4.01, 0.5):
    ax.plot([0, 8], [yg, yg], c='0.88', lw=0.5, zorder=0)
ax.text(0.05, -0.3, r'boîte dyadique $8\times4$ m (tirets), grille $2^{12}\times2^{11}$ cellules, $h=2$ mm $=\lambda/64$',
        ha='left', va='top', fontsize=7*FS, color='0.4')

# fuselage wall (metal, Dirichlet) with rounded nose and windows (small periodic notches)
ax.add_patch(FancyBboxPatch((X0, Y0), L, W, boxstyle='round,pad=0,rounding_size=0.6', fill=False, ec=WALL, lw=3.2))
for i in range(NROW):
    xw = X0 + 0.8 + i*PITCH + 0.3
    for yw in (Y0-0.035, Y0+W-0.035):
        ax.add_patch(Rectangle((xw, yw), 0.25, 0.07, color='#9ecae1', lw=0, zorder=3))     # windows

# galley (metal cabinets) and toilet block at the front
ax.add_patch(Rectangle((X0+0.12, Y0+0.15), 0.45, 1.2, color=METAL, alpha=0.75, lw=0))
ax.add_patch(Rectangle((X0+0.12, Y0+W-1.35), 0.45, 1.2, color=METAL, alpha=0.75, lw=0))
ax.text(X0+0.35, Y0+W/2, 'office', rotation=90, ha='center', va='center', fontsize=7.5*FS, color='0.3')

# seat rows: 3 + 3, pitch 0.8 m
for i in range(NROW):
    x = X0 + 0.8 + i*PITCH
    for j in range(3):
        seat(ax, x, Y0 + 0.05 + j*SEAT_W)
        seat(ax, x, Y0 + W - 0.05 - (j+1)*SEAT_W)
    # floor rails (thin metal strips along x below the seats)
for yr in (Y0+0.30, Y0+1.30, Y0+W-0.30, Y0+W-1.30):
    ax.plot([X0+0.75, X0+L-0.05], [yr, yr], c='0.55', lw=0.6, ls=(0, (6, 3)))

# Wi-Fi access point (point source) in the aisle and a schematic wave
xs, ys = X0+1.2, Y0+W/2
ax.plot(xs, ys, marker='*', ms=17, c='crimson', zorder=6, mec='k', mew=0.6)
for r in np.arange(0.25, 1.6, 0.25):
    th = np.linspace(-0.55, 0.55, 60)
    ax.plot(xs + r*np.cos(th), ys + r*np.sin(th), c='crimson', lw=0.6, alpha=0.5*(1.6-r)/1.6+0.1)
ax.text(xs+0.95, ys-0.06, 'borne Wi-Fi', ha='left', fontsize=8*FS, color='crimson')

# lambda bar
ax.plot([X0+L-1.0, X0+L-1.0+LAM], [Y0-0.12]*2, c='k', lw=2.5)
ax.text(X0+L-1.0+LAM/2+0.1, Y0-0.15, r'$\lambda=12{,}5$ cm', ha='center', va='top', fontsize=8*FS)
ax.set_xlim(-0.05, 8.05); ax.set_ylim(-0.4, 4.05); ax.set_aspect('equal'); ax.axis('off')
fig.suptitle(r'Cas proposé : Wi-Fi 2,4 GHz dans une cabine d’avion (vue de dessus), $kL\approx320$', fontsize=11*FS, y=1.03)
ax.add_patch(Rectangle((X0+0.8+2*PITCH-0.03, Y0+0.02), 0.56, 0.56, fill=False, ec='crimson', lw=1.2, ls='--'))

# --- zoom on one seat ---
az = fig.add_subplot(gs[0, 1])
seat(az, 0, 0, detail=True)
az.set_xlim(-0.05, 0.55); az.set_ylim(-0.06, 0.56); az.set_aspect('equal')
az.set_xticks([0, 0.25, 0.5]); az.set_yticks([0, 0.25, 0.5]); az.tick_params(labelsize=7*FS)
az.set_title('zoom : un siège (cadre rouge), en m', fontsize=9*FS, pad=8)
az.annotate('tubes métal 2 cm\n($\\lambda/6$)', (0.2, 0.01), (0.12, -0.2), fontsize=7*FS,
            arrowprops=dict(arrowstyle='->', lw=0.8), annotation_clip=False)
az.annotate('pieds 2,5 cm', (0.105, 0.075), (0.13, 0.15), fontsize=7*FS, arrowprops=dict(arrowstyle='->', lw=0.8),
            annotation_clip=False)
az.annotate('passager : diélectrique\nà pertes, $\\varepsilon_r\\approx50-13i$\n'
            '($\\lambda_{\\rm corps}\\approx1{,}8$ cm)', (0.3, 0.37), (0.6, 0.36), fontsize=7*FS,
            arrowprops=dict(arrowstyle='->', lw=0.8), annotation_clip=False)
az.annotate('détail 1 cm', (0.33, 0.25), (0.6, 0.15), fontsize=7*FS, arrowprops=dict(arrowstyle='->', lw=0.8),
            annotation_clip=False)
az.plot([0.42, 0.42+LAM], [0.53, 0.53], c='k', lw=2); az.text(0.42+LAM/2, 0.545, r'$\lambda$', ha='center',
                                                               fontsize=8*FS)

# --- table of difficulties / ladder of cases ---
at = fig.add_subplot(gs[1, :2]); at.axis('off')
rows = [
    ('Difficulté', 'Dans le cas', 'FEM P2 / BEM', 'Ce que le QTT exploite'),
    ('haute fréquence', r'$L/\lambda\approx51$ (×2 à 5 GHz)', r'$N\propto k^{2.5}$ (pollution)',
     r'rang $\sim k^{1/2}$ ; $h$ fin pour un coût en $\log N$'),
    ('petits détails', 'tubes 2 cm, pieds 2,5 cm, 1 cm', 'maillage gradué',
     r'$\log_2(L/a)\approx9$ niveaux de plus'),
    ('répétition', '42 sièges identiques', r'coût $\propto$ nombre d’objets',
     'rang plat si le pas est dyadique'),
    ('fort contraste', r'corps $\varepsilon_r\approx50-13i$', 'maillage interne fin',
     'même grille, coefficient de faible rang'),
    ('cavité métallique', 'fuselage fermé, hublots', 'résonances, solveur',
     'pertes des passagers : amortissement'),
]
y = 0.98
for i, r in enumerate(rows):
    for x, txt in zip([0.0, 0.17, 0.43, 0.68], r):
        at.text(x, y, txt, fontsize=(6.3 if i else 6.6)*FS, va='top', weight='bold' if i == 0 else 'normal', transform=at.transAxes)
    y -= 0.16 if i else 0.2
at.plot([0, 1], [0.79, 0.79], c='0.5', lw=0.8, transform=at.transAxes)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cabine_proposition.png'), dpi=180,
            bbox_inches='tight')
print('ok')
