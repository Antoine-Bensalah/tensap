"""2D metamaterial test case for Helmholtz (scalar acoustics, sound-hard = Neumann obstacles).

A finite patch of subwavelength Helmholtz resonators (split square rings with an inward neck) in checkerboard with
blocks of small non-resonant squares, inside a large homogeneous air region truncated by a PML, plus a few small
generic (non lattice-aligned) details elsewhere.

Units: the dyadic box is [0, 2] x [0, 1] (two root squares of side 1). Lattice unit u = 2^-9 (leg of a level-9
leaf); cell a = 16 u = 2^-5. Every coordinate of the patch is an integer multiple of u, so every patch edge lies
on a lattice line of level 9: no leaf is cut, no node is moved, and identical cells are identical sub-trees (the
repetition is exact). The details are deliberately generic (rotated, off-lattice) and use the cut-leaf machinery.

Resonator (cell coordinates in u, cell = [0, 16]^2): ring [1, 15]^2 with wall thickness 1 u, slit of width 1 u in
the bottom wall, neck channel of width 1 u and length 6 u formed by two inner plates. 2D Helmholtz-resonator
estimate (cavity area A = 144 u^2 - plates, neck width w = 1 u, effective length L ~ 7 u with end corrections):
k0 ~ sqrt(w/(A L)) ~ 0.032/u, i.e. lambda0 ~ 200 u ~ 12 a ~ 0.39. A rough estimate only: the actual resonance
is to be located by a frequency sweep."""
import numpy as np

BOX = (2.0, 1.0)
LEV_U = 9
U = 2.0**-LEV_U                    # lattice unit
A_CELL = 16*U                      # cell size a = 2^-5
LAM0_EST = 200*U                   # resonance wavelength estimate (to be calibrated)
PML = 0.125                        # PML thickness (2^-3), a coefficient zone, not geometry
NX, NY = 8, 16                     # patch size in cells (blocks of 2 x 2 cells, checkerboard)
PATCH_X0, PATCH_Y0 = 0.5, 0.25     # lower-left corner of the patch (multiples of a)
THETA_INC = 20.0                   # incidence angle of the plane wave (degrees, from the x axis)

# resonator outline in cell units (u), one simple polygon (C-shaped ring + inner neck plates)
RESONATOR = np.array([(7, 1), (1, 1), (1, 15), (15, 15), (15, 1), (8, 1), (8, 8), (9, 8), (9, 2), (14, 2),
                      (14, 14), (2, 14), (2, 2), (6, 2), (6, 8), (7, 8)], float)
SQUARES = [np.array([(x, y), (x+2, y), (x+2, y+2), (x, y+2)], float) for x in (3, 11) for y in (3, 11)]
BLOCK_ROT = {(0, 1): 0, (1, 1): 3, (1, 0): 2, (0, 0): 1}       # C4 rotations inside a 2 x 2 resonator block


def _rot(P, k, c=8.0):
    a = k*np.pi/2; R = np.round(np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]))
    return (P - c) @ R.T + c


def patch_polys(nx=NX, ny=NY, x0=PATCH_X0, y0=PATCH_Y0):
    """Metal polygons of the patch and the type of each ('res' or 'sq')."""
    polys, kinds = [], []
    for i in range(nx):
        for j in range(ny):
            bi, bj, di, dj = i//2, j//2, i % 2, j % 2
            org = np.array([x0 + i*A_CELL, y0 + j*A_CELL])
            if (bi + bj) % 2 == 0:
                polys.append(org + U*_rot(RESONATOR, BLOCK_ROT[(di, dj)])); kinds.append('res')
            else:
                for S in SQUARES:
                    polys.append(org + U*S); kinds.append('sq')
    return polys, kinds


def ngon(cx, cy, r, n, rot=0.0):
    th = rot + 2*np.pi*np.arange(n)/n
    return np.stack([cx + r*np.cos(th), cy + r*np.sin(th)], 1)


def plate(cx, cy, L, t, ang):
    c, s = np.cos(ang), np.sin(ang); d, n = np.array([c, s]), np.array([-s, c]); C = np.array([cx, cy])
    return np.array([C - L/2*d - t/2*n, C + L/2*d - t/2*n, C + L/2*d + t/2*n, C - L/2*d + t/2*n])


def details():
    """Small generic obstacles (not aligned on the lattice), sizes ~ lambda0/20 to lambda0/8."""
    return [ngon(1.4137, 0.7029, 0.012, 3, 0.37),          # triangle, 2 cm-like
            ngon(1.5521, 0.3013, 0.010, 6, 0.11),          # hexagonal nut
            plate(1.2489, 0.2477, 0.05, 0.006, 0.52)]      # thin slanted plate


def geometry(nx=NX, ny=NY, with_details=True):
    """Polygons (outer boundary first: air inside), kinds, metadata."""
    outer = np.array([(0.0, 0.0), (BOX[0], 0.0), (BOX[0], BOX[1]), (0.0, BOX[1])])
    P, K = patch_polys(nx, ny)
    D = details() if with_details else []
    polys = [outer] + P + D; kinds = ['outer'] + K + ['detail']*len(D)
    meta = dict(box=BOX, u=U, lev_u=LEV_U, a=A_CELL, lam0_est=LAM0_EST, pml=PML, nx=nx, ny=ny,
                patch=(PATCH_X0, PATCH_Y0, PATCH_X0 + nx*A_CELL, PATCH_Y0 + ny*A_CELL), theta_inc=THETA_INC)
    return polys, kinds, meta
