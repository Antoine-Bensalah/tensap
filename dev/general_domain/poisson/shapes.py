"""Obstacles for the hierarchical triangulation: star (mesh2), faceted disk 'disk<N>', faceted NACA 0012 'naca<N>'."""
import os, numpy as np


def disk(N, c=(0.52, 0.53), r=0.2):
    t = 2*np.pi*(np.arange(N)+0.5)/N
    return np.stack([c[0]+r*np.cos(t), c[1]+r*np.sin(t)], 1)


def cstar(N, c=(0.52, 0.53), r0=0.3, a=0.05, k=5):
    """Smooth 'curved' star r = r0 + a cos(k theta), faceted in N segments."""
    t = 2*np.pi*(np.arange(N)+0.5)/N; r = r0 + a*np.cos(k*t)
    return np.stack([c[0]+r*np.cos(t), c[1]+r*np.sin(t)], 1)


def naca0012(N, chord=0.56, c=(0.5, 0.52), aoa_deg=6.0):
    """N facets (N even), cosine spacing, sharp closed trailing edge, rotated by the angle of attack."""
    n = N//2; b = np.linspace(0, np.pi, n+1); x = 0.5*(1-np.cos(b))          # 0 (LE) .. 1 (TE)
    yt = 0.6*(0.2969*np.sqrt(x)-0.1260*x-0.3516*x**2+0.2843*x**3-0.1036*x**4)  # closed TE coefficient
    up = np.stack([x, yt], 1)[::-1]; lo = np.stack([x, -yt], 1)[1:-1]          # TE -> LE (upper), LE -> TE (lower)
    Pt = np.vstack([up, lo]) - [0.5, 0]
    a = np.radians(-aoa_deg); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    Pt = chord*Pt @ R.T + c
    return Pt if _ccw(Pt) else Pt[::-1]


def _ccw(Pt):
    x, y = Pt[:, 0], Pt[:, 1]
    return np.sum(x*np.roll(y, -1) - np.roll(x, -1)*y) > 0


def get(name):
    if name == 'star':
        from mesh2 import star_polygon
        return star_polygon()
    if name.startswith('bigdisk'):
        return disk(int(name[7:]), c=(0.505, 0.51), r=0.42)
    if name.startswith('disk'):
        return disk(int(name[4:]))
    if name.startswith('cstar'):
        return cstar(int(name[5:]))
    if name.startswith('naca'):
        return naca0012(int(name[4:]))
    raise ValueError(name)
