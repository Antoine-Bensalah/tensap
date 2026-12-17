"""Simplified cabin test case (no passengers): rounded-rectangle metal fuselage, metal seats, small polygonal
metal details. All objects are polygons, already 'adaptively polygonised' (many sides on the rounded corners, few
on straight walls). Units: metres; dyadic box [0, 8] x [0, 4].

Alignment: row pitch 0.75 m = 3 x 0.25 m and seat width 0.5 m = 2 x 0.25 m, i.e. integer multiples of the
level-4 cell size (box 4 m / 2^4), so that identical seats fall on identical positions of the hierarchical
triangulation at every level >= 4 (repetition visible to the QTT)."""
import numpy as np

BOX = (8.0, 4.0)
LAM = 0.125                                   # 2.4 GHz
CAB = dict(x0=0.75, y0=0.25, L=6.5, W=3.5, R=0.6)
PITCH, NROW, SEAT_W = 0.75, 7, 0.5
ROW_X0 = 1.75                                 # first row (rear-left corner of the backrest), multiple of 0.25
GAP = 0.0625                                  # wall-to-seat gap, = box 4 m / 2^6


def rounded_rect(x0, y0, L, W, R, delta):
    """Polygon of a rounded rectangle; each quarter arc gets n sides with chord deviation <= delta
    (side length sqrt(8 delta R)); straight walls get a single side."""
    n = max(2, int(np.ceil((np.pi/2*R)/np.sqrt(8*delta*R))))
    pts = []
    for cx, cy, a0 in [(x0+L-R, y0+R, -np.pi/2), (x0+L-R, y0+W-R, 0.0), (x0+R, y0+W-R, np.pi/2), (x0+R, y0+R, np.pi)]:
        th = a0 + np.linspace(0, np.pi/2, n+1)
        pts += list(zip(cx + R*np.cos(th), cy + R*np.sin(th)))
    return np.array(pts), n


def rect(x, y, w, h):
    return np.array([(x, y), (x+w, y), (x+w, y+h), (x, y+h)])


def ngon(cx, cy, r, n, rot=0.0):
    th = rot + 2*np.pi*np.arange(n)/n
    return np.stack([cx + r*np.cos(th), cy + r*np.sin(th)], 1)


def seat_polys(x, y, details=True):
    """Metal parts of one seat seen from above, (x, y) = rear-left corner."""
    t, w, d = 0.02, SEAT_W, 0.45                         # U-shaped frame: backrest (6 cm) + armrests (2 cm tubes)
    P = [np.array([(x, y), (x+d, y), (x+d, y+t), (x+0.06, y+t), (x+0.06, y+w-t), (x+d, y+w-t), (x+d, y+w), (x, y+w)])]
    for dx in (0.10, 0.375):
        for dy in (0.06, SEAT_W-0.085):
            P.append(rect(x+dx, y+dy, 0.025, 0.025))      # legs 2.5 cm
    if details:
        P.append(ngon(x+0.25, y+0.10, 0.008, 3, 0.3))      # small triangle bracket (~1.4 cm)
        P.append(ngon(x+0.25, y+0.40, 0.010, 6))           # small hexagonal nut (2 cm)
        P.append(rect(x+0.44, y+0.22, 0.012, 0.06))        # seat-belt latch (1.2 x 6 cm)
    return P


def bench_frame(x, y, n=3, t=0.02, d=0.45, b=0.06):
    """One metal comb polygon for a bench of n seats: backrest bar (b) along the bench and n+1 armrests (t),
    armrests centred on the seat boundaries (adjacent seats share them, as in real triple seats)."""
    w = n*SEAT_W; ys = [y + i*SEAT_W for i in range(n+1)]
    lo = [max(y, yi - t/2) for yi in ys]; hi = [min(y + w, yi + t/2) for yi in ys]
    P = [(x, y)]
    for i in range(n+1):
        P += [(x + d, lo[i]) if i == 0 else (x + b, lo[i]), (x + d, lo[i]) if i else None]
        P = [p for p in P if p is not None]
        P += [(x + d, hi[i]), (x + b, hi[i])] if i < n else [(x + d, hi[i])]
    P += [(x, y + w)]
    out = [P[0]]
    for p in P[1:]:
        if np.hypot(p[0]-out[-1][0], p[1]-out[-1][1]) > 1e-12:
            out.append(p)
    return np.array(out)


def seat_parts(x, y, details=True):
    """Legs and small details of one seat (the frame belongs to the bench)."""
    P = []
    for dx in (0.10, 0.375):
        for dy in (0.06, SEAT_W-0.085):
            P.append(rect(x+dx, y+dy, 0.025, 0.025))
    if details:
        P.append(ngon(x+0.25, y+0.10, 0.008, 3, 0.3))
        P.append(ngon(x+0.25, y+0.40, 0.010, 6))
        P.append(rect(x+0.40, y+0.22, 0.012, 0.06))
    return P


def cabin(delta=1e-3, nrow=NROW, details=True, pitch=PITCH):
    """List of polygons (fuselage first) and a dict of metadata."""
    c = CAB
    fus, n_arc = rounded_rect(c['x0'], c['y0'], c['L'], c['W'], c['R'], delta)
    polys = [fus]
    polys.append(rect(c['x0']+0.25, c['y0']+0.25, 0.5, 1.25))          # galley blocks (front)
    polys.append(rect(c['x0']+0.25, c['y0']+c['W']-1.5, 0.5, 1.25))
    for i in range(nrow):
        x = ROW_X0 + i*pitch
        for yb in (c['y0'] + GAP, c['y0'] + c['W'] - GAP - 3*SEAT_W):           # left / right bench, aisle 0.375 m
            polys.append(bench_frame(x, yb))
            for j in range(3):
                polys += seat_parts(x, yb + j*SEAT_W, details)
    src = (c['x0'] + 1.1, c['y0'] + c['W']/2)
    return polys, dict(n_arc=n_arc, source=src, delta=delta)


def cabin_coarse(nrow=NROW, pitch=PITCH, offset=(0.0123, 0.0071), delta=5e-3):
    """Reduced scale-ratio variant for R4.1 (leaves stop around level 6-7): thicker tubes (4 cm armrests,
    8 cm backrest), 5 cm legs, one 6 cm hexagonal detail per seat, coarser arcs. The whole geometry is shifted
    by a small offset so that no polygon edge lies on a lattice line (relative positions, hence the dyadic
    alignment of the repeated objects, are unchanged)."""
    c = dict(CAB); c['L'] = 6.75; ox, oy = offset            # longer cabin: no seat close to the rounded corners
    sh = lambda P: P + np.array([ox, oy])
    fus, n_arc = rounded_rect(c['x0'], c['y0'], c['L'], c['W'], c['R'], delta)
    polys = [sh(fus), sh(rect(c['x0']+0.25, c['y0']+0.25, 0.5, 1.25)), sh(rect(c['x0']+0.25, c['y0']+c['W']-1.5, 0.5, 1.25))]
    for i in range(nrow):
        x = ROW_X0 + i*pitch
        for yb in (c['y0'] + GAP, c['y0'] + c['W'] - GAP - 3*SEAT_W):
            polys.append(sh(bench_frame(x, yb, t=0.06, b=0.08)))
            for j in range(3):
                y = yb + j*SEAT_W
                for dx in (0.12, 0.33):
                    for dy in (0.10, SEAT_W-0.16):
                        polys.append(sh(rect(x+dx, y+dy, 0.06, 0.06)))
                polys.append(sh(ngon(x+0.255, y+SEAT_W/2, 0.035, 3, np.pi/2)))   # 6 cm triangular bracket
    return polys, dict(n_arc=n_arc, source=(c['x0']+1.1+ox, c['y0']+c['W']/2+oy), delta=delta)
