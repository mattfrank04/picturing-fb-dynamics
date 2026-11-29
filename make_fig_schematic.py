"""Figure 1: a schematic of the linearizing coordinates.

Right: R^2 in the coordinates of K, with the circles |z| = r, r/4,
r/16 through an orbit, the graph K(U) of y = x(1 + A sin(2 pi log_4 x))
with the oscillation greatly exaggerated (A = 0.22 here; the true
amplitude of xi is about 1.3e-4), a ray inside the cone swept by K(U),
which meets it along two orbits of multiplication by 1/4, and a ray
outside it, which does not meet it.

Left: the same objects carried by a fixed smooth map G, standing in
for H, into a schematic real basin, open below like the real basin of
Q.  Beyond p, U is continued by hand to the saddle q on the edge, and
the green flow line (dashed) keeps crossing it, with the crossings
accumulating at q; the grey flow line is shown only near 0.  As G is
one map applied to both pictures, the crossings near 0 correspond.
Nothing here is computed from P.

    python make_fig_schematic.py [--out FILE.pdf]
"""
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

import common                   # noqa: E402
import make_fig_flow as F5      # noqa: E402

matplotlib.rcParams.update(common.LIGHT_BOLD)
PURPLE, GREEN = F5.PURPLE, F5.GREEN
GREY = '0.55'
DARK = '0.5'
A = 0.22                        # exaggerated amplitude of the wiggle
SLOPE_OUT = 1.6                 # slope of the ray outside the cone
XEND = 1.45                     # K(U) and the rays are drawn to x = XEND
XL = 1.08                       # on the left, G of them up to x = XL
R0 = np.sqrt(2)                 # |K(p)| for K(p) = (1, 1)


def wiggle(x):
    return x*(1 + A*np.sin(2*np.pi*np.log(x)/np.log(4)))


def G(x, y):
    """The stand-in for H: a mild bend, close to a scaling near 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 0.70*(x + 0.10*y*y - 0.05*x*y), 0.70*(y - 0.20*x*x)


def bezier(p0, p1, p2, p3, n=300):
    t = np.linspace(0, 1, n)[:, None]
    P = [np.asarray(p, float) for p in (p0, p1, p2, p3)]
    c = ((1 - t)**3*P[0] + 3*(1 - t)**2*t*P[1] + 3*(1 - t)*t*t*P[2]
         + t**3*P[3])
    return c[:, 0], c[:, 1]


def edge_y(x):
    """The edge of the schematic basin, which lies below it and is
    unbounded below, like the real basin of Q."""
    return 2.0 - 0.55*(x - 0.05)**2


def crossings():
    """x > 0 with wiggle(x) = x: x = 2^k.  Even k: the orbit of p."""
    return [2.0**k for k in range(-8, 1)]


def right_panel(ax):
    t = np.linspace(0, 2*np.pi, 400)
    for k in range(3):
        r = R0/4**k
        ax.plot(r*np.cos(t), r*np.sin(t), color=GREY, lw=.6,
                ls=(0, (3, 2)))
    x = np.geomspace(1e-6, XEND, 6000)
    ax.plot([0, XEND], [0, XEND], color=GREEN, lw=1.1)
    ax.plot([0, XEND/SLOPE_OUT], [0, XEND], color=DARK, lw=1.0)
    ax.plot(x, wiggle(x), color=PURPLE, lw=1.6)
    for x0 in crossings():
        filled = round(np.log2(x0)) % 2 == 0
        ax.plot(x0, x0, 'o', ms=3.6 if x0 > 0.03 else 2.4,
                mfc=PURPLE if filled else 'white', mec=PURPLE, mew=.8,
                zorder=5)
    ax.plot(0, 0, 'ko', ms=3.2, zorder=6)
    ax.text(1.02, 0.93, r'$K(p)$', fontsize=8.5, va='top')
    ax.text(0.27, 0.20, r'$K(p)/4$', fontsize=8.5, va='top')
    ax.text(0.80, 0.50, r'$K(\mathbf{U})$', color=PURPLE, fontsize=9,
            va='top')
    ax.text(-0.04, -0.06, r'$0$', fontsize=8.5, ha='right', va='top')
    ax.text(-0.24, 1.58, r'$\mathbb{R}^2$', fontsize=9, va='top')
    ax.set(xlim=(-0.25, 1.55), ylim=(-0.25, 1.6), aspect='equal')


def straighten(x, y):
    """A shear that takes K(U) to the diagonal, fixes the points where
    K(U) crosses it, and fades away from the diagonal; composed with G,
    it carries the right panel to the left one, so that U is drawn
    convex, as in Figure 2, and the oscillation shows in the flow lines
    instead."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.exp(-((y/x - 1)/0.35)**2)     # fades away from the diagonal
    return x, y - (wiggle(x) - x)*w


def left_panel(ax):
    ex = np.linspace(-2.2, 2.4, 600)
    ey = edge_y(ex)
    ax.fill_between(ex, ey, -3, color='0.95', zorder=0)
    ax.plot(ex, ey, color='k', lw=1.0)
    q = np.array([1.485, edge_y(1.485)])
    t = np.linspace(0, 2*np.pi, 400)
    for k in range(3):
        r = R0/4**k
        gx, gy = G(r*np.cos(t), r*np.sin(t))
        ax.plot(gx, gy, color=GREY, lw=.6, ls=(0, (3, 2)))
    # U: the image of the diagonal under G, continued convexly to q
    x = np.geomspace(1e-6, XL, 6000)
    ux, uy = G(x, x)
    p0 = np.array([ux[-1], uy[-1]])
    d0 = np.array([ux[-1] - ux[-40], uy[-1] - uy[-40]])
    d0 /= np.hypot(*d0)
    d1 = np.array([1.0, 0.3])/np.hypot(1.0, 0.3)
    cx, cy = bezier(p0, p0 + 0.22*d0, q - 0.21*d1, q)
    ax.plot(np.r_[ux, cx], np.r_[uy, cy], color=PURPLE, lw=1.6, zorder=3)
    # the flow lines: G of the straightened rays
    fx, fy = G(*straighten(x, x))
    ax.plot(fx, fy, color=GREEN, lw=1.1, zorder=4)
    tt = np.linspace(0, 1, len(cx))
    nx, ny = -np.gradient(cy), np.gradient(cx)
    nn = np.hypot(nx, ny)
    off = np.array([fx[-1] - cx[0], fy[-1] - cy[0]])
    wob = 0.10*(1 - tt)**1.2*np.sin(4*np.pi*tt)
    ax.plot(cx + off[0]*(1 - tt) + wob*nx/nn,
            cy + off[1]*(1 - tt) + wob*ny/nn, color=GREEN, lw=1.1,
            ls=(0, (2, 1.5)), zorder=4)
    xs = np.geomspace(1e-6, XL/SLOPE_OUT, 3000)
    gx, gy = G(*straighten(xs, SLOPE_OUT*xs))
    ax.plot(gx, gy, color=DARK, lw=1.0)
    for x0 in crossings():
        if x0 > XL:
            continue
        filled = round(np.log2(x0)) % 2 == 0
        gx, gy = G(x0, x0)
        ax.plot(gx, gy, 'o', ms=3.6 if x0 > 0.03 else 2.4,
                mfc=PURPLE if filled else 'white', mec=PURPLE, mew=.8,
                zorder=5)
    ax.plot(0, 0, 'ko', ms=3.2, zorder=6)
    ax.plot(*q, 'ko', ms=3.6, zorder=6)
    px, py = G(1, 1)
    ax.text(px + 0.04, py - 0.06, r'$p$', fontsize=8.5, va='top')
    px, py = G(.25, .25)
    ax.text(px + 0.06, py - 0.04, r'$Q(p)$', fontsize=8.5, va='top')
    ax.text(q[0] + 0.07, q[1] + 0.03, r'$q$', fontsize=9)
    ax.text(1.05, 0.98, r'$\mathbf{U}$', color=PURPLE, fontsize=9)
    ax.text(-0.05, -0.07, r'$0$', fontsize=8.5, ha='right', va='top')
    ax.text(-1.0, -0.75, r'$\mathbf{\Omega}$', fontsize=10)
    ax.set(xlim=(-1.15, 1.8), ylim=(-0.95, 2.1), aspect='equal')


def main(out=None):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75),
                               gridspec_kw=dict(wspace=0.32))
    left_panel(a)
    right_panel(b)
    for ax in (a, b):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for y, lab, sgn in ((0.535, r'$K$', 1), (0.465, r'$H$', -1)):
        x0, x1 = (0.47, 0.565)[::sgn]
        fig.add_artist(FancyArrowPatch(
            (x0, y), (x1, y), transform=fig.transFigure,
            arrowstyle='->', mutation_scale=10, lw=.8, color='k'))
        fig.text(0.517, y + 0.035*sgn, lab, ha='center',
                 va='bottom' if sgn > 0 else 'top', fontsize=10)
    for ax, lab in ((a, r'basin coordinates $(x,y)$'),
                    (b, r'linearized coordinates $(u,v)$')):
        ax.set_title(lab, fontsize=9)
    common.savefig(fig, common.figure_path('fig_schematic', out), dpi=150)


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--out') + 1]
         if '--out' in sys.argv else None)
