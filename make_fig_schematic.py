"""Figure 1: basin coordinates and linearized coordinates.

Left: the real basin of Q in basin coordinates (x, y), computed: its
edge (escape test), the branch U of the saddle q into 0, the flow line
H(ray of slope e^{1e-4}) (green, from the cache of make_fig_flow.py),
the flow lines H(rays at 15 and 75 degrees) (grey; P swaps them), the
images under H of the circles |z| = r, r/4, r/16 with r = 2|K(p)|/3
(dashed), and the points where the green flow line crosses U, on two
orbits of Q (filled and open circles), among them p.  Near 0 the
green line lies within about 1e-4 of U, so the crossings there are
marked rather than visible.

Right: the same objects in linearized coordinates (u, v), where K(U) is
the graph of v = u(1 + xi(log_4 u)).  Here the deviations of K(U) and
of the green ray from the diagonal are exaggerated by a common factor,
so that the amplitude of xi shows as A = 0.22 instead of 1.3e-4; the
crossings stay where they are.  The grey rays and the circles are
exact.  Grey shading marks the real basin in basin coordinates only,
so the right panel is unshaded; the cone swept by K(U), between the
slopes 1 + xi_- and 1 + xi_+ (exaggerated alike), is pink.

    python make_fig_schematic.py [--out FILE.pdf]
"""
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import brentq

import common                   # noqa: E402
import fnum                     # noqa: E402
import make_fig_flow as F5      # noqa: E402
import make_fig_profile as F6   # noqa: E402

matplotlib.rcParams.update(common.LIGHT_BOLD)
PURPLE, GREEN = F5.PURPLE, F5.GREEN
GREY, DARK, SHADE = '0.55', '0.42', F5.GREY_FILL
DELTA = 1e-4                    # the green ray has slope e^DELTA
ANGLES = (15, 75)               # the grey rays, in degrees
A = 0.22                        # amplitude of xi as drawn on the right
AMP = 1.3074e-4                 # amplitude of xi
EX = A/AMP                      # the exaggeration factor on the right
LEFT = (-0.42, 1.0, -0.5, 1.1)
CIRCLE = 2/3                    # the circles have radii CIRCLE*r0/4^k


def crossings(xi):
    """theta in [0, 1) with xi(theta) = e^DELTA - 1: filled, open."""
    d = np.expm1(DELTA)
    th = np.linspace(0, 1, 2001)
    v = xi(th) - d
    return [brentq(lambda t: xi(t) - d, th[i], th[i + 1])
            for i in range(len(th) - 1) if v[i]*v[i + 1] < 0]


def H(u, v):
    X, Y = fnum.H(u, v)
    return X.real, Y.real


def setup(xi):
    ta, tb = crossings(xi)
    up = 4**(ta - 1)                    # K(p) = (up, up e^DELTA)
    r0 = up*np.hypot(1, np.exp(DELTA))
    pts = [(4**(t + k), t == ta) for t in (ta, tb) for k in range(-6, 2)]
    return up, r0, pts


def left_panel(ax, xi):
    up, r0, pts = setup(xi)
    x0, x1, y0, y1 = LEFT
    xs = np.linspace(x0 - .05, x1 + .05, 900)
    ys = np.linspace(y0 - .05, y1 + .05, 900)
    inside = fnum.in_basin(xs[None, :], ys[:, None]).astype(float)
    ax.contourf(xs, ys, inside, levels=[.5, 1.5], colors=[SHADE],
                zorder=0)
    ax.contour(xs, ys, inside, levels=[.5], colors='k', linewidths=.9)
    t = np.linspace(0, 2*np.pi, 1441)
    for k in range(3):
        r = CIRCLE*r0/4**k
        ax.plot(*H(r*np.cos(t), r*np.sin(t)), color=GREY,
                lw=.6, ls=(0, (3, 2)))
    s = np.linspace(0, 1.2, 3000)
    for a in np.deg2rad(ANGLES):
        ax.plot(*H(s*np.cos(a), s*np.sin(a)), color=DARK, lw=1.0)
    ub = fnum.unstable_branch()
    ax.plot(ub[:, 0], ub[:, 1], color=PURPLE, lw=2.6, alpha=.55,
            solid_capstyle='round', zorder=3)
    D = F5.flow_line_data()
    green = np.abs(D[:, 1] - np.arctan(np.exp(DELTA))) < 1e-12
    F5.draw(ax, D[green][:, 3:5], GREEN, .9, 4)
    for u, filled in pts:
        x, y = H(u, u*np.exp(DELTA))
        ax.plot(x, y, 'o', ms=3.4 if u > 0.02 else 2.2,
                mfc=PURPLE if filled else 'white', mec=PURPLE, mew=.8,
                zorder=5)
    ax.plot(0, 0, 'ko', ms=3.2, zorder=6)
    ax.plot(.75, .375, 'ko', ms=3.4, zorder=6)
    px, py = H(up, up*np.exp(DELTA))
    ax.text(px[0] + .012, py[0] - .02, r'$p$', fontsize=8.5, va='top')
    qx, qy = H(up/4, up/4*np.exp(DELTA))
    ax.annotate(r'$Q(p)$', (qx[0], qy[0]), xytext=(.03, -.20),
                fontsize=8.5, ha='center', va='top',
                arrowprops=dict(arrowstyle='->', lw=.6, color='k',
                                shrinkA=1, shrinkB=3))
    ax.text(.78, .40, r'$q$', fontsize=9)
    ax.text(.40, .32, r'$\mathbf{U}$', color=PURPLE, fontsize=9)
    ax.text(-.03, -.04, r'$0$', fontsize=8.5, ha='right', va='top')
    ax.text(-.39, 1.06, r'$\mathbf{\Omega}$', fontsize=10, va='top')
    ax.set(xlim=LEFT[:2], ylim=LEFT[2:], aspect='equal')


def right_panel(ax, xi):
    up, r0, pts = setup(xi)
    x0, x1, y0, y1 = LEFT
    lim = np.array([-0.4, 2.05, -0.4, 0])*up
    lim[3] = lim[2] + (lim[1] - lim[0])*(y1 - y0)/(x1 - x0)
    t = np.linspace(0, 2*np.pi, 400)
    for k in range(3):
        r = CIRCLE*r0/4**k
        ax.plot(r*np.cos(t), r*np.sin(t), color=GREY, lw=.6,
                ls=(0, (3, 2)))
    for a in np.deg2rad(ANGLES):
        ax.plot([0, 5*np.cos(a)], [0, 5*np.sin(a)], color=DARK,
                lw=1.0)
    slope = 1 + EX*np.expm1(DELTA)
    th = np.linspace(0, 1, 2000)
    far = 10*lim[1]
    lo, hi = 1 + EX*xi(th).min(), 1 + EX*xi(th).max()
    ax.fill([0, far, far], [0, lo*far, hi*far], color=F5.PINK, lw=0,
            zorder=0.5)
    ax.plot([0, lim[1]], [0, slope*lim[1]], color=GREEN, lw=1.1)
    u = np.geomspace(1e-5, lim[1], 6000)
    ax.plot(u, u*(1 + EX*xi(np.log(u)/np.log(4))), color=PURPLE, lw=1.6)
    for uu, filled in pts:
        ax.plot(uu, slope*uu, 'o', ms=3.4 if uu > 0.02 else 2.2,
                mfc=PURPLE if filled else 'white', mec=PURPLE, mew=.8,
                zorder=5)
    ax.plot(0, 0, 'ko', ms=3.2, zorder=6)
    ax.text(up*1.04, slope*up*0.93, r'$K(p)$', fontsize=8.5, va='top')
    ax.text(up/4*1.2, slope*up/4*0.62, r'$K(p)/4$', fontsize=8.5,
            va='bottom')
    ax.text(0.52, 0.528, r'$K(\mathbf{U})$', color=PURPLE, fontsize=9,
            va='top')
    ax.text(-.01, -.015, r'$0$', fontsize=8.5, ha='right', va='top')
    ax.text(lim[0] + .015, lim[3] - .015, r'$\mathbb{R}^2$', fontsize=9,
            va='top')
    ax.set(xlim=lim[:2], ylim=lim[2:], aspect='equal')


def main(out=None):
    xi = F6.xi_series()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.85),
                               gridspec_kw=dict(wspace=0.32))
    left_panel(a, xi)
    right_panel(b, xi)
    for ax in (a, b):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(.8)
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
