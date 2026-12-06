"""Figure: the real basin of Q at the start of the tongue of the left
arm and at the end of the right arm, in the coordinates (x, y), with
the flow lines of Figure 2 drawn as level sets of the angle of K.

The direction of K(x, y) is computed from K o P = M o K: iterate P
until the point is within 1e-8 of 0; then K(x, y) is M^{-n} of it to
relative accuracy 1e-8 (agreeing with the sampled flow lines of
Figure 2 to about 3e-9 rad).

    python make_fig_arms.py [OUT.pdf]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common                   # noqa: E402
import make_fig_flow as F5      # noqa: E402
from kdir import K_dir          # noqa: E402

matplotlib.rcParams.update(common.LIGHT_BOLD)
FILL = F5.GREY_FILL
WINDOWS = ((-4.05, -3.82, -32.5, -30.0), (3.24, 3.47, -24.5, -22.0))
# P^{-1} of the highest points of the inner and outer boundary arches
# (0.0677758, -1.9715583) and (-0.0662941, 1.7220045), found by bisection
MARKS = ((-3.9431165, -30.9607845), (3.4440091, -23.8549849))
TITLES = ('start of the tongue in the left arm', 'end of the right arm')


def rays():
    out = []
    for d in F5.GREY_DEG:
        th = np.deg2rad(d)
        mirror = d in (0, 90)
        out.append((th, '0.45' if mirror else '0.62', .7 if mirror else .6))
    out.append((np.arctan(F5.SLOPES[0]), F5.ORANGE, .9))
    out.append((np.arctan(F5.SLOPES[1]), F5.GREEN, .9))
    return out


def panel(ax, win, mark, title, n=1300):
    x0, x1, y0, y1 = win
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    X, Y = np.meshgrid(xs, ys)
    ux, uy = K_dir(X, Y)
    inside = np.isfinite(ux).astype(float)
    ax.contourf(xs, ys, inside, levels=[.5, 1.5], colors=[FILL], zorder=0)
    ax.contour(xs, ys, inside, levels=[.5], colors='k', linewidths=.8,
               zorder=5)
    for th, c, lw in rays():
        g = uy*np.cos(th) - ux*np.sin(th)
        g[~(ux*np.cos(th) + uy*np.sin(th) > 0)] = np.nan
        ax.contour(xs, ys, g, levels=[0], colors=[c], linewidths=lw,
                   zorder=4 if c in (F5.ORANGE, F5.GREEN) else 2)
    ax.plot(*mark, 'o', ms=3.5, color='k', zorder=6)
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax.set_xlabel('$x$', labelpad=1)
    ax.set_ylabel('$y$', labelpad=1)
    ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=9.5)


def main(out=None):
    out = common.figure_path('fig_arms', out)
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.75))
    for ax, w, m, t in zip(axs, WINDOWS, MARKS, TITLES):
        panel(ax, w, m, t)
    fig.tight_layout()
    for ax, (x0, x1, y0, y1) in zip(axs, WINDOWS):
        bb = ax.get_position()
        w, h = bb.width*fig.get_figwidth(), bb.height*fig.get_figheight()
        # the factor by which the vertical scale is compressed
        print('vertical compression %.1f' % ((y1 - y0)/(x1 - x0)*w/h))
    fig.savefig(out, metadata={'CreationDate': None})
    fig.savefig(Path(out).with_suffix('.png'), dpi=160)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
