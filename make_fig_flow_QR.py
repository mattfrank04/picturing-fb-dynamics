"""Figure 2: flow lines of Q (top) and of the toy R (bottom), stacked.

Top row: the flow Q^s in the real basin (as in make_fig_flow.py of the
single paper).  Bottom row: the model R of Section 4, with the same
windows, panel sizes and positions, so that the rows can be compared
panel by panel.  In the bottom row the branch U of Q is dotted for
comparison.

    python make_fig_flow_QR.py [OUT.pdf]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerTuple
from scipy.ndimage import distance_transform_edt

import fnum                     # noqa: E402
import common                   # noqa: E402
import make_fig_flow as F5      # noqa: E402
import model as R               # noqa: E402

matplotlib.rcParams.update(common.LIGHT_BOLD)
PURPLE, ORANGE, GREEN = F5.PURPLE, F5.ORANGE, F5.GREEN
RED, BLUE, BAND, MARK = F5.RED, F5.BLUE, F5.BAND, F5.MARK
CMP = '#cc79a7'                 # Q's curves, dotted, in the R row
DOT = (0, (1, 1.4))

# layout in inches: two panels per row, identical in both rows
FW = 6.5
PH = 2.42                       # panel height
WL, WR = PH/F5.ASPECT[0], PH/F5.ASPECT[1]
X0, GAP = 0.55, 0.75
TOP, ROWGAP, LEG = 0.3, 0.64, 1.15
FH = TOP + 2*PH + ROWGAP + 0.45 + LEG


def axes(fig, row):
    y = FH - TOP - PH - row*(PH + ROWGAP)
    a = fig.add_axes([X0/FW, y/FH, WL/FW, PH/FH])
    b = fig.add_axes([(X0 + WL + GAP)/FW, y/FH, WR/FW, PH/FH])
    return a, b


def finish(ax, lim):
    ax.set(xlim=lim[:2], ylim=lim[2:])
    ax.set_xlabel('$x$', labelpad=1)
    ax.set_ylabel('$y$', labelpad=1)
    ax.tick_params(labelsize=8)


def zoom_box(a):
    z = F5.ZOOM
    a.add_patch(Rectangle((z[0], z[2]), z[1] - z[0], z[3] - z[2],
                          fill=False, ec='0.3', lw=.7, ls=':', zorder=8))
    a.set_yticks([-2, -1, 0, 1, 2])


def main(out=None, show_PR=True):
    """show_PR: in the R row, draw the orbit of P_R and the mirror pair
    of upsilon_R through it (rays at 0 degrees and at the image of 0
    degrees under the reflection D0 diag(1, -1) D0^{-1}) instead of the
    rays at 0 and 90 degrees."""
    out = common.figure_path('fig_flow_QR' + ('' if show_PR else '_noPR'),
                             out)
    D = F5.flow_line_data()
    xs = np.linspace(*F5.GRID[:2], 1750)
    ys = np.linspace(*F5.GRID[2:], 4200)
    inside = fnum.in_basin(xs[None, :], ys[:, None])
    dist = distance_transform_edt(inside, sampling=((ys[1] - ys[0])/3,
                                                     xs[1] - xs[0]))
    ub = fnum.unstable_branch()
    orb = F5.orbit()

    def panel_Q(ax, lim):
        ax.contourf(xs, ys, inside.astype(float), levels=[.5, 1.5],
                    colors=[F5.GREY_FILL], zorder=0)
        ax.contourf(xs, ys, (inside & (dist < 0.03)).astype(float),
                    levels=[.5, 1.5], colors=[BAND], zorder=0.5)
        ax.contour(xs, ys, inside.astype(float), levels=[.5], colors='k',
                   linewidths=.8)
        for i in np.unique(D[:, 0]):
            E = D[D[:, 0] == i]
            th, xy = E[0, 1], E[:, 3:5]
            if abs(th - np.pi/4) < 1e-3:
                F5.draw(ax, xy, ORANGE if th < np.pi/4 else GREEN, .9, 4)
            else:
                mirror = min(abs(th), abs(th - np.pi/2)) < 1e-9
                F5.draw(ax, xy, '0.45' if mirror else '0.62',
                        .7 if mirror else .6)
        for mk, pts in (('s', orb[0::2]), ('D', orb[1::2])):
            ax.plot(pts[:, 0], pts[:, 1], mk, ms=2.3, mfc=MARK, mec=MARK,
                    mew=0, zorder=8)
        ax.plot(ub[:, 0], ub[:, 1], color=PURPLE, lw=.6, zorder=5)
        for end, c in ((F5.W_ENDS[1], RED), (F5.W_ENDS[0], BLUE)):
            ax.plot((0, end), (0, 0), color=c, lw=1.1, zorder=6)
            ax.plot(end, 0, 'o', ms=3, mfc='w', mec=c, mew=.8, zorder=6)
        ax.plot([0, .75], [0, .375], 'o', ms=3.2, color=PURPLE, zorder=7)
        finish(ax, lim)

    r = np.geomspace(1e-7, 1e7, 12000)

    def ray(th):
        X, Y = R.H_R(r*np.cos(th), r*np.sin(th))
        return np.column_stack([X, Y])

    Ups = R.D0 @ np.diag([1, -1]) @ R.D0inv
    th_m = np.arctan2(*(Ups @ [1, 0])[::-1])          # about 144.83 deg
    grey = [np.deg2rad(d) for d in F5.GREY_DEG]
    dark = [0.0, np.pi/2]
    if show_PR:
        grey.append(th_m)
        dark = [0.0, th_m]
    rays = [(th, ray(th)) for th in grey]
    pr = R.H_R(np.array([1.5]), np.array([0.0]))
    orbR = [(float(pr[0][0]), float(pr[1][0]))]
    for _ in range(4):
        orbR.append(R.P_R(*orbR[-1]))
    orbR = np.array(orbR)
    rays += [(np.arctan(s), ray(np.arctan(s))) for s in F5.SLOPES]
    xb = np.linspace(-60, 60, 60001)
    ab = np.linspace(0, 1, 4001)
    Ux, Uy = R.Psi(ab, 0*ab)

    def panel_R(ax, lim):
        # the real basin of R is Psi_R(a < 1) = {y < chi(x)}, as beta > 0
        ax.fill_between(xb, R.chi(xb), -1e3, color=F5.GREY_FILL, lw=0,
                        zorder=0)
        ax.plot(xb, R.chi(xb), 'k', lw=.8)
        for th, xy in rays:
            if abs(th - np.pi/4) < 1e-3:
                F5.draw(ax, xy, ORANGE if th < np.pi/4 else GREEN, .9, 4)
            else:
                mirror = min(abs(th - t) for t in dark) < 1e-9
                F5.draw(ax, xy, '0.45' if mirror else '0.62',
                        .7 if mirror else .6)
        if show_PR:
            for mk, pts in (('s', orbR[0::2]), ('D', orbR[1::2])):
                ax.plot(pts[:, 0], pts[:, 1], mk, ms=2.3, mfc=MARK,
                        mec=MARK, mew=0, zorder=8)
        ax.plot(Ux, Uy, color=PURPLE, lw=.6, zorder=5)
        ax.plot([0, .75], [0, .375], 'o', ms=3.2, color=PURPLE, zorder=7)
        finish(ax, lim)

    fig = plt.figure(figsize=(FW, FH))
    (a, b), (c, d) = axes(fig, 0), axes(fig, 1)
    panel_Q(a, F5.LEFT)
    panel_Q(b, F5.ZOOM)
    panel_R(c, F5.LEFT)
    panel_R(d, F5.ZOOM)
    zoom_box(a)
    zoom_box(c)
    a.set_title('$Q$: flows from the attractor at $(0,0)$', fontsize=9.5)
    b.set_title('$Q$: flows near the saddle point '
                '$q=(\\frac{3}{4},\\frac{3}{8})$', fontsize=9.5,
                loc='right')
    c.set_title('$R$: flows from the attractor at $(0,0)$', fontsize=9.5)
    d.set_title('$R$: flows near the saddle point $q$', fontsize=9.5,
                loc='right')

    seg = (Line2D([], [], color=RED, lw=1.1, marker='o', ms=3, mfc='w',
                  mec=RED, mew=.8),
           Line2D([], [], color=BLUE, lw=1.1, marker='o', ms=3, mfc='w',
                  mec=BLUE, mew=.8))
    items = [
        (Patch(fc=F5.GREY_FILL, ec='k', lw=.8),
         'the real basin $\\boldsymbol{\\Omega}_T$, $T=Q,R$'),
        (Line2D([], [], color=PURPLE, lw=.8, marker='o', ms=3.2),
         'unstable branch $\\mathbf{U}_T$ of $q$ approaching $(0,0)$'),
        (Line2D([], [], color='0.62', lw=.6),
         '$K_T^{-1}$(selected rays $\\geq1^\\circ$ from the diagonal)'),
        (Line2D([], [], color=ORANGE, lw=.9),
         '$K_T^{-1}$(ray of slope $e^{-10^{-4}}$)'),
        (Line2D([], [], color=GREEN, lw=.9),
         '$K_T^{-1}$(ray of slope $e^{10^{-4}}$)'),
        (seg, r'$Q$ row: the segment $P(\mathbf{J})$, from $w>0$ and $w<0$'),
        (Line2D([], [], ls='none', marker='s', ms=2.3, mfc=MARK, mec=MARK,
                mew=0),
         ('$P^{2k}(p)$ and $P_R^{2k}(p_R)$' if show_PR else
          '$Q$ row: $P^{2k}(p)$, $p=H(3/2,0)$, $k=0,1,2$')),
        (Line2D([], [], ls='none', marker='D', ms=2.3, mfc=MARK, mec=MARK,
                mew=0), ('$P^{2k+1}(p)$ and $P_R^{2k+1}(p_R)$' if show_PR
                         else '$Q$ row: $P^{2k+1}(p)$, $k=0,1$')),
        (Patch(fc=BAND, ec='none'),
         '$Q$ row: leaves repeatedly approaching boundary'),
    ]
    fig.legend([h for h, _ in items], [s for _, s in items],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               loc='upper left', bbox_to_anchor=(X0/FW, (LEG - 0.05)/FH),
               ncol=2, fontsize=8.2, frameon=False, columnspacing=1.6,
               labelspacing=0.3, handletextpad=0.6, borderaxespad=0)
    fig.savefig(out, metadata={'CreationDate': None})
    fig.savefig(Path(out).with_suffix('.png'), dpi=150)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--noPR']
    main(args[0] if args else None, show_PR='--noPR' not in sys.argv)
