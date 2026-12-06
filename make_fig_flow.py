"""Flow-line data and styling for Figure 2 (Section 5.2): flow lines of
Q = P^2 in the real basin.  Running it draws the Q row alone.

Since M^2 = 1/4, Q^s = H o 4^{-s} o K is a flow on B with
Q^1 = P^2; its flow lines are the images H(R_phi) of the rays
R_phi from (0,0).  Left: [-1.15,1.15] x [-2.5,2.5]; right:
[0.4,0.9] x [0.05,0.65], a detail near the saddle point q = (3/4, 3/8).
Shown: the boundary of the real basin
(escape test), flow lines of rays at 45 deg +- 1, 45, 90, 135, 180 deg
(grey; the mirror pair at 0 and 90 deg darker), of the rays of slope
exp(-+1e-4) (orange, green), the unstable branch of q into 0 (purple),
the orbit of p = H(3/2, 0) (squares: even, diamonds: odd powers of P),
the real segment of S on the x-axis (red: w > 0, blue: w < 0),
and a band of arbitrary width along the boundary, on which the orange
and green flow lines accumulate.

The flow lines are computed by flows.flow_line (one period by the shear
product, the others by P^{-2} and P^2) and cached in
cache/flow_lines.npy as rows (line, phi, log4 r, X, Y); about 2
minutes to recompute.  About 30 s from the cache.

    python make_fig_flow.py [--recompute] [--out FILE.pdf]
"""
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerTuple
from scipy.ndimage import distance_transform_edt
import fnum
import flows
import common

matplotlib.rcParams.update(common.LIGHT_BOLD)

GRID = (-1.25, 1.25, -3, 3)          # grid for the basin and the band
LEFT = (-1.15, 1.15, -2.5, 2.5)      # x-range past +-sqrt(5)/2
ZOOM = (0.4, 0.9, 0.05, 0.65)
ASPECT = (0.95, 1.2)                 # box height/width of the panels
PURPLE, ORANGE, GREEN = '#5b2c83', '#e69f00', '#009e73'
RED, BLUE = '#c0392b', '#2c5fa8'     # w > 0, w < 0, as in FrI, Fig. 1
W_ENDS = (float(common.W_LO), float(common.W_HI))
BAND, MARK = '#dcebb0', '0.1'
# the tints shared by the figures: grey, the real basin, in basin
# coordinates only; pink, the range of 1 + xi; chartreuse (BAND), where
# flow lines accumulate on the edge
GREY_FILL, PINK = '0.94', '#efe6f5'
GREY_DEG = (0, 90, 135, 180, 225, 270, 315, 44, 46)
SLOPES = (np.exp(-1e-4), np.exp(1e-4))   # mirror images: product 1


def flow_line_data(recompute=False):
    """Rows (line, phi, log4 r, X, Y): first the grey lines, then the
    two lines of slopes exp(-+1e-4)."""
    path = common.CACHE/'flow_lines.npy'
    if path.exists() and not recompute:
        return np.load(path, allow_pickle=False)
    specs = [(np.deg2rad(d), 3000, 3) for d in GREY_DEG] + \
            [(np.arctan(s), 20000, 7) for s in SLOPES]
    rows = []
    for i, (th, n, kmax) in enumerate(specs):
        L, X, Y = flows.flow_line(th, n=n, kmax=kmax)
        rows.append(np.column_stack([np.full(L.size, i), np.full(L.size, th),
                                     L, X, Y]))
    D = np.vstack(rows)
    common.CACHE.mkdir(exist_ok=True)
    np.save(path, D)
    return D


def orbit(n=5):
    """p = H(3/2, 0) and P^k(p) = H(M^k (3/2, 0)), k < n."""
    out = []
    with mp.workdps(120):
        for k in range(n):
            a, b = mp.mpf(3)/2, mp.mpf(0)
            for _ in range(k):
                a, b = fnum.M(a, b)
            A, B = fnum.H_mp(a, b, n=260, dps=120)
            out.append((float(A), float(B)))
    return np.array(out)


def draw(ax, xy, c, lw, z=2):
    jump = np.r_[False, np.hypot(*np.diff(xy, axis=0).T) > 0.08]
    xy = np.insert(xy, np.where(jump)[0], np.nan, axis=0)
    ax.plot(xy[:, 0], xy[:, 1], color=c, lw=lw, zorder=z)


def main(out=None, recompute=False):
    out = common.figure_path('fig_flow', out)
    D = flow_line_data(recompute)
    xs = np.linspace(*GRID[:2], 1750)
    ys = np.linspace(*GRID[2:], 4200)
    inside = fnum.in_basin(xs[None, :], ys[:, None])
    # distance to the boundary in plotted units (y squeezed by 3)
    dist = distance_transform_edt(inside, sampling=((ys[1] - ys[0])/3,
                                                     xs[1] - xs[0]))
    ub = fnum.unstable_branch()
    orb = orbit()

    def panel(ax, lim):
        ax.contourf(xs, ys, (inside & (dist < 0.03)).astype(float),
                    levels=[.5, 1.5], colors=[BAND], zorder=0)
        ax.contour(xs, ys, inside.astype(float), levels=[.5], colors='k',
                   linewidths=.8)
        for i in np.unique(D[:, 0]):
            E = D[D[:, 0] == i]
            th = E[0, 1]
            xy = E[:, 3:5]
            if abs(th - np.pi/4) < 1e-3:          # slopes 1 -+ 1e-4
                draw(ax, xy, ORANGE if th < np.pi/4 else GREEN, .9, 4)
            else:
                mirror = min(abs(th), abs(th - np.pi/2)) < 1e-9
                draw(ax, xy, '0.45' if mirror else '0.62',
                     .7 if mirror else .6)
        ax.plot(orb[0::2, 0], orb[0::2, 1], 's', ms=2.3, mfc=MARK,
                mec=MARK, mew=0, zorder=8)
        ax.plot(orb[1::2, 0], orb[1::2, 1], 'D', ms=2.3, mfc=MARK,
                mec=MARK, mew=0, zorder=8)
        ax.plot(ub[:, 0], ub[:, 1], color=PURPLE, lw=.6, zorder=5)
        for end, c in ((W_ENDS[1], RED), (W_ENDS[0], BLUE)):
            ax.plot((0, end), (0, 0), color=c, lw=1.1, zorder=6)
            ax.plot(end, 0, 'o', ms=3, mfc='w', mec=c, mew=.8, zorder=6)
        ax.plot([0, .75], [0, .375], 'o', ms=3.2, color=PURPLE, zorder=7)
        ax.set(xlim=lim[:2], ylim=lim[2:])
        ax.set_xlabel('$x$', labelpad=1)
        ax.set_ylabel('$y$', labelpad=1)
        ax.tick_params(labelsize=8)

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(6.5, 3.75),
        gridspec_kw=dict(wspace=0.3, width_ratios=[1/r for r in ASPECT]))
    panel(a, LEFT)
    panel(b, ZOOM)
    a.set_box_aspect(ASPECT[0])
    b.set_box_aspect(ASPECT[1])
    a.set_yticks([-2, -1, 0, 1, 2])
    a.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0],
                          ZOOM[3] - ZOOM[2], fill=False, ec='0.3', lw=.7,
                          ls=':', zorder=8))
    a.set_title('Flows from the attractor at $(0,0)$', fontsize=9.5)
    b.set_title('Flows near the saddle point '
                '$q=(\\frac{3}{4},\\frac{3}{8})$', fontsize=9.5)
    h = [Line2D([], [], color='k', lw=.8,
                label='boundary of $\\boldsymbol{\\Omega}$'),
         Line2D([], [], color=PURPLE, lw=.8, marker='o', ms=3.2,
                label='unstable branch of $q$ approaching $(0,0)$'),
         (Line2D([], [], color=RED, lw=1.1, marker='o', ms=3, mfc='w',
                 mec=RED, mew=.8),
          Line2D([], [], color=BLUE, lw=1.1, marker='o', ms=3, mfc='w',
                 mec=BLUE, mew=.8)),
         Line2D([], [], ls='none', marker='s', ms=2.3, mfc=MARK, mec=MARK,
                mew=0, label='$P^{2k}(p)$, $p=H(3/2,0)$, $k=0,1,2$'),
         Line2D([], [], ls='none', marker='D', ms=2.3, mfc=MARK, mec=MARK,
                mew=0, label='$P^{2k+1}(p)$, $k=0,1$'),
         Line2D([], [], color='0.62', lw=.6,
                label='$H$(selected rays $\\geq1^\\circ$ from the diagonal)'),
         Line2D([], [], color=ORANGE, lw=.9,
                label='$H$(ray of slope $1-10^{-4}$)'),
         Line2D([], [], color=GREEN, lw=.9,
                label='$H$(ray of slope $1+10^{-4}$)'),
         Patch(fc=BAND, ec='none',
               label='leaves repeatedly approaching boundary')]
    labels = [x.get_label() if not isinstance(x, tuple) else
              '$(\\mathbf{S}\\cap\\mathbb{R})\\times\\{0\\}$, '
              '$w>0$ and $w<0$, ending on $\\mathbf{W}^s(q)$' for x in h]
    fig.legend(h, labels, handler_map={tuple: HandlerTuple(ndivide=None,
                                                            pad=0)},
               loc='upper center', bbox_to_anchor=(0.5, 0.085),
               ncol=2, fontsize=8.5, frameon=False, columnspacing=2.0,
               labelspacing=0.25, handletextpad=0.6, borderaxespad=0.1)
    # align the left panel with the text of the left legend column
    fig.canvas.draw()
    leg = fig.legends[0]
    inv = fig.transFigure.inverted()
    x_text = min(inv.transform(t.get_window_extent().p0)[0]
                 for t in leg.get_texts())
    pos = a.get_position()
    a.set_position([x_text, pos.y0, pos.width, pos.height])
    common.savefig(fig, out, dpi=150)


if __name__ == '__main__':
    args = common.parser(__doc__, recompute=True).parse_args()
    main(args.out, args.recompute)
