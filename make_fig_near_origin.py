"""Figure: the branches and the orange and green flow lines near the
sink 0, for Q (solid) and the toy map R (dashed), in the coordinates
(x, y - x) (Corollary 6.4).  The whole window lies in both real
basins, so it is shaded grey.

The branch U of Q is sampled from the unstable parametrization
phi(t) = (x(t), x(t/lambda_u)/2) of q, with P(phi(t)) = phi(lambda_u t)
(certify_shape.py; Appendix B), over a fundamental interval of t and
pushed toward 0 by P.  The flow lines of Q are H(s, (1 + delta) s),
with H from fnum; those of R, and U_R = H_R(diagonal), come from
model.py.  The circles are the crossings of U with the two flow lines
of Q, found as sign changes along U; there are two in each factor 4
of x for each flow line (Corollary 7.2).  About 10 s.

    python make_fig_near_origin.py [--out FILE.pdf]
"""
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import fnum                     # noqa: E402
import common                   # noqa: E402
import model                    # noqa: E402
import make_fig_flow as F5      # noqa: E402

matplotlib.rcParams.update(common.LIGHT_BOLD)
PURPLE, ORANGE, GREEN = F5.PURPLE, F5.ORANGE, F5.GREEN
XMAX = 2e-5                     # window 0 <= x <= XMAX
YSCALE = 1e9                    # y - x, plotted in units of 1e-9
DASH = (0, (4, 3))


def branch_of_Q(nper=80, npts=4000):
    """Points of U, sorted by x: phi(t) for t in [0.001,
    0.001 lambda_u^2], and their images under P, P^2, ..."""
    mp.mp.dps = 40
    lam = (3 + mp.sqrt(13))/4
    a = [mp.mpf(3)/4, mp.mpf(-1)]
    for j in range(2, 31):
        a.append(sum(a[i]*a[j - i] for i in range(1, j))
                 / (lam**j - mp.mpf(3)/2 - lam**(-j)/4))
    a = np.array([float(v) for v in a])
    lu = float(lam)
    t = 1e-3*lu**np.linspace(0, 2, npts)
    x = np.polynomial.polynomial.polyval(t, a)
    y = np.polynomial.polynomial.polyval(t/lu, a)/2
    X, Y = [], []
    for _ in range(nper):
        X.append(x.copy())
        Y.append(y.copy())
        x, y = x*x + y/2, x/2
    X, Y = np.concatenate(X), np.concatenate(Y)
    o = np.argsort(X)
    X, Y = X[o], Y[o]
    keep = X < 1.2*XMAX
    return np.r_[0, X[keep]], np.r_[0, Y[keep]]


def image_of_ray(Hmap, slope, n=4000):
    s = np.r_[0, np.geomspace(1e-12, 1.3*XMAX, n)]
    u, v = Hmap(s, slope*s)
    return np.real(u), np.real(v)


def crossings(bx, by, lx, ly):
    """Points where the curve (bx, by), increasing in bx, crosses the
    graph (lx, ly), by linear interpolation of y - x."""
    d = (by - bx) - np.interp(bx, lx, ly - lx)
    i = np.nonzero(np.sign(d[:-1])*np.sign(d[1:]) < 0)[0]
    w = d[i]/(d[i] - d[i + 1])
    cx = bx[i] + w*(bx[i + 1] - bx[i])
    return cx, np.interp(cx, lx, ly)


def draw(out=None):
    UX, UY = branch_of_Q()
    fig, ax = plt.subplots(figsize=(3.2, 2.45))
    ax.set_facecolor(F5.GREY_FILL)      # the window lies in the basins
    ax.axhline(0, color='.7', lw=.6, ls=':', zorder=0)
    for slope, col in zip(F5.SLOPES, (ORANGE, GREEN)):
        rx, ry = image_of_ray(model.H_R, slope)
        ax.plot(rx, YSCALE*(ry - rx), color=col, lw=.9, ls=DASH,
                zorder=1)
        qx, qy = image_of_ray(fnum.H, slope)
        ax.plot(qx, YSCALE*(qy - qx), color=col, lw=1.1, zorder=2)
        cx, cy = crossings(UX[1:], UY[1:], qx, qy)
        ok = cx > 2e-8
        ax.plot(cx[ok], YSCALE*(cy[ok] - cx[ok]), 'o', ms=3.4, mfc='w',
                mec=col, mew=1, zorder=5)
    rx, ry = image_of_ray(model.H_R, 1.0)
    ax.plot(rx, YSCALE*(ry - rx), color=PURPLE, lw=1.4, ls=DASH,
            zorder=3)
    ax.plot(UX, YSCALE*(UY - UX), color=PURPLE, lw=1.4, zorder=4)
    ax.set(xlim=(0, XMAX), ylim=(-2.7, 1.8))
    ax.set_xticks([0, 1e-5, 2e-5])
    ax.set_xticklabels(['0', r'$10^{-5}$', r'$2\cdot10^{-5}$'])
    ax.set_yticks([-2, -1, 0, 1])
    ax.set_yticklabels([r'$-2\cdot10^{-9}$', r'$-10^{-9}$', '0',
                        r'$10^{-9}$'])
    ax.minorticks_off()
    ax.set_xlabel(r'$x$', labelpad=1)
    ax.set_ylabel(r'$y-x$')
    ax.set_title(r'$Q$ (solid) and $R$ (dashed) near the attractor',
                 fontsize=9.5)
    common.savefig(fig, common.figure_path('fig_near_origin', out),
                   dpi=200)


if __name__ == '__main__':
    args = common.parser(__doc__).parse_args()
    draw(args.out)
