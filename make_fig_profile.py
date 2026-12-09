"""Figures 3, 5, 7 and 8: the real zero curve of f, the ends of the real
zero curve, the family P_{c,d}, and the complex sheets; and panel (b)
of Figure 4, the profile xi, drawn by make_fig_sink.py.

  fig_zero_J      J = Omega n {x = 0}, its images P^n(J), n <= 6, their
                  height above U, and the arcs in linearized coordinates
  fig_edges       (a) v/u on the two ends of the real zero curve, against
                  xi; (b) log_10 |v/u - 1 - xi| on them
  fig_sheets_v    v/u along the complex sheets (u -> -inf, u -> +inf)
  fig_family      amplitude of xi_{c,d} across the family P_{c,d}

The real zero curve of f is K(J), and K(Q^k(J)) = 4^{-k} K(J), so in the
coordinates (log_4 u, v/u - 1) the arc for k is the end of the zero curve
shifted by -k.  Uses cache/edges.npy and the sheet caches of common.py;
the family data are cached in cache/family.json (about 7 minutes the
first time). --recompute refreshes only the family data. About 1 minute
otherwise.

    python make_fig_profile.py [--recompute]
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.interpolate import CubicSpline

import fnum
import common
import make_fig_flow as F5
import xi_size

matplotlib.rcParams.update(common.LIGHT_BOLD)
PURPLE, ORANGE, GREEN = F5.PURPLE, F5.ORANGE, F5.GREEN
RED, BLUE = F5.RED, F5.BLUE
C0, C1, C2, GREY = '0.1', '#1b9e77', '#e6a118', '0.72'
AMP = 1.3074e-4
CACHE = Path(__file__).with_name('cache')
DASH = (0, (3, 1.5))


def xi_series():
    c = xi_size.fourier_complex()

    def xi(t, d=0):
        t = np.asarray(t, float)
        s = c[0].real*(d == 0)*np.ones_like(t)
        for n in range(1, len(c)):
            w = 2*np.pi*n
            s = s + 2*np.real(c[n]*(1j*w)**d*np.exp(1j*w*t))
        return s
    return xi


def edges():
    D = common.edge_data(False)
    return {s: CubicSpline(D[D[:, 0] == s][:, 1], D[D[:, 0] == s][:, 2])
            for s in (1, -1)}


def j_curve(w1, n=4000):
    """J = {0} x 2(S n R), one half, dense toward its end (0, 2 w1)."""
    w = np.concatenate([w1*np.linspace(0, 0.9, 400),
                        w1 - w1*np.geomspace(0.1, 1e-13, n)])
    return 0*w, 2*w


def basin(ax, lim, grid=(1400, 3000), pad=.1):
    xs = np.linspace(lim[0] - pad, lim[1] + pad, grid[0])
    ys = np.linspace(lim[2] - pad, lim[3] + pad, grid[1])
    inside = fnum.in_basin(xs[None, :], ys[:, None])
    ax.contourf(xs, ys, inside.astype(float), levels=[.5, 1.5],
                colors=[F5.GREY_FILL], zorder=0)
    ax.contour(xs, ys, inside.astype(float), levels=[.5], colors='k',
               linewidths=.8)


def spread(y, gap, iters=50):
    """Positions near the sorted values y, at least gap apart."""
    y = np.asarray(y, float)
    p = y.copy()
    for _ in range(iters):
        for i in range(1, len(p)):
            p[i] = max(p[i], p[i - 1] + gap)
        for i in range(len(p) - 2, -1, -1):
            p[i] = min(p[i], p[i + 1] - gap)
        p += np.mean(y - p)
    return p


def entry_labels(ax, curves, gap_frac=0.055, fs=6.5, dx=6.0, dx_right=1.5,
                 nudge=None):
    """Label each curve, given as (x, y, text, color), where it first
    enters the axes: outside the left edge (with short leaders, spread
    apart), or just inside the top or bottom edge, dx points to the right
    of the curve (or dx_right points to its left, near the right edge);
    nudge maps a label to an extra shift in points."""
    nudge = nudge or {}
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    left = []
    for x, y, txt, c in curves:
        ins = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        ent = [i for i in range(1, len(x)) if ins[i] and not ins[i - 1]]
        if not ent:
            continue
        i = ent[0]
        if x[i - 1] < x0:
            left.append((y[i], txt, c))
        elif y[i - 1] > y1 or y[i - 1] < y0:
            top = y[i - 1] > y1
            right = x[i] > x1 - 0.06*(x1 - x0)
            ax.annotate(txt, (x[i], y1 if top else y0),
                        xytext=((-dx_right if right else dx)
                                + nudge.get(txt, 0),
                                -1.5 if top else 1.5),
                        textcoords='offset points', color=c, fontsize=fs,
                        ha='right' if right else 'left',
                        va='top' if top else 'bottom')
    if not left:
        return
    left.sort()
    ys = np.array([v for v, _, _ in left])
    pos = spread(ys, gap_frac*(y1 - y0))
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes,
                                                         ax.transData)
    for (v, txt, c), yp in zip(left, pos):
        ax.add_line(plt.Line2D([0, -0.006, -0.012], [v, v, yp],
                               transform=tr, color=c, lw=.6,
                               clip_on=False))
        ax.text(-0.015, yp, txt, transform=tr, color=c, fontsize=fs,
                ha='right', va='center')


def fig_zero_J(xi, out=None):
    """J and P^n(J) in the basin (a); the same near q, enlarged (b); and
    the same arcs in linearized coordinates, where K(P^n(J)) = M^n K(J)
    (c)."""
    cmap = matplotlib.colormaps['plasma']
    col = lambda n: cmap(0.05 + 0.75*(n - 1)/5)
    ub = fnum.unstable_branch()
    # top row: the panel sizes and positions of Figure 2 (inches)
    FW, PH = 6.5, 2.42
    WL, WR = PH/F5.ASPECT[0], PH/F5.ASPECT[1]
    X0, GAP, TOP, ROWGAP, CH, BOT = 0.55, 0.75, 0.3, 0.62, 1.95, 0.72
    FH = TOP + PH + ROWGAP + CH + BOT
    fig = plt.figure(figsize=(FW, FH))
    ytop = (FH - TOP - PH)/FH
    a = fig.add_axes([X0/FW, ytop, WL/FW, PH/FH])
    b = fig.add_axes([(X0 + WL + GAP)/FW, ytop, WR/FW, PH/FH])
    c = fig.add_axes([X0/FW, BOT/FH, (FW - X0 - 0.12)/FW, CH/FH])
    # the inset (b): x in xw, with a y-range that puts q at the same
    # height in (a) and (b); tick pairs inside (a) mark its edges
    lo, hi = F5.LEFT[2:]
    t = (0.375 - lo)/(hi - lo)
    xw, yh = (0.70, 0.80), 0.08
    yw = (0.375 - t*yh, 0.375 + (1 - t)*yh)
    basin(a, F5.LEFT)
    basin(b, (*xw, *yw), grid=(1500, 1500), pad=.005)
    for ax in (a, b):
        ax.plot(ub[:, 0], ub[:, 1], color=PURPLE, lw=2.2, alpha=.5,
                zorder=3)
    for sec, v in ((a.secondary_xaxis('top'), xw),
                   (a.secondary_yaxis('right'), yw)):
        sec.set_ticks(v)
        sec.tick_params(direction='in', length=6, width=.9, color='0.25',
                        labeltop=False, labelright=False)
    sign = {1: '+', -1: '-'}
    for w1, ls in ((F5.W_ENDS[1], '-'), (F5.W_ENDS[0], DASH)):
        x, y = j_curve(w1, 8000)
        a.plot(x, y, color='k', lw=1.4, ls=ls, zorder=5)
        for n in range(1, 7):
            x, y = x*x + y/2, x/2
            for ax, lw in ((a, .9), (b, 1)):
                ax.plot(x, y, color=col(n), lw=lw, ls=ls, zorder=5)
    a.plot([0, .75], [0, .375], 'o', ms=3.5, color=PURPLE, zorder=7)
    b.plot([.75], [.375], 'o', ms=3.5, color=PURPLE, zorder=7)
    a.set(xlim=F5.LEFT[:2], ylim=F5.LEFT[2:])
    a.set_yticks([-2, -1, 0, 1, 2])
    b.set(xlim=xw, ylim=yw)
    b.set_xticks([.70, .725, .75, .775, .80])
    for ax in (a, b):
        ax.tick_params(labelsize=8)
        ax.set_xlabel('$x$', labelpad=1)
        ax.set_ylabel('$y$', labelpad=1)
    # (c): the y-axis on the right, and each arc labelled n^+ or n^-
    # (from w > 0 or w < 0) where it enters
    c.yaxis.tick_right()
    c.yaxis.set_label_position('right')
    a.set_title(r'(a) $\mathbf{J}=\mathbf{\Omega}\cap\{x=0\}$ and '
                r'$P^n(\mathbf{J})$',
                fontsize=9.5, loc='left')
    b.set_title(r'(b) near $q$: $P^n(\mathbf{J})$ closes in on '
                r'$\mathbf{U}$', fontsize=9.5, loc='left')
    D = common.edge_data(False)
    th = np.linspace(0, 2, 1500)
    c.axhspan(1 + xi(th).min(), 1 + xi(th).max(), color=F5.PINK,
              zorder=0)
    c.plot(th, 1 + xi(th), color=PURPLE, lw=3, alpha=.45, zorder=2)
    c_curves = []
    for side, ls in ((1, '-'), (-1, DASH)):
        Es = D[D[:, 0] == side]
        L, r = Es[:, 1], 1 + Es[:, 2]
        for n in range(1, 7):
            k, odd = divmod(n, 2)
            if odd:       # M swaps the coordinates and halves them
                T, R = L + np.log(r)/np.log(4) - 0.5 - k, 1/r
            else:
                T, R = L - k, r
            ok = (T > -0.05) & (T < 2.05)
            c.plot(T[ok], R[ok], color=col(n), lw=1, ls=ls)
            c_curves.append((T[ok], R[ok], r'$%d^{%s}$' % (n, sign[side]),
                             col(n)))
    c.set(xlim=(0, 2), ylim=(1 - 3e-4, 1 + 4e-4))
    c.set_xticks([0, .5, 1, 1.5, 2])
    c.set_yticks([0.9998, 0.9999, 1, 1.0001, 1.0002, 1.0003, 1.0004])
    c.set_yticklabels(['0.9998', '0.9999', '1', '1.0001', '1.0002',
                       '1.0003', '1.0004'])
    c.minorticks_off()
    c.tick_params(labelsize=8)
    c.set_xlabel(r'$\log_4 u$', labelpad=1)
    c.set_ylabel('$v/u$')
    entry_labels(c, c_curves, nudge={r'$4^{-}$': -1.8})
    c.set_title(r'(c) the same arcs in linearized coordinates: '
                r'$K(P^n(\mathbf{J}))=M^nK(\mathbf{J})$ converges onto '
                r'$K(\mathbf{U})$',
                fontsize=9.5, loc='left')
    h = [plt.Line2D([], [], color='k', lw=1.4, label=r'$\mathbf{J}$'),
         plt.Line2D([], [], color=PURPLE, lw=2.4, alpha=.5,
                    label=r'$\mathbf{U}$, $K(\mathbf{U})$'),
         Patch(fc=F5.PINK, ec='none', label=r'range of $1+\xi$')]
    h += [plt.Line2D([], [], color='.3', lw=1,
                     label=r'$n^+$: $P^n$ of $\mathbf{J}$ for $w>0$'),
          plt.Line2D([], [], color='.3', lw=1, ls=DASH,
                     label=r'$n^-$: for $w<0$')]
    fig.legend(handles=h, loc='lower center', ncol=5, fontsize=7.6,
               frameon=False, bbox_to_anchor=(0.53, 0.0))
    common.savefig(fig, common.figure_path('fig_zero_J', out), dpi=150)


def panel_profile(ax, xi):
    """Panel (b) of Figure 4: 1 + xi against log_4 u, with its range,
    the toy's diagonal, and the crossings of the orange and green flow
    lines (Corollary 7.2).  Drawn by make_fig_sink.py."""
    from scipy.optimize import brentq
    th = np.linspace(0, 2, 2000)
    ax.axhspan(1 + xi(th).min(), 1 + xi(th).max(), color='#efe6f5',
               zorder=0)
    ax.plot(th, 1 + xi(th), color=PURPLE, lw=1.4, zorder=3)
    ax.axhline(1, color=PURPLE, lw=1, ls=(0, (4, 3)), zorder=2)
    for dl, col in ((np.exp(-1e-4) - 1, ORANGE),
                    (np.exp(1e-4) - 1, GREEN)):
        ax.axhline(1 + dl, color=col, lw=1, zorder=1)
        g = lambda t: xi(t) - dl
        grid = np.linspace(0, 2, 801)
        v = g(grid)
        roots = [brentq(g, grid[i], grid[i + 1]) for i in range(800)
                 if v[i]*v[i + 1] < 0]
        ax.plot(roots, [1 + dl]*len(roots), 'o', ms=3.4, mfc='w',
                mec=col, mew=1, zorder=5)
    ax.text(1.98, 1 + xi(th).max() + 8e-6, r'$1+\xi_+$', ha='right',
            va='bottom', fontsize=8, color=PURPLE)
    ax.text(1.98, 1 + xi(th).min() - 8e-6, r'$1+\xi_-$', ha='right',
            va='top', fontsize=8, color=PURPLE)
    ax.set(xlim=(0, 2), ylim=(1 - 2.1e-4, 1 + 2.1e-4))
    ax.set_xticks([0, .5, 1, 1.5, 2])
    ax.set_xticklabels(['0', '0.5', '1', '1.5', '2'])
    ax.set_yticks([0.9998, 0.9999, 1, 1.0001, 1.0002])
    ax.set_yticklabels(['0.9998', '0.9999', '1', '1.0001', '1.0002'])
    ax.minorticks_off()
    ax.set_xlabel(r'$\log_4 u$', labelpad=1)
    ax.set_ylabel(r'$v/u$', labelpad=1)
    ax.set_title('(b) linearized coordinates', fontsize=9.5)


def fig_edges(xi, E, out=None):
    """Figure 5, over 2 <= log_4 u <= 5: (a) v/u on the two ends of the
    real zero curve of f against log_4 u, approaching 1 + xi; (b) their
    relative vertical deviation log_10 |v/u - 1 - xi(log_4 u)|, from the
    60-digit edges, along nearly parallel lines of slope
    -(2 + kappa) log_10 4 (Theorem 7.7)."""
    X0, X1 = 2.0, 5.0
    D = common.edge_data(False)
    fig = plt.figure(figsize=(6.5, 2.7))
    left, right, gap, bottom, height = 0.105, 0.985, 0.115, 0.15, 0.68
    total = right - left - gap
    wa = total*2/3
    a = fig.add_axes([left, bottom, wa, height])
    b = fig.add_axes([left + wa + gap, bottom, total - wa, height])
    LL = np.linspace(X0, X1, 3000)
    a.axhspan(1 + xi(LL).min(), 1 + xi(LL).max(), color='#efe6f5',
              zorder=0)
    a.axhline(1, color='0.45', lw=0.8, ls=(0, (4, 3)), zorder=1,
              label=r'$v=u$')
    a.plot(LL, 1 + xi(LL), color=PURPLE, lw=3, alpha=.35, zorder=2,
           label=r'$1+\xi(\log_4u)$, from $K(\mathbf{U})$')
    for side, col, nm in ((1, RED, r'end $w\to w_+$'),
                          (-1, BLUE, r'end $w\to w_-$')):
        a.plot(LL, 1 + E[side](LL), color=col, lw=.9, zorder=3, label=nm)
    a.set(xlim=(X0, X1), ylim=(1 - 2.6e-4, 1 + 2.6e-4))
    a.set_xticks([2, 3, 4, 5])
    a.set_yticks([0.9998, 0.9999, 1, 1.0001, 1.0002])
    a.set_yticklabels(['0.9998', '0.9999', '1', '1.0001', '1.0002'])
    a.minorticks_off()
    a.set_xlabel(r'$\log_4 u$', labelpad=1)
    a.set_ylabel(r'$v/u$', labelpad=1)
    a.set_title('(a)', fontsize=9.5, loc='left')
    for side, col in ((1, RED), (-1, BLUE)):
        R = D[D[:, 0] == side]
        k = (R[:, 1] >= X0 - 1e-9) & (R[:, 1] <= X1 + 1e-9)
        b.plot(R[k, 1], np.log10(abs(R[k, 2] - xi(R[k, 1]))), color=col,
               lw=.9)
    b.set(xlim=(X0, X1), ylim=(-9, -1))
    b.set_xticks([2, 3, 4, 5])
    b.set_yticks([-8, -6, -4, -2])
    b.minorticks_off()
    b.set_xlabel(r'$\log_4 u$', labelpad=1)
    b.set_ylabel(r'$\log_{10}|v/u-1-\xi|$', labelpad=1)
    b.set_title('(b)', fontsize=9.5, loc='left')
    h, lab = a.get_legend_handles_labels()
    order = [1, 0, 2, 3]
    fig.legend([h[i] for i in order], [lab[i] for i in order],
               fontsize=7.6, ncol=4, frameon=False, loc='upper center',
               bbox_to_anchor=(0.54, 1.0))
    common.savefig(fig, common.figure_path('fig_edges', out), dpi=150)


def fig_sheets_v(out=None):
    xs, inS, U, _, Lu, _ = common.s_grid()
    Z, V = common.zeros_of_u(xs, inS, Lu)

    def v_over_u(path):
        uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
        return uv[:, 0], uv[:, 1]
    fig, (c, b) = plt.subplots(1, 2, figsize=(6.5, 3.2))
    om = np.exp(2j*np.pi/3)
    for lev, z0, path in common.sheet_data(-1, Z, V, False):
        u, v = v_over_u(path)
        r = (v/u)[u.real < -1]
        if r[-1].imag > 0:
            c.plot(r.real, r.imag, color=(C0, C1, C2, GREY)[lev],
                   lw=(1.3, 1.0, .8, .6)[lev], zorder=5 - lev)
    c.plot(om.real, om.imag, '+', color='0.3', ms=8, mew=1)
    c.set(xlim=(-0.52, -0.48), ylim=(om.imag - .02, om.imag + .02),
          aspect='equal')
    c.set_xlabel('Re $v/u$', labelpad=1)
    c.set_ylabel('Im $v/u$')
    c.set_title(r'(a) $u\to-\infty$: a loop about $\omega$', fontsize=9.5,
                loc='left')
    for lev, z0, path in common.sheet_data(1, Z, V, False):
        if lev in (1, 2):
            u, v = v_over_u(path)
            r = (v/u)[u.real > 1]
            b.plot(1e4*(r.real - 1), r.imag, color=(None, C1, C2)[lev],
                   lw=(1.4, 1.0)[lev - 1], zorder=3 - lev)
    D = common.edge_data(False)
    for side, col in ((1, RED), (-1, BLUE)):
        Es = D[D[:, 0] == side]
        b.plot(1e4*Es[:, 2], 0*Es[:, 1], color=col, lw=2.2, zorder=4,
               solid_capstyle='butt')
    th = np.linspace(0, 1, 2000)
    xi = xi_series()
    b.axvspan(1e4*xi(th).min(), 1e4*xi(th).max(), color=F5.PINK,
              zorder=0)
    b.set(xlim=(-2.5, 2.5), ylim=(-1.6e-5, 1.6e-5))
    b.set_yticks([-1e-5, 0, 1e-5])
    b.set_yticklabels(['$-10^{-5}$', '0', '$10^{-5}$'])
    b.set_xticks([-2, -1, 0, 1, 2])
    b.set_xticklabels(['0.9998', '0.9999', '1', '1.0001', '1.0002'])
    b.set_xlabel('Re $v/u$', labelpad=1)
    b.set_ylabel('Im $v/u$', labelpad=-4)
    b.set_title(r'(b) $u\to+\infty$: $v/u\to1$', fontsize=9.5, loc='left')
    for a in (b, c):
        a.tick_params(labelsize=7.5)
    fig.tight_layout()
    common.savefig(fig, common.figure_path('fig_sheets_v', out), dpi=150)


FAMILY = {2: ['20', '10', '20/3', '4', '20/7', '2', '20/13', '4/3',
              '20/17', '10/9', '20/19', '100/97'],
          3: ['20', '10', '4', '2', '20/13', '4/3', '20/17', '10/9',
              '20/19']}


def family_data(recompute=False):
    path = CACHE/'family.json'
    if path.exists() and not recompute:
        return json.loads(path.read_text())
    rows = []
    for d, cs in FAMILY.items():
        for c in cs:
            a, ph = xi_size.gamma(c, d, N=24)
            rows.append((d, float(xi_size.mpf_c(c)),
                         float(xi_size.mp.log10(a)),
                         float(ph)))
    path.write_text(json.dumps(rows))
    return rows


def fig_family(rows, out=None):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9))
    cols = {2: PURPLE, 3: '#0072b2'}
    marks = {2: 'o', 3: 's'}
    for d in (2, 3):
        R = np.array([(c, l, p) for dd, c, l, p in rows if dd == d])
        c, lg, ph = R.T
        L = np.log(c)
        a.plot(1/L, lg, '-', marker=marks[d], ms=3.5, lw=.8, color=cols[d])
        slope = -2*np.pi**2/(d - 1)/np.log(10)
        xx = np.array([0, 36])
        a.plot(xx, lg[-1] + slope*(xx - 1/L[-1]), ls=(0, (5, 3)),
               color=cols[d], lw=.7)
        b.plot(L, ph, marks[d], ms=3.5, color=cols[d])
        b.axhline(np.pi/(d - 1), color=cols[d], lw=.7, ls=(0, (5, 3)))
        b.text(2.75, np.pi/(d - 1) + 0.05,
               r'$\pi$' if d == 2 else r'$\pi/2$', color=cols[d],
               fontsize=9)
    k = [r for r in rows if r[0] == 2 and abs(r[1] - 4) < 1e-9][0]
    a.plot(1/np.log(4), k[2], 'o', ms=8, mfc='none', mec=ORANGE, mew=1.4,
           zorder=6)
    b.plot(np.log(4), k[3], 'o', ms=8, mfc='none', mec=ORANGE, mew=1.4,
           zorder=6)
    a.set(xlim=(0, 35))
    a.set_xlabel(r'$1/\log c$')
    a.set_ylabel(r'$\log_{10}$ amplitude of $\xi_{c,d}$')
    a.set_title(r'(a) dashed: slope $-2\pi^2/((d-1)\log10)$', fontsize=9,
                loc='left')
    b.set(xlim=(0, 3.1), ylim=(0.5, 3.4))
    b.set_xlabel(r'$\log c$')
    b.set_ylabel(r'$\gamma_d(c)$', fontsize=9)
    b.set_title(r'(b) $\gamma_d(c)\to\pi/(d-1)$?', fontsize=9, loc='left')
    for ax in (a, b):
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    common.savefig(fig, common.figure_path('fig_family', out), dpi=150)


def main(recompute=False):
    xi = xi_series()
    E = edges()
    fig_zero_J(xi)
    fig_edges(xi, E)
    fig_sheets_v()
    fig_family(family_data(recompute))


if __name__ == '__main__':
    main('--recompute' in sys.argv)
