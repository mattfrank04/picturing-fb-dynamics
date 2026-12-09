"""The former Figures 1 and 2 (no longer in the paper; Figure 8 is
drawn by make_fig_profile.py from the same caches): the curves in S
along which u is real, traced from the zeros of u to the ends where
u -> +inf (Figure 1) or u -> -inf (Figure 2), and v/u along them.

Each such curve is one sheet v(u) of {f(u, v) = 0} over a ray of real
u, where (u, v) = M^{-1} K(w, 0) is the zero of f over w in S (forward
route, double precision).  Levels of zeros of u: 0 (the double zero at
w = 0), 1 (six zeros, |v| = 2.78), 2 (24 zeros, |v| about 11), 3 (96
zeros, grey).  The curves are cached in cache/sheets_pos.npy and
cache/sheets_neg.npy, and the real edges of Figure 1 (60 digits) in
cache/edges.npy; each cache is recomputed when missing (about 2 minutes
each) or with --recompute.  About 10 s from the caches.

    python make_fig_sheets.py [--recompute] [--out-pos F] [--out-neg F]
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fnum
import common

matplotlib.rcParams.update(common.LIGHT_BOLD)
matplotlib.rcParams['font.size'] = 14   # printed at about 0.6 scale

RED, BLUE = '#c0392b', '#2c5fa8'
C0, C1, C2, GREY = '0.1', '#1b9e77', '#e6a118', '0.72'
AMP = 1.3074e-4                       # amplitude of y/x - 1 on the edges


def s_panel(a, xs, inS, U, sign, sh, colour, outer, zeros):
    c = plt.figure().add_subplot().contour(
        xs, xs[::-1], np.where(inS & (sign*U.real > 0), U.imag, np.nan),
        levels=[0])
    for p in c.allsegs[0]:
        a.plot(p[:, 0], p[:, 1], color=GREY, lw=.5, zorder=1)
    a.contour(xs, xs[::-1], inS.astype(float), levels=[.5], colors='k',
              linewidths=.7, zorder=2)
    # inner ends of the grey curves: the outer zeros of u, as small dots
    a.plot(zeros.real, zeros.imag, 'o', color=GREY, ms=1.1, mew=0,
           zorder=3)
    for lev, z0, path in sorted(sh, key=lambda t: -t[0]):
        col, lw = colour(lev, path), (1.8, 1.5, 1.1, .6)[lev]
        pw = path[1:]
        a.plot(pw.real, pw.imag, color=col, lw=lw, zorder=6 - lev)
        if lev < 3:
            a.plot(z0.real, z0.imag, 'o', color=col if lev else 'k',
                   ms=(4, 3.2, 2.4)[lev], zorder=7)
            mk = outer(path)
            a.plot(pw[-1].real, pw[-1].imag, mk, mfc='white', mec=col,
                   ms=(5, 4, 3)[lev] + (mk != 's'), mew=1, zorder=7)
    a.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect='equal')
    a.set_xlabel('Re $w$', labelpad=1)
    a.set_ylabel('Im $w$')
    a.set_title('Curves in $\\mathbf{S}$ with $u%s0$'
                % ('>' if sign > 0 else '<'),
                fontsize=14)


def legend(a, entries, marks):
    for col, lab in entries:
        a.plot([], [], color=col, lw=1.8, label=lab)
    for mk, lab in marks:                  # markers, drawn in dark grey
        filled = mk == 'o'
        a.plot([], [], mk, ls='none', ms=4.5, mew=1, mec='0.25',
               mfc='0.25' if filled else 'white', label=lab)
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2,
             fontsize=12, frameon=False)


def v_over_u(path):
    uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
    return uv[:, 0], uv[:, 1]


def main(out_pos=None, out_neg=None, recompute=False):
    xs, inS, U, _, Lu, _ = common.s_grid()
    Z, V = common.zeros_of_u(xs, inS, Lu)
    level = common.level
    outer_zeros = np.array([z for z, v in zip(Z, V) if level(z, v) == 3])
    lv_names = ('the 6 zeros of $u$ with $|v|\\approx2.78$',
                'the 24 zeros of $u$ with $|v|\\approx11$')

    # Figure 1: u > 0
    sh = common.sheet_data(1, Z, V, recompute)
    fig = plt.figure(figsize=(9, 13.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.5], hspace=0.5,
                          wspace=0.32)
    a = fig.add_subplot(gs[0, :])
    b, c = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    col = lambda lev, p: ((RED if p[-1].real > 0 else BLUE) if lev == 0
                          else (None, C1, C2, GREY)[lev])
    s_panel(a, xs, inS, U, 1, sh, col, lambda p: 's', outer_zeros)
    for lev, z0, path in sh:
        if lev in (1, 2):
            u, v = v_over_u(path)
            k = u.real > 1
            r = (v/u)[k]
            lw = (1.7, 1.2)[lev - 1]
            b.plot(np.log(u.real[k])/np.log(4), 1e4*(r.real - 1),
                   color=col(lev, path), lw=lw, zorder=3 - lev)
            c.plot(1e4*(r.real - 1), r.imag, color=col(lev, path),
                   lw=lw, zorder=3 - lev)
    D = common.edge_data(recompute)
    for side, c_ in ((1, RED), (-1, BLUE)):
        E = D[D[:, 0] == side]
        b.plot(E[:, 1], 1e4*E[:, 2], color=c_, lw=1.0,
               zorder=4)
        c.plot(1e4*E[:, 2], 0*E[:, 1], color=c_, lw=2.2,
               zorder=4, solid_capstyle='butt')
    for ax_ in (b, c):
        for c_ in (1, -1):
            if ax_ is b:
                ax_.axhline(c_*1e4*AMP, ls=':', color='0.35', lw=.8)
            else:
                ax_.axvline(c_*1e4*AMP, ls=':', color='0.35', lw=.8)
    b.axhline(0, color='0.4', lw=.7, ls='--')
    b.set(xlim=(2, 7), ylim=(-2, 2))
    b.set_yticks([-2, -1, 0, 1, 2])
    b.set_yticklabels(['0.9998', '0.9999', '1.0000', '1.0001', '1.0002'])
    b.set_ylabel('Re $v/u$')
    b.set_xlabel('$\\log_4 u$', labelpad=1)
    b.set_title('Re $v/u$ against $\\log_4 u$', fontsize=15)
    c.set(xlim=(-2.5, 2.5), ylim=(-1.6e-5, 1.6e-5))
    c.set_yticks([-1e-5, 1e-5])
    c.set_yticklabels(['$-10^{-5}$', '$10^{-5}$'])
    c.set_xticks([-2, -1, 0, 1, 2])
    c.set_xticklabels(['0.9998', '0.9999', '1.0000', '1.0001', '1.0002'])
    c.set_xlabel('Re $v/u$', labelpad=1)
    c.set_ylabel('Im $v/u$', labelpad=-22)
    c.set_title('$v/u$ along curves with $v/u\\sim1$', fontsize=15)
    for ax_ in (b, c):
        ax_.tick_params(labelsize=12)
    legend(a, ((RED, 'from $w=0$, $w>0$: upper edge'),
               (BLUE, 'from $w=0$, $w<0$: lower edge'),
               (C1, 'from ' + lv_names[0]), (C2, 'from ' + lv_names[1]),
               (GREY, 'others with $u>0$')),
           (('s', 'outer end, $v/u\\to1$'),))
    common.savefig(fig, common.figure_path('fig_sheets_pos', out_pos),
                   dpi=110)

    # Figure 2: u < 0
    sh = common.sheet_data(-1, Z, V, recompute)
    fig = plt.figure(figsize=(9, 13.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.5], hspace=0.5,
                          wspace=0.32)
    a = fig.add_subplot(gs[0, :])
    b, c = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    col = lambda lev, p: (C0, C1, C2, GREY)[lev]
    def omega_end(p):                       # up: v/u near omega; down: omega^2
        u, v = fnum.uv_from_w(p[-1])
        return '^' if (v/u).imag > 0 else 'v'
    s_panel(a, xs, inS, U, -1, sh, col, omega_end, outer_zeros)
    omega = np.exp(2j*np.pi/3)
    for lev, z0, path in sh:
        u, v = v_over_u(path)
        k = u.real < -1
        r = (v/u)[k]
        lw = (1.5, 1.2, .8)[lev]
        b.plot(np.log(-u.real[k])/np.log(4), r.real, color=col(lev, path),
               lw=lw, zorder=5 - lev)
        if r[-1].imag > 0:                 # the others are conjugates
            c.plot(r.real, r.imag, color=col(lev, path), lw=lw,
                   zorder=5 - lev)
    b.axhline(-0.5, color='0.4', lw=.7, ls='--')
    b.set(xlim=(0.5, 5.5), ylim=(-0.52, -0.48))
    b.set_ylabel('Re $v/u$')
    b.set_xlabel('$\\log_4|u|$', labelpad=1)
    b.set_title('Re $v/u$ against $\\log_4|u|$', fontsize=15)
    c.plot(omega.real, omega.imag, '+', color='0.3', ms=8, mew=1,
           label='$\\omega=e^{2\\pi i/3}$')
    c.legend(loc="lower right", fontsize=12, frameon=False, handletextpad=0.3)
    c.set(xlim=(-0.52, -0.48), ylim=(omega.imag - 0.02, omega.imag + 0.02),
          aspect='equal')
    c.set_xlabel('Re $v/u$', labelpad=1)
    c.set_ylabel('Im $v/u$')
    c.set_title('$v/u$ along curves with $v/u\\sim\\omega$', fontsize=15)
    for ax_ in (b, c):
        ax_.tick_params(labelsize=12)
    legend(a, ((C0, 'from $w=0$ (a conjugate pair)'),
               (C1, 'from ' + lv_names[0]), (C2, 'from ' + lv_names[1]),
               (GREY, 'others with $u<0$')),
           (('^', 'outer end, $v/u\\to\\omega$'),
            ('v', 'outer end, $v/u\\to\\omega^2$')))
    common.savefig(fig, common.figure_path('fig_sheets_neg', out_neg),
                   dpi=110)


if __name__ == '__main__':
    p = common.parser(__doc__, recompute=True)
    p.add_argument('--out-pos', help='output .pdf for Figure 1')
    p.add_argument('--out-neg', help='output .pdf for Figure 2')
    args = p.parse_args()
    main(args.out_pos or args.out, args.out_neg, args.recompute)
