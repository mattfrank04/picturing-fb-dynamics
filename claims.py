"""Recompute every numerical claim in the paper and print each value
next to the value stated in the paper (about 3 minutes, plus about 4
minutes the first time, to fill cache/).  Labels refer to "Log-Periodic
Oscillations toward the Edge of an Attracting Basin"; claims labelled
'Code check' test the numerical tools rather than a statement of the
paper.

    python claims.py [--recompute]

Each line reads:  [where in the paper] claim: paper value | computed.
"""
import argparse
import time
from math import factorial
from fractions import Fraction
import numpy as np
import mpmath as mp
from scipy import ndimage
import fnum
import flows
import common

P, P_inv = fnum.P, fnum.P_inv


def report(where, claim, paper, computed):
    """Print a claim of the paper with its computed value.  Claims
    labelled 'Not in paper' are further computations, not stated in the
    current version; their reference values are printed as 'expected'."""
    label = 'expected' if where.startswith('Not in paper') else 'paper'
    print(f'[{where}] {claim}:\n    {label}: {paper}\n    code:  {computed}')


def closure_under_symmetry(Z, tol=1e-6):
    """The orbit of the points Z under w -> omega w and conjugation,
    which preserve S and the sets of zeros of u and of v."""
    pts = []
    for z in Z:
        for k in range(3):
            for q in (z*fnum.OMEGA**k, np.conj(z*fnum.OMEGA**k)):
                if all(abs(q - p) > tol for p in pts):
                    pts.append(q)
    return np.array(pts)


def real_segment():
    """Sec. 2.3: endpoint orbits; transversality (not in paper)."""
    with mp.workdps(130):
        rows = []
        for lo, hi in [('0.8', '0.9'), ('-0.95', '-1.05')]:
            a, b = mp.mpf(lo), mp.mpf(hi)
            for _ in range(420):
                mid = (a + b)/2
                x, y = mid, mp.mpf(0)
                for _ in range(4000):
                    x, y = P(x, y)
                    if abs(x) > 1e6 or abs(x) + abs(y) < 1e-40:
                        break
                if abs(x) + abs(y) < 1e-40:
                    a = mid
                else:
                    b = mid
            w = a
            xs, ds = [w, w*w], [mp.mpf(1), 2*w]
            for n in range(1, 160):
                xs.append(xs[n]**2 + xs[n - 1]/4)
                ds.append(2*xs[n]*ds[n] + ds[n - 1]/4)
            e = [t - mp.mpf(3)/4 for t in xs[1:120]]
            alt = all(e[n]*e[n + 1] <= 0 for n in range(len(e) - 1))
            sgn = 1 if w > 0 else -1
            nstart = 1 if w > 0 else 2
            signs = all(sgn*d > 0 for d in ds[nstart:160])
            # tangent of W^s at (w, 0): least-expanded direction of DP^n
            A = mp.eye(2)
            px, py = w, mp.mpf(0)
            for _ in range(120):
                A = mp.matrix([[2*px, mp.mpf(1)/2],
                               [mp.mpf(1)/2, 0]])*A
                px, py = P(px, py)
            U, Sv, V = mp.svd_r(A)
            ang = mp.degrees(mp.acos(abs(V[1, 0])))
            rows.append((w, alt, signs, ang))
    report('Prop. 2.8', 'x_n - 3/4 alternates in sign along the endpoint '
           'orbits; x_n\' has one sign (n >= 1 at w+, n >= 2 at w-)',
           'yes; yes', '; '.join('w = %s: %s, %s' % (mp.nstr(w, 8), a, s)
                                 for w, a, s, _ in rows))


def edge_slopes(D):
    """Not in paper: consecutive periods of the edges, values and
    slopes."""
    out = []
    for side in (1, -1):
        E = D[D[:, 0] == side]
        L, xi = E[:, 1], E[:, 2]
        dxi = np.gradient(xi, L)
        per = lambda k: (L >= k - 1e-9) & (L < k + 1 - 1e-9)
        r1 = [abs(dxi[per(k + 1)] - dxi[per(k)]).max() for k in (5, 6)]
        out.append(r1[0]/r1[1])
    report('Not in paper', 'slopes of the edge profiles: ratio of consecutive '
           'period differences (periods 5-6 vs 6-7)',
           'approaching 43.63', 'upper %.1f, lower %.1f' % tuple(out))


def zero_curve_rate(D):
    """Thm. 7.7 and Fig. 5(b): log_10 |v/u - 1 - xi(log_4 u)| on the two
    ends of the real zero curve lies near lines of slope
    -(2 + kappa) log_10 4, the red (upper) end about 1.16 below the
    blue (lower) one."""
    import xi_size
    c = xi_size.fourier_complex()

    def xi(t):
        return c[0].real + sum(2*np.real(c[n]*np.exp(2j*np.pi*n*t))
                               for n in range(1, len(c)))
    alpha = (3 + np.sqrt(13))/2
    kappa = np.log2(alpha) - 1
    fits, logs = [], {}
    for side in (1, -1):
        E = D[D[:, 0] == side]
        k = (E[:, 1] >= 4 - 1e-9) & (E[:, 1] <= 7 + 1e-9)
        L, y = E[k, 1], np.log10(abs(E[k, 2] - xi(E[k, 1])))
        fits.append(np.polyfit(L, y, 1)[0])
        logs[side] = y
    report('Thm. 7.7, Fig. 5(b)', 'slope of log_10 |v/u - 1 - xi| on the '
           'two ends (fit on 4 <= log_4 u <= 7)',
           '-(2 + kappa) log_10 4 = %.4f, about -1.64'
           % (-(2 + kappa)*np.log10(4)),
           'upper %.4f, lower %.4f' % tuple(fits))
    off = logs[-1] - logs[1]
    report('Fig. 5(b)', 'the red (upper) line lies below the blue (lower) '
           'one by', 'about 1.16',
           '%.4f to %.4f on 4 <= log_4 u <= 7' % (off.min(), off.max()))


def saddle_nonresonance():
    """Sec. 2.2: kappa, and the nonresonance of the eigenvalues
    lambda_u^2 = alpha^2/4, lambda_s^2 = 1/(4 alpha^2) of DQ(q)."""
    import sympy as sp
    x = sp.symbols('x')
    a = (3 + sp.sqrt(13))/2
    poly = sp.minimal_polynomial(a, x)
    norm = sp.simplify(a*(3 - sp.sqrt(13))/2)
    report('Sec. 2.2', 'alpha is a unit of Z[alpha]: minimal polynomial, '
           'norm', 'x^2 - 3x - 1; -1', '%s; %s' % (poly, norm))
    lu2, ls2 = a**2/4, 1/(4*a**2)
    bad = [(j, k) for j in range(12) for k in range(12) if j + k >= 2
           for target in (lu2, ls2)
           if sp.simplify(lu2**j*ls2**k - target) == 0]
    report('Sec. 2.2', 'lambda_u^{2j} lambda_s^{2k} is neither eigenvalue '
           'for j + k >= 2 (checked exactly for j, k < 12)', 'none',
           'resonances: %s' % (bad or 'none'))
    report('Sec. 2.2', 'kappa = log_2 lambda_u = log_2 alpha - 1',
           '0.72368', '%.5f' % float(sp.log(a, 2) - 1))


def orbit_of_085():
    """Prop. 2.8: the orbit of (0.85, 0) enters [0, 3/4)^2."""
    w = Fraction(85, 100)
    x1 = w*w
    x2 = x1*x1 + w/4
    x3 = x2*x2 + x1/4
    report('Prop. 2.8', 'orbit of (0.85, 0): x_2, x_3 in [0, 3/4)',
           'about 0.7345, 0.7201', '%.6f, %.6f (exact rationals)'
           % (float(x2), float(x3)))


def graph_of_branch():
    """Lemma 6.1, Prop. 6.2: positivity of DK and monotonicity on B."""
    B = fnum.unstable_branch(n=60, steps=60)
    B = B[B[:, 0] > 1e-6]
    B = B[np.argsort(B[:, 0])]
    B = B[np.r_[True, np.diff(B[:, 0]) > 1e-12]]
    worst = np.inf
    for x, y in B[::7]:
        A = np.eye(2)
        for _ in range(200):
            u = x*x + y/2
            A = np.array([[16*x*u + 1, 4*u], [4*x, 1.0]]) @ A
            x, y = u*u + x/4, x*x/2 + y/4
            if abs(x) + abs(y) < 1e-30:
                break
        worst = min(worst, (A - np.eye(2)).min())
    Kx, Ky = fnum.K(B[:, 0], B[:, 1])
    Kx, Ky = Kx.real, Ky.real
    ok = np.isfinite(Kx)
    report('Lemma 6.1, Prop. 6.2', 'on B: DK - I >= 0 entrywise; B, K_1 '
           'and K_2 increasing toward q; K(p) >= p',
           'yes; yes', 'min entry of DK - I %.1e over %d points; %s, %s, '
           '%s; %s' % (worst, len(B[::7]),
                       bool(np.all(np.diff(B[:, 1]) > 0)),
                       bool(np.all(np.diff(Kx[ok]) > 0)),
                       bool(np.all(np.diff(Ky[ok]) > 0)),
                       bool(np.all(Kx[ok] >= B[ok, 0])
                            and np.all(Ky[ok] >= B[ok, 1]))))


def bounds_on_xi():
    """Prop. 6.6, Cor. 6.7 and App. B: the certificate of
    certify_xi_fourier.py, and the independent check of
    certify_xi_integer.py (about 80 s)."""
    import certify_xi_fourier as cf
    cf.main()
    report('Prop. 6.6, Cor. 6.7, App. B',
           '1.09e-4 < -xi_- < 1.6e-4, 1.09e-4 < xi_+ < 1.61e-4; '
           'exactly one nondegenerate maximum and minimum per period; '
           'minimal period 1',
           'certified', 'certified')
    import certify_xi_integer as ci
    count, u_lo, u_hi = ci.certify_negative()
    report('Not in paper (independent check)',
           'xi < 0 on theta([1.27e-3, 1.83e-3]), '
           'of length > 1/3', '7364 pieces; u(a)^3 > 4 u(b)^3',
           '%d pieces; u from > %d to < %d' % (count, u_lo, u_hi))
    ci.certify_lower()
    report('Not in paper (independent check)',
           'xi_- < -1.30731e-4 at t = 1.522e-3',
           'certified', 'certified')
    count = ci.certify_upper()
    report('Not in paper (independent check)',
           'xi_- > -1.308e-4 over a whole period',
           '473717 pieces', '%d pieces' % count)


def shape_of_xi():
    """Sec. 6.3: independent interval check of Proposition 6.6 by
    certify_shape.py (J' < 0 on the first disc and one sign change,
    with J'' > 0, on the second; so one nondegenerate minimum and maximum
    of xi per period), with the enclosures of xi_- and xi_+ and the
    consequences after them."""
    import certify_shape as cs
    s1, s2, q, second, xi_min, xi_max = cs.certify()
    report('Sec. 6.3', "signs of J' on the two discs; J'' "
           "where J' changes sign", "-; one sign change, J'' > 0",
           "%s; %s then %s (subinterval %s), J'' >= %.3e"
           % (''.join(sorted(set(s1))), ''.join(sorted(set(s2[:q[0]]))),
              ''.join(sorted(set(s2[q[-1] + 1:]))), q,
              second[0]/cs.SCALE))
    lo, hi = cs.as_float(xi_max)
    report('Sec. 6.3', 'xi_+', 'about 1.3074909e-4',
           '[%.10e, %.10e]' % (lo, hi))
    lo2, hi2 = cs.as_float(xi_min)
    report('Sec. 6.3', 'xi_-', 'about -1.30732004e-4',
           '[%.10e, %.10e]' % (lo2, hi2))
    report('Sec. 6.3', 'xi_+ - xi_-; amplitude; xi_+ + xi_-',
           '> 2.6146e-4; 1.307406e-4; about 1.71e-8',
           '> %.6e; [%.8e, %.8e]; %.4e'
           % (lo - hi2, (lo - hi2)/2, (hi - lo2)/2, lo**2/(1 + lo)))


def elementary_amplitude_checks():
    """Secs. 6.3 and 9.1: two supplementary numerical estimates."""
    from xi_quick import estimate
    from xi_orbit_fourier import coefficients
    lo, hi, width = estimate()
    report('Sec. 6.3', 'direct iteration: extrema and angular width (deg)',
           'xi_- about -1.30732004e-4; xi_+ about 1.3074909e-4; '
           'width about 0.007491',
           'xi_- %.10g; xi_+ %.10g; width %.9g' % (lo, hi, width))
    ih0, ih1 = coefficients()
    report('Sec. 9.1', 'Fourier-integral first-harmonic estimate '
           '4|iota_hat(1)|/iota_hat(0)',
           'about 1.30741e-4', '%.9g' % (4*abs(ih1)/ih0))


def xi_samples(npts=400):
    """Rows (log_4 u, v/u - 1) along K(B), B the unstable branch of
    q = (3/4, 3/8) into 0 (Prop. 6.2): points of B just off q along the
    unstable eigenvector, followed by P toward 0 and back out by M^{-1}
    at 60 digits.  The second column is xi(log_4 u).  About 1 s."""
    with mp.workdps(60):
        lu = (3 + mp.sqrt(13))/4
        e = (mp.mpf(1), 1/(2*lu))
        nrm = mp.sqrt(e[0]**2 + e[1]**2)
        q = (mp.mpf(3)/4, mp.mpf(3)/8)
        rows = []
        for t in np.linspace(0, 2, npts, endpoint=False):
            s = -mp.mpf('1e-20')*lu**t
            a, b = q[0] + s*e[0]/nrm, q[1] + s*e[1]/nrm
            n = 0
            while abs(a) + abs(b) > mp.mpf(10)**-45:
                a, b = P(a, b)
                n += 1
            for _ in range(n):
                a, b = fnum.M_inv(a, b)
            rows.append((float(mp.log(a, 4)), float(b/a - 1)))
    return np.array(rows)


def size_of_xi():
    """Secs. 6.3 and 9.1: Fourier coefficients of xi, the fold of the
    complexified branch, and the amplitude of xi_{c,2} (xi_size.py)."""
    import xi_size
    F = xi_size.fourier()
    report('Sec. 6.3',
           '|hat xi(1)| (nonzero: least period 1), |hat xi(2)|, mean of xi',
           '6.54e-5, 9.9e-9, 4.3e-9', '%.3e, %.2e, %.2e'
           % (F[1], F[2], F[0]))
    deg, gamma = xi_size.fold()
    report('Sec. 9.1', 'fold of the complexified branch: arg u, Im theta',
           '+-98.55 deg, +-1.24068', '+-%.3f deg, +-%.6f'
           % (abs(float(deg)), float(gamma)))
    import mpmath as mp
    A = [float(F[n]*n**1.5*mp.exp(2*mp.pi*gamma*n)) for n in range(1, 15)]
    report('Sec. 9.1', '|hat xi(n)| n^{3/2} e^{2 pi gamma n}, n = 1..14',
           'about 0.17', '%.3f to %.3f' % (min(A), max(A)))
    amps = [(c, float(xi_size.amplitude(c)))
            for c in ('20', '4', '2', '10/9')]
    report('Sec. 9.1', 'amplitude of xi_{c,2} at c = 20, 4, 2, 10/9',
           '4e-2, 1.31e-4, 8.6e-10, 5e-76',
           ', '.join('%.2e' % a for _, a in amps))
    D, fac = xi_size.darboux()
    report('Sec. 9.1', 'fold strength |c_*| and Darboux factor |c_*|/(2 sqrt 2 '
           'pi)', '1.508, 0.1697', '%.4f, %.4f' % (D, fac))
    rows = [(d, c, float(xi_size.gamma(c, d)[1]))
            for d, c in ((2, '10/9'), (3, '10/9'))]
    report('Sec. 9.1', 'gamma_d(c) at c = 10/9 for d = 2, 3 (Conj. 9.1; '
           'xi_size.py --limit extrapolates to c = 1)', '2.906, 1.426',
           ', '.join('%.3f' % p for _, _, p in rows))


def flow_lines_cross_branch(nharm=5):
    """Theorem 7.1 and Corollary 7.2: the extreme values of xi, and the
    rays of slope 1 + c of the orange and green flow lines of Figures 1,
    2 and 4,
    c = exp(-+1e-4) - 1, which are mirror images (product of slopes 1):
    each c lies strictly between min xi and max xi and is a regular
    value of xi, with two transversal solutions of xi = c per period.
    xi is fitted by a trigonometric polynomial of degree nharm in
    log_4 u, whose residual is reported."""
    R = xi_samples()
    t = np.mod(R[:, 0], 1)
    k = np.arange(1, nharm + 1)

    def basis(t, deriv=False):
        a = 2*np.pi*np.outer(t, k)
        if deriv:
            return np.column_stack([np.zeros_like(t)]
                                   + [z for j in range(nharm) for z in
                                      (-2*np.pi*k[j]*np.sin(a[:, j]),
                                       2*np.pi*k[j]*np.cos(a[:, j]))])
        return np.column_stack([np.ones_like(t)]
                               + [z for j in range(nharm) for z in
                                  (np.cos(a[:, j]), np.sin(a[:, j]))])
    co = np.linalg.lstsq(basis(t), R[:, 1], rcond=None)[0]
    res = abs(basis(t) @ co - R[:, 1]).max()
    s = np.linspace(0, 1, 200001)
    ph, dph = basis(s) @ co, basis(s, True) @ co
    report('Thm. 7.1', 'min xi < 0 < max xi', 'about -+1.307e-4',
           '%+.5e, %+.5e (fit residual %.0e)' % (ph.min(), ph.max(), res))
    for c, name in ((np.expm1(-1e-4), 'orange'), (np.expm1(1e-4), 'green')):
        sgn = np.sign(ph - c)
        idx = np.nonzero(sgn[:-1] != sgn[1:])[0]
        report('Cor. 7.2', '%s ray, c = %+.4e: min xi < c < max xi, '
               'c a regular value of xi' % (name, c), 'yes',
               '%s; %d solutions per period, |xi\'| >= %.2e there '
               '(max |xi\'| %.2e)'
               % (bool(ph.min() < c < ph.max()), len(idx),
                  abs(dph[idx]).min(), abs(dph).max()))


def taylor():
    c = fnum.taylor_coefficients(4, exact=True)
    terms = {(1, 0): 1, (0, 2): '-4/3', (2, 1): '64/45',
             (4, 0): '-256/567', (1, 3): '-2048/2835'}
    got = {k: str(c[sum(k)].get(k, 0)) for k in terms}
    others = [k for d in c for k in c[d] if k not in terms]
    report('Code check', 'Taylor coefficients of x, y^2, x^2y, x^4, xy^3 '
           'of f',
           ', '.join(str(v) for v in terms.values()),
           ', '.join(got.values()) + f'; no other terms: {not others}')


def real_ends():
    with mp.workdps(200):
        ends = []
        for lo, hi in [('0.8', '0.9'), ('-0.95', '-1.05')]:
            a, b = mp.mpf(lo), mp.mpf(hi)
            for _ in range(205):        # 2^-205 < 10^-61
                mid = (a + b)/2
                x, y = mid, mp.mpf(0)
                for _ in range(3000):
                    x, y = P(x, y)
                    if abs(x) > 1e6 or abs(x) + abs(y) < 1e-30:
                        break
                if abs(x) + abs(y) < 1e-30:
                    a = mid
                else:
                    b = mid
            x, y = a, mp.mpf(0)
            for _ in range(40):
                x, y = P(x, y)
            ends.append((a, x, y))
    report('Sec. 2.3, after Prop. 2.8', 'real segment (w_-, w_+) of S',
           '(-0.9903, 0.8566)', '(%s, %s)' % (mp.nstr(ends[1][0], 10),
                                              mp.nstr(ends[0][0], 10)))
    report('Prop. 2.8', 'at the real ends the orbit of (w,0) converges to '
           'q = (3/4, 3/8) (60 digits)', 'yes',
           '; '.join('P^40(%s, 0) = (%s, %s)' % (mp.nstr(a, 8),
                                                 mp.nstr(x, 8),
                                                 mp.nstr(y, 8))
                     for a, x, y in ends))


def supremum():
    """sup f(R^2) = 2 sup{Y : (X, Y) in B, real} is the maximum
    of X over the real stable manifold of the saddle q, grown by
    backward iteration at 100 digits."""
    with mp.workdps(100):
        lam = (3 - mp.sqrt(13))/4
        q = (mp.mpf(3)/4, mp.mpf(3)/8)
        e = (mp.mpf(1), -(3 - 2*lam))
        s0, K, NB = mp.mpf('1e-40'), 1500, 70

        def ws_point(sgn, t, n):
            s = sgn*s0*abs(lam)**(-t)
            X, Y = q[0] + s*e[0], q[1] + s*e[1]
            for _ in range(n):
                X, Y = P_inv(X, Y)
            return X, Y

        best = (-mp.inf, None)
        for sgn in (1, -1):
            for i in range(K):
                s = sgn*s0*abs(lam)**(-mp.mpf(i)/K)
                X, Y = q[0] + s*e[0], q[1] + s*e[1]
                for n in range(1, NB + 1):
                    X, Y = P_inv(X, Y)
                    if X > best[0]:
                        best = (X, (sgn, mp.mpf(i)/K, n))
        sgn, t0, n = best[1]
        a, b = t0 - mp.mpf(2)/K, t0 + mp.mpf(2)/K
        xi = (mp.sqrt(5) - 1)/2
        c, d = b - xi*(b - a), a + xi*(b - a)
        for _ in range(220):
            if ws_point(sgn, c, n)[0] > ws_point(sgn, d, n)[0]:
                b, d = d, c
                c = b - xi*(b - a)
            else:
                a, c = c, d
                d = a + xi*(b - a)
        Xs, Ys = ws_point(sgn, (a + b)/2, n)
        x, y = Xs - mp.mpf('1e-20'), Ys
        for _ in range(4000):
            x, y = P(x, y)
            if abs(x) > 1e6 or abs(x) + abs(y) < mp.mpf('1e-60'):
                break
        inside = abs(x) + abs(y) < 1e-60
    report('Sec. 7.3', 'supremum of f on R^2',
           'about 3.444; 3.44401',
           '%s (max of X on the real stable manifold of q, at Y = %s; '
           '(X - 1e-20, Y) in the basin: %s)'
           % (mp.nstr(Xs, 12), mp.nstr(Ys, 8), inside))


def zeros(grid):
    xs, inS, U, V, Lu, Lv = grid
    Z, V0 = common.zeros_of_u(xs, inS, Lu)
    found = len(Z)
    Z = closure_under_symmetry(Z)
    V0 = np.array([fnum.uv_from_w(z)[1] for z in Z])
    parts = []
    for lo, hi in ((-1, 0.5), (0.5, 5), (5, 20), (20, 80)):
        k = (abs(V0) > lo) & (abs(V0) <= hi)
        parts.append('%d at %.2f-%.2f' % (k.sum(), abs(V0[k]).min(),
                                          abs(V0[k]).max()))
    report('Sec. 9.2, Fig. 8', 'zeros of u in S, grouped by |v|',
           '1 at 0, 6 at 2.8, 24 at 10.7-11.5, 96 at 42.7-45.9',
           '; '.join(parts) + ' (%d found on the grid, closed under '
           'the symmetries)' % found)
    k = (abs(V0) > 0.5) & (abs(V0) <= 5) & (abs(Z.real - 0.138) < 0.01)
    pts = ['w = %.4f%+.4fi, (u, v) = (0, %.4f%+.4fi)'
           % (w.real, w.imag, v.real, v.imag)
           for w, v in zip(Z[k], V0[k])]
    report('Not in paper',
           'the green zeros of u near w = 0.138 +- 0.781i',
           'w = 0.138 +- 0.781i, (u, v) = (0, 2.734 -+ 0.503i)',
           '; '.join(pts))

    Zv = fnum.zeros_on_grid(xs, inS, Lv, comp=1)
    found = len(Zv)
    Zv = closure_under_symmetry(np.where(abs(Zv) < 1e-5, 0j, Zv))
    Uz = np.array([fnum.uv_from_w(z)[0] for z in Zv])
    parts = []
    for lo, hi in [(-1, .5), (1, 2), (4, 7), (18, 26), (80, 100)]:
        k = (abs(Uz) > lo) & (abs(Uz) < hi)
        parts.append('%d at %.2f-%.2f' % (k.sum(), abs(Uz[k]).min(),
                                          abs(Uz[k]).max()))
    report('Not in paper', 'zeros t of f(t, 0) (the zeros of v in S), '
           'by |t|', '0; 3 at 1.32; 12 at 5.4-5.7; 48 at 21.4-22.9; '
           '192 at 85.5-91.7',
           '; '.join(parts) + ' (%d found on the grid, closed under '
           'the symmetries)' % found)


def edges_and_periods(recompute):
    D = common.edge_data(recompute)
    up, lo = D[D[:, 0] == 1], D[D[:, 0] == -1]
    L = up[:, 1]
    xi = {'upper': up[:, 2], 'lower': lo[:, 2]}
    period = lambda k: (L >= k - 1e-9) & (L < k + 1 - 1e-9)
    rows = []
    for k in range(3, 7):
        a, b = period(k), period(k + 1)
        rows.append((abs(xi['upper'][b] - xi['upper'][a]).max(),
                     abs(xi['lower'][b] - xi['lower'][a]).max(),
                     abs(xi['upper'][a] - xi['lower'][a]).max()))
    rows = np.array(rows)
    amp = max(abs(xi[s][period(7)]).max() for s in xi)
    report('Fig. 8, Sec. 9.2', 'amplitude of v/u - 1 on the '
           'real edges', '1.31e-4', '%.5e (on 7 <= log_4 u < 8)' % amp)
    report('Not in paper', 'consecutive periods of each edge, and the two '
           'edges, agree by x = 4^7 to within', 'about 2e-9',
           'max differences, periods 6 vs 7: upper %.1e, lower %.1e; '
           'upper vs lower on period 6: %.1e' % tuple(rows[-1]))
    ratios = rows[:-1]/rows[1:]
    lam = (3 - np.sqrt(13))/4
    report('Not in paper', 'differences shrink per period by about 43, '
           'matching lambda_s^-2 = (3 + sqrt 13)^2', '43; 43.63',
           'ratios %s; lambda_s^-2 = %.2f, lambda_s = %.6f'
           % (' '.join('%.1f' % r for r in ratios.ravel()), lam**-2,
              lam))
    return D


def curves(D, recompute):
    xs, inS, U, V, Lu, Lv = common.s_grid()
    Z, V0 = common.zeros_of_u(xs, inS, Lu)
    inner = Z[abs(V0) < 4]
    dev = 0.0
    for z0 in inner:
        for s, path in flows.branches(z0, double=abs(z0) < 1e-9):
            if s < 0:
                continue
            uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
            u, v = uv[:, 0], uv[:, 1]
            k = abs(u) > 1e3
            dev = max(dev, abs(v[k]/u[k] - 1).max())
    report('Fig. 8', 'v/u approaches 1 within (u -> +inf, curves from '
           'the zeros with |v| < 4)', 'about 1.3e-4',
           'max |v/u - 1| for |u| > 1e3: %.2e' % dev)

    for s, path in flows.branches(0j, double=True):
        if s > 0:
            continue
        uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
        u, v = uv[:, 0], uv[:, 1]
        lu = np.log(abs(u.real))/np.log(4)
        k = (lu >= 4) & (lu <= 7)
        q = v[k]/u[k]
        q = np.where(q.imag > 0, q, np.conj(q))/fnum.OMEGA - 1
        ang = np.unwrap(np.angle(q))
        report('Fig. 8, Sec. 9.2', 'v/u near omega (u -> -inf, '
               'from w = 0): radius of the loop about omega, turns per '
               'factor 4', 'about 7.5e-3; once',
               '|v/(omega u) - 1| in [%.5f, %.5f], centre %.1e; %.2f turns '
               'for 4 <= log_4|u| <= 7' % (abs(q).min(), abs(q).max(),
                                         abs(q.mean()),
                                         abs(ang[-1] - ang[0])/(2*np.pi)))
        break

    pos = common.sheet_data(1, Z, V0, recompute)
    neg = common.sheet_data(-1, Z, V0, recompute)
    worst = 0.0
    for lev, z0, path in pos:
        if lev != 0:
            continue
        side = 1 if path[-1].real > 0 else -1
        E = D[D[:, 0] == side]
        uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
        u, v = uv[:, 0].real, uv[:, 1].real
        k = (u >= 4) & (u <= 4.0**8)
        mine = np.interp(E[:, 1], np.log(u[k])/np.log(4), v[k]/u[k] - 1)
        ok = (E[:, 1] >= 3) & (E[:, 1] <= 7.9)
        worst = max(worst, abs(mine[ok] - E[ok, 2]).max())
    report('Fig. 8 (consistency)', 'real sheets in double precision vs '
           'the 60-digit edges, 4^3 <= u < 4^8', 'agree at plot scale '
           '1e-4', 'max |difference in v/u| = %.1e (linear interpolation '
           'between samples 1.03 apart)' % worst)

    for sheets, sign in ((pos, 1), (neg, -1)):
        for lev, z0, path in sheets:
            if lev != 0:
                continue
            uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
            u, v = uv[:, 0], uv[:, 1]
            r = v/u
            if sign < 0 and r[-1].imag < 0:
                continue
            q = r - 1 if sign > 0 else r/fnum.OMEGA - 1
            t = np.log(np.abs(u.real))/np.log(4)
            k = np.argsort(t)
            tt = np.linspace(5, 6, 4096, endpoint=False)
            qq = (np.interp(tt, t[k], q.real[k])
                  + 1j*np.interp(tt, t[k], q.imag[k]))
            c = np.fft.fft(qq)/len(qq)
            cs = '  '.join('%+d: %.1e' % (m, abs(c[m]))
                           for m in range(-3, 4))
            if sign > 0:
                report('Sec. 6.3', 'xi nearly a sinusoid of '
                       'amplitude 1.31e-4: |c_k| of v/u - 1, '
                       '5 <= log_4 u <= 6', 'c_{+-1} dominant',
                       cs)
            else:
                report('Not in paper', 'psi very nearly a circle of radius '
                       '7.5e-3, winding number -1: |c_k| of '
                       'v/(omega u) - 1', 'c_{-1} dominant, about 7.5e-3',
                       cs)
            break

    worst = 0.0
    for sheets in (pos, neg):
        for lev, z0, path in sheets:
            if lev not in (1, 2):
                continue
            for w in path[1:][::max(1, len(path)//6)]:
                u, v = fnum.uv_from_w(w)
                if abs(u) < 1:
                    continue
                with mp.workdps(60):
                    a, b = fnum.uv_from_w(mp.mpc(w.real, w.imag))
                worst = max(worst, abs(v/u - complex(b)/complex(a)))
    report('Fig. 8 (consistency)', 'complex sheets in double '
           'precision vs 60 digits', 'agree at plot scale',
           'max |difference in v/u| = %.1e' % worst)

    rows = []
    for lev in (1, 2):
        G = []
        for l, z0, path in pos:
            if l != lev:
                continue
            uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
            u, v = uv[:, 0], uv[:, 1]
            lu = np.log(u.real)/np.log(4)
            k = np.argsort(lu)
            G.append([abs(np.interp(L, lu[k], v.imag[k]))
                      for L in (4, 5, 6, 7, 8)])
            r = v/u
            far = lu > 6
            dev = abs(r[far] - 1).max() if far.any() else np.nan
            rows.append(dev)
        G = np.array(G).max(0)
        report('Sec. 9.2', 'complex sheets (level %d) become real: '
               'max |Im v| at log_4 u = 4..8' % lev,
               'v/u becomes real', ' '.join('%.1e' % x for x in G))
    report('Sec. 9.2', 'complex sheets accumulate within the range of the '
           'real edges', '|v/u - 1| <= 1.31e-4',
           'max |v/u - 1| for log_4 u > 6: %.3e' % np.nanmax(rows))


def complex_profile(D):
    """Not in paper: along the sheets with u -> -inf, v/u - omega is
    about omega xi(t + i pi/(3 log 4)), t = log_4|u|; so 1 + xi^C of
    Conjecture 9.2(b) traces a near circle about omega."""
    up = D[D[:, 0] == 1]
    k = (up[:, 1] >= 7 - 1e-9) & (up[:, 1] < 8 - 1e-9)
    L, xi = up[k, 1], up[k, 2]
    c = {j: np.mean(xi*np.exp(-2j*np.pi*j*L)) for j in range(-3, 4)}
    report('Not in paper', 'Fourier coefficients of xi (upper edge, period '
           '7): |xi_hat(1)|, |xi_hat(2)|, |xi_hat(3)|',
           '6.54e-5, about 1e-8, about 2e-12',
           '%.3e, %.2e, %.2e' % tuple(abs(c[j]) for j in (1, 2, 3)))

    def series(t, K):
        return sum(c[j]*np.exp(2j*np.pi*j*t) for j in range(-K, K + 1))

    t = np.linspace(0, 1, 400, endpoint=False)
    f = series(t, 3).real
    lhs = series(t - 0.5 + np.log1p(f)/np.log(4), 3).real
    report('Prop. 6.2', 'half-period relation xi(t - 1/2 + log_4(1 + '
           'xi(t))) = 1/(1 + xi(t)) - 1', 'exact',
           'max residual %.1e (|k| <= 3)' % abs(lhs - (1/(1 + f) - 1)).max())
    s = np.pi/(3*np.log(4))
    report('Not in paper', 'radius of the circle traced by 1 + xi^C: '
           '|xi_hat(1)| exp(2 pi^2/(3 log 4))', 'about 7.5e-3',
           '%.4e (factor %.1f)' % (abs(c[1])*np.exp(2*np.pi*s),
                                   np.exp(2*np.pi*s)))
    for sgn, path in flows.branches(0j, double=True):
        if sgn > 0:
            continue
        uv = np.array([fnum.uv_from_w(w) for w in path[1:]])
        u, v = uv[:, 0], uv[:, 1]
        lu = np.log(abs(u.real))/np.log(4)
        m = (lu >= 5) & (lu <= 7)
        r = v[m]/u[m]
        r = np.where(r.imag > 0, r, np.conj(r)) - fnum.OMEGA
        err = [abs(r - fnum.OMEGA*series(lu[m] + e*1j*s, 2)).max()
               for e in (1, -1)]
        report('Not in paper', 'v/u - omega along the curve from w = 0 with '
               'u -> -inf vs omega xi(t + i pi/(3 log 4)), t = log_4|u| '
               'in [5, 7]', 'within 4e-6 (|v/u - omega| about 7.7e-3)',
               'max error %.1e; |v/u - omega| in [%.2e, %.2e]; with the '
               'opposite shift %.1e' % (err[0], abs(r).min(),
                                        abs(r).max(), err[1]))
        break


def accuracy_and_identities():
    rng = np.random.default_rng(1)
    z = rng.uniform(-7, 7, (60, 2))
    z = z[np.hypot(z[:, 0], z[:, 1]) <= 10]
    err = 0.0
    for a, b in z:
        exact = complex(fnum.f_mp(a, b, n=200, dps=200))
        approx = complex(fnum.f(np.array([a]), np.array([b]))[0])
        err = max(err, abs(approx - exact)/max(1, abs(exact)))
    report('Code check', 'double-precision H, |z| <= 10', 'about twelve '
           'digits', 'max relative error %.1e at %d points' % (err, len(z)))

    with mp.workdps(200):
        f = fnum.f_mp
        x, y = mp.mpf('2'), mp.mpf('-1.4')
        lhs = f(x, y)
        eq = f(4*x, 4*y)/4 + f(2*y, 2*x)**2
        s = x - sum(mp.mpf(4)**j*f(2*y/mp.mpf(4)**j, 2*x/mp.mpf(4)**j)**2
                    for j in range(1, 60))
        g = lambda a, b: f(2*b, 2*a)/2
        d = lambda F, i: (lambda a, b: mp.diff(lambda t: F(t, b), a)
                          if i == 0 else mp.diff(lambda t: F(a, t), b))
        J = d(f, 0)(x, y)*d(g, 1)(x, y) - d(f, 1)(x, y)*d(g, 0)(x, y)
    report('Code check', 'spot checks at (2, -1.4): f, (3), (8), det DH',
           'equal; equal; 1', 'f = %s; (3): %s; (8): %s; det DH = %s'
           % (mp.nstr(lhs, 15), mp.nstr(eq, 15), mp.nstr(s, 15),
              mp.nstr(J, 15)))


# ------------------------------------------------------------------
# Section 5.2 (Figure 2): the real basin B and the flow lines.
# ------------------------------------------------------------------
def _in_basin_mp(x, y, nmax=6000):
    for _ in range(nmax):
        x, y = P(x, y)
        if abs(x) + abs(y) < 1e-30:
            return True
        if abs(x) > 1e8:
            return False
    raise RuntimeError('undecided')


def _edge_y(x, yin, yout, n=110):
    """The boundary of B on the vertical line through x, between a
    point yin inside and a point yout outside."""
    a, b = mp.mpf(yin), mp.mpf(yout)
    for _ in range(n):
        m = (a + b)/2
        if _in_basin_mp(mp.mpf(x), m):
            a = m
        else:
            b = m
    return (a + b)/2


def _highest(yin, yout, lo, hi):
    """Highest point of a boundary arc of B, by golden section."""
    xi = (mp.sqrt(5) - 1)/2
    a, b = mp.mpf(lo), mp.mpf(hi)
    c, d = b - xi*(b - a), a + xi*(b - a)
    fc, fd = _edge_y(c, yin, yout), _edge_y(d, yin, yout)
    for _ in range(60):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - xi*(b - a)
            fc = _edge_y(c, yin, yout)
        else:
            a, c, fc = c, d, fd
            d = a + xi*(b - a)
            fd = _edge_y(d, yin, yout)
    x = (a + b)/2
    return x, _edge_y(x, yin, yout)


def real_basin(D):
    """Since P^{-1}(X, Y) = (2Y, ...) and B is P-invariant,
    sup X = 2 sup Y on B and R^2, and a point of the boundary with a
    vertical tangent is P^{-1} of one with a horizontal tangent."""
    with mp.workdps(50):
        tips = []
        for yin, yout, lo, hi in ((1.0, 2.5, -0.4, 0.2),
                                  (-1.5, -2.5, -0.3, 0.4)):
            X1, Y1 = _highest(yin, yout, lo, hi)
            tips.append((X1, Y1) + P_inv(X1, Y1))
    (xo, yo, to, so), (xi, yi, ti, si) = tips
    report('Sec. 7.3', 'right arm ends at the preimage under P of the '
           'highest point of the outer boundary', '(3.44, -23.85); '
           '(-0.066, 1.722)', '(%s, %s); highest point (%s, %s); '
           '2 x %s = %s = mu' % (mp.nstr(to, 8), mp.nstr(so, 8),
                                mp.nstr(xo, 6), mp.nstr(yo, 9),
                                mp.nstr(yo, 9), mp.nstr(2*yo, 9)))
    report('Sec. 7.3', 'tongue enters the left arm at the preimage under '
           'P of the highest point of the inner boundary',
           '(-3.94, -30.96); (0.068, -1.972)',
           '(%s, %s); highest point (%s, %s)'
           % (mp.nstr(ti, 8), mp.nstr(si, 8), mp.nstr(xi, 6),
              mp.nstr(yi, 9)))
    with mp.workdps(30):                    # step along Y = -2X^2 + c
        c = si + 2*ti**2
        ins = [_in_basin_mp(ti + dx, -2*(ti + dx)**2 + c)
               for dx in (-0.01, 0.01)]
    report('Sec. 7.3', 'just left of the tongue tip is outside B, '
           'just right of it inside', 'yes',
           'outside left: %s, inside right: %s' % (not ins[0], ins[1]))

    up, lo = D[D[:, 0] == 1], D[D[:, 0] == -1]
    k = up[:, 1] >= 7
    report('Sec. 6.3, Fig. 8', 'range of xi', '|xi| <= 1.31e-4',
           '%+.5e <= xi <= %+.5e (on 7 <= log_4 u <= 8)'
           % (min(up[k, 2].min(), lo[k, 2].min()),
              max(up[k, 2].max(), lo[k, 2].max())))
    R = xi_samples()
    ph = np.mod(R[:, 0], 1)
    o = np.argsort(ph)
    U7 = up[(up[:, 1] >= 7) & (up[:, 1] < 8)]
    L7 = lo[(lo[:, 1] >= 7) & (lo[:, 1] < 8)]
    dif = max(abs(np.interp(np.mod(E[:, 1], 1), ph[o], R[o, 1], period=1)
                  - E[:, 2]).max() for E in (U7, L7))
    report('Prop. 6.2', 'K maps the unstable branch of q to '
           'v = u(1 + xi(log_4 u)), xi as in Prop. 6.2',
           'numerically', 'profile of K(branch) vs the edges on '
           '7 <= log_4 u < 8: max difference %.1e (sampling); '
           'max |profile| %.5e' % (dif, abs(R[:, 1]).max()))
    p = fnum.H_mp(mp.mpf(3)/2, 0, n=260, dps=120)
    report('Fig. 2', 'p = H(3/2, 0)', '(-0.629, -2.239)',
           '(%s, %s)' % (mp.nstr(p[0], 6), mp.nstr(p[1], 6)))
    return (to, so), (ti, si)


# ------------------------------------------------------------------
# Section 7.3 (Figure 6): the arms of the real basin.
# ------------------------------------------------------------------
def _runs(mask):
    m = np.r_[False, mask, False]
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def strands(x0, half=1.6, step=2e-6):
    """Components of B on the vertical line through x0 < -3.  Since
    P(x0, y) = (x0^2 + y/2, x0/2), they correspond one to one, by an
    affine map, to the components of B on the horizontal line at height
    x0/2, which are sampled near X = +-sqrt(-x0/4) (or on |X| < 4)."""
    c = x0/2
    if c > -3:
        centers, half = [0.0], 4.0
    else:
        centers = [-np.sqrt(-c/2), np.sqrt(-c/2)]
    out = []
    for xc in centers:
        X = np.arange(xc - half, xc + half, step)
        inside = fnum.in_basin(X, np.full_like(X, c), maxit=3000)
        out += [(X[i], X[j - 1]) for i, j in _runs(inside)]
    return out


def left_arm(arm_end, tongue):
    """The left arm is unbounded; its strands alternate between one and
    two, switching at the images under P^{-1} of the end of the right
    arm and of the start of the first tongue."""
    zs = []
    for t in (-10, -100, -1000):
        a, b = fnum.H_mp(mp.mpf(t), 0, n=260, dps=120)
        zs.append('f(%d, 0) = %s' % (t, mp.nstr(a, 6)))
    report('Sec. 7.3', 'the left arm is unbounded: f(t, 0) < t for t < 0',
           'f(t, 0) < t', '; '.join(zs))
    with mp.workdps(60):
        ends, tongues = [arm_end], [tongue]
        for _ in range(2):
            ends.append(P_inv(*ends[-1]))
            tongues.append(P_inv(*tongues[-1]))
    report('Sec. 7.3', 'upper strand ends, second tongue starts (images '
           'under P^{-1})', '(-47.7, -4546); (-61.9, -7676)',
           '(%s, %s); (%s, %s)' % tuple(mp.nstr(v, 6) for v in
                                       ends[1] + tongues[1]))
    sw = sorted([float(e[0]) for e in ends[1:]] +
                [float(t[0]) for t in tongues], reverse=True)
    report('not in paper', 'strand counts switch at', '-3.94, -47.7, -61.9, '
           '-9091, -15353', ', '.join('%.6g' % v for v in sw))
    samples = (-3.9, -4.0, -10, -40, -47.5, -48, -61.5, -62.5, -1000,
               -9000, -9200, -15000, -15700, -30000)
    counts = ['%g: %d' % (x0, len(strands(x0))) for x0 in samples]
    report('not in paper', 'number of strands of the arm on vertical lines',
           '1, 2, 1, 2, 1, 2 between the switches', '; '.join(counts))


# ------------------------------------------------------------------
# Appendix A.3: the invariant manifolds of q, exactly.
# ------------------------------------------------------------------
def invariant_manifolds():
    """y = 3/8 + sum c_k(t) (x - 3/4)^k with t = alpha (W^s) or
    t = -1/alpha (W^u) is invariant under P to third order:
    x/2 = g(x^2 + g(x)/2) for the graph y = g(x)."""
    import sympy as sp
    import model
    d = sp.symbols('d')
    res = []
    for t, name in ((model.ALPHA, 'W^s'), (-1/model.ALPHA, 'W^u')):
        c = model.c_coeffs(t)
        g = lambda x: sp.Rational(3, 8) + sum(
            c[i]*(x - sp.Rational(3, 4))**(i + 1) for i in range(3))
        x = sp.Rational(3, 4) + d
        err = sp.expand(x/2 - g(x**2 + g(x)/2))
        lead = [sp.nsimplify(sp.radsimp(sp.expand(err.coeff(d, i))))
                for i in range(4)]
        res.append('%s: coefficients of d^0..d^3 of the defect %s'
                   % (name, lead))
    report('App. A.3', 'Taylor coefficients c_k(t) of the invariant '
           'manifolds of q', 'defect O(d^4)', '; '.join(res))


# ------------------------------------------------------------------
# Section 5.1: P in the family of Hayes and Wolf.
# ------------------------------------------------------------------
def hayes_wolf():
    import sympy as sp
    x, y = sp.symbols('x y')
    mu, de = sp.Rational(3, 2), sp.Rational(1, 2)
    u = lambda X, Y: sp.Rational(1, 2) - 2*X/3
    v = lambda X, Y: sp.Rational(1, 4) - 2*Y/3
    PX, PY = x**2 + y/2, x/2
    lhs = (u(PX, PY), v(PX, PY))
    U, Vv = u(x, y), v(x, y)
    rhs = (mu*U*(1 - U) + de*Vv, de*U)
    ok = all(sp.expand(a - b) == 0 for a, b in zip(lhs, rhs))
    inside = (0 < de < 1) and (1 - de**2 < mu < 3*(1 - de**2))
    report('Sec. 5.1', 'P is conjugate by (u, v) = (1/2 - 2x/3, '
           '1/4 - 2y/3) to (mu u(1-u) + delta v, delta u), mu = 3/2, '
           'delta = 1/2, in the region H_{1,1} of Hayes-Wolf', 'yes',
           'identity: %s; in H_{1,1}: %s' % (ok, inside))


# ------------------------------------------------------------------
# Section 4: the toy map R and its square root P_R.
# ------------------------------------------------------------------
def toy_model():
    import sympy as sp
    import model as T
    report('Secs. 2.2, 4.1', 'kappa, m, n', '0.72368, 0.38183, 4.44736',
           '%.5f, %.5f, %.5f' % (T.kappa, T.m, T.n))
    a, b, t = 0.3, -0.7, 0.9
    a1, b1 = T.phi(a, b, t)
    lin = np.array(T.K_toy(a1, b1)) - np.exp(-t)*np.array(T.K_toy(a, b))
    report('Lemma 4.1', 'K_toy o phi^t = e^{-t} K_toy', '0',
           '%.1e' % abs(lin).max())
    report('App. A.3', 'beta = chi(0)',
           '9 alpha (alpha - 1)/40 = 1.7112',
           '%.5f' % T.beta)
    report('App. A.3', 'h(a) and its jet at 1', 'h ~ 1.35754 a - 1.19697 '
           'a^2 + 0.92711 a^3 - 0.41805 a^4 + 0.08038 a^5; h\'(1) = '
           '9(8 alpha + 1)/520, h\'\'(1) = -27(16 alpha + 5)/6500',
           'coeffs %s; h\'(1) = %s, h\'\'(1) = %s, h\'\'\'(1) = %.6f' % (
               np.round(T.HC, 5), sp.nsimplify(sp.radsimp(T.H_JET[0])),
               sp.radsimp(2*T.H_JET[1]), float(6*T.H_JET[2])))
    al = T.alpha
    report('App. A.3', 'closed forms of h\'(1), h\'\'(1)',
           '%.8f, %.8f' % (9*(8*al + 1)/520, -27*(16*al + 5)/6500),
           '%.8f, %.8f' % (float(T.H_JET[0]), float(2*T.H_JET[1])))
    q = (0.75, 0.375)
    JR, JPR = T.jacobian(T.R, *q), T.jacobian(T.P_R, *q)
    report('Prop. 4.2', 'DR(q) = DQ(q), DP_R(q) = DP(q)',
           '[[5/2, 3/4], [3/4, 1/4]], [[3/2, 1/2], [1/2, 0]]',
           '%s, %s' % (np.round(JR, 7).tolist(), np.round(JPR, 7).tolist()))
    J0 = T.jacobian(T.P_R, 0.0, 0.0)
    w, vec = np.linalg.eig(J0)
    sl = [vec[1, i]/vec[0, i] for i in range(2)]
    report('App. A.3', 'DP_R(0): eigenvalues +-1/2, eigenvector slopes 1 '
           'and chi\'(0) = alpha(2 alpha - 7)/5 = -0.26',
           '%.5f' % (al*(2*al - 7)/5),
           'eigenvalues %s, slopes %s' % (np.round(w, 7), np.round(sl, 5)))
    p = (0.31, -0.42)
    r2 = np.array(T.P_R(*T.P_R(*p))) - np.array(T.R(*p))
    kr = np.array(T.K_R(*T.R(*p))) - np.array(T.K_R(*p))/4
    report('Prop. 4.2', 'P_R^2 = R, K_R o R = K_R/4', '0',
           '%.1e, %.1e' % (abs(r2).max(), abs(kr).max()))
    ub = fnum.unstable_branch()
    ub = ub[(ub[:, 0] > 1e-3) & (ub[:, 0] < 0.75)]
    aa = np.linspace(0, 1, 200001)
    Ux, Uy = T.Psi(aa, 0*aa)
    o = np.argsort(Ux)
    dy = np.interp(ub[:, 0], Ux[o], Uy[o]) - ub[:, 1]
    i = np.argmax(abs(dy))
    report('Sec. 4.2', 'the branches of Q and R differ in y by at most',
           '0.0036, at x ~ 0.26', '%.4f at x = %.3f' % (abs(dy[i]),
                                                       ub[i, 0]))


def toy_taylor_at_0(N=4):
    """Taylor series of R at 0, from R = Psi o H_toy(K_toy/4) o Psi^{-1}
    in truncated power series."""
    import sympy as sp
    import model as T
    x, y, a = sp.symbols('x y a')
    m, n = sp.Float(T.m, 30), sp.Float(T.n, 30)
    k = sp.series(a*sp.exp(-m*a)*(1 - a)**(-(1 + m)), a, 0, N + 1).removeO()
    lE = (n - 1)*(m*a + (1 + m)/2*sp.log(1 - a) + (m - 1)/4*sp.log(1 + a**2)
                  + (1 - m)/2*sp.atan(a))
    E = sp.series(sp.exp(lE), a, 0, N + 1).removeO()
    Ei = sp.series(sp.exp(-lE), a, 0, N + 1).removeO()
    vv = sp.symbols('vv')
    w = vv
    for _ in range(N + 1):                          # reversion of k
        w = sp.expand(vv - (k.subs(a, w) - w))
        w = sum(w.coeff(vv, i)*vv**i for i in range(N + 1))
    a1 = sp.expand(w.subs(vv, k/4))
    a1 = sum(a1.coeff(a, i)*a**i for i in range(N + 1))
    ratio = sp.expand(E*Ei.subs(a, a1)/4)
    ratio = sum(ratio.coeff(a, i)*a**i for i in range(N))

    def tr(ex):
        p = sp.Poly(sp.expand(ex), x, y)
        return sum(c*x**i*y**j for (i, j), c in p.terms() if i + j <= N)
    h = lambda s: sum(sp.Float(T.HC[i], 30)*s**(i + 1) for i in range(5))
    c1, c2 = (sp.Float(v, 30) for v in T.chi_c)
    chi = lambda s: sp.Rational(3, 8) + c1*(s - sp.Rational(3, 4)) + \
        c2*(s - sp.Rational(3, 4))**2
    beta = sp.Float(T.beta, 30)
    A = tr(1 + (y - chi(x))/beta)                   # Psi^{-1}
    B = tr(x - h(A))
    A1 = tr(a1.subs(a, A))
    B1 = tr(B*ratio.subs(a, A))
    X1 = tr(h(A1) + B1)
    Y1 = tr(chi(X1) + beta*(A1 - 1))
    big = {(1, 0, 0): '1/4', (0, 2, 0): '0.164', (3, 0, 0): '0.165',
           (2, 1, 0): '0.611', (4, 0, 0): '0.565', (0, 1, 1): '1/4',
           (2, 0, 1): '0.385', (2, 1, 1): '0.212'}
    got, rest = [], []
    for comp, P_ in enumerate((X1, Y1)):
        for (i, j), c in sp.Poly(P_, x, y).terms():
            if (i, j, comp) in big:
                got.append('%s: %.4f' % ((i, j, comp), float(c)))
            elif i + j <= 3 and abs(float(c)) > 1e-12:
                rest.append(float(c))
    report('App. A.3', 'Taylor series of R at 0: displayed terms',
           ', '.join('%s: %s' % kv for kv in big.items()), '; '.join(got))
    report('App. A.3', 'other terms of degree <= 3', 'nine, of absolute '
           'value < 0.1', '%d, of absolute value <= %.4f'
           % (len(rest), max(abs(v) for v in rest)))

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--recompute', action='store_true',
                   help='recompute the caches in cache/')
    args = p.parse_args()
    t0 = time.time()
    taylor()
    real_ends()
    real_segment()
    supremum()
    orbit_of_085()
    zeros(common.s_grid())
    D = edges_and_periods(args.recompute)
    edge_slopes(D)
    zero_curve_rate(D)
    curves(D, args.recompute)
    complex_profile(D)
    graph_of_branch()
    bounds_on_xi()
    shape_of_xi()
    elementary_amplitude_checks()
    size_of_xi()
    flow_lines_cross_branch()
    accuracy_and_identities()
    tips = real_basin(D)
    left_arm(*tips)
    invariant_manifolds()
    saddle_nonresonance()
    hayes_wolf()
    toy_model()
    toy_taylor_at_0()
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
