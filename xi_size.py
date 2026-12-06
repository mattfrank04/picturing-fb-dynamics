"""The size of xi (Sections 6.1 and 8.1): its Fourier coefficients, the
fold of the complexified branch that limits them, and the amplitude of
the analogue xi_{c,2} for the maps P_{c,2}(x, y) = (x^2 + 2y/c, x/2),
c > 1, of FrI, Section 3.6 (P is the case c = 4).  Values of c are
given as strings such as '20/3', read exactly by mpf_c.

K(U) is the graph of v = u(1 + xi(log_4 u)), in linearized
coordinates (u, v).  Points of U are taken
along the unstable eigenvector of q at distance s = S0 * lu**t, pushed
toward 0 by P and pulled back by M^{-1}(x, y) = (2y, 2x); as
K(p) = p + O(|p|^2), this gives K exactly up to the stopping radius.
t -> t + 2 is one period of theta = log_4 u, so the trapezoidal rule
in t is spectrally accurate.  The same parametrization, continued to
complex t, locates the folds du/dt = 0 of the complexified branch.

    python xi_size.py           # about 20 seconds
    python xi_size.py --limit   # also gamma_d(c) as c -> 1+ (several minutes)
"""
import sys
import mpmath as mp

LOG4 = None


def _setup(dps):
    mp.mp.dps = dps
    global LOG4
    LOG4 = mp.log(4)


def mpf_c(c):
    """The parameter c as an mpf; strings 'p/q' are read exactly."""
    if isinstance(c, str) and '/' in c:
        p, q = c.split('/')
        return mp.mpf(p)/mp.mpf(q)
    return mp.mpf(c)


def k_point(t, c=4, d=2, s0=None, stop=None):
    """K(p) for the point p of U_{c,d} at parameter t (real or complex).
    For c = 4, d = 2 this is K(U) of the paper."""
    c = mpf_c(c)
    e = 1 - 1/c
    a0 = e**(1/mp.mpf(d - 1))
    lu = (d*e + mp.sqrt(d*d*e**2 + 4/c))/2
    nr = mp.sqrt(4*lu*lu + 1)
    s = -s0*lu**t
    x, y = a0 + s*2*lu/nr, a0/2 + s/nr
    n = 0
    while abs(x) + abs(y) > stop:
        x, y = x**d + 2*y/c, x/2
        n += 1
    for _ in range(n):
        x, y = 2*y, c*x/2
    return x, y


def theta_xi(t, c=4, d=2, **kw):
    """(theta, xi_{c,d}(theta)) with theta = log_c x and
    y = (sqrt c/2) x (1 + xi)."""
    x, y = k_point(t, c, d, **kw)
    c = mpf_c(c)
    return mp.log(x)/mp.log(c), 2*y/(mp.sqrt(c)*x) - 1


def fourier(N=128, nmax=18, dps=170):
    """|hat xi(n)| for n = 0..nmax, by the trapezoidal rule in t."""
    _setup(dps)
    kw = dict(s0=mp.mpf(10)**(-dps//3), stop=mp.mpf(10)**(-3*dps//4))
    h = mp.mpf(10)**(-dps//3 - 5)
    acc = [mp.mpc(0)]*(nmax + 1)
    for j in range(N):
        t = 2*mp.mpf(j)/N
        th, xi = theta_xi(t, **kw)
        dth = (theta_xi(t + h, **kw)[0] - theta_xi(t - h, **kw)[0])/(2*h)
        for n in range(nmax + 1):
            acc[n] += xi*mp.expj(-2*mp.pi*n*th)*dth
    return [abs(a*2/N) for a in acc]


def fourier_complex(N=64, nmax=6, dps=90):
    """Complex Fourier coefficients c_n, n = 0..nmax, of xi, with
    xi(theta) = sum_n c_n e^{2 pi i n theta} (c_{-n} = conj c_n)."""
    _setup(dps)
    kw = dict(s0=mp.mpf(10)**(-dps//3), stop=mp.mpf(10)**(-3*dps//4))
    h = mp.mpf(10)**(-dps//3 - 5)
    acc = [mp.mpc(0)]*(nmax + 1)
    for j in range(N):
        t = 2*mp.mpf(j)/N
        th, xi = theta_xi(t, **kw)
        dth = (theta_xi(t + h, **kw)[0] - theta_xi(t - h, **kw)[0])/(2*h)
        for n in range(nmax + 1):
            acc[n] += xi*mp.expj(-2*mp.pi*n*th)*dth
    # t runs against theta (dth < 0), so the sum carries a minus sign
    return [complex(-a*2/N) for a in acc]


def fold(t0=mp.mpc(1.33, 2.8), dps=50):
    """The fold dx/dt = 0 of the complexified branch nearest the real
    axis: returns (arg u in degrees, |Im theta|)."""
    _setup(dps)
    kw = dict(s0=mp.mpf('1e-18'), stop=mp.mpf('1e-40'))
    lx = lambda t: mp.log(k_point(t, **kw)[0])
    h = mp.mpf('1e-12')
    t = t0
    for _ in range(40):
        d1 = (lx(t + h) - lx(t - h))/(2*h)
        d2 = (lx(t + h) - 2*lx(t) + lx(t - h))/h**2
        dt = d1/d2
        t -= dt
        if abs(dt) < 1e-14:
            break
    x = k_point(t, **kw)[0]
    return mp.degrees(mp.arg(x)), abs(mp.im(mp.log(x)))/LOG4


def amplitude(c, d=2, N=48, dps=130):
    """Half the range of xi_{c,d} over N points of a period."""
    _setup(dps)
    kw = dict(s0=mp.mpf('1e-55'), stop=mp.mpf('1e-115'))
    v = [theta_xi(2*mp.mpf(j)/N, c, d, **kw)[1] for j in range(N)]
    return (max(v) - min(v))/2


def darboux(dps=60):
    """Strength of the square-root singularity at the fold:
    xi = xi_* + D (theta - theta_*)^{1/2} + ...; returns |D| and the
    Darboux factor |D|/(2 sqrt 2 pi) for
    |hat xi(n)| n^{3/2} e^{2 pi gamma n}."""
    _setup(dps)
    kw = dict(s0=mp.mpf('1e-22'), stop=mp.mpf('1e-48'))

    def th_xi(t):
        x, y = k_point(t, **kw)
        return mp.log(x)/LOG4, y/x - 1
    h = mp.mpf('1e-8')
    t = mp.mpc(1.33, 2.8)
    for _ in range(40):
        f = lambda u: th_xi(u)[0]
        d1 = (f(t + h) - f(t - h))/(2*h)
        d2 = (f(t + h) - 2*f(t) + f(t - h))/h**2
        dt = d1/d2
        t -= dt
        if abs(dt) < mp.mpf('1e-20'):
            break
    th0 = th_xi(t)[0]
    a2 = (th_xi(t + h)[0] - 2*th0 + th_xi(t - h)[0])/(2*h**2)
    b1 = (th_xi(t + h)[1] - th_xi(t - h)[1])/(2*h)
    D = abs(b1/mp.sqrt(a2))
    return D, D/(2*mp.sqrt(2)*mp.pi)


def gamma(c, d, N=16):
    """gamma_d(c) = -log(amp) log(c)/(2 pi) for xi_{c,d}, at a precision
    chosen from the conjectured size exp(-2 pi^2/((d - 1) log c))."""
    L = mp.log(mpf_c(c))
    dps = int(2*2*mp.pi**2/(d - 1)/L/mp.log(10)) + 60
    _setup(dps)
    kw = dict(s0=mp.mpf(10)**(-dps//2 + 5), stop=mp.mpf(10)**(-dps + 10))
    v = [theta_xi(2*mp.mpf(j)/N, c, d, **kw)[1] for j in range(N)]
    a = (max(v) - min(v))/2
    return a, -mp.log(a)*L/(2*mp.pi)


# Compatibility with earlier versions of the repository.
phi = gamma


def limit_fit(d, cs):
    """Fit gamma_d(c) = gamma_0 + L (a + b log L), L = log c, through three
    values of c; returns gamma_0, conjecturally pi/(d - 1)."""
    rows = [(mp.log(mpf_c(c)), gamma(c, d)[1]) for c in cs]
    A = mp.matrix([[1, L, L*mp.log(L)] for L, _ in rows])
    return mp.lu_solve(A, mp.matrix([p for _, p in rows]))[0]


def main():
    F = fourier()
    print('|hat xi(n)|, n = 0..14:')
    for n in range(15):
        print('  %2d  %s' % (n, mp.nstr(F[n], 6)))
    deg, gamma_fold = fold()
    print('fold of the complexified branch: arg u = +-%s deg, '
          '|Im theta| = %s' % (mp.nstr(abs(deg), 6), mp.nstr(gamma_fold, 7)))
    print('n^{3/2} e^{2 pi gamma n} |hat xi(n)|, n = 1..14 (about 0.17):')
    print('  ' + ' '.join(mp.nstr(F[n]*n**1.5*mp.exp(2*mp.pi*gamma_fold*n), 3)
                          for n in range(1, 15)))
    print('amplitude of xi_{c,2}:')
    for c in ('20', '20/3', '4', '20/7', '2', '20/13', '4/3', '20/17',
              '10/9'):
        a = amplitude(c)
        ph = -mp.log(a)*mp.log(mpf_c(c))/(2*mp.pi)
        print('  c = %-5s %s   gamma_2 = %s' % (c, mp.nstr(a, 5),
                                           mp.nstr(ph, 4)))
    D, fac = darboux()
    print('fold strength |D| = %s, Darboux factor %s (about 0.169)'
          % (mp.nstr(D, 6), mp.nstr(fac, 5)))
    if '--limit' in sys.argv:
        for d, cs in ((2, ('10/9', '20/19', '100/97')),
                      (3, ('4/3', '10/9', '20/19'))):
            print('d = %d: gamma_0 = %s (pi/(d - 1) = %s)'
                  % (d, mp.nstr(limit_fit(d, cs), 5),
                     mp.nstr(mp.pi/(d - 1), 5)))


if __name__ == '__main__':
    main()
