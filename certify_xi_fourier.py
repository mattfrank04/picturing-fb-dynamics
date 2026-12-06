"""Certificate for Proposition 6.6 (Appendix B): bounds on xi using a sector
majorant, one complex evaluation and Fourier estimates.

It certifies, with integers and exact fractions only,

  (a) 1.09e-4 < -xi_- < 1.6e-4, and so 1.09e-4 < xi_+ < 1.61e-4;
  (b) xi has exactly one maximum and one minimum in each period of
      length 1, both nondegenerate,

so that the minimal period of xi is 1 (Corollary 6.7).  Run
(without -O, as the assertions are the certificate):

    python certify_xi_fourier.py

Notation.  lam_u = lambda_u = (3 + sqrt 13)/4.  The unstable manifold of
q is psi(t) = (x(t), x(t/lam_u)/2), x(t) = 3/4 - t + sum_{j>=2} c_j t^j,
with |c_j| <= 1 (Appendix B), and u(t), v(t) = K(psi(t)).  The
recurrence (u, v) <- (v + 2^{1-n} u^2, u), n = 0, 1, ..., takes psi(t)
to 2^n P^n(psi(t)), whose even terms converge to K(psi(t)).

1. A majorant.  For |arg t| <= 4/3 and 6e-4 <= |t| <= 3e-3,
   |x(t)| <= 3/4 - |t|/5 + 2|t|^2 < 0.7499.  The same recurrence on
   moduli, started at (0.7499, 0.7499/2), bounds the moduli of the
   iterates on the annular sector t0 <= |t| <= lam_u^2 t0,
   t0 = |t*|, t* = (5 + 2i)/5000, where |t| and |t/lam_u| lie in that
   range.  If after k = 30 steps the moduli are at most delta, and
   delta + eps < ell with eps = 4 ell^2 / 2^k, they stay below ell.
   So psi(t) lies in the basin and |u(t)| <= ell = 130000 there; by
   u(lam_u^2 t) = u(t)/4, u is holomorphic on the whole punctured sector.

2. A complex evaluation.  For |t| <= 1/900, x(t) is its quadratic
   Taylor polynomial up to 1/(899 * 900^2).  Thirty steps at t* in
   rectangular complex intervals, and the tail bound eps with ell = 5200,
   give 3.2 < |v - u| < 3.9 and 5101 < |v + u|/2 < 5102 at t*.

3. Fourier estimates (fourier_checks): iota(s) = 2^s u(t0 lam_u^s) has
   period 2 and |iota| <= mu = 520000 on |Im s| <= 4/(3 log lam_u), and
   Delta(s) = iota(s+1) - iota(s) = 2^s (v - u)(t0 lam_u^s) has only odd
   harmonics.  So Delta = c_star cos(pi s + varphi) + zeta with
   c_star = 4|iota_hat(1)| and |zeta| < 4e-5 for real s. The value at
   s = i w, t* = t0 lam_u^{iw}, gives 0.56 < c_star < 0.8; the even
   part of iota gives 5090 < iota < 5120 for real s. As
   xi(log_4 u) = Delta/iota, these give (a).

4. Critical points.  Primes denote derivatives with respect to pi s.
   The differentiated Fourier bounds give |zeta'| < 0.0002,
   |zeta''| < 0.0004, |iota'| < 0.6 and |iota''| < 0.7.  For
   h = Delta' iota - Delta iota', they imply
   |h/iota + c_star sin(pi s + varphi)| < 0.001 and
   |h'/iota + c_star cos(pi s + varphi)| < 0.001. The sign argument in
   Proposition 6.6 then gives exactly two simple zeros of h per
   period of length 2 in s.  The change to theta = log_4 u has
   negative derivative, and theta(s+2) = theta(s)-1, giving (b).
"""
from fractions import Fraction as Q
from math import isqrt

S = 10**10              # interval endpoints are integers over S
k = 30                  # steps of the recurrence (even)
if not __debug__:
    raise RuntimeError('Run without -O: the assertions are the '
                       'certificate.')
assert k % 2 == 0


# Real intervals: pairs (l, r) standing for [l/S, r/S].
def rat(a, b=1):
    return a*S//b, -(-a*S//b)


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def sub(a, b):
    return a[0] - b[1], a[1] - b[0]


def mul(a, b):
    p = [x*y for x in a for y in b]
    return min(p)//S, -(-max(p)//S)


def div(a, b):
    assert b[0] > 0
    p = [(x*S, y) for x in a for y in b]
    return min(x//y for x, y in p), max(-(-x//y) for x, y in p)


def sq(a):
    lo = 0 if a[0] <= 0 <= a[1] else min(x*x for x in a)
    return lo//S, -(-max(x*x for x in a)//S)


def sqrt(a):
    assert a[0] >= 0
    return isqrt(a[0]*S), isqrt(a[1]*S) + 1


# Rectangular complex intervals: pairs of real intervals.
def real(a):
    return a, rat(0)


def cadd(a, b):
    return add(a[0], b[0]), add(a[1], b[1])


def csub(a, b):
    return sub(a[0], b[0]), sub(a[1], b[1])


def scale(a, b):
    return mul(a[0], b), mul(a[1], b)


def csq(a):
    x, y = a
    return sub(sq(x), sq(y)), mul(rat(2), mul(x, y))


def modulus(a):
    return sqrt(add(sq(a[0]), sq(a[1])))


def enlarge(a, e):
    return tuple(add(x, (-e, e)) for x in a)


def iterate(u, v):
    """k steps of (u, v) <- (v + 2^{1-n} u^2, u)."""
    for n in range(k):
        u, v = cadd(v, scale(csq(u), rat(2, 2**n))), u
    return u, v


def tail(u, v, ell):
    """eps = 4 ell^2 / 2^k, after checking the modulus bound."""
    delta = max(modulus(u)[1], modulus(v)[1])
    eps = rat(4*ell*ell, 2**k)[1]
    assert delta + eps < ell*S
    return eps


def show(name, a):
    def fmt(x):
        sign = '-' if x < 0 else ''
        x = abs(x)
        return '%s%d.%0*d' % (sign, x//S, len(str(S)) - 1, x % S)
    print('%s: [%s, %s]' % (name, fmt(a[0]), fmt(a[1])))


def atan_bounds(x, n=20):
    """Alternating Taylor series, 0 < x < 1, n even."""
    assert 0 < x < 1 and n % 2 == 0
    a = sum((-1)**k*x**(2*k + 1)/(2*k + 1) for k in range(n))
    return a, a + x**(2*n + 1)/(2*n + 1)


def log_bounds(x, n=100):
    """log x, x >= 1, by the positive series in z = (x - 1)/(x + 1)."""
    assert x >= 1
    z = (x - 1)/(x + 1)
    a = 2*sum(z**(2*k + 1)/(2*k + 1) for k in range(n))
    return a, a + 2*z**(2*n + 1)/((2*n + 1)*(1 - z*z))


def fourier_checks(lam_u):
    """The inequalities of steps 3 and 4 and of the sector, in fractions."""
    a, b = atan_bounds(Q(1, 5))           # Machin's formula for pi
    c, d = atan_bounds(Q(1, 239))
    pi_lo, pi_hi = 16*a - 4*d, 16*b - 4*c
    ll = log_bounds(Q(lam_u[0], S))[0]      # log lam_u
    lh = log_bounds(Q(lam_u[1], S))[1]
    # nu = exp(-4 pi/(3 log lam_u)) < 1/4000
    assert 4*pi_lo/(3*lh) > log_bounds(Q(4))[1] + 3*log_bounds(Q(10))[1]
    # w = atan(2/5)/log lam_u has 10 < e^{pi w} < 11
    a, b = atan_bounds(Q(2, 5))
    assert pi_lo*a/lh > log_bounds(Q(10))[1]
    assert pi_hi*b/ll < log_bounds(Q(11))[0]
    # cos(4/3) > 1/5, from the alternating series cut after a minus
    x = Q(4, 3)
    assert 1 - x*x/2 + x**4/24 - x**6/720 > Q(1, 5)
    # the radii of the annular sector, and the majorant of |x(t)|
    r = modulus((rat(1, 1000), rat(1, 2500)))
    assert div(r, lam_u)[0] >= rat(6, 10000)[1]
    assert mul(r, sq(lam_u))[1] <= rat(3, 1000)[0]
    for r in (Q(6, 10000), Q(3, 1000)):    # convex in r
        assert Q(3, 4) - r/5 + 2*r*r < Q(7499, 10000)
    mu, nu = 520000, Q(1, 4000)           # upper bound for nu
    nu_star = 11*nu                      # upper bound for nu_*
    assert 4*mu*nu**3/(1 - nu*nu) < Q(4, 100000)  # |zeta| on R
    assert 4*mu*nu_star**3/(1 - nu_star**2) < Q(5, 100)  # |zeta(iw)|
    assert 2*mu*nu_star**2/(1 - nu_star**2) < 8
    # sinh(pi w) > 4.95 and cosh(pi w) < 5.55 give bounds on c_star.
    assert (10 - Q(1, 10))/2 == Q(495, 100)
    assert (11 + Q(1, 11))/2 < Q(555, 100)
    assert Q(56, 100) < (Q(32, 10) - Q(5, 100))/Q(555, 100)
    assert (Q(39, 10) + Q(5, 100))/Q(495, 100) < Q(8, 10)
    # 5093 < iota_hat(0) < 5110 and |iota - iota_hat(0)| < 1/2.
    assert 2*mu*nu**2/(1 - nu) < Q(7, 100)
    assert Q(8, 10)/2 + Q(7, 100) < Q(1, 2)
    assert 5093 - Q(1, 2) > 5090 and 5110 + Q(1, 2) < 5120
    # (a): bounds on the extrema, using reciprocity.
    assert Q(109, 10**6) < (Q(56, 100) - Q(4, 100000))/5120
    upper = Q(16, 100000)
    assert (Q(8, 10) + Q(4, 100000))/5090 < upper
    assert upper/(1 - upper) < Q(161, 10**6)

    # (b): derivatives with respect to pi s.  For a starting index j,
    # sum_{n>=j} n nu^n and sum_{n>=j} n^2 nu^n are obtained
    # by applying nu*d/dnu once and twice to nu^j/(1-nu).
    # Here the starting index is 3 for zeta and 2 for iota.
    def sum1(j):
        return nu**j*(j/(1-nu) + nu/(1-nu)**2)

    def sum2(j):
        return nu**j*(j*j/(1-nu) + 2*j*nu/(1-nu)**2
                      + nu*(1+nu)/(1-nu)**3)

    assert 4*mu*sum1(3) < Q(2, 10000)      # |zeta'|
    assert 4*mu*sum2(3) < Q(4, 10000)      # |zeta''|
    assert Q(8, 10)/2 + 2*mu*sum1(2) < Q(6, 10)  # |iota'|
    assert Q(8, 10)/2 + 2*mu*sum2(2) < Q(7, 10)  # |iota''|
    # h = Delta' iota - Delta iota'; h' = Delta'' iota - Delta iota''.
    assert Q(8, 10) + Q(4, 100000) < Q(801, 1000)  # |Delta|
    assert Q(2, 10000) + Q(801, 1000)*Q(6, 10)/5090 < Q(1, 1000)
    assert Q(4, 10000) + Q(801, 1000)*Q(7, 10)/5090 < Q(1, 1000)
    # The sign tests for h and h' use sin(pi/6) = 1/2 and
    # cos(pi/6) > 1/2.  Both dominate the error after multiplication
    # by c_star > 0.56.
    assert Q(56, 100)/2 > Q(1, 1000)
    # theta' = -1/(2*pi) + iota'/(iota*log(4)) < 0.
    assert Q(6, 10)/(5090*log_bounds(Q(4))[0]) < 1/(2*pi_hi)


def main():
    lam_u = div(add(rat(3), sqrt(rat(13))), rat(4))
    lam_u2 = sq(lam_u)
    assert sub(lam_u2, lam_u)[0] > S    # lam_u(lam_u - 1) > 1
    bracket = sub(sub(lam_u2, rat(3, 2)), div(rat(1, 4), lam_u2))
    assert bracket[0] > S                               # exceeds 1
    c2 = div(rat(1), bracket)
    eps_init = rat(1, 899*900**2)[1]
    t = rat(1, 1000), rat(1, 2500)                      # t* = (5 + 2i)/5000
    assert modulus(t)[1] <= rat(1, 900)[0]

    def x(z):
        return enlarge(cadd(csub(real(rat(3, 4)), z), scale(csq(z), c2)),
                       eps_init)
    # 1. The majorant on the annular sector.
    u, v = iterate(real(rat(7499, 10000)), real(rat(7499, 20000)))
    show('majorant |u|', modulus(u))
    show('majorant |v|', modulus(v))
    tail(u, v, 130000)
    # 2. The complex evaluation at t*.
    u, v = iterate(x(t), scale(x(scale(t, div(rat(1), lam_u))), rat(1, 2)))
    d = modulus(csub(v, u))
    g = modulus(scale(cadd(u, v), rat(1, 2)))
    eps = tail(u, v, 5200)
    assert eps < rat(101, 1000)[0]
    d = add(d, (-2*eps, 2*eps))
    g = add(g, (-eps, eps))
    show('|v - u| at t*', d)
    show('|v + u|/2 at t*', g)
    assert d[0] > rat(32, 10)[1] and d[1] < rat(39, 10)[0]
    assert g[0] > 5101*S and g[1] < 5102*S
    # 3 and 4. The Fourier estimates and critical-point bounds.
    fourier_checks(lam_u)
    print('certified: 1.09e-4 < -xi_- < 1.6e-4, 1.09e-4 < xi_+ < 1.61e-4,'
          '\nexactly one maximum and one minimum per period of length 1,'
          '\nboth nondegenerate; minimal period 1.')


if __name__ == '__main__':
    main()
