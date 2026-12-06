"""An independent check of Proposition 6.6, in integer arithmetic, by
monotonicity alone: no derivatives and no complex values.  The paper
relies on certify_xi_fourier.py (Appendix B); this check gives sharper
bounds.  It certifies three facts about the profile xi of the branch U:

  (a) xi < 0 on an interval of theta = log_4 u longer than 1/3;
  (b) xi_- < -1.30731e-4, so xi_+ > 1.30731e-4 as well;
  (c) xi_- > -1.308e-4, so 1 + xi > 1 - 1.308e-4 on a whole period.

The minimal period also follows independently from (a) and Proposition
6.2. Indeed, if the minimal period is 1/k with k even, xi has period
1/2. The increasing map F(theta) = theta - 1/2 + log_4(1 + xi(theta))
satisfies F(F(theta)) = theta - 1 and F(theta + 1/2) = F(theta) + 1/2.
Thus F + 1/2 is an increasing involution of R, necessarily the identity,
which would give xi = 0. So k is odd. If k >= 3, (a) forces xi to be
negative everywhere, contrary to the reciprocal-slope relation.
This is an alternative to the proof of Corollary 6.7 in the paper. Run
(about a minute and a half; (a) and (b) take a second):

    python certify_xi_integer.py

Every number is an integer.  An interval [l/S, r/S] is stored as the
pair (l, r) with S = 10^45, and products and quotients are rounded
outward by floor and ceiling division.  No floating point is used.

1. The point psi(t).  The unstable manifold of q is parametrized by
   psi(t) = (x(t), x(t/lam)/2), lam = lambda_u = (3 + sqrt 13)/4,
   with x(t) = sum c_n t^n, c_0 = 3/4, c_1 = -1, and, for n >= 2,
       c_n (lam^n - 3/2 - lam^{-n}/4) = sum_{j=1}^{n-1} c_j c_{n-j}.
   The bracket exceeds n - 1 (it exceeds 1 at n = 2 and grows by more
   than 1 at each step, as lam(lam - 1) > 1), so |c_n| <= 1 by
   induction, and for 0 <= t <= 1/500 the terms of degree above 12
   add at most 1/(499 * 500^12).  sqrt 13 is bracketed by an integer
   square root.  psi(t) lies on U for t > 0.

2. The point K(psi(t)).  (A_n, B_n) = 2^n P^n(psi(t)) satisfies
       A_{n+1} = B_n + 2^{1-n} A_n^2,   B_{n+1} = A_n,
   and K = lim (A_{2m}, B_{2m}) (Theorem 2.1).  The even terms are
   nondecreasing: A_{n+2} = A_n + 2^{-n} A_{n+1}^2 and
   B_{n+2} = B_n + 2^{1-n} A_n^2.  If after N = 64 steps both
   coordinates are positive and at most M, and E = 16 M^2 / 2^N < M,
   then all later coordinates stay below 2M, as the later increments
   sum to at most E; so K_1 lies in [A_N^-, A_N^+ + E] and K_2 in
   [B_N^-, B_N^+ + E].

3. Monotonicity.  u(t) = K_1(psi(t)) and v(t) = K_2(psi(t)) decrease
   strictly in t (Lemma 6.1 and Proposition 6.2), and
   xi(log_4 u(t)) = v(t)/u(t) - 1.  So for r <= t <= s,
       v(t)/u(t) <= v(r)/u(s)   and   v(t)/u(t) >= v(s)/u(r),
   and a test at the ends of [r, s] bounds xi on the whole of
   theta([r, s]).  Intervals that fail the test are bisected.

4. The facts.  (a) On [1.27e-3, 1.83e-3], v(r) < u(s) on every piece,
   and u(1.27e-3)^3 > 4 u(1.83e-3)^3, so the interval of theta has
   length more than 1/3.  (b) At t = 1.522e-3, 1 - v/u > 1.30731e-4.
   (c) u(7e-4) > 4 u(2e-3), so [7e-4, 2e-3] covers a whole period in
   theta, and v(s)/u(r) > 1 - 1.308e-4 on every piece.
"""
from functools import lru_cache
from math import isqrt

S = 10**45              # interval endpoints are integers over S
TU = 10**12             # parameters t are integers over TU
DEG = 12                # degree of the truncated series for x(t)
N = 64                  # steps of the recurrence


def rat(a, b=1):
    """The interval [floor(S a/b), ceil(S a/b)] / S."""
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
    q = [(x*S, y) for x in a for y in b]
    return min(n//d for n, d in q), max(-(-n//d) for n, d in q)


ROOT13 = isqrt(13*S*S)                    # sqrt 13 in [ROOT13, ROOT13+1]/S
LAM = div(add(rat(3), (ROOT13, ROOT13 + 1)), rat(4))


def _coefficients():
    powers = [rat(1)]
    for _ in range(DEG):
        powers.append(mul(powers[-1], LAM))
    br = [sub(sub(p, rat(3, 2)), div(rat(1, 4), p)) for p in powers]
    assert br[2][0] > S                         # bracket at 2 exceeds 1
    assert sub(powers[2], powers[1])[0] > S     # lam (lam - 1) > 1
    c = [rat(3, 4), rat(-1)]
    for n in range(2, DEG + 1):
        v = rat(0)
        for j in range(1, n):
            v = add(v, mul(c[j], c[n - j]))
        c.append(div(v, br[n]))
    return c


COEF = _coefficients()
TAIL = rat(1, 499*500**DEG)[1]


def x_of(t):
    """Enclosure of x(t) for an interval t in [0, 1/500]."""
    assert 0 <= t[0] <= t[1] <= S//500
    v = rat(0)
    for c in reversed(COEF):
        v = add(mul(v, t), c)
    return v[0] - TAIL, v[1] + TAIL


@lru_cache(None)
def point(i):
    """Enclosures of u = K_1(psi(t)) and v = K_2(psi(t)), t = i/TU."""
    t = rat(i, TU)
    a, b = x_of(t), div(x_of(div(t, LAM)), rat(2))
    for n in range(N):
        a, b = add(b, mul(rat(2, 2**n), mul(a, a))), a
    m = max(a[1], b[1])
    assert min(a[0], b[0]) > 0
    e = -(-(16*m*m)//(S*2**N))
    assert e < m
    return (a[0], a[1] + e), (b[0], b[1] + e)


def sweep(lo, hi, ok):
    """Cover [lo, hi] by pieces [r, s] with ok(r, s), bisecting the
    others; return the number of pieces."""
    stack, count = [(lo, hi)], 0
    while stack:
        r, s = stack.pop()
        if ok(r, s):
            count += 1
        else:
            assert s - r > 1, 'bisection failed at %d' % r
            m = (r + s)//2
            stack += [(r, m), (m, s)]
    return count


def t_units(num, den):
    return num*TU//den


def negative(r, s):
    """xi < 0 on theta([r, s]): v(r) < u(s)."""
    return point(s)[0][0] > point(r)[1][1]


def certify_negative(lo=t_units(127, 10**5), hi=t_units(183, 10**5)):
    """(a): xi < 0 on theta([lo, hi]), an interval longer than 1/3."""
    count = sweep(lo, hi, negative)
    u_lo, u_hi = point(lo)[0][0], point(hi)[0][1]
    assert u_lo**3 > 4*u_hi**3
    return count, u_lo//S, -(-u_hi//S)


def certify_lower(t=t_units(1522, 10**6), bound=130731, den=10**9):
    """(b): 1 - v/u > bound/den at t, so xi_- < -bound/den."""
    u, v = point(t)
    assert den*(u[0] - v[1]) > bound*u[0]
    return bound, den


def certify_upper(lo=t_units(7, 10**4), hi=t_units(2, 10**3),
                  bound=1308, den=10**7):
    """(c): 1 + xi > 1 - bound/den on theta([lo, hi]), a whole period."""
    assert point(lo)[0][0] > 4*point(hi)[0][1]

    def ok(r, s):
        return den*point(s)[1][0] > (den - bound)*point(r)[0][1]
    return sweep(lo, hi, ok)


def main():
    count, u_lo, u_hi = certify_negative()
    print('(a) xi < 0 on %d pieces; u decreases from more than %d to'
          ' less than %d, a factor above 4^(1/3)' % (count, u_lo, u_hi))
    print('    so the minimal period of xi is 1 '
          '(independent argument in docstring)')
    certify_lower()
    print('(b) xi_- < -1.30731e-4, so xi_+ > 1.30731e-4')
    count = certify_upper()
    print('(c) 1 + xi > 1 - 1.308e-4 on a whole period (%d pieces),'
          ' so xi_- > -1.308e-4' % count)
    print('certified')


if __name__ == '__main__':
    main()
