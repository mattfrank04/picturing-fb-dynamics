"""Independent interval-arithmetic check of Proposition 6.6 and the
sharper extrema stated after it: in each period, xi has exactly two
critical points, a nondegenerate minimum and a nondegenerate maximum,
and its extreme values xi_- and xi_+ lie in the printed intervals.
The proof in the paper relies instead on certify_xi_fourier.py.

    python certify_shape.py        (a few seconds)

The paper does not describe this computation.  All arithmetic is
on intervals of integers in units of 10^-65 (SCALE), rounded outward.

1. With lambda_u = (3 + sqrt 13)/4, the curve phi(t) = (x(t),
   x(t/lambda_u)/2), x(t) = 3/4 - t + sum_{j>=2} a_j t^j, satisfies
   P(phi(t)) = phi(lambda_u t) when
   a_j (lambda_u^j - 3/2 - lambda_u^-j/4) = sum_{i=1}^{j-1} a_i a_{j-i}.
   The bracket is at least j - 1, so |a_j| <= 1 by induction.
2. Write J(t) = xi(theta(t)) = K_2(phi(t))/K_1(phi(t)) - 1.  As
   K o P = M o K, J(lambda_u t) = 1/(1 + J(t)) - 1, so P carries
   critical points of J to critical points, minima to maxima, and it
   suffices to show that J has exactly one critical point, a
   nondegenerate minimum, on half a period, [t_0, lambda_u t_0] with
   t_0 = 0.001.
3. That interval is covered by two discs |t - c| <= r, r = 3.3e-4,
   with centres c = 0.001163 and 0.00149, as |t - c| <= r/2.  On each,
   the Taylor coefficients in w = (t - c)/r of degrees 0..50 are carried
   through (u_n, v_n) = 2^n P^n(phi(t)),
       u_{n+1} = v_n + 2^(1-n) u_n^2,   v_{n+1} = u_n,
   for 80 steps.  Bounds e_u, e_v on the variation of u_n and v_n on
   the disc start at r/(1 - 0.002)^2 < 3.32e-4 and are updated by
   (e_u, e_v) -> (e_v + 2^(1-n) (2 |u_n(c)| e_u + e_u^2), e_u).  The
   terms of x(t) of degree above 30 are at most 0.002^31/(1 - 0.002)
   < 10^-65 on the disc, as is their contribution to each coefficient.
   If T bounds |u_80|, |v_80| on the disc, the later increments sum to
   at most E = 2^-78 (2T)^2 <= 2T/3, so the coefficients of
   K(phi(t)) = lim (u_{2m}, v_{2m}) are known to within E (Cauchy).
4. J is analytic and bounded on each disc; on |w| <= 1/2 its first
   and second derivatives are enclosed on 200 subintervals by Horner's
   rule plus Cauchy bounds for the omitted terms: if |J| <= C on
   |w| <= 1, the omitted terms of J, J' and J'' on |w| <= 1/2 are at
   most C 2^-50, 3 C 51 2^-50 and 3 C 51 50 2^-49.  The first derivative
   is negative on the first disc and changes sign once on the second,
   where the second derivative is positive.  Refining that subinterval
   encloses the minimum xi_-, and (1 + xi_+)(1 + xi_-) = 1 gives xi_+.
"""
from math import isqrt, comb

SCALE = 10**65
ZERO, ONE = (0, 0), (SCALE, SCALE)
DEG = 50                        # degree of the Taylor polynomials in w
NA = 30                         # degree of the truncation of x(t)
STEPS = 80                      # iterations of P
PIECES = 200                    # subintervals of |w| <= 1/2
REFINE = 512                    # pieces of the subinterval of the minimum
DISCS = ((1163, 1000000), (149, 100000))     # centres c
R = (33, 100000)                # radius r = 3.3e-4


# ---------------------------------------------------- interval arithmetic
def rat(p, q=1):
    """Smallest interval of integers (units of 1/SCALE) containing p/q."""
    return p*SCALE//q, -(-p*SCALE//q)


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def neg(a):
    return -a[1], -a[0]


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    p = [i*j for i in a for j in b]
    return min(p)//SCALE, -(-max(p)//SCALE)


def div(a, b):
    assert b[0] > 0 or b[1] < 0, 'division by an interval containing 0'
    if b[1] < 0:
        return div(neg(a), neg(b))
    return (min(i*SCALE//j for i in a for j in b),
            max(-(-i*SCALE//j) for i in a for j in b))


def times(a, n):
    return (a[0]*n, a[1]*n) if n >= 0 else (a[1]*n, a[0]*n)


def absup(a):
    return max(abs(a[0]), abs(a[1]))


def upmul(a, b):
    """Upper bound for a b/SCALE, for nonnegative integers a, b."""
    return -(-a*b//SCALE)


def widen(a, e):
    return a[0] - e, a[1] + e


def power(a, n):
    v = ONE
    for _ in range(n):
        v = mul(v, a)
    return v


def as_float(a):
    return a[0]/SCALE, a[1]/SCALE


# ------------------------------------------------- the parametrization phi
ROOT13 = isqrt(13*SCALE*SCALE)
LAM_U = div(add(rat(3), (ROOT13, ROOT13 + 1)), rat(4))
assert rat(165, 100)[1] < LAM_U[0] and LAM_U[1] < rat(166, 100)[0]


def x_coefficients():
    """3/4, a_1 = -1, a_2, ..., a_NA, with the checks of step 1."""
    a = [rat(3, 4), rat(-1)]
    for j in range(2, NA + 1):
        s = ZERO
        for i in range(1, j):
            s = add(s, mul(a[i], a[j - i]))
        den = sub(sub(power(LAM_U, j), rat(3, 2)),
                  div(rat(1, 4), power(LAM_U, j)))
        assert den[0] >= rat(j - 1)[1]
        a.append(div(s, den))
        assert absup(a[-1]) <= SCALE
    return a


A_X = x_coefficients()
# Coefficients of the second coordinate x(t/lambda_u)/2 of phi.
A_Y = [div(c, times(power(LAM_U, i), 2)) for i, c in enumerate(A_X)]
RAD = rat(*R)
HALF = rat(1, 2)                # the part |w| <= 1/2 of the disc used


def initial(coeffs, t):
    """Taylor coefficients in w of sum_i coeffs_i t^i at t = c + r w,
    widened by 1 unit for the omitted terms of degree > NA, which are
    at most 0.002^31/(1 - 0.002) < 10^-65 on the disc."""
    tp = [power(t, i) for i in range(NA + 1)]
    rp = [power(RAD, j) for j in range(DEG + 1)]
    out = []
    for j in range(DEG + 1):
        v = ZERO
        for i in range(j, NA + 1):
            v = add(v, times(mul(coeffs[i], tp[i - j]), comb(i, j)))
        out.append(widen(mul(v, rp[j]), 1))
    return out


def square(A):
    """Truncated square of a Taylor polynomial."""
    out = []
    for k in range(DEG + 1):
        z = ZERO
        for j in range((k + 1)//2):
            z = add(z, times(mul(A[j], A[k - j]), 2))
        if k % 2 == 0:
            z = add(z, mul(A[k//2], A[k//2]))
        out.append(z)
    return out


def horner(A, w):
    z = ZERO
    for c in reversed(A):
        z = add(mul(z, w), c)
    return z


def j_series(c):
    """Taylor coefficients in w of J(c + r w), degrees 0..DEG, as
    intervals, and a bound C for |J| on the disc |w| <= 1."""
    assert c[1] + RAD[1] < rat(2, 1000)[0]
    U, V = initial(A_X, c), initial(A_Y, c)
    # Bounds on |u - u(c)|, |v - v(c)| on the disc: r/(1 - 0.002)^2,
    # as |x'(t)| <= 1/(1 - |t|)^2 for |t| < 1.
    ru = rv = upmul(RAD[1], rat(1000000, 996004)[1]) + 1
    for n in range(STEPS):
        h = rat(2, 2**n)
        ru_new = rv + upmul(h[1], upmul(2*absup(U[0]), ru)
                            + upmul(ru, ru))
        ru, rv = ru_new, ru
        U, V = [add(v, mul(h, s)) for v, s in zip(V, square(U))], U
    # STEPS is even, so (U, V) approximates K(phi(t)) without a swap.
    assert STEPS % 2 == 0
    T = max(absup(U[0]) + ru, absup(V[0]) + rv)
    assert T < 10**4*SCALE               # T < 10^4
    E = upmul(rat(4, 2**STEPS)[1], upmul(2*T, 2*T))
    assert 3*E <= 2*T                    # E <= 2T/3
    k1_lo = U[0][0] - ru - E             # |K_1| >= k1_lo on the disc
    k2_hi = absup(V[0]) + rv + E         # |K_2| <= k2_hi on the disc
    assert k1_lo > 0
    C = div((k2_hi, k2_hi), (k1_lo, k1_lo))[1] + SCALE
    U = [widen(x, E) for x in U]
    V = [widen(x, E) for x in V]
    Q = []
    for k in range(DEG + 1):
        v = V[k]
        for j in range(k):
            v = sub(v, mul(Q[j], U[k - j]))
        Q.append(div(v, U[0]))
    Q[0] = sub(Q[0], ONE)
    return Q, C


def derivative(Q, m):
    """Coefficients of the m-th derivative in w."""
    out = Q
    for _ in range(m):
        out = [times(out[j], j) for j in range(1, len(out))]
    return out


def tails(C):
    """Cauchy bounds on |w| <= 1/2 for the omitted terms of degree
    > DEG of J, J' and J'' (in w), when |J| <= C on |w| <= 1:
    C 2^-DEG, 3 C (DEG+1) 2^-DEG and 3 C (DEG+1) DEG 2^(1-DEG)."""
    e0 = upmul(C, rat(1, 2**DEG)[1])
    e1 = upmul(C, rat(3*(DEG + 1), 2**DEG)[1])
    e2 = upmul(C, rat(3*(DEG + 1)*DEG, 2**(DEG - 1))[1])
    return e0, e1, e2


def piece(k, n, lo, width):
    """The k-th of n equal subintervals of [lo, lo + n width]."""
    a = add(lo, times(width, k))
    b = add(a, width)
    return a[0], b[1]


def sign(z):
    return '+' if z[0] > 0 else '-' if z[1] < 0 else '?'


def disc_signs(c):
    """Signs of J' on the PIECES subintervals of |w| <= 1/2, and the
    series data, for the disc with centre c."""
    Q, C = j_series(c)
    e0, e1, e2 = tails(C)
    D1, D2 = derivative(Q, 1), derivative(Q, 2)
    width = div(rat(1), rat(PIECES))
    lo = neg(HALF)
    signs = [sign(widen(horner(D1, piece(k, PIECES, lo, width)), e1))
             for k in range(PIECES)]
    return signs, (Q, D1, D2, e0, e1, e2, lo, width)


def minimum(data, ks):
    """Enclosure of the minimum of J over the pieces ks, which contain
    a unique critical point: the least value at the centres of REFINE
    subpieces bounds it above, and the mean value form below."""
    Q, D1, _, e0, e1, _, lo, width = data
    a0 = piece(ks[0], PIECES, lo, width)[0]
    fine = div(times(width, len(ks)), rat(REFINE))
    half = upmul(absup(fine), SCALE//2)
    lo_min = hi_min = None
    for k in range(REFINE):
        a, b = piece(k, REFINE, (a0, a0), fine)
        mid = ((a + b)//2, (a + b + 1)//2)
        val = widen(horner(Q, mid), e0)
        slope = widen(horner(D1, (a, b)), e1)
        low = val[0] - upmul(absup(slope), half)
        lo_min = low if lo_min is None else min(lo_min, low)
        hi_min = val[1] if hi_min is None else min(hi_min, val[1])
    return lo_min, hi_min


def certify():
    """Return the signs of J' on the two discs, the subintervals where
    J' changes sign, and enclosures of xi_- and xi_+."""
    # The two discs cover [t_0, lambda_u t_0] with |w| <= 1/2.
    c1, c2 = (rat(*d) for d in DISCS)
    assert sub(c1, mul(HALF, RAD))[1] <= rat(1, 1000)[0]
    assert add(c1, mul(HALF, RAD))[0] >= sub(c2, mul(HALF, RAD))[1]
    assert add(c2, mul(HALF, RAD))[0] >= mul(LAM_U, rat(1, 1000))[1]
    s1, _ = disc_signs(c1)
    s2, data = disc_signs(c2)
    assert set(s1) == {'-'}
    word = ''.join(s2)
    q = [k for k, x in enumerate(s2) if x == '?']
    assert q and q == list(range(q[0], q[-1] + 1))
    assert set(word[:q[0]]) == {'-'} and set(word[q[-1] + 1:]) == {'+'}
    Q, D1, D2, e0, e1, e2, lo, width = data
    span = (piece(q[0], PIECES, lo, width)[0],
            piece(q[-1], PIECES, lo, width)[1])
    second = widen(horner(D2, span), e2)
    assert second[0] > 0                 # J'' > 0: one simple minimum
    xi_min = minimum(data, q)
    # (1 + xi_+)(1 + xi_-) = 1.
    xi_max = (div(ONE, add(ONE, (xi_min[1], xi_min[1])))[0] - SCALE,
              div(ONE, add(ONE, (xi_min[0], xi_min[0])))[1] - SCALE)
    return s1, s2, q, second, xi_min, xi_max


def main():
    s1, s2, q, second, xi_min, xi_max = certify()
    print("signs of J' on the first disc:  " + ''.join(s1))
    print("signs of J' on the second disc: " + ''.join(s2))
    print("J' changes sign once, on subinterval(s) %s of the second "
          "disc, where J'' >= %.3e > 0" % (q, second[0]/SCALE))
    print('xi_- in [%.10e, %.10e]' % as_float(xi_min))
    print('xi_+ in [%.10e, %.10e]' % as_float(xi_max))
    amp = ((xi_max[0] - xi_min[1])/2/SCALE,
           (xi_max[1] - xi_min[0])/2/SCALE)
    print('amplitude (xi_+ - xi_-)/2 in [%.10e, %.10e]' % amp)


if __name__ == '__main__':
    main()
