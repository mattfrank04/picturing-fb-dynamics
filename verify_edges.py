"""Independent recomputation of cache/edges.npy (about 2 minutes).

Does not use fnum: works directly from P(x,y) = (x^2 + y/2, x/2) and
M^{-1}(X,Y) = (2Y, 2X).  For real w in S, the zero of f over w is
(u, v) = M^{-1} K(w, 0) = lim M^{-(n+1)} P^n(w, 0).  For each x = 4^L
on the grid of the cache, bisection on real w gives the real zero
(u, v) of f with u = x on each edge; the script compares
y/x - 1 = v/u - 1 with the cached values, and checks f(u, v) = 0 at a
few points by the backward limit f = first coordinate of
lim P^{-n} M^n.

    python verify_edges.py
"""
import numpy as np
import mpmath as mp
import common

mp.mp.dps = 60
W_LO, W_HI = mp.mpf(common.W_LO), mp.mpf(common.W_HI)


def zero_over(w):
    a, b, n = w, mp.mpf(0), 1
    while abs(a) + abs(b) > mp.mpf(10)**-45:
        a, b = a*a + b/2, a/2
        n += 1
    for _ in range(n):
        a, b = 2*b, 2*a
    return a, b


def f_backward(x, y, n=240):
    with mp.workdps(300):
        a, b = mp.mpf(x), mp.mpf(y)
        for _ in range(n):
            a, b = b/2, a/2
        for _ in range(n):
            a, b = 2*b, 2*a - 8*b*b
        return a


def main():
    D = common.edge_data()
    worst, zeros = 0.0, []
    for side, end in ((1, W_HI), (-1, W_LO)):
        for row in D[D[:, 0] == side]:
            L = row[1]
            lo, hi = side*mp.mpf('1e-20'), end
            for _ in range(190):
                mid = (lo + hi)/2
                if zero_over(mid)[0] < mp.mpf(4)**L:
                    lo = mid
                else:
                    hi = mid
            u, v = zero_over((lo + hi)/2)
            mine = float(v/u - 1)
            worst = max(worst, abs(mine - row[2])/max(abs(row[2]), 1e-300))
            if L in (1.0, 2.0, 3.0):
                zeros.append(abs(f_backward(u, v)))
    print('points recomputed: %d' % len(D))
    print('max relative difference in y/x - 1 from the cache: %.1e' % worst)
    print('|f(u, v)| at the recomputed zeros, both edges, x = 4, 16, 64: %s'
          % ', '.join(mp.nstr(z, 3) for z in zeros))


if __name__ == '__main__':
    main()
