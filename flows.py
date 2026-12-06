"""Flow lines of Q = P o P, and curves in S on which u is real, for the
paper "Log-Periodic Oscillations toward the Edge of an Attracting
Basin".  These build on the shared module fnum.py.

Since M^2 = 1/4, Q^s = H o 4^{-s} o K is a flow on B with Q^1 = P^2;
its flow lines are the images H(R_phi) of the rays
R_phi = {r (cos phi, sin phi) : r > 0}.
"""
import numpy as np
import mpmath as mp
from fnum import P, P_inv, H_mp, comp_of, d_comp, newton


def flow_line(phi, n=3000, kmin=-6, kmax=3, dps=120, big=1e6):
    """The flow line H(R_phi), sampled at r = 4^(k + j/n),
    kmin <= k <= kmax, 0 <= j < n.

    Only the seed period 1 <= r < 4 is evaluated by the shear product
    (H_mp); since H(4z) = P^{-2}(H(z)) and H(z/4) = P^2(H(z)), the
    other periods follow by applying P^{-2} outward and P^2 inward, two
    polynomial steps per point.  Returns (log4 r, X, Y) as float
    arrays, with nan where max(|X|, |Y|) > big.
    """
    with mp.workdps(dps):
        th = mp.mpf(phi)
        c, s = mp.cos(th), mp.sin(th)
        seed = []
        for j in range(n):
            r = mp.mpf(4)**(mp.mpf(j)/n)
            seed.append(H_mp(r*c, r*s, n=260, dps=dps))
        periods = {0: seed}
        for k in range(1, kmax + 1):
            periods[k] = [P_inv(*P_inv(a, b)) for a, b in periods[k - 1]]
        for k in range(-1, kmin - 1, -1):
            periods[k] = [P(*P(a, b)) for a, b in periods[k + 1]]
        L, X, Y = [], [], []
        for k in range(kmin, kmax + 1):
            for j, (a, b) in enumerate(periods[k]):
                L.append(k + j/n)
                ok = abs(a) < big and abs(b) < big
                X.append(float(a) if ok else np.nan)
                Y.append(float(b) if ok else np.nan)
    return np.array(L), np.array(X), np.array(Y)


def trace(z0, w1, sign, factor=1.15):
    """Follow the curve {u real} from w1 with |u| increasing by the
    given factor per step until |u| > 1e15; returns [z0, w1, ...]."""
    w, val, path = w1, abs(comp_of(w1)), [z0, w1]
    while val < 1e15:
        val *= factor
        w2 = newton(w, sign*val)
        if w2 is None or abs(w2 - w) > 0.05:
            break
        w = w2
        path.append(w)
    return np.array(path)


def branches(z0, double=False, eps=1e-3, factor=1.15):
    """The curves {u real} starting at a zero z0 of u, as a list of
    (sign of u, path).  At the double zero w = 0, u ~ (16/3) w^2."""
    if double:
        starts = [(eps, 1), (-eps, 1), (1j*eps, -1), (-1j*eps, -1)]
    else:
        d = 1/d_comp(z0)
        d /= abs(d)                           # u increases along d
        starts = [(z0 + eps*d, 1), (z0 - eps*d, -1)]
    out = []
    for w1, s in starts:
        w1 = newton(w1, s*abs(comp_of(w1)))
        if w1 is not None:
            out.append((s, trace(z0, w1, s, factor)))
    return out
