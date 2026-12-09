"""Tests for certify_shape.py (the numerical shape of xi, Sec. 6.3)."""
import numpy as np
import certify_shape as cs
import fnum


def mid(a):
    return (a[0] + a[1])/2/cs.SCALE


def phi(t):
    a = np.array([mid(c) for c in cs.A_X])
    lu = mid(cs.LAM_U)
    return (np.polynomial.polynomial.polyval(t, a),
            np.polynomial.polynomial.polyval(t/lu, a)/2)


def test_parametrization_is_invariant():
    """P(phi(t)) = phi(lambda_u t) for the truncated series."""
    lu = mid(cs.LAM_U)
    for t in (1e-3, 2e-3, 1e-2):
        px, py = fnum.P(*phi(t))
        x1, y1 = phi(lu*t)
        assert abs(px - x1) < 1e-14 and abs(py - y1) < 1e-14


def test_series_matches_K():
    """J at the centre of a disc agrees with K computed by fnum."""
    c = cs.DISCS[0]
    Q, _ = cs.j_series(cs.rat(*c))
    x, y = phi(c[0]/c[1])
    k1, k2 = fnum.K(np.array([x]), np.array([y]))
    assert abs(mid(Q[0]) - (k2[0]/k1[0] - 1)) < 1e-9


def test_symmetry_under_P():
    """J(lambda_u t) = 1/(1 + J(t)) - 1, checked with fnum.K."""
    lu = mid(cs.LAM_U)
    for t in (1.1e-3, 1.4e-3):
        J = []
        for s in (t, lu*t):
            x, y = phi(s)
            k1, k2 = fnum.K(np.array([x]), np.array([y]))
            J.append(k2[0]/k1[0] - 1)
        assert abs(J[1] - (1/(1 + J[0]) - 1)) < 1e-10


def test_certificate():
    s1, s2, q, second, xi_min, xi_max = cs.certify()
    assert len(q) == 1 and second[0] > 0
    assert 1.3074909e-4 < cs.as_float(xi_max)[0]
    assert cs.as_float(xi_max)[1] < 1.3074910e-4
    assert -1.307320044e-4 < cs.as_float(xi_min)[0]
    assert cs.as_float(xi_min)[1] < -1.307320043e-4
