"""Tests for certify_xi_integer.py (an independent check of Prop. 6.6)."""
import certify_xi_integer as c


def test_coefficients_bounded():
    for lo, hi in c.COEF[1:]:
        assert -c.S <= lo <= hi <= c.S


def test_point_encloses_K():
    u, v = c.point(c.t_units(3, 2000))
    assert u[0] < u[1] and v[0] < v[1]
    assert 3228*c.S < u[0] and v[1] < 3228*c.S      # xi < 0 here


def test_negative_and_lower():
    count, u_lo, u_hi = c.certify_negative()
    assert count > 1000 and u_lo**3 > 4*u_hi**3
    c.certify_lower()


def test_upper_on_a_piece():
    def ok(r, s):
        return (c.point(s)[1][0]*10**7
                > (10**7 - 1308)*c.point(r)[0][1])
    assert c.sweep(c.t_units(150, 10**5), c.t_units(151, 10**5), ok) > 0
