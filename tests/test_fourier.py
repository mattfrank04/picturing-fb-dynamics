"""Tests for certify_xi_fourier.py (Proposition 6.6, Appendix B)."""
import certify_xi_fourier as c


def test_main_certifies():
    c.main()                       # raises AssertionError on failure


def test_majorant_bound():
    A, B = c.iterate(c.real(c.rat(7499, 10000)),
                     c.real(c.rat(7499, 20000)))
    assert c.modulus(A)[1] < 126471*c.S
    assert c.tail(A, B, 130000) > 0
