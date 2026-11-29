"""Tests for the toy map R, its square root P_R, and the facts of
Sections 2.2, 4 and 5.1 that the code checks exactly or numerically."""
import numpy as np
import sympy as sp
import model as T
import claims


def test_linearization_of_toy_flow():
    for a, b, t in ((0.3, -0.7, 0.9), (-2.0, 1.5, 0.4), (0.95, 0.1, 2.0)):
        a1, b1 = T.phi(a, b, t)
        lhs = np.array(T.K_toy(a1, b1))
        rhs = np.exp(-t)*np.array(T.K_toy(a, b))
        assert np.allclose(lhs, rhs, rtol=1e-9, atol=1e-12)


def test_Psi_inverse():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 50))
    x, y = T.Psi(a, b)
    a2, b2 = T.Psi_inv(x, y)
    assert np.allclose(a, a2) and np.allclose(b, b2)


def test_saddle_and_branch_data():
    assert np.allclose(T.Psi(1.0, 0.0), (0.75, 0.375))
    assert np.allclose(T.Psi(0.0, 0.0), (0.0, 0.0), atol=1e-14)
    assert abs(T.D0[1, 0]/T.D0[0, 0] - 1) < 1e-12        # tangent to y = x


def test_derivatives_at_q_match_P_and_Q():
    q = (0.75, 0.375)
    assert np.allclose(T.jacobian(T.R, *q), [[2.5, 0.75], [0.75, 0.25]],
                       atol=1e-6)
    assert np.allclose(T.jacobian(T.P_R, *q), [[1.5, 0.5], [0.5, 0]],
                       atol=1e-6)


def test_P_R_squares_to_R_and_K_R_conjugates():
    p = (0.31, -0.42)
    assert np.allclose(T.P_R(*T.P_R(*p)), T.R(*p), atol=1e-10)
    assert np.allclose(T.K_R(*T.R(*p)), np.array(T.K_R(*p))/4, atol=1e-10)


def test_h_jet_closed_forms():
    al = T.ALPHA
    assert sp.simplify(T.H_JET[0] - 9*(8*al + 1)/520) == 0
    assert sp.simplify(2*T.H_JET[1] + 27*(16*al + 5)/6500) == 0


def test_invariant_manifold_coefficients():
    d = sp.symbols('d')
    for t in (T.ALPHA, -1/T.ALPHA):
        c = T.c_coeffs(t)
        g = lambda x: sp.Rational(3, 8) + sum(
            c[i]*(x - sp.Rational(3, 4))**(i + 1) for i in range(3))
        x = sp.Rational(3, 4) + d
        err = sp.expand(x/2 - g(x**2 + g(x)/2))
        for i in range(4):
            assert sp.simplify(err.coeff(d, i)) == 0


def test_hayes_wolf_conjugacy():
    x, y = sp.symbols('x y')
    u, v = sp.Rational(1, 2) - 2*x/3, sp.Rational(1, 4) - 2*y/3
    Px, Py = x**2 + y/2, x/2
    uP = sp.Rational(1, 2) - 2*Px/3
    vP = sp.Rational(1, 4) - 2*Py/3
    assert sp.expand(uP - (sp.Rational(3, 2)*u*(1 - u) + v/2)) == 0
    assert sp.expand(vP - u/2) == 0


def test_strand_counts():
    assert len(claims.strands(-10)) == 2
    assert len(claims.strands(-55)) == 1
    assert len(claims.strands(-100)) == 2
