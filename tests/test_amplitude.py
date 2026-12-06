"""Supplementary numerical estimates of the profile amplitude."""
import numpy as np
from xi_quick import estimate
from xi_orbit_fourier import coefficients


def test_direct_amplitude():
    lo, hi, width = estimate()
    assert np.isclose(lo, -1.30732004e-4, rtol=1e-6, atol=0)
    assert np.isclose(hi, 1.3074909e-4, rtol=1e-6, atol=0)
    assert np.isclose(width, 0.007491, rtol=2e-5, atol=0)


def test_orbit_fourier_amplitude():
    ih0, ih1 = coefficients()
    lo, hi, _ = estimate()
    assert ih0 > 0
    assert np.isclose(4*abs(ih1)/ih0, (hi-lo)/2, rtol=1e-6, atol=0)
