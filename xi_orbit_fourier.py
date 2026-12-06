"""Numerical amplitude estimate from a Fourier integral along U.

With psi(t) = (x(t), x(t/lam)/2), set F(r) = 2**r*x(lam**r)**2.
For iota(s) = 2**s*K_1(psi(lam**s)), the recurrence for x gives
    iota(s) = 2*sum(F(s+2*j+1) for j in Z).
Hence its Fourier coefficients are
    iota_hat(k) = (-1)**k * integral_R F(r)*exp(-pi*i*k*r) dr.
Since xi = (iota(s+1)-iota(s))/iota(s), 4*abs(iota_hat(1))/iota_hat(0)
approximates the amplitude of xi (first-harmonic approximation).
Use a composite midpoint rule on [-K, N], iterating the quadratic
approximation to psi.  These are numerical, not certified estimates.

    python xi_orbit_fourier.py
"""
import numpy as np

LAM = (3 + np.sqrt(13))/4
C2 = 1/(LAM**2 - 1.5 - 0.25/LAM**2)


def x_start(t):
    return 0.75 - t + C2*t*t


def coefficients(K=35, N=100, samples=4096):
    """Return iota_hat(0) and iota_hat(1), truncating the integral to
    [-K, N]."""
    s = (np.arange(samples) + 0.5)/samples
    t = LAM**(s-K)
    x, y = x_start(t), x_start(t/LAM)/2
    phase = np.exp(-1j*np.pi*s)
    A, B = 0., 0j
    for n in range(-K, N):
        f = 2.**(s+n)*x*x
        A += np.mean(f)
        B += (-1 if n % 2 else 1)*np.mean(f*phase)
        x, y = x*x + y/2, x/2
    return A, -B


def main():
    # Vary the negative tail, positive tail and quadrature resolution.
    for K, N, samples in ((30, 100, 4096), (35, 100, 4096),
                          (40, 100, 4096), (35, 120, 4096),
                          (35, 100, 8192)):
        ih0, ih1 = coefficients(K, N, samples)
        rho = abs(ih1)/ih0
        print(f'K = {K}, N = {N}, samples = {samples}:')
        print(f'  iota_hat(0) = {ih0:.9g}, iota_hat(1) = {ih1:.9g}')
        print(f'  rho = {rho:.9g}, 4*rho = {4*rho:.9g}')


if __name__ == '__main__':
    main()
