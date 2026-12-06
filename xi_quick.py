"""Elementary numerical estimates of the extrema and amplitude of xi.

Use a quadratic approximation to the unstable parametrization psi(t),
with P(psi(t)) = psi(lam*t).  Sample one fundamental segment for P^2
and iterate toward the sink.  For an even number of iterates, the ratio
of the coordinates tends to K_2(psi(t))/K_1(psi(t)); the normalization
factor cancels.  The results are numerical, not certified.

    python xi_quick.py
"""
import numpy as np

LAM = (3 + np.sqrt(13))/4
C2 = 1/(LAM**2 - 1.5 - 0.25/LAM**2)


def x_start(t):
    return 0.75 - t + C2*t*t


def estimate(eps=1e-5, samples=100001, steps=100):
    """Return the extrema of xi and the angular width in degrees."""
    if steps <= 0 or steps % 2:
        raise ValueError('steps must be positive and even')
    t = np.linspace(eps, LAM**2*eps, samples)
    x, y = x_start(t), x_start(t/LAM)/2
    for _ in range(steps):
        x, y = x*x + y/2, x/2
    slope = y/x
    lo, hi = slope.min(), slope.max()
    width = np.degrees(np.arctan(hi) - np.arctan(lo))
    return lo - 1, hi - 1, width


def main():
    for eps in (1e-4, 1e-5, 1e-6):
        lo, hi, width = estimate(eps)
        print(f'eps = {eps:g}: xi_- = {lo:.9g}, xi_+ = {hi:.9g}')
        print(f'  amplitude = {(hi-lo)/2:.9g}')
        print(f'  angular width = {width:.9g} degrees; '
              f'fraction of rays = {width/360:.9g}')


if __name__ == '__main__':
    main()
