"""The toy map R of Section 4: the logistic skew product moved to q.

    a' = (a^2 - a)/(1 + m a^2),   b' = -(1 + n a^2) b/(1 + a^2),
    m = 1/kappa - 1,  n = 3 + 2 kappa,  kappa = log_2(lambda_u),

with closed-form linearization K_toy(a, b) = (k(a), b E(a)) on a < 1,
and the polynomial automorphism

    Psi_R(a, b) = (h(a) + b, chi(h(a) + b) + beta (a - 1)),

where chi is the quadratic Taylor polynomial of W^s(q) at q,
beta = chi(0), and the quintic h has h(0) = 0, the slope at 0 that makes
U_R tangent to the diagonal, and agreement of U_R with U through cubic
order at q.  The coefficients of h lie in Q(alpha); they are computed
exactly here with sympy.  R = Psi_R o phi^{log 4} o Psi_R^{-1}, and
P_R = Psi_R o rho o phi^{log 2} o Psi_R^{-1} with rho(a, b) = (a, -b).
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------- exact data
ALPHA = (3 + sp.sqrt(13))/2                 # alpha^2 = 3 alpha + 1
LAM_U, LAM_S = ALPHA/2, -1/(2*ALPHA)        # eigenvalues of DP(q)
_t = sp.symbols('t')


def c_coeffs(t):
    """Taylor coefficients c_1, c_2, c_3 of the invariant manifolds of q:
    t = alpha for W^s(q), t = -1/alpha for the unstable manifold."""
    return (-t, -4*t*(t - 1)/15, -32*(73*t - 223)/110925)


_x = sp.symbols('x')
_d = _x - sp.Rational(3, 4)
CS = c_coeffs(ALPHA)
CU = c_coeffs(-1/ALPHA)
CHI = sp.Rational(3, 8) + CS[0]*_d + CS[1]*_d**2          # chi(x)
U_CUBIC = sp.Rational(3, 8) + CU[0]*_d + CU[1]*_d**2 + CU[2]*_d**3
BETA = sp.nsimplify(sp.expand(CHI.subs(_x, 0)))
CHI0P = sp.expand(sp.diff(CHI, _x).subs(_x, 0))


def _h_exact():
    """Solve for h(1 + e) = 3/4 + p1 e + p2 e^2 + p3 e^3 + O(e^4) (cubic
    agreement of U_R with U at q), then for the quintic h."""
    e, eta = sp.symbols('e eta')
    p = sp.symbols('p1:4')
    X = sp.Rational(3, 4) + p[0]*eta + p[1]*eta**2 + p[2]*eta**3
    lhs = sp.expand((U_CUBIC - CHI).subs(_x, X))     # = beta*eta + O(eta^4)
    eqs = [sp.expand(lhs).coeff(eta, 1) - BETA] + \
        [sp.expand(lhs).coeff(eta, k) for k in (2, 3)]
    sol = sp.solve(eqs, p, dict=True)
    sol = [s for s in sol if float(s[p[0]]) > 0][0]
    P = [sp.nsimplify(sp.radsimp(sol[pk])) for pk in p]
    c = sp.symbols('c1:6')
    a = sp.symbols('a')
    h = sum(c[k]*a**(k + 1) for k in range(5))
    conds = [sp.diff(h, a).subs(a, 0) - BETA/(1 - CHI0P),
             h.subs(a, 1) - sp.Rational(3, 4),
             sp.diff(h, a).subs(a, 1) - P[0],
             sp.diff(h, a, 2).subs(a, 1) - 2*P[1],
             sp.diff(h, a, 3).subs(a, 1) - 6*P[2]]
    cs = sp.solve(conds, c, dict=True)[0]
    return P, [sp.radsimp(cs[ck]) for ck in c]


H_JET, H_COEFFS = _h_exact()        # (h'(1), h''(1)/2, h'''(1)/6), quintic
HC = np.array([float(sp.N(v, 30)) for v in H_COEFFS])
alpha = float(sp.N(ALPHA, 30))
lam_u, lam_s = alpha/2, -1/(2*alpha)
kappa = np.log2(lam_u)              # = log_2(alpha) - 1
m = 1/kappa - 1
n = 3 + 2*kappa
beta = float(sp.N(BETA, 30))
chi_c = [float(sp.N(v, 30)) for v in CS[:2]]


# ------------------------------------------------------------ the toy flow
def V(a, b):
    """The vector field of the logistic skew product."""
    return (a*a - a)/(1 + m*a*a), -(1 + n*a*a)*b/(1 + a*a)


def k(a):
    return a*np.exp(-m*a)/(1 - a)**(1 + m)


def logE(a):
    return (n - 1)*(m*a + (1 + m)/2*np.log1p(-a)
                    + (m - 1)/4*np.log1p(a*a) + (1 - m)/2*np.arctan(a))


def E(a):
    return np.exp(logE(a))


def k_inv(v, iters=200):
    """Inverse of the increasing bijection k: (-inf, 1) -> R."""
    v = np.asarray(v, float)
    lo = np.where(v < 0, -1.0, 0.0)
    hi = np.where(v < 0, 0.0, 0.5)
    while np.any(k(lo) > v):
        lo = np.where(k(lo) > v, 2*lo - 1, lo)
    while np.any(k(hi) < v):
        hi = np.where(k(hi) < v, 1 - (1 - hi)/2, hi)
    for _ in range(iters):
        mid = (lo + hi)/2
        up = k(mid) < v
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return (lo + hi)/2


def K_toy(a, b):
    return k(a), b*E(a)


def H_toy(u, v):
    a = k_inv(u)
    return a, v/E(a)


def phi(a, b, t):
    """Time-t map of the toy flow, by integration (any a, b)."""
    out = solve_ivp(lambda s, z: V(z[0], z[1]), (0, t), [a, b],
                    rtol=1e-12, atol=1e-14, method='DOP853')
    return out.y[0, -1], out.y[1, -1]


# ------------------------------------------------ the change of coordinates
def h(a):
    return sum(HC[i]*a**(i + 1) for i in range(5))


def chi(x):
    d = x - 0.75
    return 0.375 + chi_c[0]*d + chi_c[1]*d*d


def Psi(a, b):
    x = h(a) + b
    return x, chi(x) + beta*(a - 1)


def Psi_inv(x, y):
    a = 1 + (y - chi(x))/beta
    return a, x - h(a)


_hp0 = HC[0]
_chip0 = chi_c[0] - 2*chi_c[1]*0.75
D0 = np.array([[_hp0, 1.0], [_chip0*_hp0 + beta, _chip0]])
D0inv = np.linalg.inv(D0)


def K_R(x, y):
    """Linearization of R on its basin {y < chi(x)}."""
    a, b = Psi_inv(x, y)
    u, v = K_toy(a, b)
    return D0[0, 0]*u + D0[0, 1]*v, D0[1, 0]*u + D0[1, 1]*v


def H_R(u, v):
    p = D0inv[0, 0]*u + D0inv[0, 1]*v
    r = D0inv[1, 0]*u + D0inv[1, 1]*v
    return Psi(*H_toy(p, r))


def R(x, y):
    """The toy map, by integrating the toy flow for time log 4."""
    return Psi(*phi(*Psi_inv(x, y), np.log(4)))


def P_R(x, y):
    """The orientation-reversing square root of R."""
    a, b = phi(*Psi_inv(x, y), np.log(2))
    return Psi(a, -b)


def jacobian(F, x, y, eps=1e-6):
    fx = (np.array(F(x + eps, y)) - np.array(F(x - eps, y)))/(2*eps)
    fy = (np.array(F(x, y + eps)) - np.array(F(x, y - eps)))/(2*eps)
    return np.column_stack([fx, fy])
