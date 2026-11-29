# picturing-fb-dynamics

Code for the paper *Log-Periodic Oscillations toward the Edge of
Fatou–Bieberbach Domains* by Matthew Frank, the companion to *A
Fatou–Bieberbach Definition of the Reals That Does Not Come from
Exponential Quotients* (code: `picturing-fb-reals`).  It draws every
figure in the paper and recomputes every numerical claim in it,
including the machine-verified computation behind Proposition 6.5.
The other proofs in the paper can be checked by hand.

Version 1.1.0, the version cited in the paper, is archived on Zenodo
as [doi:10.5281/zenodo.24664596](https://doi.org/10.5281/zenodo.24664596).

`fnum.py` and `common.py` are shared with `picturing-fb-reals`.  Apart
from docstrings, and except that `common.FIG_SUFFIX` is empty here,
they match the version of that repository that will accompany the
revised companion paper.

## Notation (as in the paper)

    basin coordinates (x, y);  linearized coordinates (u, v) = K(x, y)
    P(x, y) = (x^2 + y/2, x/2),   Q = P o P,   M(u, v) = (v/2, u/2)
    H = (f, g): C^2 -> B (the basin of 0),     K = H^{-1}
    Omega = B n R^2,   q = (3/4, 3/8),   U = branch of W^u(q) in Omega
    Q^s = H o 4^{-s} o K (the interpolating flow)
    K(U) is the graph v = u (1 + xi(log_4 u))
    alpha = (3 + sqrt 13)/2,   lambda_u = alpha/2,   kappa = log_2 lambda_u
    R, P_R, Psi_R, chi, beta, h: the toy map of Section 4 (model.py)

## Scripts

| File | What it does | Paper |
|---|---|---|
| `make_fig_schematic.py` | schematic of the linearizing coordinates: K(U), rays and circles on the right, a smooth image of them on the left (not computed from P) | Fig. 1 |
| `make_fig_profile.py` | J and its images P^n(J), enlarged near q, and in linearized coordinates; xi with the flow-line crossings and the slope of the edges; v/u along the complex sheets; the amplitude across P_{c,d} | Figs. 3, 4, 7, 8 |
| `make_fig_sheets.py` | builds the sheet caches (its figures are no longer in the paper) | Fig. 8 (data) |
| `make_fig_flow_QR.py` | flow lines of Q and of the toy R, with orbits of P and P_R (`--noPR`: without the P_R orbit) | Fig. 2 |
| `make_fig_near_origin.py` | the branches of Q and R and the orange and green flow lines near the sink, in the coordinates (x, y - x), with the crossings (about 2 seconds) | Fig. 5 |
| `make_fig_arms.py` | start of the tongue, end of the right arm | Fig. 6 |
| `claims.py` | recomputes every numerical claim (about 2 minutes, plus about 4 the first time, to fill `cache/`) | throughout |
| `certify_shape.py` | interval-arithmetic certificate: xi has exactly one maximum and one minimum per period, both nondegenerate, with 1.3074909e-4 < xi_+ < 1.3074910e-4 and -1.307320044e-4 < xi_- < -1.307320043e-4 (under a second) | Prop. 6.5, App. B |
| `xi_size.py` | Fourier coefficients of xi, the fold of the complexified branch at arg x = +-98.55 deg, the amplitude of xi_{c,2} for P_{c,2}, the Darboux factor, and (`--limit`, about 1.5 minutes more) phi(c) as c -> 1+ for d = 2, 3 (about 20 seconds) | Secs. 6.1, 8.1 |
| `verify_edges.py` | independent recomputation of the real edges in `cache/edges.npy` | Thm. 7.6, Figs. 3, 4 |
| `model.py` | the logistic skew product, Psi_R, R, P_R, K_R, H_R; exact data in Q(alpha) with sympy | Sec. 4 |
| `kdir.py` | direction of K on the real basin, for flow lines as level sets | Fig. 6 |
| `fnum.py`, `common.py` | f, H, K, the basin, flow lines, caches | shared |

`claims.py` prints each claim as `[where] claim: paper value | code
value`.  Among others it checks:

* the Taylor coefficients c_k(t) of the invariant manifolds of q
  (exactly, by invariance under P);
* the conjugacy of P to the Hayes–Wolf map with mu = 3/2, delta = 1/2
  (exactly);
* the toy: kappa, m, n, the linearization, h and its jet at 1, DR(q) =
  DQ(q), DP_R(q) = DP(q), P_R^2 = R, the slanted eigenvector of DP_R(0),
  the 0.0036 distance between the branches, and the Taylor series of R
  at 0;
* the arms of the basin: their ends, the images under P^{-1}, and the
  number of strands of the left arm on vertical lines, counted through
  the identity P(x, y) = (x^2 + y/2, x/2), which maps the vertical line
  through x affinely onto the horizontal line at height x/2;
* the shape of xi (via `certify_shape.py`): the signs of J' on the
  two discs and of J'' where J' changes sign, the enclosures of xi_-
  and xi_+, and (1 + xi_+)(1 + xi_-) = 1;
* the size of xi: |hat xi(n)| n^{3/2} e^{2 pi tau n} is about 0.17 for
  n <= 14, with tau = 1.24068 from the fold (via `xi_size.py`).

## Running

    pip install -r requirements.txt
    python claims.py
    python certify_shape.py
    python xi_size.py
    python make_fig_schematic.py && python make_fig_flow_QR.py \
        && python make_fig_arms.py \
        && python make_fig_profile.py && python make_fig_near_origin.py
    python -m pytest tests

Figures are written to `figures/`.  `cache/` holds the flow lines, edges
and sheets; `python claims.py --recompute` rebuilds it.

## License

MIT (see `LICENSE`).
