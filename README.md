# picturing-fb-dynamics

Code for the paper *Log-Periodic Oscillations toward the Edge of an
Attracting Basin* by Matthew Frank (preprint:
[doi:10.5281/zenodo.25024410](https://doi.org/10.5281/zenodo.25024410)).
The related paper *A Fatou–Bieberbach Definition of the Reals That Does
Not Come from Exponential Quotients* (preprint:
[arXiv:2612.11794](https://arxiv.org/abs/2612.11794) and
[doi:10.5281/zenodo.25024417](https://doi.org/10.5281/zenodo.25024417))
has its own repository, `picturing-fb-reals`; the two repositories are
independent.  This repository draws every
figure in the paper and recomputes every numerical claim in it,
including the integer-arithmetic certificate behind Proposition 6.6.
The other proofs in the paper can be checked by hand.

Version 1.1.0 is archived on Zenodo as
[doi:10.5281/zenodo.24664596](https://doi.org/10.5281/zenodo.24664596).
Version 1.2.0 redraws Figures 1, 2, 3, 5, 7 and 9, splits the former
Figure 4 into Figures 4 and 6, and adds `certify_xi_fourier.py`, the
integer-arithmetic certificate on which the paper now relies, and
`certify_xi_integer.py`, an independent check with sharper bounds. The
updated Fourier certificate also proves the critical-point structure and
minimal period of xi. `certify_shape.py` independently checks that
structure and gives sharper enclosures of the extrema.
Version 1.4.0 goes with the paper's version of December 6, 2026; there
is no version 1.3.0, as the number matches `picturing-fb-reals`.  The
paper adds Theorem 3.4 (the complex form of Theorem 3.3); no other
result is renumbered, and no figure or number changes.  Labels follow
the paper's notation: iota_hat(n) for the Fourier coefficients of iota,
sup f(R^2) for the supremum of f, and xi^C for the complex profile of
Conjecture 8.2(b).  A new `.zenodo.json` supplies the Zenodo metadata,
including the link to the paper's preprint record.  In the code, `fnum.py` is
now the module shared byte for byte with `picturing-fb-reals`; the flow
lines and the continuation of curves in S have moved from it to the new
`flows.py`; the checks in `claims.py` that concerned the related paper
are relabelled as checks of this paper or of the code; and the sympy
requirement no longer conflicts with the mpmath pin (see *Running*).
Figure 1 is computed, and the figures share three tints (defined in
`make_fig_flow.py`): grey for the real basin, in basin coordinates only;
pink for the range of 1 + xi; and chartreuse where flow lines accumulate
on the edge.

Version 1.5.0 goes with the paper's version of December 8, 2026, which
renumbers many results: Theorems 3.3 and 3.4 exchange places, the
former Section 7.3 is now Section 8, and the former Section 8 is now
Section 9.  It merges the former Figures 4 and 5 into Figure 4, so the
former Figures 6-9 are now Figures 5-8.  `make_fig_sink.py` draws the
new Figure 4 from `panel` in `make_fig_near_origin.py` and
`panel_profile` in `make_fig_profile.py`, which no longer write figures
of their own.  `fig_edges` in `make_fig_profile.py` draws Figure 5 with
a second panel, the relative vertical deviation of the two ends of the
real zero curve from 1 + xi on a logarithmic scale.  The panel titles
of Figures 2 and 4 say "sink" rather than "attractor".  `claims.py`
adds the claims of Section 2.2 (kappa and the nonresonance of the
eigenvalues at q, exactly) and of Theorem 7.7 and Figure 5(b) (the
slope -(2 + kappa) log_10 4 and the offset of about 1.16 between the
two ends).  The docstring of `fnum.py`, shared with
`picturing-fb-reals`, now names (u, v) as linearized coordinates and
(x, y) as coordinates in the basin; its code is unchanged.
`picturing-fb-reals` 1.5.0 is released with it.  References
to results follow the numbering of the paper's version of December 8,
2026 (including the two supplementary amplitude calculations).

From version 1.4.0 on, `picturing-fb-dynamics` and `picturing-fb-reals`
carry the same version number, released together, even when only one
of them changes; matching numbers go together.

`fnum.py` is shared with `picturing-fb-reals` by copying: the two
copies are identical byte for byte, with SHA-256

    47f615c55410b81e212a824cfb01b35b3511bdd41d87b6132f4853cc2a9e12a4

and the file refers to no numbered result of either paper, so that it
can stay identical as the papers change (check with `sha256sum
fnum.py` in each repository).  Neither repository imports from or
depends on a release of the other; `flows.py` and `common.py` belong to
this repository only.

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
| `make_fig_schematic.py` | basin and linearized coordinates: on the left, computed, the real basin, U, the flow lines of the rays at 15 and 75 degrees and of slope e^{1e-4} (from the flow-line cache), the images of three circles and the crossings; on the right, the same in linearized coordinates, with K(U), its cone and the green ray exaggerated by a common factor | Fig. 1 |
| `make_fig_profile.py` | J and its images P^n(J), enlarged near q, and in linearized coordinates; v/u on the two ends of the real zero curve, and their relative vertical deviation from 1 + xi on a logarithmic scale; v/u along the complex sheets; the amplitude across P_{c,d}; and `panel_profile`, xi with the flow-line crossings | Figs. 3, 4(b), 5, 7, 8 |
| `make_fig_sheets.py` | builds the sheet caches (its figures are no longer in the paper) | Fig. 8 (data) |
| `make_fig_flow_QR.py` | flow lines of Q and of the toy R, with orbits of P and P_R (`--noPR`: without the P_R orbit) | Fig. 2 |
| `make_fig_sink.py` | the branch at the sink: panels (a) and (b) of Figure 4 together (about 15 seconds) | Fig. 4 |
| `make_fig_near_origin.py` | `panel`: the branches of Q and R and the orange and green flow lines near the sink, in the coordinates (x, y - x), with the crossings | Fig. 4(a) |
| `make_fig_arms.py` | start of the tongue, end of the right arm | Fig. 6 |
| `claims.py` | recomputes every numerical claim (about 4 minutes, plus about 4 the first time, to fill `cache/`) | throughout |
| `certify_xi_fourier.py` | integer-arithmetic certificate using a sector majorant, one complex evaluation and Fourier estimates: 1.09e-4 < -xi_- < 1.6e-4, 1.09e-4 < xi_+ < 1.61e-4; exactly one nondegenerate maximum and minimum per period, hence minimal period 1 (well under a second) | Prop. 6.6, Cor. 6.7, App. B |
| `certify_xi_integer.py` | an independent integer-arithmetic check by monotonicity, without derivatives or complex values: xi < 0 on an interval of theta longer than 1/3, and -1.308e-4 < xi_- < -1.30731e-4 (about 80 seconds; the first two facts in a second) | Prop. 6.6 |
| `certify_shape.py` | independent interval-arithmetic check, with derivatives, of Prop. 6.6 and sharper enclosures of its extrema: xi has exactly one maximum and one minimum per period, both nondegenerate, with 1.3074909e-4 < xi_+ < 1.3074910e-4 and -1.307320044e-4 < xi_- < -1.307320043e-4 (under a second) | Sec. 6.3 |
| `xi_quick.py` | Elementary numerical estimates of the extrema and amplitude of xi and the angular width of K(U), by iteration of a quadratic approximation to the unstable parametrization | Sec. 6.3 |
| `xi_orbit_fourier.py` | Alternative numerical amplitude estimate from the Fourier-integral representation of the coefficients of iota | Sec. 9.1 |
| `xi_size.py` | Fourier coefficients of xi, the fold of the complexified branch at arg u = +-98.55 deg, the amplitude of xi_{c,2} for P_{c,2}, the Darboux factor, and (`--limit`, about 1.5 minutes more) gamma_d(c) as c -> 1+ for d = 2, 3 (about 20 seconds) | Secs. 6.3, 9.1 |
| `verify_edges.py` | independent recomputation of the real edges in `cache/edges.npy` | Thm. 7.7, Figs. 3, 5 |
| `model.py` | the logistic skew product, Psi_R, R, P_R, K_R, H_R; exact data in Q(alpha) with sympy | Sec. 4 |
| `kdir.py` | direction of K on the real basin, for flow lines as level sets | Fig. 6 |
| `flows.py` | the flow lines of Q (one period by the shear product, the others by P^{-2} and P^2) and the curves in S on which u is real | Figs. 1, 2, 8 |
| `fnum.py` | f, H, K, S, the basin, the unstable branch, the Green function | shared, byte-identical |
| `common.py` | paths, deterministic saving of figures, the caches | |

`claims.py` prints each claim as `[where] claim: paper value | code
value`; claims labelled `Code check` test the numerical tools rather
than a statement of the paper.  Among others it checks:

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
* the bounds on xi, its nondegenerate extrema and minimal period (via
  `certify_xi_fourier.py`); independent bounds on xi_- and a negative
  interval longer than 1/3 (via `certify_xi_integer.py`);
* the shape of xi (via `certify_shape.py`): the signs of J' on the
  two discs and of J'' where J' changes sign, the enclosures of xi_-
  and xi_+, and (1 + xi_+)(1 + xi_-) = 1;
* the angular width of K(U) and the first-harmonic amplitude estimate
  from the Fourier integral (via `xi_quick.py` and `xi_orbit_fourier.py`);
* the size of xi: |hat xi(n)| n^{3/2} e^{2 pi gamma n} is about 0.17 for
  n <= 14, with gamma = 1.24068 from the fold (via `xi_size.py`);
* kappa, and the nonresonance of the eigenvalues of DQ(q) (exactly,
  with sympy);
* the slope -(2 + kappa) log_10 4 of the relative vertical deviation of
  the two ends of the real zero curve from 1 + xi, and the offset of
  about 1.16 between them (Figure 5(b)).

## Running

    pip install -r requirements.txt
    pip install --no-deps sympy==1.14.0
    python claims.py
    python certify_xi_fourier.py
    python certify_xi_integer.py
    python certify_shape.py
    python xi_quick.py
    python xi_orbit_fourier.py
    python xi_size.py
    python xi_size.py --limit  # also the limiting-exponent fit
    python make_fig_schematic.py && python make_fig_flow_QR.py \
        && python make_fig_arms.py \
        && python make_fig_profile.py && python make_fig_sink.py
    python -m pytest tests

sympy 1.14.0 declares mpmath < 1.4, while the pinned mpmath is 1.4.1;
installing sympy with `--no-deps` avoids the conflict, and sympy works
with that mpmath here (it emits deprecation warnings only).

The two standalone amplitude scripts require only NumPy and give
supplementary numerical checks, not rigorous certificates.

Figures are written to `figures/`.  `cache/` holds the flow lines, edges
and sheets; `python claims.py --recompute` rebuilds the caches used by
that script. In `make_fig_profile.py`, `--recompute` refreshes the family
data only. To regenerate all cached data, remove `cache/` before running
the scripts. Run certificates without Python optimization (`-O`).

## License

MIT (see `LICENSE`).
