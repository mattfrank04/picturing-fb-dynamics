"""Figure 4: the branch at the sink.

(a) In basin coordinates (x, y - x) near the sink 0: the branches of Q
    (solid) and R (dashed) and the orange and green flow lines
    (make_fig_near_origin.panel).
(b) In linearized coordinates, plotted as (log_4 u, v/u): 1 + xi, its
    range, the toy's diagonal, and the rays of slopes e^{-+1e-4}, which
    meet K(U) at the circled points (make_fig_profile.panel_profile).

About 15 s.

    python make_fig_sink.py [--out FILE.pdf]
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common                   # noqa: E402
import make_fig_near_origin as MN   # noqa: E402
import make_fig_profile as MP   # noqa: E402

matplotlib.rcParams.update(common.LIGHT_BOLD)


def main(out=None):
    fig = plt.figure(figsize=(6.5, 2.45))
    a = fig.add_axes([0.125, 0.17, 0.34, 0.72])
    b = fig.add_axes([0.635, 0.17, 0.35, 0.72])
    MN.panel(a)
    MP.panel_profile(b, MP.xi_series())
    common.savefig(fig, common.figure_path('fig_sink', out), dpi=200)


if __name__ == '__main__':
    main(common.parser(__doc__).parse_args().out)
