"""Figures that put the systems together: Figs. 1, 3 and 4 of the paper.

The panels of each system are drawn by figures_fhn.py, figures_kolmogorov.py and figures_heatwave.py; the functions
here arrange them on one page and add what they share.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

import fhn
import figures_fhn
import figures_heatwave
import figures_kolmogorov
import heatwave
import kolmogorov
from postprocessing import (CM, COLS1, H1, LW_LIMIT, ROW3, ROWS1, SCORE, STYLE3, W1, W3, fx, fy, minus, save, text_cm,
                            use_style)

H3, GAP3 = 3394 / 600, 0.28                    # Fig. 3: height (inches), gap between the first two rows (cm)
X4, W4, HA4, HB4 = 1.3, 7.2, 3.6, 4.6          # Fig. 4: left edge, width and heights of A and B (cm)
YB4 = 1.0                                      # lower edges of B and A
YA4 = YB4 + HB4 + 1.95


@mpl.rc_context()
def plot_fig1(filepath):
    """
    Fig. 1 of the paper: scores and limits of all events in the FHN network (A, B) and the Kolmogorov flow (C, D).
    """
    use_style(**{'axes.titlepad': 6.0})
    fig = plt.figure(figsize=(W1 * CM, H1 * CM))
    gs = GridSpec(len(ROWS1), len(COLS1), figure=fig, width_ratios=COLS1, height_ratios=ROWS1,
                  left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
    axB = figures_fhn.scores_and_example(fig, gs, fhn.Events(filepath))
    axD = figures_kolmogorov.scores_and_example(fig, gs, kolmogorov.Events(filepath))

    # shared colour bar and T_e* key
    c = gs[4, 5].get_position(fig)
    top, bottom = axB.get_position().y1, axD.get_position().y0
    cb = fig.colorbar(mpl.cm.ScalarMappable(**SCORE), extend='min', extendfrac=0.03,
                      cax=fig.add_axes([c.x0, bottom, c.width, top - bottom]))
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.set_ticklabels([minus(v) for v in (-1, -0.5, 0, 0.5, 1)])
    cb.ax.tick_params(length=2, width=0.5, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r'$S_e(T)$', labelpad=3)
    fig.canvas.draw()
    to_fig, renderer = fig.transFigure.inverted(), fig.canvas.get_renderer()
    y = axD.xaxis.label.get_window_extent(renderer).transformed(to_fig).y0 + fy(0.12)
    key = fig.text(axD.get_position().x1, y, r'$T_e^*$', fontsize=7, ha='right', va='center')
    x = key.get_window_extent(renderer).transformed(to_fig).x0 - fx(0.12)
    fig.add_artist(Line2D([x, x], [y - fy(0.13), y + fy(0.13)], color='black', lw=LW_LIMIT, transform=fig.transFigure))
    for row, title, left, right in ((1, 'FitzHugh–Nagumo network', 'A', 'B'), (6, 'Kolmogorov flow', 'C', 'D')):
        y = gs[row, 1].get_position(fig).y0 + fy(0.10)
        for x, s in ((fx(0.12), left), (axB.get_position().x0 - fx(0.30), right)):
            fig.text(x, y, s, fontsize=8, fontweight='bold', ha='left', va='baseline')
        fig.text(fx(0.54), y, title, fontsize=7, fontweight='bold', ha='left', va='baseline')
    save(fig, filepath, 'fig1', 600)


@mpl.rc_context()
def plot_fig3(filepath):
    """
    Fig. 3 of the paper: limits across the ensembles of the FHN network (A, B), the diffusion models of the Kolmogorov
    flow (C, D) and the forecasting systems for the heatwaves (E, F). Each row can be drawn alone with plot_fig3ab,
    plot_fig3cd and plot_fig3ef of the three systems.
    """
    use_style(**STYLE3)
    fig = plt.figure(figsize=(W3 * CM, H3))
    top = H3 / CM
    figures_fhn.limits_of_ensembles(fig, top - ROW3, fhn.Events(filepath))
    figures_kolmogorov.limits_of_models(fig, top - 2 * ROW3 - GAP3, kolmogorov.Events(filepath))
    figures_heatwave.limits_of_systems(fig, 0, heatwave.Events(filepath))
    save(fig, filepath, 'fig3', 600)


@mpl.rc_context()
def plot_fig4(filepath):
    """
    Fig. 4 of the paper: event sequences in the FHN network (A) and spectral cutoff of the initial state in the
    Kolmogorov flow (B).
    """
    use_style(**{'lines.linewidth': 1.2, 'legend.labelspacing': 0.5})
    F, K = fhn.Events(filepath), kolmogorov.Events(filepath)
    fig = plt.figure(figsize=(8.7 * CM, (YA4 + HA4 + 0.75) * CM))
    axes = [*figures_fhn.event_sequences(fig, F, X4, YA4, W4, HA4),
            figures_kolmogorov.cutoff_correlation(fig, K, X4, YB4, W4, HB4)]
    for ax in axes:
        ax.yaxis.set_label_coords(-(X4 - 0.62) / W4, 0.5)
    for y, s, title in ((YA4 + HA4 + 0.42, 'A', 'FitzHugh–Nagumo network'),
                        (YB4 + HB4 + 0.65, 'B', 'Kolmogorov flow')):
        text_cm(fig, 0.10, y, s, fontsize=9, fontweight='bold')
        text_cm(fig, 0.55, y, title, fontsize=7, fontweight='bold')
    save(fig, filepath, 'fig4', 600)
