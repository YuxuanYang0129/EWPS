"""Figures of the FHN network: panels of Figs. 1, 3 and 4, and Fig. S2 of the SI Appendix."""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import event_score as es
import fhn
from postprocessing import (BLUE, CM, GAP1, GREY, INK, LW_LIMIT, ROW3, SKILL1, STRIP1, STYLE3, TEAL, W3, axes_cm,
                            density_strip, frame, fx, fy, limits_row, point_at_row, rank_order, save, score_map,
                            score_matrix, score_strip, small_colorbar, text_cm, time_strip, use_style)

FHN_EXAMPLE, FHN_SPAN, FHN_WINDOW = 18, 200, (-90, 10)       # Fig. 1: event in A, leads in B, times in A
RASTER = LinearSegmentedColormap.from_list('raster', ['#FBFBFB', '#BDBDBD', '#4D4D4D', '#141414'])


## ------------------------
## Panels of the figures that put the systems together
## ------------------------

def scores_and_example(fig, gs, F):
    """Fig. 1 A, B: one event, and the scores of all events. Returns the axes of B."""
    S = score_matrix(FHN_SPAN, F.score(), F.score('reference_later_leads', 0.05, 1))
    T, peak = F.limits(), F.catalog.peak_index[FHN_EXAMPLE]
    assert np.isfinite(S[:, 1:]).all()
    order = rank_order(S, T)
    x_units = np.load(os.path.join(F.folder, 'example_units.npy'))                    # x_i(t), t - t_e = -90..10
    t = np.arange(FHN_WINDOW[0], FHN_WINDOW[1] + 1)
    q = np.asarray(F.q[peak + t])

    strip = fig.add_subplot(gs[3, 3])
    axB = fig.add_subplot(gs[4, 3], sharex=strip)
    score_map(axB, S, T, order, 40, 10)
    density_strip(strip, T, FHN_SPAN, 40, 10, F.lyapunov_time(), 0.2, 0.05, bandwidth=3.0)
    point_at_row(fig, axB, int(np.flatnonzero(order == FHN_EXAMPLE)[0]))

    col = gs[3:5, 1].get_position(fig)
    width = col.width - fx(0.62)
    axAs = fig.add_axes([col.x0, col.y0, width, fy(SKILL1)])
    axAq = fig.add_axes([col.x0, col.y0 + fy(SKILL1 + GAP1), width, fy(STRIP1)], sharex=axAs)
    base = fy(SKILL1 + GAP1 + STRIP1 + 0.10)
    axA = fig.add_axes([col.x0, col.y0 + base, width, col.height - base], sharex=axAq)
    imA = axA.imshow(x_units, aspect='auto', cmap=RASTER, interpolation='nearest', origin='lower', vmin=0, vmax=1,
                     extent=(t[0] - 0.5, t[-1] + 0.5, 0.5, 101.5), rasterized=True)
    axA.axvline(0, color='white', lw=0.5, ls=(0, (1, 1.5)))
    axA.axvline(-T[FHN_EXAMPLE], color='black', lw=LW_LIMIT)
    axA.set_yticks([1, 101])
    axA.set_ylabel('Unit $i$', labelpad=1)
    axA.tick_params(axis='x', labelbottom=False)
    frame(axA)
    pA = axA.get_position()
    small_colorbar(fig, imA, [pA.x1 + fx(0.12), pA.y0 + 0.08 * pA.height, fx(0.12), 0.72 * pA.height],
                   [0, 0.5, 1], '$x_i$', extend='min', extendfrac=0.08)
    time_strip(axAq, t, q, fhn.THRESHOLD, T[FHN_EXAMPLE], [-90, -60, -30, 0], [0, 0.6], (-0.3, 1.05), True)
    axAq.set_ylabel(r'$q=\bar{x}$', labelpad=1)
    score_strip(axAs, S[FHN_EXAMPLE], T[FHN_EXAMPLE], FHN_WINDOW, 3, [-90, -60, -30, 0])
    for ax in (axA, axAq, axAs):
        ax.yaxis.set_label_coords(-fx(0.62) / width, 0.5)
    return axB


def limits_of_ensembles(fig, y0, F):
    """Fig. 3 A, B, with the lower edge at y0 (cm)."""
    limits = {'Reference': F.limits(), 'Bred': F.limits('bred', 0.05, 1),
              'Imperfect model': F.limits('imperfect_model', 0.05, 1)}
    limits_row(fig, y0, 'FitzHugh–Nagumo network', 'AB', limits, 'reference', 200, ([0, 50, 100, 150, 200], 200),
               (40, 190), [50, 100, 150], 2.0)


def event_sequences(fig, F, x0, y0, w, h):
    """Fig. 4A: q(t) of every event aligned at t_e; a dot marks -T_e*."""
    ev, q, limit = F.catalog, F.q, F.limits().astype(int)
    second = ev.role.str.startswith('second')
    t = np.arange(-215, 13)
    height = (h - 0.12) / 2
    axes = []
    for k, (keep, title) in enumerate(((~second, 'Isolated and first peaks'), (second, 'Second peaks'))):
        ax = axes_cm(fig, x0, y0 + (1 - k) * (height + 0.12), w, height)
        for p in ev.peak_index[keep]:
            ax.plot(t, q[p + t], color='#C8C8C8', lw=0.35, alpha=0.8, zorder=1)
        ax.axhline(fhn.THRESHOLD, color='#808080', lw=0.5, ls=(0, (3, 2)), zorder=2)
        ax.scatter(-limit[keep], q[(ev.peak_index - limit)[keep].to_numpy()], s=7, color=INK, lw=0, zorder=5)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-0.35, 1.05)
        ax.set_yticks([0, 0.6])
        ax.text(0.01, 0.97, f'{title} (n = {keep.sum()})', transform=ax.transAxes, ha='left', va='top', fontsize=6)
        ax.tick_params(labelbottom=(k == 1))
        ax.set_ylabel(r'$q=\bar{x}$', labelpad=1)
        axes.append(ax)
    axes[1].annotate('first peak of the pair', xy=(-128, 0.72), xytext=(-95, 0.86), fontsize=5.5, color='#595959',
                     ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=0.4, color='#595959'))
    axes[1].set_xlabel(r'$t - t_e$ (t.u.)')
    axes[0].legend(handles=[Line2D([], [], ls='none', marker='o', ms=2.6, color=INK, mec='none',
                                   label=r'predictability limit, $-T_e^*$')],
                   loc='upper left', bbox_to_anchor=(0.0, 0.62), fontsize=5.5, handletextpad=0.2, borderaxespad=0.1,
                   handlelength=2.0)
    return axes


## ------------------------
## Figures
## ------------------------

@mpl.rc_context()
def plot_fig3ab(filepath):
    """
    Fig. 3 A, B of the paper: limits in the reference, bred and imperfect-model ensembles.
    """
    use_style(**STYLE3)
    fig = plt.figure(figsize=(W3 * CM, ROW3 * CM))
    limits_of_ensembles(fig, 0, fhn.Events(filepath))
    save(fig, filepath, 'fig3ab', 600)


@mpl.rc_context()
def plot_figS2(filepath):
    """
    Fig. S2 of the paper: limits of the FHN events across perturbation amplitudes, under two criteria.
    """
    use_style()
    F = fhn.Events(filepath)
    upper = F.limits() >= fhn.UPPER_TIER
    fig = plt.figure(figsize=(12 * CM, 5 * CM))
    panels = ((1.25, 'A', r'CRPS $<$ reference (main text)', lambda d: F.limits('gaussian', d, 1)),
              (6.95, 'B', r'$\geq$50% of members capture the event', lambda d: _majority_limits(F, d)))
    for x, letter, title, criterion in panels:
        ax = axes_cm(fig, x, 0.95, 4.55, 3.5)
        text_cm(fig, x - 1.05, 4.62, letter, fontsize=9, fontweight='bold')
        text_cm(fig, x - 0.62, 4.62, title, fontsize=7)
        limits = [criterion(d) for d in fhn.AMPLITUDES]
        for tier, color, label in ((~upper, INK, 'Lower tier (82)'), (upper, BLUE, 'Upper tier (30)')):
            q = [np.quantile(T[tier], [0.1, 0.5, 0.9]) for T in limits]
            low, median, high = zip(*q)
            ax.fill_between(fhn.AMPLITUDES, low, high, color=color, alpha=0.15, lw=0)
            ax.plot(fhn.AMPLITUDES, median, '-o', color=color, ms=2.5, lw=0.9, label=label)
        ax.set_xscale('log')
        ax.set_xlim(0.0015, 0.7)
        ax.set_xticks([0.002, 0.01, 0.05, 0.2])
        ax.set_xticklabels(['0.2%', '1%', '5%', '20%'])
        ax.set_yscale('log')
        ax.set_ylim(35, 1300)
        ax.set_yticks([50, 100, 200, 500, 1000])
        ax.axvline(0.05, color=GREY, lw=0.5, ls=':', zorder=0)
        ax.set_xlabel(r'Perturbation amplitude $\delta$')
        if letter == 'A':
            for d in (0.05, 0.005):
                T = F.limits('bred', d, 1)
                ax.plot([d, d], [np.median(T[~upper]), np.median(T[upper])], 'o', ms=3.2, mfc='white', mec=TEAL,
                        mew=0.8, zorder=4)
            ax.set_yticklabels(['50', '100', '200', '500', '1000'])
            ax.set_ylabel(r'$T_e^*$ (t.u.)')
            handles, labels = ax.get_legend_handles_labels()
            handles.append(Line2D([], [], ls='none', marker='o', ms=3.2, mfc='white', mec=TEAL, mew=0.8))
            ax.legend(handles, labels + ['Bred'], loc='upper right')
        else:
            ax.set_yticklabels([])
    save(fig, filepath, 'figS2', 600)


def _majority_limits(F, delta):
    """Limits under the criterion of panel B: at least half of the members reach the event threshold."""
    fraction = F.score('gaussian', delta, 1, column='fraction_above_threshold')
    return es.compute_limit(np.where(np.isnan(fraction), np.nan, np.where(fraction >= 0.5, 1, -1)))[0]
