"""What the figures share: colours, styles, helper functions, and the panels that show several systems in one way.

The figures of each system are in figures_fhn.py, figures_kolmogorov.py and figures_heatwave.py, and those that put
the systems together in figures_combined.py. All are saved as png and pdf in filepath/results_figures.
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy import stats

import event_statistics as st

CM = 1 / 2.54                                  # inches
INK, GREY = '#222222', '#9A9A9A'
BLUE, AMBER, VERMILION = '#2171B5', '#E69F00', '#D55E00'
TEAL, PURPLE = '#1C9A8E', '#9A4FB8'
RUN_COLORS = (INK, TEAL, PURPLE)               # main run and the two alternatives to it, in every system
FIELD = 'PuOr_r'                               # vorticity
SCORE = dict(cmap=mpl.colormaps['RdBu'], norm=mpl.colors.Normalize(-1, 1))     # colours of the score S_e

STYLE = {
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
    'axes.linewidth': 0.5, 'lines.linewidth': 0.8,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.minor.size': 1.2, 'ytick.minor.size': 1.2,
    'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.labelpad': 2, 'axes.titlepad': 3,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
    'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': 0.4,
    'legend.borderaxespad': 0.2, 'legend.labelspacing': 0.3,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150,
}

# Fig. 2 and Figs. S1 and S4 of the paper have a style of their own
_installed = {f.name for f in mpl.font_manager.fontManager.ttflist}
FONT = next((f for f in ('Nimbus Sans', 'Helvetica', 'Arial') if f in _installed), 'DejaVu Sans')
INK_HW, AXIS_HW = '#0b0b0b', '#52514e'
STYLE_HW = {
    'font.family': FONT, 'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': f'{FONT}:italic', 'mathtext.bf': f'{FONT}:bold', 'mathtext.sf': FONT,
    'mathtext.bfit': f'{FONT}:italic:bold', 'mathtext.cal': FONT,
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'legend.title_fontsize': 7, 'axes.edgecolor': AXIS_HW, 'axes.labelcolor': INK_HW,
    'xtick.color': AXIS_HW, 'ytick.color': AXIS_HW, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'hatch.linewidth': 0.5}


def use_style(style=STYLE, **changes):
    """
    Default settings of matplotlib with the given style. Call it under mpl.rc_context(), which restores the
    settings of the user after the figure.
    """
    plt.rcdefaults()
    plt.rcParams.update({**style, **changes})


def save(fig, filepath, name, dpi):
    """
    Save a figure as png and pdf in filepath/results_figures.
    """
    folder = os.path.join(filepath, 'results_figures')
    os.makedirs(folder, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(folder, f'{name}.{ext}'), dpi=dpi, facecolor='white')
    plt.close(fig)
    print(f'Saved {name}.png and {name}.pdf to {folder}', flush=True)


def axes_cm(fig, x, y, w, h, **kw):
    """
    Axes at an absolute position in cm from the lower-left corner of the figure.
    """
    width, height = fig.get_size_inches() / CM
    return fig.add_axes([x / width, y / height, w / width, h / height], **kw)


def text_cm(fig, x, y, s, **kw):
    """
    Text at an absolute position in cm from the lower-left corner of the figure.
    """
    width, height = fig.get_size_inches() / CM
    return fig.text(x / width, y / height, s, **kw)


def minus(value):
    """
    Number as text, with a true minus sign.
    """
    return (value if isinstance(value, str) else f'{value:g}').replace('-', '\u2212')


def frame(ax, lw=0.5, color=INK):
    """
    Show all four sides of the axes.
    """
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(lw)
        s.set_edgecolor(color)


## ------------------------
## Panels of Fig. 1: one example event, and the scores of all events
## ------------------------

LW_LIMIT = 1.3                                # every T_e* mark
XLABEL = r'$t - t_e$ (t.u.)'
W1, H1 = 17.8, 12.2                     # cm
COLS1 = [0.95, 5.14, 0.71, 9.35, 0.42, 0.22, 1.01]
ROWS1 = [0.06, 0.40, 0.26, 0.56, 3.97, 0.86, 0.40, 0.26, 0.56, 3.97, 0.86, 0.04]
STRIP1, SKILL1, GAP1 = 1.25, 1.05, 0.12          # heights of the q(t) and S_e(T) strips and the gap between them


def fx(cm):
    """
    Centimetres as a fraction of the width of Fig. 1.
    """
    return cm / W1


def fy(cm):
    """
    Centimetres as a fraction of the height of Fig. 1.
    """
    return cm / H1


def score_matrix(span, *scores):
    """
    Scores (event, lead) for the leads 1..span (column 0 is unused), filled from one or more runs.
    """
    out = np.full((len(scores[0]), span + 1), np.nan)
    for S in scores:
        S = S[:, :span]
        out[:, 1:S.shape[1] + 1] = np.where(np.isfinite(S), S, out[:, 1:S.shape[1] + 1])
    return out


def rank_order(S, limit):
    """
    Largest T_e* first; ties are ordered by the summed skill up to T_e*.
    """
    M = np.clip(S[:, 1:], 0, None)
    M[np.arange(1, S.shape[1])[None, :] > limit[:, None]] = 0
    return np.lexsort((-M.sum(1), -limit))


def score_map(ax, S, limit, order, major, minor):
    """
    Score of every event (rows, in the given order) against the start of the forecast; black marks show T_e*.
    """
    n, span = len(order), S.shape[1] - 1
    ax.pcolormesh(np.arange(-span, 1), np.arange(n + 1), S[:, 1:][order][:, ::-1], **SCORE,
                  shading='flat', rasterized=True)
    ax.vlines(-limit[order], np.arange(n), np.arange(n) + 1, colors='black', lw=LW_LIMIT)
    ax.set_xlim(-span, 0)
    ax.set_ylim(n, 0)
    ax.set_yticks([])
    ax.set_ylabel(f'Events (n = {n})', labelpad=3)
    ax.set_xticks(np.arange(-span, 1, major))
    ax.set_xticks(np.arange(-span, 1, minor), minor=True)
    ax.set_xticklabels([minus(v) for v in np.arange(-span, 1, major)])
    ax.set_xlabel(XLABEL)
    frame(ax)


def density_strip(ax, limit, span, major, minor, t_lambda, lam_major, lam_minor, bandwidth):
    """
    Kernel density of T_e* with the (t - t_e) / T_lambda axis on top.
    """
    x = np.linspace(-span, 0, 1200)
    d = stats.gaussian_kde(-limit, bw_method=bandwidth / np.std(limit, ddof=1))(x)
    ax.fill_between(x, 0, d, color='#EBEBEB', lw=0, zorder=1)
    ax.plot(x, d, color=INK, lw=0.7, zorder=2)
    ax.set_ylim(0, d.max() * 1.12)
    ax.set_yticks([])
    ax.set_xlim(-span, 0)
    ax.set_xticks(np.arange(-span, 1, major))
    ax.set_xticks(np.arange(-span, 1, minor), minor=True)
    ax.tick_params(axis='x', which='both', direction='in', labelbottom=False)
    ax.grid(True, axis='x', linestyle='--', alpha=0.5, linewidth=0.4, zorder=0)
    frame(ax)
    top = ax.secondary_xaxis('top', functions=(lambda v: v / t_lambda, lambda v: v * t_lambda))
    top.xaxis.set_major_locator(mpl.ticker.MultipleLocator(lam_major))
    top.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(lam_minor))
    top.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: minus(round(v, 6))))
    top.tick_params(axis='x', which='both', pad=1.5)
    top.set_xlabel(r'$(t - t_e)\,/\,T_\lambda$', labelpad=2.5)
    top.spines['top'].set_linewidth(0.5)


def time_strip(ax, t, q, threshold, limit, xticks, yticks, ylim, labels):
    """
    q(t) with the exceedance shaded, t_e (dotted) and t_e - T_e* (thick).
    """
    ax.fill_between(t, threshold, q, where=q >= threshold, color=AMBER, alpha=0.45, lw=0, zorder=2)
    ax.plot(t, q, color=INK, lw=0.8, zorder=3)
    ax.axhline(threshold, color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=INK, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.axvline(-limit, color='black', lw=LW_LIMIT, zorder=1)
    if labels:
        for x, s in ((0, r' $t_e$'), (-limit, r' $t_e - T_e^*$')):
            ax.text(x, 1.0, s, transform=ax.get_xaxis_transform(), ha='left', va='top', fontsize=6)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.tick_params(axis='x', labelbottom=False)


def score_strip(ax, S, limit, xlim, step, xticks):
    """
    S_e(T) of the example event at t - t_e = -T; the diamond at lead 0 is S_e = 1 by construction.
    """
    T = np.arange(1, len(S))
    keep = T <= -xlim[0]
    T, y = T[keep], S[1:][keep]
    ax.axhline(0, color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=INK, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.axvline(-limit, color='black', lw=LW_LIMIT, zorder=1)
    ax.plot(-T, y, color=INK, lw=0.7, zorder=2)
    d = (T % step == 0) | (T == limit) | (T == limit + 1)
    ax.scatter(-T[d], y[d], c=y[d], **SCORE, s=7, edgecolors=INK, linewidths=0.35, zorder=3, clip_on=False)
    ax.plot([0, -T[0]], [1.0, y[0]], color=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    ax.plot(0, 1.0, 'D', ms=2.6, mfc=SCORE['cmap'](1.0), mec=INK, mew=0.4, zorder=4, clip_on=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(min(-0.3, y.min() - 0.12), 1.18)
    ax.set_yticks([0, 1])
    ax.set_xticks(xticks)
    ax.set_xticklabels([minus(v) for v in xticks])
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(r'$S_e(T)$', labelpad=1)


def point_at_row(fig, ax, row):
    """
    Short arrow from the right at the example event's row.
    """
    tr = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    ends = []
    for shift in (8.5, 0.8):
        t = tr + mpl.transforms.ScaledTranslation(shift / 72, 0, fig.dpi_scale_trans)
        ends.append(fig.transFigure.inverted().transform(t.transform((1, row + 0.5))))
    fig.add_artist(FancyArrowPatch(*ends, transform=fig.transFigure, arrowstyle='-|>,head_length=0.4,head_width=0.2',
                                   mutation_scale=7, lw=0.6, color=INK, shrinkA=0, shrinkB=0, zorder=8))


def small_colorbar(fig, image, box, ticks, title, **kw):
    """
    Colour bar in the given box, with a title.
    """
    cb = fig.colorbar(image, cax=fig.add_axes(box), **kw)
    cb.set_ticks(ticks)
    cb.set_ticklabels([minus(v) for v in ticks])
    cb.ax.tick_params(length=1.5, pad=1, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title(title, fontsize=7, pad=2)


## ------------------------
## Rows of Fig. 3: limits in different ensembles, models and forecasting systems
## ------------------------

SEED3 = 20261111                                        # display jitter
W3, ROW3 = 8.7, 4.6                                     # width and height of a row (cm)
STYLE3 = {'lines.linewidth': 0.6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6}


def limits_row(fig, y0, title, letters, limits, reference, top, ticks, scatter_range, scatter_ticks, jitter):
    """
    Left: fraction of events with T_e* >= T. Right: T_e* of the alternatives against the reference.
    """
    names, colors = list(limits), dict(zip(limits, RUN_COLORS))
    text_cm(fig, 0.10, y0 + ROW3 - 0.28, title, fontsize=7, fontweight='bold')
    for x, s in ((0.10, letters[0]), (4.45, letters[1])):
        text_cm(fig, x, y0 + ROW3 - 0.82, s, fontsize=9, fontweight='bold')

    ax = axes_cm(fig, 0.95, y0 + 0.72, 3.25, 2.66)
    lead = np.arange(0, top + 1)
    for name in names:
        fraction = (limits[name][None, :] >= lead[:, None]).mean(1)
        # where="pre": an event leaves the curve immediately after its T_e*
        ax.step(lead, fraction, where='pre', color=colors[name], lw=1.0, label=name,
                zorder=3 if name == names[0] else 2)
    ax.set_xlim(0, ticks[1])
    ax.set_ylim(0, 1.03)
    ax.set_xticks(ticks[0])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(['0', '0.5', '1'])
    ax.set_xlabel(r'$T$ (t.u.)')
    ax.set_ylabel('Fraction predictable')
    ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.93), fontsize=5.5, handlelength=1.0, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.0)

    ax = axes_cm(fig, 5.45, y0 + 0.72, 2.66, 2.66)
    rng = np.random.default_rng(SEED3)
    ax.plot(scatter_range, scatter_range, color='#7A7A7A', lw=0.6, ls=(0, (3, 2)), zorder=1)
    x, handles = limits[names[0]], []
    for name, marker, size in zip(names[1:], 'os', (2.4, 2.2)):
        y = limits[name]
        rho = st.spearman(x, y)
        ax.plot(x + rng.uniform(-jitter, jitter, len(x)), y + rng.uniform(-jitter, jitter, len(x)), marker, ms=size,
                mfc=colors[name], mec='none', alpha=0.75, zorder=3)
        handles.append(Line2D([], [], ls='none', marker=marker, ms=3.0, mfc=colors[name], mec='none',
                              label=rf'{name}  $\rho$ = {rho:.2f}'))
    ax.set_xlim(scatter_range)
    ax.set_ylim(scatter_range)
    ax.set_xticks(scatter_ticks)
    ax.set_yticks(scatter_ticks)
    ax.set_xlabel(rf'$T_e^*$, {reference} (t.u.)')
    ax.set_ylabel(r'$T_e^*$ (t.u.)')
    height = fig.get_size_inches()[1] / CM
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(4.95 / W3, (y0 + ROW3 - 0.42) / height),
               fontsize=5.5, handletextpad=0.2, labelspacing=0.25, borderaxespad=0.0)
