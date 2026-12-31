"""Figures of the Kolmogorov flow: panels of Figs. 1, 3 and 4, and Figs. S3, S5 and S6 of the SI Appendix."""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import event_statistics as st
import kolmogorov as kol
from postprocessing import (AMBER, BLUE, CM, FIELD, GAP1, GREY, H1, INK, ROW3, RUN_COLORS, SKILL1, STRIP1, STYLE3,
                            VERMILION, W1, W3, axes_cm, density_strip, frame, fx, fy, limits_row, minus, point_at_row,
                            rank_order, save, score_map, score_matrix, score_strip, small_colorbar, text_cm,
                            time_strip, use_style)

KOL_SPAN, KOL_WINDOW = 15, (-8, 2)              # Fig. 1: leads in D, times in C
KOL_SNAPSHOTS = (-5, -3, 0)
SNAP_COLORS = ('black', '#009E73', AMBER)
VORTICITY_RANGE = 20.0
COLORS4 = [INK, '#A6A6A6', BLUE, '#A6A6A6', AMBER, '#A6A6A6', '#A6A6A6', VERMILION]     # full, 0.15, ..., 0.45
INSETS4 = ('full', '0.20', '0.30', '0.45')
MODEL_COLORS = dict(zip(kol.MODELS, RUN_COLORS))
GREYS_S3 = LinearSegmentedColormap.from_list('greys', ['#F7F7F7', '#D9D9D9', '#A3A3A3', '#5E5E5E', '#2B2B2B'])
CUTOFF_COLORS = {'full': INK, '0.20': BLUE, '0.30': AMBER, '0.45': VERMILION}
REFILL_CUTOFFS = kol.CUTOFFS[1:]


## ------------------------
## Panels of the figures that put the systems together
## ------------------------

def scores_and_example(fig, gs, K):
    """Fig. 1 C, D: one event, and the scores of all events. Returns the axes of D."""
    S, T, peak = score_matrix(KOL_SPAN, K.score()), K.limits(), K.catalog.peak_index[kol.EXAMPLE_EVENT]
    assert np.isfinite(S[:, 1:]).all()
    order = rank_order(S, T)
    frames = np.arange(round(KOL_WINDOW[0] / kol.DT), round(KOL_WINDOW[1] / kol.DT) + 1)
    t, q = frames * kol.DT, np.asarray(K.q[peak + frames])
    fields = [kol.vorticity_from_spectrum(K.initial_state(kol.EXAMPLE_EVENT, -s)) if s else
              np.load(os.path.join(K.folder, 'example_vorticity.npy')) for s in KOL_SNAPSHOTS]

    strip = fig.add_subplot(gs[8, 3])
    axD = fig.add_subplot(gs[9, 3], sharex=strip)
    score_map(axD, S, T, order, 3, 1)
    density_strip(strip, T, KOL_SPAN, 3, 1, K.lyapunov_time(), 1, 0.2, bandwidth=0.6)
    point_at_row(fig, axD, int(np.flatnonzero(order == kol.EXAMPLE_EVENT)[0]))

    col = gs[8:10, 1].get_position(fig)
    width = col.width - fx(0.62)
    axCs = fig.add_axes([col.x0, col.y0, width, fy(SKILL1)])
    axCq = fig.add_axes([col.x0, col.y0 + fy(SKILL1 + GAP1), width, fy(STRIP1)], sharex=axCs)
    T_ex, xticks = T[kol.EXAMPLE_EVENT], [-8, -6, -4, -2, 0, 2]
    time_strip(axCq, t, q, K.threshold, T_ex, xticks, [10, 20], (4, 27), False)
    axCq.set_ylabel(r'$q=\langle\omega^2\rangle$', labelpad=1)
    score_strip(axCs, S[kol.EXAMPLE_EVENT], T_ex, KOL_WINDOW, 1, xticks)
    for ax in (axCq, axCs):
        ax.yaxis.set_label_coords(-fx(0.62) / width, 0.5)
    gap, lead = 0.12, 0.50
    side = (width * W1 + lead - 2 * gap) / 3
    base = SKILL1 + GAP1 + STRIP1 + 0.15
    y0 = col.y0 + fy(base + 0.5 * (col.height * H1 - base - side) - 0.14)
    for k, (s, field, c) in enumerate(zip(KOL_SNAPSHOTS, fields, SNAP_COLORS)):
        ax = fig.add_axes([col.x0 + fx(k * (side + gap) - lead), y0, fx(side), fy(side)])
        imC = ax.imshow(field.T, origin='lower', cmap=FIELD, vmin=-VORTICITY_RANGE, vmax=VORTICITY_RANGE,
                        aspect='auto', interpolation='bilinear', rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        frame(ax, lw=1.1, color=c)
        ax.set_title('$t_e$' if s == 0 else r'$t_e - T_e^*$' if s == -T_ex else f'$t_e - {-s}$', fontsize=6, pad=2)
        axCq.plot(s, float(np.interp(s, t, q)), 'o', ms=3.6, mfc=c, mec='white', mew=0.6, zorder=6)
    small_colorbar(fig, imC, [col.x0 + width + fx(0.12), y0 + fy(0.08 * side), fx(0.12), fy(0.72 * side)],
                   [-20, 0, 20], r'$\omega$')
    return axD


def limits_of_models(fig, y0, K):
    """Fig. 3 C, D, with the lower edge at y0 (cm)."""
    limits_row(fig, y0, 'Kolmogorov flow', 'CD', {m: K.limits(m) for m in kol.MODELS}, 'Conv', 14, ([0, 4, 8, 12], 14),
               (0, 14), [0, 4, 8, 12], 0.3)


def cutoff_correlation(fig, K, x0, y0, w, h):
    """
    Fig. 4B: rank correlation between filtered and full-state limits; insets show the filtered vorticity 3 t.u. before
    the event.
    """
    full = K.limits()
    rho, ci = [1.0], [(1.0, 1.0)]
    for c in kol.CUTOFFS:
        filtered = K.limits(cutoff=c)
        r, low, high = st.spearman_ci(full, filtered, seed=kol.SEED_CUTOFF)
        rho.append(r)
        ci.append((low, high))
    lam = np.r_[1 / 64, [float(c) for c in kol.CUTOFFS]]
    ax = axes_cm(fig, x0, y0, w, h)
    ax.fill_between(lam, *np.transpose(ci), color='black', alpha=0.12, lw=0, zorder=1)
    ax.plot(lam, rho, color='black', zorder=3)
    ax.scatter(lam, rho, s=16, c=COLORS4, edgecolor='white', lw=0.4, zorder=4)
    ax.axvline(0.25, color='#595959', lw=0.7, ls=(0, (4, 2)), zorder=2)
    ax.text(0.257, 0.025, r'$\lambda_f$ (forcing scale, $k_f$ = 4)', ha='left', va='bottom', fontsize=6)
    ax.text(1 / 64, 0.955, 'full', ha='center', va='top', fontsize=6)
    ax.set_xticks(lam)
    ax.set_xticklabels(['0.016', *kol.CUTOFFS])
    ax.set_xlim(0, 0.47)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r'Cutoff $\lambda_c/L$')
    ax.set_ylabel(r'Spearman $\rho$' '\n(filtered vs. full)')
    top = ax.secondary_xaxis('top')
    top.set_xticks(lam)
    top.set_xticklabels(['64', '6.7', '5', '4', '3.3', '2.9', '2.5', '2.2'])
    top.tick_params(width=0.5, length=2.0, pad=1.5, labelsize=6)
    top.spines['top'].set_linewidth(0.5)
    ax.annotate('$k_c$', xy=(0.083, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 3.5),
                textcoords='offset points', ha='center', va='bottom', fontsize=7)
    omega = kol.vorticity_from_spectrum(K.initial_state(kol.EXAMPLE_EVENT, 3))
    size, gap = 1.3, 0.25
    for i, c in enumerate(INSETS4):
        x = x0 + 0.2 + i * (size + gap) if i < 2 else x0 + w - 0.05 - (4 - i) * size - (3 - i) * gap
        y = y0 + 0.15 if i < 2 else y0 + h - 0.08 - size
        inset = axes_cm(fig, x, y, size, size)
        inset.imshow(kol.lowpass(omega, c).T, origin='lower', cmap=FIELD, vmin=-10, vmax=10, interpolation='bilinear')
        inset.set_xticks([])
        inset.set_yticks([])
        for s in inset.spines.values():
            s.set_visible(True)
            s.set_color(COLORS4[('full', *kol.CUTOFFS).index(c)])
            s.set_linewidth(1.2)
        inset.text(0.04, 0.96, c, transform=inset.transAxes, ha='left', va='top', fontsize=6,
                   bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.6))
    return ax


## ------------------------
## Figures
## ------------------------

@mpl.rc_context()
def plot_fig3cd(filepath):
    """
    Fig. 3 C, D of the paper: limits in the three diffusion models.
    """
    use_style(**STYLE3)
    fig = plt.figure(figsize=(W3 * CM, ROW3 * CM))
    limits_of_models(fig, 0, kol.Events(filepath))
    save(fig, filepath, 'fig3cd', 600)


@mpl.rc_context()
def plot_figS3(filepath):
    """
    Fig. S3 of the paper: groups of Kolmogorov events with low and high limits across the diffusion models (A), and
    their error in perturbed simulations (B).
    """
    use_style()
    K = kol.Events(filepath)
    limits = {m: K.limits(m) for m in kol.MODELS}
    groups = {m: (st.group_weights(T, 'low'), st.group_weights(T, 'high')) for m, T in limits.items()}
    fig = plt.figure(figsize=(8.7 * CM, 4.7 * CM))
    axA, axB = _group_transfer(fig, limits, groups), _group_dns_error(fig, groups, K)
    for label in (*axA.get_xticklabels(), *axA.get_yticklabels(), *axB.get_xticklabels()):
        label.set_color(MODEL_COLORS[label.get_text()])
    for x, s, title in ((0.05, 'A', r'$\Delta T_e^*$ (t.u.), high − low'),
                        (4.40, 'B', r'DNS error gap $\Delta\varepsilon$, low − high')):
        text_cm(fig, x, 4.62, s, fontsize=8, fontweight='bold', va='top')
        text_cm(fig, x + 0.37, 4.55, title, fontsize=6, va='top')
    save(fig, filepath, 'figS3', 600)


@mpl.rc_context()
def plot_figS5(filepath):
    """
    Fig. S5 of the paper: filtered initial vorticity (A), and filtered against unfiltered limits at every cutoff (B).
    """
    use_style()
    K = kol.Events(filepath)
    omega = kol.vorticity_from_spectrum(K.initial_state(kol.EXAMPLE_EVENT, 3))
    full = K.limits()
    jx, jy = np.random.default_rng(3).uniform(-0.25, 0.25, (2, len(full)))
    fig = plt.figure(figsize=(17.8 * CM, 5.6 * CM))
    side, step, x0, y0 = 1.78, 2.0, 0.55, 3.05
    for j, c in enumerate(('full', *kol.CUTOFFS)):
        x = x0 + j * step
        ax = axes_cm(fig, x, y0, side, side)
        image = ax.imshow(kol.lowpass(omega, c).T, origin='lower', cmap=FIELD, vmin=-10, vmax=10,
                          interpolation='bilinear')
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(CUTOFF_COLORS.get(c, '#A6A6A6'))
            s.set_linewidth(1.4 if c in CUTOFF_COLORS else 0.8)
        title = (('unfiltered', r'$k_c$ = 64') if c == 'full' else
                 (rf'$\lambda_c/L$ = {c}', rf'$k_c$ = {1 / float(c):.2g}'))
        ax.set_title('\n'.join(title), fontsize=5.6, pad=2, linespacing=1.1)
        if c == 'full':
            continue
        ax = axes_cm(fig, x, 0.7, side, side)
        T, color = K.limits(cutoff=c), CUTOFF_COLORS.get(c, '#7A7A7A')
        zero = T == 0                                             # unresolved events
        ax.scatter((full + jx)[~zero], (T + jy)[~zero], s=2.2, color=color, alpha=0.75, lw=0, zorder=3)
        ax.scatter((full + jx)[zero], T[zero], s=4, facecolor='none', edgecolor=color, lw=0.45, zorder=3)
        ax.plot([0, 14], [0, 14], color=GREY, lw=0.4, ls='--', zorder=1)
        ax.set_xlim(-0.5, 14)
        ax.set_ylim(-0.5, 14)
        ax.set_xticks([0, 6, 12])
        ax.set_yticks([0, 6, 12])
        ax.tick_params(labelsize=5.2, labelleft=(j == 1))
        ax.text(0.05, 0.97, rf'$\rho$ = {st.spearman(full, T):.2f}', transform=ax.transAxes, va='top', fontsize=5.3)
        if j == 1:
            ax.set_ylabel(r'Filtered $T_e^*$', fontsize=5.8, labelpad=1)
        if j == 4:
            ax.set_xlabel(r'Unfiltered $T_e^*$ (t.u.)', fontsize=6, labelpad=1)
    cb = fig.colorbar(image, cax=axes_cm(fig, x0 + 8 * step - 0.05, y0 + 0.15, 0.12, side - 0.3), ticks=[-10, 0, 10])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.5, length=1.5)
    cb.ax.set_title(r'$\omega$', fontsize=6, pad=2)
    key = axes_cm(fig, 0.1, 0.7, 1.2, side)
    key.axis('off')
    key.scatter([0.1], [0.62], s=2.2, color='#7A7A7A')
    key.text(0.22, 0.62, 'event', fontsize=5.1, va='center')
    key.scatter([0.1], [0.40], s=4, facecolor='none', edgecolor='#7A7A7A', lw=0.45)
    key.text(0.22, 0.40, 'unresolved', fontsize=5.1, va='center')
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    for y, s in ((5.5, 'A'), (2.75, 'B')):
        text_cm(fig, 0.08, y, s, fontsize=8, fontweight='bold', va='top')
    save(fig, filepath, 'figS5', 600)


@mpl.rc_context()
def plot_figS6(filepath):
    """
    Fig. S6 of the paper: refilling the removed scales restores the initial enstrophy (A) but not the limits (B).
    """
    use_style()
    K = kol.Events(filepath)
    x = [float(c) for c in REFILL_CUTOFFS]
    q = pd.read_csv(os.path.join(K.folder, 'refill_initial_enstrophy.csv')).groupby('cutoff').mean()
    enstrophy = [100 * q[band] / q.unfiltered for band in ('filtered', 'refilled')]
    full = K.limits().mean()
    limit = [[100 * K.limits(cutoff=c, band=band).mean() / full for c in REFILL_CUTOFFS]
             for band in ('none', 'refilled')]
    fig = plt.figure(figsize=(17.8 * CM, 5.0 * CM))
    for k, ((filtered, refilled), label) in enumerate(((enstrophy, 'Initial enstrophy (% of unfiltered)'),
                                                       (limit, r'Mean $T_e^*$ (% of unfiltered)'))):
        ax = axes_cm(fig, 1.5 + k * 8.9, 0.95, 7.1, 3.75)
        ax.axhline(100, color=INK, lw=0.5, zorder=1)
        ax.text(0.468, 101.5, 'unfiltered', fontsize=5.6, ha='right', va='bottom')
        ax.axvline(0.25, color=GREY, lw=0.5, ls=':', zorder=0)
        ax.text(0.253, 104, r'$\lambda_f$', fontsize=5.8, color=GREY, va='center')
        ax.plot(x, filtered, '--o', color=GREY, ms=3.2, mfc='white', mew=0.8, zorder=3, label='filtered')
        ax.plot(x, refilled, '-o', color=INK, ms=3.2, zorder=4, label='refilled')
        ax.set_xticks(x)
        ax.set_xticklabels(REFILL_CUTOFFS)
        ax.set_xlim(0.185, 0.47)
        ax.set_ylim(20, 108)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel(r'Cutoff $\lambda_c/L$')
        ax.set_ylabel(label)
        if k == 0:
            ax.legend(loc='lower center', bbox_to_anchor=(0.62, 0.0), fontsize=5.8)
        ax.text(-0.2, 1.0, 'AB'[k], transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
    save(fig, filepath, 'figS6', 600)


## ------------------------
## Panels of Fig. S3
## ------------------------

def _group_transfer(fig, limits, groups):
    """High-minus-low difference in mean T_e*: groups defined in one model (row), T_e* from another (column)."""
    ax = axes_cm(fig, 1.45, 0.55, 2.55, 2.55)
    for i, a in enumerate(kol.MODELS):
        for j, b in enumerate(kol.MODELS):
            low, high = groups[a]
            d = st.group_difference(limits[b], high, low)
            face = '#F4F4F4' if i == j else GREYS_S3(np.clip(d / 5, 0, 1))
            dark = np.dot(to_rgb(face), [0.299, 0.587, 0.114]) < 0.5
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=face, ec='white', lw=1.2))
            ax.text(j, i, f'{d:.1f}' if i == j else f'+{d:.1f}', ha='center', va='center', fontsize=6,
                    color='#A0A0A0' if i == j else 'white' if dark else INK)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xticks(range(3))
    ax.set_xticklabels(kol.MODELS)
    ax.set_yticks(range(3))
    ax.set_yticklabels(kol.MODELS)
    ax.tick_params(length=0, pad=1.5)
    ax.spines[:].set_visible(False)
    ax.set_xlabel(r'$T_e^*$ evaluated in')
    ax.set_ylabel('Groups defined by')
    return ax


def _group_dns_error(fig, groups, K):
    """Low-minus-high difference in DNS error with bootstrap interval and permutation null distribution."""
    ax = axes_cm(fig, 5.45, 0.75, 3.15, 3.25)
    error = K.dns_error()
    for k, (m, marker, size) in enumerate(zip(kol.MODELS, 'oos', (3.4, 3.4, 3.0))):
        low, high = groups[m]
        d, p, null = st.group_permutation(error, low, high, two_sided=False, seed=kol.SEED_GROUPS + 100 + k)
        lo, hi = st.group_difference_ci(error, low, high, seed=kol.SEED_GROUPS + 200 + k)
        violin = ax.violinplot(null, positions=[k], widths=0.55, showextrema=False, points=200, bw_method=0.25)
        for body in violin['bodies']:
            body.set(facecolor='#E3E3E3', edgecolor='none', alpha=1.0)
        ax.plot([k, k], [lo, hi], color=MODEL_COLORS[m], lw=1.0, solid_capstyle='butt', zorder=3)
        ax.plot(k, d, marker, ms=size, mfc=MODEL_COLORS[m], mec='white', mew=0.4, zorder=4)
        ax.text(k, hi + 0.07, rf'$p$ = {p:.4f}' if p < 0.0005 else rf'$p$ = {p:.3f}', ha='center', va='bottom',
                fontsize=5, color=GREY)
    ax.axhline(0, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(kol.MODELS)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-1.0, 2.6)
    ax.set_yticks([-1, 0, 1, 2])
    ax.set_yticklabels([minus(v) for v in (-1, 0, 1, 2)])
    ax.set_xlabel('Groups defined by')
    ax.set_ylabel(r'$\Delta\varepsilon$')
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.0, marker='o', ms=3.0, mfc=INK, mec='white', mew=0.4,
                              label='Observed, 95% CI'), Patch(fc='#E3E3E3', ec='none', label='Permutation null')],
              loc='upper right', bbox_to_anchor=(1.0, 1.03), fontsize=5.5, handlelength=1.0, handletextpad=0.4,
              labelspacing=0.25, borderaxespad=0.0)
    return ax
