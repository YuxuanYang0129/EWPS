"""Figures of the two idealized systems: scores, limits, their comparison and their sources.

The functions read data/datasets/fhn and data/datasets/kolmogorov in filepath and save each figure as png and pdf in
filepath/results_<system>/figures, those that show both systems in filepath/results_fhn_kolmogorov/figures.
mpl.rc_context() restores the settings of matplotlib after each one.
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from scipy.stats import gaussian_kde

import event_score as es
import event_statistics as st
import fhn
import kolmogorov as kol
from postprocessing import _save

FOLDER = 'fhn_kolmogorov'                      # results of the figures that show both systems
CM = 1 / 2.54
INK, GREY = "#222222", "#9A9A9A"
BLUE, AMBER, VERMILION = "#2171B5", "#E69F00", "#D55E00"
TEAL, PURPLE = "#1C9A8E", "#9A4FB8"          # first / second alternative ensemble or model
FIELD = "PuOr_r"                              # vorticity

STYLE = {
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "lines.linewidth": 0.8,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "axes.titlepad": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
}


## ------------------------
## Main methods for users
## ------------------------

@mpl.rc_context()
def plot_event_scores(filepath):
    """
    Fig. 1 of the paper: scores and limits of all events in the FHN network (A, B) and the Kolmogorov flow (C, D).
    """
    print('Plotting [plot_event_scores]')
    _use_style(**{"axes.titlepad": 6.0})
    F, K = fhn.Events(filepath), kol.Events(filepath)
    # ---------------- data
    ev = F.catalog
    S_fhn, T_fhn = _score_matrix(FHN_SPAN, F.score(), F.score("reference_later_leads")), F.limits()
    S_kol, T_kol = _score_matrix(KOL_SPAN, K.score()), K.limits()
    assert np.isfinite(S_fhn[:, 1:]).all() and np.isfinite(S_kol[:, 1:]).all()
    ord_fhn, ord_kol = _rank_order(S_fhn, T_fhn), _rank_order(S_kol, T_kol)

    x_units = np.load(os.path.join(F.folder, "example_units.npy"))                    # x_i(t), t - t_e = -90..10
    t_fhn = np.arange(FHN_WINDOW[0], FHN_WINDOW[1] + 1)
    q_fhn = np.asarray(F.q[ev.peak_index[FHN_EXAMPLE] + t_fhn])

    peak = K.catalog.peak_index[KOL_EXAMPLE]
    frames = np.arange(round(KOL_WINDOW[0] / kol.DT), round(KOL_WINDOW[1] / kol.DT) + 1)
    t_kol, q_kol = frames * kol.DT, np.asarray(K.q[peak + frames])
    fields = [kol.vorticity_from_spectrum(K.initial_state(KOL_EXAMPLE, -s)) if s else
              np.load(os.path.join(K.folder, "example_vorticity.npy")) for s in KOL_SNAPSHOTS]

    # ---------------- layout
    fig = plt.figure(figsize=(W1 * CM, H1 * CM))
    gs = GridSpec(len(ROWS1), len(COLS1), figure=fig, width_ratios=COLS1, height_ratios=ROWS1,
                  left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)

    # B, D: skill of every event
    heat = []
    for top_row, S, T, order, ticks, lam, bw in (
            (3, S_fhn, T_fhn, ord_fhn, (40, 10), (F.lyapunov_time(), 0.2, 0.05), 3.0),
            (8, S_kol, T_kol, ord_kol, (3, 1), (K.lyapunov_time(), 1, 0.2), 0.6)):
        strip = fig.add_subplot(gs[top_row, 3])
        ax = fig.add_subplot(gs[top_row + 1, 3], sharex=strip)
        _score_map(ax, S, T, order, *ticks)
        _density_strip(strip, T, S.shape[1] - 1, *ticks, *lam, bw)
        heat.append(ax)
    axB, axD = heat

    # A: one FHN event
    col = gs[3:5, 1].get_position(fig)
    width = col.width - _fx(0.62)
    axAs = fig.add_axes([col.x0, col.y0, width, _fy(SKILL1)])
    axAq = fig.add_axes([col.x0, col.y0 + _fy(SKILL1 + GAP1), width, _fy(STRIP1)], sharex=axAs)
    base = _fy(SKILL1 + GAP1 + STRIP1 + 0.10)
    axA = fig.add_axes([col.x0, col.y0 + base, width, col.height - base], sharex=axAq)
    imA = axA.imshow(x_units, aspect="auto", cmap=RASTER, interpolation="nearest", origin="lower", vmin=0, vmax=1,
                     extent=(t_fhn[0] - 0.5, t_fhn[-1] + 0.5, 0.5, 101.5), rasterized=True)
    axA.axvline(0, color="white", lw=0.5, ls=(0, (1, 1.5)))
    axA.axvline(-T_fhn[FHN_EXAMPLE], color="black", lw=LW_LIMIT)
    axA.set_yticks([1, 101]); axA.set_ylabel("Unit $i$", labelpad=1)
    axA.tick_params(axis="x", labelbottom=False)
    _frame(axA)
    pA = axA.get_position()
    _small_colorbar(fig, imA, [pA.x1 + _fx(0.12), pA.y0 + 0.08 * pA.height, _fx(0.12), 0.72 * pA.height],
                   [0, 0.5, 1], "$x_i$", extend="min", extendfrac=0.08)
    _time_strip(axAq, t_fhn, q_fhn, fhn.THRESHOLD, T_fhn[FHN_EXAMPLE], [-90, -60, -30, 0], [0, 0.6], (-0.3, 1.05), True)
    axAq.set_ylabel(r"$q=\bar{x}$", labelpad=1)
    _score_strip(axAs, S_fhn[FHN_EXAMPLE], T_fhn[FHN_EXAMPLE], FHN_WINDOW, 3, [-90, -60, -30, 0])

    # C: one Kolmogorov event
    col = gs[8:10, 1].get_position(fig)
    axCs = fig.add_axes([col.x0, col.y0, width, _fy(SKILL1)])
    axCq = fig.add_axes([col.x0, col.y0 + _fy(SKILL1 + GAP1), width, _fy(STRIP1)], sharex=axCs)
    T_ex, xticks = T_kol[KOL_EXAMPLE], [-8, -6, -4, -2, 0, 2]
    _time_strip(axCq, t_kol, q_kol, K.threshold, T_ex, xticks, [10, 20], (4, 27), False)
    axCq.set_ylabel(r"$q=\langle\omega^2\rangle$", labelpad=1)
    _score_strip(axCs, S_kol[KOL_EXAMPLE], T_ex, KOL_WINDOW, 1, xticks)
    for ax in (axA, axAq, axAs, axCq, axCs):
        ax.yaxis.set_label_coords(-_fx(0.62) / width, 0.5)
    gap, lead = 0.12, 0.50
    side = (width * W1 + lead - 2 * gap) / 3
    base = SKILL1 + GAP1 + STRIP1 + 0.15
    y0 = col.y0 + _fy(base + 0.5 * (col.height * H1 - base - side) - 0.14)
    for k, (s, field, c) in enumerate(zip(KOL_SNAPSHOTS, fields, SNAP_COLORS)):
        ax = fig.add_axes([col.x0 + _fx(k * (side + gap) - lead), y0, _fx(side), _fy(side)])
        imC = ax.imshow(field.T, origin="lower", cmap=FIELD, vmin=-VORTICITY_RANGE, vmax=VORTICITY_RANGE,
                        aspect="auto", interpolation="bilinear", rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        _frame(ax, lw=1.1, color=c)
        ax.set_title("$t_e$" if s == 0 else r"$t_e - T_e^*$" if s == -T_ex else f"$t_e - {-s}$", fontsize=6, pad=2)
        axCq.plot(s, float(np.interp(s, t_kol, q_kol)), "o", ms=3.6, mfc=c, mec="white", mew=0.6, zorder=6)
    _small_colorbar(fig, imC, [pA.x1 + _fx(0.12), y0 + _fy(0.08 * side), _fx(0.12), _fy(0.72 * side)],
                   [-20, 0, 20], r"$\omega$")

    # shared colour bar and T_e* key
    c = gs[4, 5].get_position(fig)
    top, bottom = axB.get_position().y1, axD.get_position().y0
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=SCORE_NORM, cmap=SCORE_CMAP), cax=fig.add_axes([c.x0, bottom, c.width, top - bottom]),
                      extend="min", extendfrac=0.03)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.set_ticklabels([_minus(v) for v in (-1, -0.5, 0, 0.5, 1)])
    cb.ax.tick_params(length=2, width=0.5, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r"$S_e(T)$", labelpad=3)
    fig.canvas.draw()
    to_fig, renderer = fig.transFigure.inverted(), fig.canvas.get_renderer()
    y = axD.xaxis.label.get_window_extent(renderer).transformed(to_fig).y0 + _fy(0.12)
    key = fig.text(axD.get_position().x1, y, r"$T_e^*$", fontsize=7, ha="right", va="center")
    x = key.get_window_extent(renderer).transformed(to_fig).x0 - _fx(0.12)
    fig.add_artist(Line2D([x, x], [y - _fy(0.13), y + _fy(0.13)], color="black", lw=LW_LIMIT, transform=fig.transFigure))

    _point_at_row(fig, axB, int(np.flatnonzero(ord_fhn == FHN_EXAMPLE)[0]))
    _point_at_row(fig, axD, int(np.flatnonzero(ord_kol == KOL_EXAMPLE)[0]))
    for row, title, left, right in ((1, "FitzHugh–Nagumo network", "A", "B"), (6, "Kolmogorov flow", "C", "D")):
        y = gs[row, 1].get_position(fig).y0 + _fy(0.10)
        for x, s in ((_fx(0.12), left), (axB.get_position().x0 - _fx(0.30), right)):
            fig.text(x, y, s, fontsize=8, fontweight="bold", ha="left", va="baseline")
        fig.text(_fx(0.54), y, title, fontsize=7, fontweight="bold", ha="left", va="baseline")
    _save(fig, filepath, FOLDER, 'fig1', 600)


@mpl.rc_context()
def plot_limit_comparison(filepath):
    """
    Fig. 3 A-D of the paper: limits across the ensembles of the FHN network (A, B) and across the diffusion models
    of the Kolmogorov flow (C, D).
    """
    print('Plotting [plot_limit_comparison]')
    _use_style(**{"lines.linewidth": 0.6, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    F, K = fhn.Events(filepath), kol.Events(filepath)
    fig = plt.figure(figsize=(W3 * CM, (2 * ROW3 + GAP3) * CM))
    limits = {"Reference": F.limits(), "Bred": F.limits("bred", 0.05, 1),
              "Imperfect model": F.limits("imperfect_model", 0.05, 1)}
    _limits_row(fig, ROW3 + GAP3, "FitzHugh–Nagumo network", "AB", limits,
                dict(zip(limits, (INK, TEAL, PURPLE))), "reference", 200, ([0, 50, 100, 150, 200], 200),
                (40, 190), [50, 100, 150], 2.0)
    limits = {m: K.limits(m) for m in kol.MODELS}
    _limits_row(fig, 0, "Kolmogorov flow", "CD", limits, dict(zip(limits, (INK, TEAL, PURPLE))), "Conv", 14,
                ([0, 4, 8, 12], 14), (0, 14), [0, 4, 8, 12], 0.3)
    _save(fig, filepath, FOLDER, 'fig3abcd', 600)


@mpl.rc_context()
def plot_sources(filepath):
    """
    Fig. 4 of the paper: event sequences in the FHN network (A) and spectral cutoff of the initial state in the
    Kolmogorov flow (B).
    """
    print('Plotting [plot_sources]')
    _use_style(**{"lines.linewidth": 1.2, "legend.labelspacing": 0.5})
    F, K = fhn.Events(filepath), kol.Events(filepath)
    fig = plt.figure(figsize=(8.7 * CM, (YA4 + HA4 + 0.75) * CM))
    for ax in (*_event_sequences(fig, F), _cutoff_correlation(fig, K)):
        ax.yaxis.set_label_coords(-(X4 - 0.62) / W4, 0.5)
    for y, s, title in ((YA4 + HA4 + 0.42, "A", "FitzHugh–Nagumo network"), (YB4 + HB4 + 0.65, "B", "Kolmogorov flow")):
        _text(fig, 0.10, y, s, fontsize=9, fontweight="bold")
        _text(fig, 0.55, y, title, fontsize=7, fontweight="bold")
    _save(fig, filepath, FOLDER, 'fig4', 600)


@mpl.rc_context()
def plot_perturbation_amplitudes(filepath, filename='fhn'):
    """
    Fig. S2 of the paper: limits of the FHN events across perturbation amplitudes, under two criteria.
    """
    print('Plotting [plot_perturbation_amplitudes]')
    _use_style()
    F = fhn.Events(filepath, filename)
    upper = F.limits() >= fhn.UPPER_TIER
    fig = plt.figure(figsize=(12 * CM, 5 * CM))
    panels = ((1.25, "A", r"CRPS $<$ reference (main text)", lambda d: F.limits("gaussian", d, 1)),
              (6.95, "B", r"$\geq$50% of members capture the event", lambda d: _majority_limits(F, d)))
    for x, letter, title, criterion in panels:
        ax = _axes(fig, x, 0.95, 4.55, 3.5)
        _text(fig, x - 1.05, 4.62, letter, fontsize=9, fontweight="bold")
        _text(fig, x - 0.62, 4.62, title, fontsize=7)
        limits = [criterion(d) for d in fhn.AMPLITUDES]
        for tier, color, label in ((~upper, INK, "Lower tier (82)"), (upper, BLUE, "Upper tier (30)")):
            q = [np.quantile(T[tier], [0.1, 0.5, 0.9]) for T in limits]
            low, median, high = zip(*q)
            ax.fill_between(fhn.AMPLITUDES, low, high, color=color, alpha=0.15, lw=0)
            ax.plot(fhn.AMPLITUDES, median, "-o", color=color, ms=2.5, lw=0.9, label=label)
        ax.set_xscale("log"); ax.set_xlim(0.0015, 0.7)
        ax.set_xticks([0.002, 0.01, 0.05, 0.2]); ax.set_xticklabels(["0.2%", "1%", "5%", "20%"])
        ax.set_yscale("log"); ax.set_ylim(35, 1300)
        ax.set_yticks([50, 100, 200, 500, 1000])
        ax.axvline(0.05, color=GREY, lw=0.5, ls=":", zorder=0)
        ax.set_xlabel(r"Perturbation amplitude $\delta$")
        if letter == "A":
            for d in (0.05, 0.005):
                T = F.limits("bred", d, 1)
                ax.plot([d, d], [np.median(T[~upper]), np.median(T[upper])], "o", ms=3.2, mfc="white", mec=TEAL, mew=0.8, zorder=4)
            ax.set_yticklabels(["50", "100", "200", "500", "1000"])
            ax.set_ylabel(r"$T_e^*$ (t.u.)")
            handles, labels = ax.get_legend_handles_labels()
            handles.append(Line2D([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=TEAL, mew=0.8))
            ax.legend(handles, labels + ["Bred"], loc="upper right")
        else:
            ax.set_yticklabels([])
    _save(fig, filepath, filename, 'figS2', 600)


@mpl.rc_context()
def plot_groups(filepath, filename='kolmogorov'):
    """
    Fig. S3 of the paper: groups of Kolmogorov events with low and high limits across the diffusion models (A), and
    their error in perturbed simulations (B).
    """
    print('Plotting [plot_groups]')
    _use_style()
    K = kol.Events(filepath, filename)
    limits = {m: K.limits(m) for m in kol.MODELS}
    groups = {m: (st.group_weights(T, "low"), st.group_weights(T, "high")) for m, T in limits.items()}
    fig = plt.figure(figsize=(8.7 * CM, 4.7 * CM))
    axA, axB = _group_transfer(fig, limits, groups), _group_dns_error(fig, groups, K)
    for label in (*axA.get_xticklabels(), *axA.get_yticklabels(), *axB.get_xticklabels()):
        label.set_color(MODEL_COLORS[label.get_text()])
    for x, s, title in ((0.05, "A", r"$\Delta T_e^*$ (t.u.), high − low"),
                        (4.40, "B", r"DNS error gap $\Delta\varepsilon$, low − high")):
        _text(fig, x, 4.62, s, fontsize=8, fontweight="bold", va="top")
        _text(fig, x + 0.37, 4.55, title, fontsize=6, va="top")
    _save(fig, filepath, filename, 'figS3', 600)


@mpl.rc_context()
def plot_cutoffs(filepath, filename='kolmogorov'):
    """
    Fig. S5 of the paper: filtered initial vorticity (A), and filtered against unfiltered limits at every cutoff (B).
    """
    print('Plotting [plot_cutoffs]')
    _use_style()
    K = kol.Events(filepath, filename)
    omega = kol.vorticity_from_spectrum(K.initial_state(kol.EXAMPLE_EVENT, 3))
    full = K.limits()
    jx, jy = np.random.default_rng(3).uniform(-0.25, 0.25, (2, len(full)))
    fig = plt.figure(figsize=(17.8 * CM, 5.6 * CM))
    side, step, x0, y0 = 1.78, 2.0, 0.55, 3.05
    for j, c in enumerate(("full", *kol.CUTOFFS)):
        x = x0 + j * step
        ax = _axes(fig, x, y0, side, side)
        image = ax.imshow(kol.lowpass(omega, c).T, origin="lower", cmap=FIELD, vmin=-10, vmax=10, interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(CUTOFF_COLORS.get(c, "#A6A6A6")); s.set_linewidth(1.4 if c in CUTOFF_COLORS else 0.8)
        title = ("unfiltered", r"$k_c$ = 64") if c == "full" else (rf"$\lambda_c/L$ = {c}", rf"$k_c$ = {1 / float(c):.2g}")
        ax.set_title("\n".join(title), fontsize=5.6, pad=2, linespacing=1.1)
        if c == "full":
            continue
        ax = _axes(fig, x, 0.7, side, side)
        T, color = K.limits(cutoff=c), CUTOFF_COLORS.get(c, "#7A7A7A")
        zero = T == 0                                             # unresolved events
        ax.scatter((full + jx)[~zero], (T + jy)[~zero], s=2.2, color=color, alpha=0.75, lw=0, zorder=3)
        ax.scatter((full + jx)[zero], T[zero], s=4, facecolor="none", edgecolor=color, lw=0.45, zorder=3)
        ax.plot([0, 14], [0, 14], color=GREY, lw=0.4, ls="--", zorder=1)
        ax.set_xlim(-0.5, 14); ax.set_ylim(-0.5, 14); ax.set_xticks([0, 6, 12]); ax.set_yticks([0, 6, 12])
        ax.tick_params(labelsize=5.2, labelleft=(j == 1))
        ax.text(0.05, 0.97, rf"$\rho$ = {st.spearman(full, T):.2f}", transform=ax.transAxes, va="top", fontsize=5.3)
        if j == 1:
            ax.set_ylabel(r"Filtered $T_e^*$", fontsize=5.8, labelpad=1)
        if j == 4:
            ax.set_xlabel(r"Unfiltered $T_e^*$ (t.u.)", fontsize=6, labelpad=1)
    cb = fig.colorbar(image, cax=_axes(fig, x0 + 8 * step - 0.05, y0 + 0.15, 0.12, side - 0.3), ticks=[-10, 0, 10])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.5, length=1.5); cb.ax.set_title(r"$\omega$", fontsize=6, pad=2)
    key = _axes(fig, 0.1, 0.7, 1.2, side); key.axis("off")
    key.scatter([0.1], [0.62], s=2.2, color="#7A7A7A"); key.text(0.22, 0.62, "event", fontsize=5.1, va="center")
    key.scatter([0.1], [0.40], s=4, facecolor="none", edgecolor="#7A7A7A", lw=0.45)
    key.text(0.22, 0.40, "unresolved", fontsize=5.1, va="center")
    key.set_xlim(0, 1); key.set_ylim(0, 1)
    for y, s in ((5.5, "A"), (2.75, "B")):
        _text(fig, 0.08, y, s, fontsize=8, fontweight="bold", va="top")
    _save(fig, filepath, filename, 'figS5', 600)


@mpl.rc_context()
def plot_refill(filepath, filename='kolmogorov'):
    """
    Fig. S6 of the paper: refilling the removed scales restores the initial enstrophy (A) but not the limits (B).
    """
    print('Plotting [plot_refill]')
    _use_style()
    K = kol.Events(filepath, filename)
    x = [float(c) for c in REFILL_CUTOFFS]
    q = pd.read_csv(os.path.join(K.folder, "refill_initial_enstrophy.csv")).groupby("cutoff")[["unfiltered", "filtered", "refilled"]].mean()
    enstrophy = [100 * q[band] / q.unfiltered for band in ("filtered", "refilled")]
    full = K.limits().mean()
    limit = [[100 * K.limits(cutoff=c, band=band).mean() / full for c in REFILL_CUTOFFS] for band in ("none", "refilled")]
    fig = plt.figure(figsize=(17.8 * CM, 5.0 * CM))
    for k, ((filtered, refilled), label) in enumerate(((enstrophy, "Initial enstrophy (% of unfiltered)"),
                                                       (limit, r"Mean $T_e^*$ (% of unfiltered)"))):
        ax = _axes(fig, 1.5 + k * 8.9, 0.95, 7.1, 3.75)
        ax.axhline(100, color=INK, lw=0.5, zorder=1)
        ax.text(0.468, 101.5, "unfiltered", fontsize=5.6, ha="right", va="bottom")
        ax.axvline(0.25, color=GREY, lw=0.5, ls=":", zorder=0)
        ax.text(0.253, 104, r"$\lambda_f$", fontsize=5.8, color=GREY, va="center")
        ax.plot(x, filtered, "--o", color=GREY, ms=3.2, mfc="white", mew=0.8, zorder=3, label="filtered")
        ax.plot(x, refilled, "-o", color=INK, ms=3.2, zorder=4, label="refilled")
        ax.set_xticks(x); ax.set_xticklabels(REFILL_CUTOFFS); ax.set_xlim(0.185, 0.47)
        ax.set_ylim(20, 108); ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel(r"Cutoff $\lambda_c/L$"); ax.set_ylabel(label)
        if k == 0:
            ax.legend(loc="lower center", bbox_to_anchor=(0.62, 0.0), fontsize=5.8)
        ax.text(-0.2, 1.0, "AB"[k], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    _save(fig, filepath, filename, 'figS6', 600)


## ------------------------
## Helper methods
## ------------------------

def _use_style(**overrides):
    plt.rcdefaults()
    plt.rcParams.update({**STYLE, **overrides})


def _axes(fig, x, y, w, h, **kw):
    """Axes at an absolute position in cm from the lower-left corner of the figure."""
    width, height = fig.get_size_inches() / CM
    return fig.add_axes([x / width, y / height, w / width, h / height], **kw)


def _text(fig, x, y, s, **kw):
    width, height = fig.get_size_inches() / CM
    return fig.text(x / width, y / height, s, **kw)


def _minus(value):
    return (value if isinstance(value, str) else f"{value:g}").replace("-", "\u2212")


# ---- Fig. 1
SCORE_CMAP, SCORE_NORM = mpl.colormaps["RdBu"], mpl.colors.Normalize(-1, 1)
RASTER = LinearSegmentedColormap.from_list("raster", ["#FBFBFB", "#BDBDBD", "#4D4D4D", "#141414"])
SNAP_COLORS = ("black", "#009E73", AMBER)
XLABEL = r"$t - t_e$ (t.u.)"
LW_LIMIT = 1.3                                # every T_e* mark
FHN_EXAMPLE, FHN_SPAN, FHN_WINDOW = 18, 200, (-90, 10)
KOL_EXAMPLE, KOL_SPAN, KOL_WINDOW = kol.EXAMPLE_EVENT, 15, (-8, 2)
KOL_SNAPSHOTS = (-5, -3, 0)
VORTICITY_RANGE = 20.0

W1, H1 = 17.8, 12.2                     # cm
COLS1 = [0.95, 5.14, 0.71, 9.35, 0.42, 0.22, 1.01]
ROWS1 = [0.06, 0.40, 0.26, 0.56, 3.97, 0.86, 0.40, 0.26, 0.56, 3.97, 0.86, 0.04]
STRIP1, SKILL1, GAP1 = 1.25, 1.05, 0.12          # heights of the q(t) and S_e(T) strips and the gap between them


def _fx(cm):
    return cm / W1


def _fy(cm):
    return cm / H1


def _score_matrix(span, *scores):
    """Scores (event, lead) for the leads 1..span (column 0 is unused), filled from one or more runs."""
    out = np.full((len(scores[0]), span + 1), np.nan)
    for S in scores:
        S = S[:, :span]
        out[:, 1:S.shape[1] + 1] = np.where(np.isfinite(S), S, out[:, 1:S.shape[1] + 1])
    return out


def _frame(ax, lw=0.5, color=INK):
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(lw); s.set_edgecolor(color)


def _rank_order(S, limit):
    """Largest T_e* first; ties are ordered by the summed skill up to T_e*."""
    M = np.clip(S[:, 1:], 0, None)
    M[np.arange(1, S.shape[1])[None, :] > limit[:, None]] = 0
    return np.lexsort((-M.sum(1), -limit))


def _score_map(ax, S, limit, order, major, minor):
    n, span = len(order), S.shape[1] - 1
    ax.pcolormesh(np.arange(-span, 1), np.arange(n + 1), S[:, 1:][order][:, ::-1], cmap=SCORE_CMAP, norm=SCORE_NORM,
                  shading="flat", rasterized=True)
    ax.vlines(-limit[order], np.arange(n), np.arange(n) + 1, colors="black", lw=LW_LIMIT)
    ax.set_xlim(-span, 0); ax.set_ylim(n, 0); ax.set_yticks([])
    ax.set_ylabel(f"Events (n = {n})", labelpad=3)
    ax.set_xticks(np.arange(-span, 1, major)); ax.set_xticks(np.arange(-span, 1, minor), minor=True)
    ax.set_xticklabels([_minus(v) for v in np.arange(-span, 1, major)])
    ax.set_xlabel(XLABEL)
    _frame(ax)


def _density_strip(ax, limit, span, major, minor, t_lambda, lam_major, lam_minor, bandwidth):
    """Kernel density of T_e* with the (t - t_e) / T_lambda axis on top."""
    x = np.linspace(-span, 0, 1200)
    d = gaussian_kde(-limit, bw_method=bandwidth / np.std(limit, ddof=1))(x)
    ax.fill_between(x, 0, d, color="#EBEBEB", lw=0, zorder=1)
    ax.plot(x, d, color=INK, lw=0.7, zorder=2)
    ax.set_ylim(0, d.max() * 1.12); ax.set_yticks([]); ax.set_xlim(-span, 0)
    ax.set_xticks(np.arange(-span, 1, major)); ax.set_xticks(np.arange(-span, 1, minor), minor=True)
    ax.tick_params(axis="x", which="both", direction="in", labelbottom=False)
    ax.grid(True, axis="x", linestyle="--", alpha=0.5, linewidth=0.4, zorder=0)
    _frame(ax)
    top = ax.secondary_xaxis("top", functions=(lambda v: v / t_lambda, lambda v: v * t_lambda))
    top.xaxis.set_major_locator(mpl.ticker.MultipleLocator(lam_major))
    top.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(lam_minor))
    top.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: _minus(round(v, 6))))
    top.tick_params(axis="x", which="both", pad=1.5)
    top.set_xlabel(r"$(t - t_e)\,/\,T_\lambda$", labelpad=2.5)
    top.spines["top"].set_linewidth(0.5)


def _point_at_row(fig, ax, row):
    """Short arrow from the right at the example event's row."""
    tr = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    ends = []
    for shift in (8.5, 0.8):
        t = tr + mpl.transforms.ScaledTranslation(shift / 72, 0, fig.dpi_scale_trans)
        ends.append(fig.transFigure.inverted().transform(t.transform((1, row + 0.5))))
    fig.add_artist(FancyArrowPatch(*ends, transform=fig.transFigure, arrowstyle="-|>,head_length=0.4,head_width=0.2",
                                   mutation_scale=7, lw=0.6, color=INK, shrinkA=0, shrinkB=0, zorder=8))


def _score_strip(ax, S, limit, xlim, step, xticks):
    """S_e(T) of the example event at t - t_e = -T; the diamond at lead 0 is S_e = 1 by construction."""
    T = np.arange(1, len(S))
    keep = T <= -xlim[0]
    T, y = T[keep], S[1:][keep]
    ax.axhline(0, color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=INK, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.axvline(-limit, color="black", lw=LW_LIMIT, zorder=1)
    ax.plot(-T, y, color=INK, lw=0.7, zorder=2)
    d = (T % step == 0) | (T == limit) | (T == limit + 1)
    ax.scatter(-T[d], y[d], c=y[d], cmap=SCORE_CMAP, norm=SCORE_NORM, s=7, edgecolors=INK, linewidths=0.35, zorder=3, clip_on=False)
    ax.plot([0, -T[0]], [1.0, y[0]], color=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    ax.plot(0, 1.0, "D", ms=2.6, mfc=SCORE_CMAP(SCORE_NORM(1.0)), mec=INK, mew=0.4, zorder=4, clip_on=False)
    ax.set_xlim(*xlim); ax.set_ylim(min(-0.3, y.min() - 0.12), 1.18); ax.set_yticks([0, 1])
    ax.set_xticks(xticks); ax.set_xticklabels([_minus(v) for v in xticks])
    ax.set_xlabel(XLABEL); ax.set_ylabel(r"$S_e(T)$", labelpad=1)


def _time_strip(ax, t, q, threshold, limit, xticks, yticks, ylim, labels):
    """q(t) with the exceedance shaded, t_e (dotted) and t_e - T_e* (thick)."""
    ax.fill_between(t, threshold, q, where=q >= threshold, color=AMBER, alpha=0.45, lw=0, zorder=2)
    ax.plot(t, q, color=INK, lw=0.8, zorder=3)
    ax.axhline(threshold, color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=INK, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.axvline(-limit, color="black", lw=LW_LIMIT, zorder=1)
    if labels:
        for x, s in ((0, r" $t_e$"), (-limit, r" $t_e - T_e^*$")):
            ax.text(x, 1.0, s, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=6)
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(*ylim); ax.set_xticks(xticks); ax.set_yticks(yticks)
    ax.tick_params(axis="x", labelbottom=False)


def _small_colorbar(fig, image, box, ticks, title, **kw):
    cb = fig.colorbar(image, cax=fig.add_axes(box), **kw)
    cb.set_ticks(ticks); cb.set_ticklabels([_minus(v) for v in ticks])
    cb.ax.tick_params(length=1.5, pad=1, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title(title, fontsize=7, pad=2)


# ---- Fig. 3 A-D
SEED3 = 20261111                 # bootstrap resamples and display jitter
W3, ROW3, GAP3 = 8.7, 4.6, 0.28


def _limits_row(fig, y0, title, letters, limits, colors, reference, top, ticks, scatter_range, scatter_ticks, jitter):
    """Left: fraction of events with T_e* >= T. Right: T_e* of the alternatives against the reference."""
    names = list(limits)
    _text(fig, 0.10, y0 + ROW3 - 0.28, title, fontsize=7, fontweight="bold")
    for x, s in ((0.10, letters[0]), (4.45, letters[1])):
        _text(fig, x, y0 + ROW3 - 0.82, s, fontsize=9, fontweight="bold")

    ax = _axes(fig, 0.95, y0 + 0.72, 3.25, 2.66)
    lead = np.arange(0, top + 1)
    for name in names:
        fraction = (limits[name][None, :] >= lead[:, None]).mean(1)
        # where="pre": an event leaves the curve immediately after its T_e*
        ax.step(lead, fraction, where="pre", color=colors[name], lw=1.0, label=name, zorder=3 if name == names[0] else 2)
    ax.set_xlim(0, ticks[1]); ax.set_ylim(0, 1.03)
    ax.set_xticks(ticks[0]); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"$T$ (t.u.)"); ax.set_ylabel("Fraction predictable")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=5.5, handlelength=1.0, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.0)

    ax = _axes(fig, 5.45, y0 + 0.72, 2.66, 2.66)
    rng = np.random.default_rng(SEED3)
    ax.plot(scatter_range, scatter_range, color="#7A7A7A", lw=0.6, ls=(0, (3, 2)), zorder=1)
    x, handles = limits[names[0]], []
    for name, marker, size in zip(names[1:], "os", (2.4, 2.2)):
        y = limits[name]
        rho = st.spearman(x, y)
        ax.plot(x + rng.uniform(-jitter, jitter, len(x)), y + rng.uniform(-jitter, jitter, len(x)), marker, ms=size,
                mfc=colors[name], mec="none", alpha=0.75, zorder=3)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=3.0, mfc=colors[name], mec="none",
                              label=rf"{name}  $\rho$ = {rho:.2f}"))
    ax.set_xlim(scatter_range); ax.set_ylim(scatter_range); ax.set_xticks(scatter_ticks); ax.set_yticks(scatter_ticks)
    ax.set_xlabel(rf"$T_e^*$, {reference} (t.u.)"); ax.set_ylabel(r"$T_e^*$ (t.u.)")
    height = fig.get_size_inches()[1] / CM
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(4.95 / W3, (y0 + ROW3 - 0.42) / height),
               fontsize=5.5, handletextpad=0.2, labelspacing=0.25, borderaxespad=0.0)


# ---- Fig. 4
SEED_CUTOFF = 20261020
COLORS4 = [INK, "#A6A6A6", BLUE, "#A6A6A6", AMBER, "#A6A6A6", "#A6A6A6", VERMILION]     # full, 0.15, ..., 0.45
INSETS4 = ("full", "0.20", "0.30", "0.45")
X4, W4, HA4, HB4 = 1.3, 7.2, 3.6, 4.6      # cm
YB4 = 1.0
YA4 = YB4 + HB4 + 1.95


def _event_sequences(fig, F):
    """q(t) of every event aligned at t_e; a dot marks -T_e*."""
    ev, q, limit = F.catalog, F.q, F.limits().astype(int)
    second = ev.role.str.startswith("second")
    t = np.arange(-215, 13)
    height = (HA4 - 0.12) / 2
    axes = []
    for k, (keep, title) in enumerate(((~second, "Isolated and first peaks"), (second, "Second peaks"))):
        ax = _axes(fig, X4, YA4 + (1 - k) * (height + 0.12), W4, height)
        for p in ev.peak_index[keep]:
            ax.plot(t, q[p + t], color="#C8C8C8", lw=0.35, alpha=0.8, zorder=1)
        ax.axhline(fhn.THRESHOLD, color="#808080", lw=0.5, ls=(0, (3, 2)), zorder=2)
        ax.scatter(-limit[keep], q[(ev.peak_index - limit)[keep].to_numpy()], s=7, color=INK, lw=0, zorder=5)
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(-0.35, 1.05); ax.set_yticks([0, 0.6])
        ax.text(0.01, 0.97, f"{title} (n = {keep.sum()})", transform=ax.transAxes, ha="left", va="top", fontsize=6)
        ax.tick_params(labelbottom=(k == 1))
        ax.set_ylabel(r"$q=\bar{x}$", labelpad=1)
        axes.append(ax)
    axes[1].annotate("first peak of the pair", xy=(-128, 0.72), xytext=(-95, 0.86), fontsize=5.5, color="#595959",
                     ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color="#595959"))
    axes[1].set_xlabel(r"$t - t_e$ (t.u.)")
    axes[0].legend(handles=[Line2D([], [], ls="none", marker="o", ms=2.6, color=INK, mec="none",
                                   label=r"predictability limit, $-T_e^*$")],
                   loc="upper left", bbox_to_anchor=(0.0, 0.62), fontsize=5.5, handletextpad=0.2, borderaxespad=0.1,
                   handlelength=2.0)
    return axes


def _cutoff_correlation(fig, K):
    """Rank correlation between filtered and full-state limits; insets show the filtered vorticity 3 t.u. before t_e."""
    full = K.limits()
    rho, ci = [1.0], [(1.0, 1.0)]
    for c in kol.CUTOFFS:
        filtered = K.limits(cutoff=c)
        r, low, high = st.spearman_ci(full, filtered, seed=SEED_CUTOFF)
        rho.append(r)
        ci.append((low, high))
    lam = np.r_[1 / 64, [float(c) for c in kol.CUTOFFS]]
    ax = _axes(fig, X4, YB4, W4, HB4)
    ax.fill_between(lam, *np.transpose(ci), color="black", alpha=0.12, lw=0, zorder=1)
    ax.plot(lam, rho, color="black", zorder=3)
    ax.scatter(lam, rho, s=16, c=COLORS4, edgecolor="white", lw=0.4, zorder=4)
    ax.axvline(0.25, color="#595959", lw=0.7, ls=(0, (4, 2)), zorder=2)
    ax.text(0.257, 0.025, r"$\lambda_f$ (forcing scale, $k_f$ = 4)", ha="left", va="bottom", fontsize=6)
    ax.text(1 / 64, 0.955, "full", ha="center", va="top", fontsize=6)
    ax.set_xticks(lam); ax.set_xticklabels(["0.016", *kol.CUTOFFS])
    ax.set_xlim(0, 0.47); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"Cutoff $\lambda_c/L$"); ax.set_ylabel(r"Spearman $\rho$" "\n(filtered vs. full)")
    top = ax.secondary_xaxis("top"); top.set_xticks(lam)
    top.set_xticklabels(["64", "6.7", "5", "4", "3.3", "2.9", "2.5", "2.2"])
    top.tick_params(width=0.5, length=2.0, pad=1.5, labelsize=6)
    top.spines["top"].set_linewidth(0.5)
    ax.annotate("$k_c$", xy=(0.083, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 3.5),
                textcoords="offset points", ha="center", va="bottom", fontsize=7)
    omega = kol.vorticity_from_spectrum(K.initial_state(kol.EXAMPLE_EVENT, 3))
    size, gap = 1.3, 0.25
    for i, c in enumerate(INSETS4):
        x = X4 + 0.2 + i * (size + gap) if i < 2 else X4 + W4 - 0.05 - (4 - i) * size - (3 - i) * gap
        y = YB4 + 0.15 if i < 2 else YB4 + HB4 - 0.08 - size
        inset = _axes(fig, x, y, size, size)
        inset.imshow(kol.lowpass(omega, c).T, origin="lower", cmap=FIELD, vmin=-10, vmax=10, interpolation="bilinear")
        inset.set_xticks([]); inset.set_yticks([])
        for s in inset.spines.values():
            s.set_visible(True); s.set_color(COLORS4[("full", *kol.CUTOFFS).index(c)]); s.set_linewidth(1.2)
        inset.text(0.04, 0.96, c, transform=inset.transAxes, ha="left", va="top", fontsize=6,
                   bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    return ax


# ---- Fig. S2
def _majority_limits(F, delta):
    """Limits under the criterion of panel B: at least half of the members reach the event threshold."""
    fraction = F.score("gaussian", delta, 1, column="fraction_above_threshold")
    return es.compute_limit(np.where(np.isnan(fraction), np.nan, np.where(fraction >= 0.5, 1, -1)))[0]


# ---- Fig. S3
SEED_S3 = 20261112
MODEL_COLORS = dict(zip(kol.MODELS, (INK, TEAL, PURPLE)))
GREYS_S3 = LinearSegmentedColormap.from_list("greys", ["#F7F7F7", "#D9D9D9", "#A3A3A3", "#5E5E5E", "#2B2B2B"])


def _group_transfer(fig, limits, groups):
    """High-minus-low difference in mean T_e*: groups defined in one model (row), T_e* from another (column)."""
    ax = _axes(fig, 1.45, 0.55, 2.55, 2.55)
    for i, a in enumerate(kol.MODELS):
        for j, b in enumerate(kol.MODELS):
            low, high = groups[a]
            d = st.group_difference(limits[b], high, low)
            face = "#F4F4F4" if i == j else GREYS_S3(np.clip(d / 5, 0, 1))
            dark = np.dot(to_rgb(face), [0.299, 0.587, 0.114]) < 0.5
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=face, ec="white", lw=1.2))
            ax.text(j, i, f"{d:.1f}" if i == j else f"+{d:.1f}", ha="center", va="center", fontsize=6,
                    color="#A0A0A0" if i == j else "white" if dark else INK)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(2.5, -0.5)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_xticks(range(3)); ax.set_xticklabels(kol.MODELS)
    ax.set_yticks(range(3)); ax.set_yticklabels(kol.MODELS)
    ax.tick_params(length=0, pad=1.5)
    ax.spines[:].set_visible(False)
    ax.set_xlabel(r"$T_e^*$ evaluated in"); ax.set_ylabel("Groups defined by")
    return ax


def _group_dns_error(fig, groups, K):
    """Low-minus-high difference in DNS error with bootstrap interval and permutation null distribution."""
    ax = _axes(fig, 5.45, 0.75, 3.15, 3.25)
    error = K.dns_error()
    for k, (m, marker, size) in enumerate(zip(kol.MODELS, "oos", (3.4, 3.4, 3.0))):
        low, high = groups[m]
        d, p, null = st.group_permutation(error, low, high, two_sided=False, seed=SEED_S3 + 100 + k)
        lo, hi = st.group_difference_ci(error, low, high, seed=SEED_S3 + 200 + k)
        violin = ax.violinplot(null, positions=[k], widths=0.55, showextrema=False, points=200, bw_method=0.25)
        for body in violin["bodies"]:
            body.set(facecolor="#E3E3E3", edgecolor="none", alpha=1.0)
        ax.plot([k, k], [lo, hi], color=MODEL_COLORS[m], lw=1.0, solid_capstyle="butt", zorder=3)
        ax.plot(k, d, marker, ms=size, mfc=MODEL_COLORS[m], mec="white", mew=0.4, zorder=4)
        ax.text(k, hi + 0.07, rf"$p$ = {p:.4f}" if p < 0.0005 else rf"$p$ = {p:.3f}", ha="center", va="bottom",
                fontsize=5, color=GREY)
    ax.axhline(0, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(kol.MODELS)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-1.0, 2.6)
    ax.set_yticks([-1, 0, 1, 2]); ax.set_yticklabels([_minus(v) for v in (-1, 0, 1, 2)])
    ax.set_xlabel("Groups defined by"); ax.set_ylabel(r"$\Delta\varepsilon$")
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.0, marker="o", ms=3.0, mfc=INK, mec="white", mew=0.4,
                              label="Observed, 95% CI"), Patch(fc="#E3E3E3", ec="none", label="Permutation null")],
              loc="upper right", bbox_to_anchor=(1.0, 1.03), fontsize=5.5, handlelength=1.0, handletextpad=0.4,
              labelspacing=0.25, borderaxespad=0.0)
    return ax


# ---- Fig. S5
CUTOFF_COLORS = {"full": INK, "0.20": BLUE, "0.30": AMBER, "0.45": VERMILION}


# ---- Fig. S6
REFILL_CUTOFFS = kol.CUTOFFS[1:]
