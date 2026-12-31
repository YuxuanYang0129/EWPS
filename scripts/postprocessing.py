"""Figures of the heatwave results: scores, limits, maps and the comparison of forecasting systems.

The functions read the results of driver_heatwave.py from filepath/results_filename and save each figure as png
and pdf in filepath/results_filename/figures. mpl.rc_context() restores the settings of matplotlib after each one.
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

import event_score as es
import event_statistics as st
import heatwave as hw

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
SYSTEM_COLORS = {'fcn3': '#222222', 'ifs_ens': '#1C9A8E', 'gencast': '#9A4FB8'}
REGION_COLORS = {'British Isles': '#E69F00', 'Central Europe': '#009E73', 'Iberian Peninsula': '#D55E00',
                 'Mediterranean': '#CC79A7', 'Scandinavia': '#7F7F7F'}
FS, FS_PANEL = 7, 9                                     # text, panel letters (pt)
ASPECT = 1 / np.cos(np.deg2rad(50))                     # degree of latitude / longitude at 50 N
LON_E = hw.LON[0] - .125 + .25 * np.arange(len(hw.LON) + 1)                    # edges of the grid cells
LAT_E = hw.LAT[0] + .125 - .25 * np.arange(len(hw.LAT) + 1)
SCORE = dict(cmap=plt.get_cmap('RdBu'), norm=mpl.colors.Normalize(-1, 1))      # colors of the score

_installed = {f.name for f in mpl.font_manager.fontManager.ttflist}
FONT = next((f for f in ('Nimbus Sans', 'Helvetica', 'Arial') if f in _installed), 'DejaVu Sans')

## ------------------------
## Main methods for users
## ------------------------

@mpl.rc_context()
def plot_scores_and_limits(filepath, filename, example='SCA-20190724', example_leads=(1, 5, 8, 11)):
    """
    Fig. 2 of the paper: scores of all events in FCN3 (A), fraction of events still predictable in each region
    (B), grid-point scores of the event 'example' at four leads (C), median limits of single grid points (D).
    """
    print(f'Plotting [plot_scores_and_limits] for {filename}')
    _use_style()
    N = hw.MAX_LEAD
    MAP_LABELS = {'British Isles': (-10.4, 59.0, 'right', 'top'), 'Central Europe': (4.2, 55.3, 'left', 'bottom'),
                  'Iberian Peninsula': (-9.8, 44.3, 'left', 'bottom'), 'Mediterranean': (24.6, 36.4, 'right', 'bottom'),
                  'Scandinavia': (20.5, 65.0, 'left', 'top')}
    D_BOX = (-16.5, 30.5, 34.5, 66.5)
    TICKS = range(-N, 1, 3)
    # layout in inches: left column A, right column B, C, D; heights follow from the map aspect ratio
    W = 7.0
    AX, RX = (.66, 3.35), (3.86, 6.92)
    BOTTOM = .62
    C_GAP, D_BAR = .06, .55                                 # between C maps; room for the D colour bar

    fp = hw.Footprints(filepath, filename)
    L, D = hw.load_limits(filepath, filename), hw.load_scores(filepath, filename)
    S = D[(D.system == 'fcn3') & (D.lead <= N)].pivot(index='event_id', columns='lead', values='score')
    limit, cens, region = L.limit_fcn3.values, L.censored_fcn3.values, L.region.values
    kx = list(L.event_id).index(example)

    s, n, w, e = hw.REGIONS[region[kx]]
    rw = RX[1] - RX[0]
    cw = (rw - 3 * C_GAP) / 4
    ch = cw * (n - s) * ASPECT / (e - w)
    dw = rw - D_BAR
    dh = dw * (D_BOX[3] - D_BOX[2]) * ASPECT / (D_BOX[1] - D_BOX[0])
    c_top = BOTTOM + dh + .59 + ch
    H = c_top + 2.19
    fig = plt.figure(figsize=(W, H))
    axes = lambda x, y, w_, h: fig.add_axes([x / W, y / H, w_ / W, h / H])

    def letter(text, x, y):
        fig.text(x / W, y / H, text, fontsize=FS_PANEL, fontweight='bold', color=INK, ha='left', va='bottom')

    # ---- A: score of every event (rows) and lead, with the distribution of limits on top
    a_top = c_top + 1.68
    row = (a_top - BOTTOM) / (len(fp) + len(hw.REGIONS) - 1)
    y = a_top
    for r in hw.REGIONS:
        ev = np.where(region == r)[0]
        ev = ev[np.lexsort((L.event_id.values[ev], -np.where(cens, N + 1, limit)[ev]))]
        h = row * len(ev)
        ax = axes(AX[0], y - h, AX[1] - AX[0], h)
        y -= h + row
        ax.pcolormesh(np.arange(-N, 1), np.arange(len(ev) + 1), S.loc[L.event_id[ev]].values[:, ::-1],
                      shading='flat', rasterized=True, **SCORE)
        for i, k in enumerate(ev):
            if cens[k]:
                _triangle(ax, N, i + .5, 2.6)
            else:
                ax.vlines(-limit[k], i, i + 1, colors=INK, lw=1.0)
            if k == kx:
                ax.add_patch(mpl.patches.Rectangle((-N, i), N, 1, fc='none', ec=INK, lw=1.6, clip_on=False, zorder=5))
                example_row = (ax, i + .5)
        ax.set_xlim(-N, 0)
        ax.set_ylim(len(ev), 0)
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(.5)
        ax.set_xticks(TICKS)
        ax.tick_params(axis='x', labelbottom=False, length=2)
        b = ax.get_position()
        fig.add_artist(mpl.patches.Rectangle((b.x0 - .19 / W, b.y0), .05 / W, b.height,
                                             transform=fig.transFigure, fc=REGION_COLORS[r], ec='none'))
        fig.text(b.x0 - .23 / W, b.y0 + b.height / 2, f'{hw.ABBR[r]}\nn = {len(ev)}', ha='right', va='center',
                 fontsize=FS, color=INK, linespacing=1.1)
    ax.tick_params(axis='x', labelbottom=True)
    ax.set_xticklabels(_minus(TICKS))
    ax.set_xlabel('$t - t_e$ (d)', labelpad=2)
    fig.legend([mpl.lines.Line2D([], [], color=INK, lw=1.0),
                mpl.lines.Line2D([], [], marker='^', ms=3.2, mfc='none', mec=INK, mew=.6, ls='none')],
               ['$T_e^*$', f'$T_e^* \\geq {N}$ d'], loc='lower left', bbox_to_anchor=(AX[0] / W - .01, .012), ncol=3,
               frameon=False, handlelength=1.2, columnspacing=1.2, handletextpad=.5, borderaxespad=0)
    ax = axes(AX[0], a_top + .04, AX[1] - AX[0], .22)
    t = limit[~cens]
    x = np.linspace(0, N, 400)
    dens = stats.gaussian_kde(t, bw_method=1.0 / t.std(ddof=1))(x) * len(t) / len(fp)        # bandwidth 1 d
    ax.fill_between(-x, 0, dens, color='0.9', lw=0)
    ax.plot(-x, dens, color=INK, lw=.9)
    _triangle(ax, N, .55 * dens.max(), 2.6)
    ax.text(-N + .3, .55 * dens.max(), f'n = {cens.sum()}', fontsize=FS, color=INK, ha='left', va='center')
    ax.set_xlim(-N, 0)
    ax.set_ylim(0, dens.max() * 1.15)
    ax.set_xticks(TICKS)
    ax.tick_params(axis='x', labelbottom=False, length=2)
    ax.set_yticks([])
    for k, sp in ax.spines.items():
        sp.set_linewidth(.5)
        sp.set_visible(k != 'top')
    letter('A', .04, c_top + 2.0)

    # ---- B: Kaplan-Meier curves by region
    b0, b1 = c_top + .69, c_top + 1.94
    ax = axes(4.22, b0, RX[1] - 4.22, b1 - b0)
    for name, sel, style in [(hw.ABBR[r], region == r, dict(color=REGION_COLORS[r], lw=1.1)) for r in hw.REGIONS] + [
            ('All', np.ones(len(fp), bool), dict(color=INK, lw=.9, ls=(0, (3, 1.5))))]:
        c = st.km_curve(limit[sel], cens[sel])
        ax.plot(-np.repeat(np.r_[c[:, 0], N], 2)[1:-1], np.repeat(c[:, 1], 2),
                label=f'{name}  {st.km_median(limit[sel], cens[sel]):g} d', **style)
        if cens[sel].any() and name != 'All':
            ax.plot(-N, c[-1, 1], marker='+', ms=4.5, mew=.8, color=style['color'], clip_on=False, zorder=4)
    ax.axhline(.5, color=INK2, lw=.6, ls=(0, (1.5, 1.5)), zorder=0)
    ax.set_xlim(-N, 0)
    ax.set_ylim(0, 1.03)
    ax.set_xticks(TICKS, _minus(TICKS))
    ax.set_yticks([0, .5, 1])
    ax.set_xlabel('$t - t_e$ (d)', labelpad=2)
    ax.set_ylabel('Fraction of events\nstill predictable', labelpad=3)
    ax.legend(title='Median $T_e^*$', loc='lower right', facecolor='white', edgecolor='none', framealpha=1,
              borderpad=.2, handlelength=1.4, columnspacing=.9, handletextpad=.4, borderaxespad=.1, labelspacing=.25)
    letter('B', RX[0] - .08, b1 + .06)

    # ---- C: grid-point score of one event at four leads
    leads, ens = hw.load_ensemble(filepath, filename, 'fcn3')
    for i, T in enumerate(example_leads):
        s_i = 1 - es.crps_fair(ens[list(leads).index(T)], fp.obs) / fp.ref
        ax = axes(RX[0] + i * (cw + C_GAP), c_top - ch, cw, ch)
        ax.pcolormesh(LON_E, LAT_E, np.ma.masked_invalid(fp.grid(kx, s_i)), shading='flat', rasterized=True, **SCORE)
        _coastline(ax, filepath, filename)
        ax.set_xlim(w, e)
        ax.set_ylim(s, n)
        _frame(ax, .9, REGION_COLORS[region[kx]])
        star = T == limit[kx]
        ax.set_title(f'$\\mathbfit{{T}}$ = {T} d = $\\mathbfit{{T_e^*}}$' if star else f'$T$ = {T} d', fontsize=FS,
                     pad=2, color=INK, fontweight='bold' if star else 'normal')
        if i == 0:
            first_map = ax
    letter('C', RX[0] - .08, c_top + .17)
    onset = fp.events.onset[kx]
    fig.text((RX[0] + .14) / W, (c_top + .17) / H, f'{hw.ABBR[region[kx]]} heatwave, onset {onset.day} {onset:%b %Y} '
             '(row boxed in A)', fontsize=FS, color=INK, ha='left', va='bottom')
    cb = fig.colorbar(mpl.cm.ScalarMappable(**{k: SCORE[k] for k in ('norm', 'cmap')}), orientation='horizontal',
                      cax=axes(RX[0] + .1 * rw, c_top - ch - .14, .8 * rw, .07), extend='min', ticks=[-1, 0, 1],
                      extendfrac=.03)
    cb.set_ticklabels(['−1', '0', '1'])
    cb.set_label('$S_e$ (A), $s_i$ (C)', fontsize=FS, labelpad=3)
    _style_bar(cb)

    # ---- D: median grid-point limit
    fname = os.path.join(hw.results_folder(filepath, filename), 'gridpoint_limits.nc')
    with xr.open_dataset(fname, decode_timedelta=False) as g:
        M, top = g.median_limit.values, g.median_censored.values.astype(bool)
    cmap = plt.get_cmap('viridis_r').copy()
    cmap.set_under(cmap(0.0))
    norm = mpl.colors.Normalize(1, N)
    ax = axes(RX[0], BOTTOM, dw, dh)
    ax.pcolormesh(LON_E, LAT_E, np.ma.masked_invalid(M), cmap=cmap, norm=norm, shading='flat', rasterized=True)
    cells = [np.array([(LON_E[i], LAT_E[j]), (LON_E[i + 1], LAT_E[j]), (LON_E[i + 1], LAT_E[j + 1]),
                       (LON_E[i], LAT_E[j + 1]), (LON_E[i], LAT_E[j])]) for j, i in zip(*np.nonzero(top & (M >= N)))]
    with mpl.rc_context({'hatch.color': 'white', 'hatch.linewidth': .45}):
        hatch = dict(ec='white', lw=0, hatch='//////')
        ax.add_patch(mpl.patches.PathPatch(mpl.path.Path.make_compound_path(
            *[mpl.path.Path(c, closed=True) for c in cells]), fc='none', **hatch))
        _coastline(ax, filepath, filename)
        ax.legend([mpl.patches.Patch(fc=cmap(1.0), **hatch)], [f'Median ≥ {N} d'], loc='upper left', frameon=False,
                  handlelength=1.1, handleheight=1.1, handletextpad=.4, labelspacing=.45, borderaxespad=.3)
    for r, (s, n, w, e) in hw.REGIONS.items():
        ax.plot([w, e, e, w, w], [s, s, n, n, s], color=REGION_COLORS[r], lw=.9)
        x, y, ha, va = MAP_LABELS[r]
        ax.text(x, y, hw.ABBR[r], fontsize=FS, color=INK, ha=ha, va=va, bbox=dict(fc='white', ec='none', pad=.3, alpha=.85))
    ax.set_xlim(*D_BOX[:2])
    ax.set_ylim(*D_BOX[2:])
    _frame(ax)
    letter('D', RX[0] - .08, BOTTOM + dh + .06)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=axes(RX[0] + dw + .1, BOTTOM + .1 * dh, .09, .8 * dh),
                      ticks=[1, 4, 7, 10, 14], extend='min', extendfrac=.05)
    cb.set_label('Median grid-point $T_e^*$ (d)', fontsize=FS, labelpad=3)
    _style_bar(cb)

    # ---- arrow from the boxed row in A to C
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    ax, y = example_row
    x0, y0 = inv.transform(ax.transData.transform((0, y)))
    (x1, c0), (_, c1) = inv.transform(first_map.get_window_extent().get_points())
    xm, y1, pad = (x0 + x1) / 2, (c0 + c1) / 2, 2 / 72 / W
    fig.add_artist(mpl.patches.FancyArrowPatch(
        path=mpl.path.Path([(x0 + pad, y0), (xm, y0), (xm, y1), (x1 - pad, y1)]), transform=fig.transFigure,
        arrowstyle='-|>', mutation_scale=5, color=INK, lw=.5, joinstyle='miter', zorder=6))
    _save(fig, filepath, filename, 'fig2', 600)



@mpl.rc_context()
def plot_system_comparison(filepath, filename):
    """
    Fig. 3 E and F of the paper: fraction of events still predictable in the three forecasting systems (E), and
    limits of IFS-ENS and GenCast against those of FCN3 (F).
    """
    print(f'Plotting [plot_system_comparison] for {filename}')
    N = hw.MAX_LEAD
    W, H = 2055, 1108                                       # canvas in pixels at 600 dpi
    TOP, HEIGHT = 306, 630                                  # axes top and height in pixels
    OPEN = 15.6                                             # position of the ">= 14 d" row and column

    ink = '#222222'
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 7, 'axes.labelsize': 7,
        'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.linewidth': .6,
        'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2, 'ytick.major.size': 1.5,
        'xtick.major.pad': 1.2, 'ytick.major.pad': 1, 'axes.labelpad': 1.5, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': ink, 'xtick.color': ink, 'ytick.color': ink,
        'axes.labelcolor': INK, 'pdf.fonttype': 42})
    L = hw.load_limits(filepath, filename)
    T = {s: L[f'limit_{s}'].values for s in hw.SYSTEMS}
    C = {s: L[f'censored_{s}'].values for s in hw.SYSTEMS}
    fig = plt.figure(figsize=(W / 600, H / 600))
    axes = lambda x0, x1: fig.add_axes([x0 / W, 1 - (TOP + HEIGHT) / H, (x1 - x0) / W, HEIGHT / H])
    fig.text(26 / W, 1 - (TOP - 265) / H, 'European heatwaves', fontweight='bold', va='top', color=INK)
    for text, x in (('E', 21), ('F', 1050)):
        fig.text(x / W, 1 - (TOP - 148) / H, text, fontsize=9, fontweight='bold', va='top', color=INK)

    # E: fraction of events with T_e* >= T
    ax = axes(224, 995)
    lead = np.arange(N + 1)
    for s, z in (('fcn3', 3), ('ifs_ens', 2), ('gencast', 2.5)):
        ax.step(lead, [(T[s] >= t).mean() for t in lead], where='pre', color=SYSTEM_COLORS[s], lw=1,
                label=hw.NAMES[s], zorder=z)
    ax.set_xlim(0, N)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_yticks([0, .5, 1], ['0', '0.5', '1'])
    ax.set_xlabel('$T$ (d)')
    ax.set_ylabel('Fraction predictable')
    ax.legend(loc='upper right', frameon=False, handlelength=1.5, handletextpad=.4, borderaxespad=.1, labelspacing=.25)

    # F: limits against those of FCN3; open symbols if either limit is >= 14 d
    ax = axes(1287, 1919)
    rng = np.random.default_rng(1)
    place = lambda s: np.where(C[s], OPEN, T[s]) + rng.uniform(-.25, .25, len(L))
    x = place('fcn3')
    ax.plot([0, N], [0, N], color='#666666', lw=.6, ls=(0, (3, 2)))
    handles = []
    for s, mk in (('ifs_ens', 'o'), ('gencast', 's')):
        y, o = place(s), C['fcn3'] | C[s]
        ax.scatter(x[~o], y[~o], s=5, color=SYSTEM_COLORS[s], alpha=.75, lw=0, marker=mk)
        ax.scatter(x[o], y[o], s=5, facecolor='none', edgecolor=SYSTEM_COLORS[s], lw=.5, marker=mk)
        handles.append((mpl.lines.Line2D([], [], ls='none', marker=mk, ms=2.6, color=SYSTEM_COLORS[s]),
                        f'{hw.NAMES[s]}  $\\rho$ = {st.spearman(T["fcn3"], T[s]):.2f}'))
    ticks = [0, 4, 8, 12, OPEN], ['0', '4', '8', '12', f'≥{N}']
    ax.set_xlim(-.5, OPEN + .6)
    ax.set_ylim(-.5, OPEN + .6)
    ax.set_xticks(*ticks)
    ax.set_yticks(*ticks)
    ax.set_xlabel('$T_e^{*}$, FCN3 (d)')
    ax.set_ylabel('$T_e^{*}$ (d)')
    fig.legend(*zip(*handles), loc='upper left', bbox_to_anchor=(1207 / W, 1 - (TOP - 168) / H), frameon=False,
               handlelength=.8, handletextpad=.3, borderaxespad=0, borderpad=0, labelspacing=.3)
    _save(fig, filepath, filename, 'fig3ef', 600)



@mpl.rc_context()
def plot_scores_21d(filepath, filename):
    """
    Fig. S1 of the paper: FCN3 scores up to 21 days for the events still predictable at 14 days.
    """
    print(f'Plotting [plot_scores_21d] for {filename}')
    N = 21
    _use_style()
    plt.rcParams.update({'xtick.major.width': .5, 'ytick.major.width': .5})
    L, D = hw.load_limits(filepath, filename), hw.load_scores(filepath, filename)
    S = D[D.system == 'fcn3'].pivot(index='event_id', columns='lead', values='score')
    E = L[L.censored_fcn3].copy()
    E['order'] = E.region.map(list(hw.REGIONS).index)
    E = E.sort_values(['order', 'limit_fcn3_21d'], ascending=[True, False], kind='stable')
    M = S.loc[E.event_id, range(1, N + 1)].values[:, ::-1].copy()
    for m, t in zip(M, E.limit_fcn3_21d):
        m[:N - int(t)] = np.nan                         # beyond the limit: grey
    cmap = mpl.colors.LinearSegmentedColormap.from_list('b', plt.get_cmap('Blues')(np.linspace(.2, 1, 256)))
    cmap.set_bad((0, 0, 0, 0))
    norm = mpl.colors.Normalize(0, 1)
    fig = plt.figure(figsize=(4.6, 1.75))
    ax = fig.add_axes([.25, .26, .62, .66])
    ax.add_patch(plt.Rectangle((-N - .5, -.5), N, len(E), facecolor='#e8e8e8', edgecolor='none', zorder=0))
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect='auto', extent=(-N - .5, -.5, len(E) - .5, -.5),
              interpolation='nearest', zorder=1)
    for i, t in enumerate(E.limit_fcn3_21d):
        ax.plot([-t - .5] * 2, [i - .5, i + .5], color='k', lw=1.2, solid_capstyle='butt', zorder=3)
    ax.axvline(-14.5, color='k', lw=.6, ls=(0, (3, 2)), zorder=3)
    ax.set_xlim(-N - .5, -.5)
    ax.set_ylim(len(E) - .5, -.5)
    ticks = [-21, -18, -14, -11, -8, -5, -2]
    ax.set_xticks(ticks, _minus(ticks))
    ax.set_yticks(range(len(E)), [f'{hw.ABBR[r]}  {_date(e[-8:])}' for r, e in zip(E.region, E.event_id)])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('$t - t_e$ (d)', labelpad=2)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=fig.add_axes([.895, .26, .018, .66]), ticks=[0, .5, 1])
    cb.set_label('$S_e$', labelpad=2)
    cb.outline.set_linewidth(.4)
    _save(fig, filepath, filename, 'figS1', 300)



@mpl.rc_context()
def plot_crps_by_lead(filepath, filename, n_boot=10_000):
    """
    Fig. S4 of the paper: CRPS by lead, averaged over the events, in the three forecasting systems. The shading
    is the 95% interval from bootstrap resamples of the events.
    """
    print(f'Plotting [plot_crps_by_lead] for {filename}')
    N = hw.MAX_LEAD
    _use_style()
    D, R = hw.load_scores(filepath, filename), hw.load_limits(filepath, filename).R_K.mean()
    fig = plt.figure(figsize=(3.5, 2.6))
    ax = fig.add_axes([.5 / 3.5, .42 / 2.6, 2.85 / 3.5, 2.05 / 2.6])
    rng = np.random.default_rng(0)
    for s, marker in (('fcn3', 'o'), ('ifs_ens', 'o'), ('gencast', 's')):
        X = D[(D.system == s) & D.lead.between(1, N)].pivot(index='event_id', columns='lead', values='crps_K')
        X = X.loc[:, X.notna().all()]                   # leads computed for all 74 events
        mean = X.mean()
        boot = np.stack([X.values[i].mean(0) for i in rng.integers(0, len(X), (n_boot, len(X)))])
        ax.fill_between(mean.index, *np.percentile(boot, [2.5, 97.5], axis=0), color=SYSTEM_COLORS[s], alpha=.15, lw=0)
        ax.plot(mean.index, mean, color=SYSTEM_COLORS[s], lw=1, marker=marker, ms=2.2, label=hw.NAMES[s])
    ax.axhline(R, color=INK2, lw=.8, ls=(0, (4, 2)))
    ax.text(N, R - .06, 'Climatological reference', color=INK2, va='top', ha='right')
    onset_day = D[(D.system == 'ifs_ens') & (D.lead == 0)].crps_K.mean()
    ax.axhline(onset_day, color=SYSTEM_COLORS['ifs_ens'], lw=.8, ls=(0, (1, 1.5)))
    ax.text(N, onset_day - .06, 'IFS-ENS initial state vs ERA5', color=SYSTEM_COLORS['ifs_ens'], va='top', ha='right')
    ax.legend(loc='upper left', frameon=False, handlelength=1.6, borderaxespad=.1)
    ax.set_xlim(.5, N + .5)
    ax.set_xticks([1] + list(range(2, N + 1, 2)))
    ax.set_ylim(0, None)
    ax.set_xlabel('Lead time $T$ (d)')
    ax.set_ylabel('CRPS (K)')
    ax.grid(color=GRID, lw=.5)
    ax.set_axisbelow(True)
    _save(fig, filepath, filename, 'figS4', 400)



## ------------------------
## Helper methods
## ------------------------

def _use_style():
    mpl.rcParams.update({
        'font.family': FONT, 'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
        'mathtext.it': f'{FONT}:italic', 'mathtext.bf': f'{FONT}:bold', 'mathtext.sf': FONT,
        'mathtext.bfit': f'{FONT}:italic:bold', 'mathtext.cal': FONT,
        'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
        'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
        'legend.title_fontsize': FS, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
        'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'hatch.linewidth': 0.5})


def _save(fig, filepath, filename, name, dpi):
    fpath = os.path.join(hw.results_folder(filepath, filename), 'figures')
    os.makedirs(fpath, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fpath, f'{name}.{ext}'), dpi=dpi, facecolor='white')
    plt.close(fig)
    print(f'Saved {name}.png and {name}.pdf to {fpath}')


def _date(day):
    day = pd.Timestamp(day)
    return f'{day.day} {day:%b %Y}'


def _triangle(ax, N, y, size):
    """Mark of a limit of at least N days."""
    ax.plot(-N - .55, y, marker='^', ms=size, mfc='none', mec=INK, mew=.5, clip_on=False)


def _style_bar(cb):
    cb.outline.set_linewidth(.4)
    cb.ax.tick_params(labelsize=FS, length=2, width=.5, pad=1.5)


def _minus(ticks):
    return [f'{v}'.replace('-', '−') for v in ticks]


def _frame(ax, lw=.4, color=INK2):
    """No ticks, a thin frame, and the map aspect ratio."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)
        sp.set_edgecolor(color)
    ax.set_aspect(ASPECT)


def _coastline(ax, filepath, filename):
    with xr.open_dataset(os.path.join(filepath, filename, 'land_mask.nc'), decode_timedelta=False) as m:
        ax.contour(m.longitude.values, m.latitude.values, m.land.values.astype(float), levels=[.5],
                   colors='0.3', linewidths=.4)
