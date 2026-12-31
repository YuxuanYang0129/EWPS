"""Every heatwave number quoted in the main text and SI Appendix of the paper, except the split-half
reproducibility (driver_heatwave_split_half.py). Run driver_heatwave.py first.

Writes filepath/results_filename/paper_numbers.txt.
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import xarray as xr

# custom libraries
CF  = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(os.path.join(CFD, "../scripts"))
import event_score as es
import event_statistics as st
import heatwave as hw

OUT = []


def say(text=''):
    print(text)
    OUT.append(text)


def ci(r):
    return f'{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]'


def regional(label, T, cens, region):
    med = ', '.join(f'{hw.ABBR[r]} {st.km_median(T[region == r], cens[region == r]):g}' for r in hw.REGIONS)
    a = st.logrank(T, cens, np.where(region == 'British Isles', 'BI', 'rest'))
    b = st.logrank(T, cens, region)
    say(f'{label}: median by region {med} d; British Isles vs rest chi2 = {a[0]:.2f}, p = {a[1]:.2g}; '
        f'five regions chi2 = {b[0]:.2f}, p = {b[1]:.2g}')


def main(filepath, filename):
    results_path = hw.results_folder(filepath, filename)
    fp = hw.Footprints(filepath, filename)
    ev, region = fp.events, fp.events.region.values
    L = hw.load_limits(filepath, filename)
    D = hw.load_scores(filepath, filename)
    S = {s: D[D.system == s].pivot(index='event_id', columns='lead', values='score').loc[ev.event_id]
         for s in hw.SYSTEMS}
    T = {s: L[f'limit_{s}'].values for s in hw.SYSTEMS}
    C = {s: L[f'censored_{s}'].values for s in hw.SYSTEMS}
    CRPS = {s: D[D.system == s].groupby('lead').crps_K.mean() for s in hw.SYSTEMS}
    dR = fp.delta / fp.R
    under14 = lambda a, b: ~(C[a] | C[b])

    say('== SI S1. Events and footprints')
    say(f'{len(ev)} events: ' + ', '.join(f'{hw.ABBR[r]} {(region == r).sum()}' for r in hw.REGIONS))
    say(f'footprint size {fp.size.min()}-{fp.size.max()} grid points, median {np.median(fp.size):g}')
    say(f'T_x minus hourly daily maximum: {np.mean(fp.obs - fp.points.tmax_hourly.values):.1f} K over all footprint points')
    say(f'footprint points not above the T_x threshold: {100 * np.mean(fp.obs <= fp.q90):.1f}%')
    r = pd.read_csv(os.path.join(filepath, filename, 'ifs_ens_0p4_roundtrip.csv'))
    d = r.limit_roundtrip - r.limit_native
    say(f'0.25 -> 0.4 -> 0.25 degree IFS-ENS: limits change by {d.mean():+.2f} d, {(d == 0).sum()} of {len(d)} unchanged')

    say('\n== Main text, Fig. 2. FCN3')
    t, c = T['fcn3'], C['fcn3']
    q = np.percentile(t, [25, 75])
    say(f'limits {t.min():g} to >= 14 d, median {st.km_median(t, c):g} d, interquartile range {q[0]:g}-{q[1]:g} d, '
        f'{c.sum()} events >= 14 d')
    say('limits of these events in the 21-day extension: '
        + ', '.join(f'{v:g}' for v in np.sort(L.limit_fcn3_21d.dropna())) + ' d')
    regional('FCN3', t, c, region)
    with xr.open_dataset(os.path.join(results_path, 'gridpoint_limits.nc'), decode_timedelta=False) as g:
        m = g.median_limit.values
    say(f'grid-point medians: {np.isfinite(m).sum()} points with >= 3 events, median {np.nanmedian(m):g} d')

    say('\n== SI S4. Scores beyond the limit (leads up to 14 d)')
    after = {}
    for s in ('fcn3', 'ifs_ens'):
        X = S[s][list(range(1, 15))].values
        after[s] = [X[k, int(T[s][k]) + 1:] for k in range(len(ev))]           # leads after the first failed one
    ok = {s: ~C[s] for s in after}
    pool = np.concatenate([after['fcn3'][k] for k in np.where(ok['fcn3'])[0]])
    peak = {s: np.array([a.max() if len(a) else -np.inf for a in after[s]]) for s in after}
    say(f'FCN3, {ok["fcn3"].sum()} events < 14 d: S_e <= 0 at {(pool <= 0).sum()} of {len(pool)} later leads '
        f'({100 * np.mean(pool <= 0):.0f}%); {(peak["fcn3"][ok["fcn3"]] > 0).sum()} events with S_e > 0, '
        f'{(peak["fcn3"][ok["fcn3"]] > .1).sum()} with S_e > 0.1')
    say(f'IFS-ENS: {(peak["ifs_ens"][ok["ifs_ens"]] > .1).sum()} of {ok["ifs_ens"].sum()} events with S_e > 0.1')
    both = ok['fcn3'] & ok['ifs_ens']
    a, b = (peak[s][both] > .1 for s in ('fcn3', 'ifs_ens'))
    say(f'of {both.sum()} events < 14 d in both, {(a & b).sum()} exceed 0.1 in both; '
        f'expected if independent {a.mean() * b.mean() * both.sum():.1f}')
    hi = ok['fcn3'] & (peak['fcn3'] > .1)
    say(f'median exceedance delta_e: {np.median(fp.delta[hi]):.1f} K for these FCN3 events, '
        f'{np.median(fp.delta[ok["fcn3"] & ~hi]):.1f} K for the others')

    say('\n== Main text, Fig. 3E,F; SI S5 and Table S3. Three systems')
    for s in hw.SYSTEMS:
        say(f'{hw.NAMES[s]}: median {st.km_median(T[s], C[s]):g} d; {C[s].sum()} events >= 14 d; '
            f'{(T[s] == 0).sum()} unresolved; mean S_e {S[s][1].mean():.2f} at day 1, {S[s][5].mean():.2f} at day 5; '
            f'mean CRPS {CRPS[s][1]:.2f} K at day 1, {CRPS[s][5]:.2f} K at day 5')
    for a, b in (('fcn3', 'ifs_ens'), ('fcn3', 'gencast'), ('ifs_ens', 'gencast')):
        d, u = T[b] - T[a], under14(a, b)
        say(f'{hw.NAMES[a]} and {hw.NAMES[b]}: rho {ci(st.spearman_ci(T[a], T[b]))}; both < 14 d '
            f'{ci(st.spearman_ci(T[a][u], T[b][u]))}, n = {u.sum()}')
        say(f'   {hw.NAMES[b]} minus {hw.NAMES[a]}: mean {d.mean():+.2f} d, p = {st.wilcoxon_p(d):.2g}; both < 14 d: '
            f'median {np.median(d[u]):+g}, mean {d[u].mean():+.2f} d, p = {st.wilcoxon_p(d[u]):.2g}; '
            f'events >= 14 d in {hw.NAMES[a]} {d[C[a]].mean():+.2f} d, other events {d[~C[a]].mean():+.2f} d')
    regional('IFS-ENS', T['ifs_ens'], C['ifs_ens'], region)
    regional('GenCast', T['gencast'], C['gencast'], region)

    say('\n== SI S5. Event intensity')
    x, y, u = T['fcn3'], T['ifs_ens'], under14('fcn3', 'ifs_ens')
    say(f'kappa = {np.median(-ev.score_climatology / dR):.2f} (median of -S_e(climatology) / (delta_e / R_e))')
    for name, z in (('delta_e / R_e', dR), ('delta_e', fp.delta)):
        say(f'partial rho FCN3 and IFS-ENS given {name}: {st.partial_spearman(x, y, z):.2f}, '
            f'both < 14 d {st.partial_spearman(x[u], y[u], z[u]):.2f}')

    ensemble_size(filepath, filename, fp, T)
    verification_offset(filepath, filename, fp, T, D)

    # save
    fname = os.path.join(results_path, 'paper_numbers.txt')
    with open(fname, 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    print(f'Saved the numbers to {fname}')


def ensemble_size(filepath, filename, fp, T, n_draw=4000, n_sub=20, seed=0):
    say('\n== SI S5. Ensemble size')
    ens = hw.load_ensemble(filepath, filename, 'gencast')[1]
    S = fp.score(es.compute_crps(ens[:, :10], fp.obs))
    # GenCast leads stop after the first crossing of 20 members; 10 members may not have crossed yet
    known = np.array([not np.isnan(s).any() or (s[:np.argmax(np.isnan(s))] <= 0).any() for s in S])
    t = es.compute_limit(S[known], hw.MAX_LEAD)[0]
    say(f'first 10 GenCast members, {known.sum()} events: median {st.km_median(t, t == 14):g} d, '
        f'rho {st.spearman(t, T["fcn3"][known]):.2f} with FCN3, {st.spearman(t, T["ifs_ens"][known]):.2f} with IFS-ENS')
    rng, sub = np.random.default_rng(seed), {}
    say(f'{n_draw} random subsets of {n_sub} members per event and lead; limits averaged over the subsets')
    for s in ('fcn3', 'ifs_ens'):
        ens = hw.load_ensemble(filepath, filename, s, 1, hw.MAX_LEAD)[1]
        a, P = st.subset_tables(ens, fp.obs, fp.size, fp.w)
        m = ens.shape[1]
        members = np.tile(np.arange(m), (len(fp), hw.MAX_LEAD, 1))
        sub[s] = np.mean([st.subset_limits(a, P, st.member_flags(rng.permuted(members, axis=2)[..., :n_sub], m), fp.R)
                          for _ in range(n_draw)], axis=0)
        d = T['gencast'] - sub[s]
        say(f'{hw.NAMES[s]}: mean limit {T[s].mean():.2f} d with 50 members, {sub[s].mean():.2f} d with 20; '
            f'rho {st.spearman(T[s], sub[s]):.2f}; with GenCast {st.spearman(sub[s], T["gencast"]):.2f}; '
            f'GenCast minus {hw.NAMES[s]} {d.mean():+.2f} d, p = {st.wilcoxon_p(d):.2g}')
    say(f'FCN3 and IFS-ENS, 20 members: rho {st.spearman(sub["fcn3"], sub["ifs_ens"]):.2f}')


def verification_offset(filepath, filename, fp, T, D):
    say('\n== SI S5. Verification offset')
    ifs = D[D.system == 'ifs_ens'].pivot(index='event_id', columns='lead', values='crps_K').loc[fp.events.event_id]
    c0 = ifs[0].values
    say(f'IFS-ENS onset-day (lead 0) CRPS {c0.mean():.2f} K, range {c0.min():.2f}-{c0.max():.2f} K')
    x, y = T['fcn3'], T['ifs_ens']
    u = (x < 14) & (y < 14)
    say(f'partial rho FCN3 and IFS-ENS given this CRPS: {st.partial_spearman(x, y, c0):.2f}, '
        f'both < 14 d {st.partial_spearman(x[u], y[u], c0[u]):.2f}')
    err, offset, days = hw.load_mean_error(filepath, filename)
    say(f'matched days per event and lead: median {np.median(days):g}')
    X = {s: hw.load_ensemble(filepath, filename, s, 1, hw.MAX_LEAD)[1] for s in ('fcn3', 'ifs_ens')}
    S = {s: fp.score(es.compute_crps(X[s] - err[s][:, None], fp.obs)) for s in X}
    (x, cx), (y, cy) = (es.compute_limit(S[s]) for s in ('fcn3', 'ifs_ens'))
    d, u = x - y, ~(cx | cy)
    say(f'both corrected: day-1 S_e IFS-ENS {S["ifs_ens"][:, 0].mean():.2f}, FCN3 {S["fcn3"][:, 0].mean():.2f}; '
        f'median IFS-ENS {st.km_median(y, cy):g} d, FCN3 {st.km_median(x, cx):g} d')
    say(f'   FCN3 minus IFS-ENS {d.mean():+.2f} d, p = {st.wilcoxon_p(d):.2g}; both < 14 d (n = {u.sum()}) '
        f'median {np.median(d[u]):+g} d, p = {st.wilcoxon_p(d[u]):.2g}')
    say(f'   rho {ci(st.spearman_ci(x, y))}; both < 14 d {ci(st.spearman_ci(x[u], y[u]))}')
    y1 = es.compute_limit(fp.score(es.compute_crps(X['ifs_ens'] - offset, fp.obs)))[0]
    say(f'IFS-ENS analysis offset only: IFS-ENS minus uncorrected FCN3 {np.mean(y1 - T["fcn3"]):+.2f} d')



if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute the heatwave numbers of the paper.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    main(args.filepath, args.filename)
