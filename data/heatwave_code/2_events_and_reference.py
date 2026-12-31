#!/usr/bin/env python
"""Heatwave events, onset-day footprints and reference scores from ERA5 (SI S1 and S2).

Needs era5/ (script 1), about 8 GB of memory and a few minutes on one core. Writes rebuilt/events.csv
and rebuilt/footprints.nc in the format of data/datasets/heatwave/.

Detection uses daily maxima of hourly temperature, detrended at every grid point and calendar day with
the 1996-2025 linear trend of the +-30-day window mean. A land point is hot if it exceeds the
calendar-day 90th percentile (+-7 days) and the 25th percentile of the annual maxima; an event needs
>= 5% of the regional land points on >= 3 consecutive days in June-September. The onset-day hot points
are the footprint. Verification uses T_x = max(00, 12 UTC), detrended in the same way: q90 and the
reference score R_i = CRPS(climatology, q90) are computed from the 450 values of 1996-2025, +-7 days.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr

import common as cm

ABBR = {'British Isles': 'BRI', 'Central Europe': 'CEN', 'Iberian Peninsula': 'IBE',
        'Mediterranean': 'MED', 'Scandinavia': 'SCA'}
DAYS = cm.season(2001).strftime('%m-%d')                  # 154 calendar days
YEAR = (cm.BASE_YEARS - cm.BASE_YEARS.mean()).astype('f8')


def load(variable):
    """(year, calendar day, latitude, longitude), 1996-2025."""
    out = np.empty((len(YEAR), len(DAYS), len(cm.LAT), len(cm.LON)), 'f4')
    for k, y in enumerate(cm.BASE_YEARS):
        with xr.open_dataset(os.path.join(cm.ERA5, f't2m_{y}.nc')) as ds:
            out[k] = ds[variable].values
    return out


def trend(x):
    """Least-squares slope (K per year) of the +-30-day window mean at every calendar day and point."""
    total = np.concatenate([np.zeros_like(x[:, :1], 'f8'), np.cumsum(x, axis=1, dtype='f8')], 1)
    b = np.empty(x.shape[1:], 'f4')
    for d in range(x.shape[1]):
        lo, hi = max(0, d - 30), min(x.shape[1], d + 31)
        m = (total[:, hi] - total[:, lo]) / (hi - lo)
        b[d] = np.tensordot(YEAR, m - m.mean(0), axes=(0, 0)) / (YEAR ** 2).sum()
    return b


def crps_fair(ens, obs):
    x, m = np.sort(ens, axis=0), len(ens)
    k = np.arange(m)[:, None]
    return np.abs(x - obs).mean(0) - ((2 * k - m + 1) * x).sum(0) / (m * (m - 1))


def runs(flag, shortest=3):
    """(first, last) of every run of True with at least `shortest` elements."""
    edge = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    return [(a, b - 1) for a, b in edge.reshape(-1, 2) if b - a >= shortest]


def detect(land):
    """Events and the hot-day masks of their onset days."""
    x = load('tmax_hourly')
    x -= trend(x)[None] * YEAR.astype('f4')[:, None, None, None]
    jjas = np.flatnonzero((DAYS >= '06-01') & (DAYS <= '09-30'))
    q90 = np.stack([np.percentile(x[:, d - 7:d + 8].reshape(-1, *x.shape[2:]), 90, axis=0) for d in jjas]).astype('f4')
    q25 = np.percentile(x.max(1), 25, axis=0).astype('f4')
    rows, masks = [], []
    for year in cm.EVENT_YEARS:
        t = x[list(cm.BASE_YEARS).index(year), jjas]
        hot = (t > q90) & (t > q25)
        for region, (s, n, w, e) in cm.REGIONS.items():
            box = land & ((cm.LAT >= s) & (cm.LAT <= n))[:, None] & ((cm.LON >= w) & (cm.LON <= e))
            for a, b in runs(hot[:, box].mean(1) >= .05):
                onset, last = (pd.Timestamp(f'{year}-{DAYS[jjas[d]]}') for d in (a, b))
                rows.append(dict(event_id=f'{ABBR[region]}-{onset:%Y%m%d}', region=region, onset=onset, last_day=last,
                                 duration_days=b - a + 1))
                masks.append(hot[a] & box)
    ev = pd.DataFrame(rows)
    order = ev.sort_values(['region', 'onset']).index
    return ev.loc[order].reset_index(drop=True), [masks[i] for i in order]


def reference(ev, masks):
    """Verification, threshold and reference score at the footprint points."""
    x = load('tx')
    b = trend(x)
    out = {v: [] for v in ('latitude', 'longitude', 'tx_era5', 'tx_q90', 'crps_ref', 'tmax_hourly')}
    clim_score = []
    for r, mask in zip(ev.itertuples(), masks):
        j, i = np.nonzero(mask)
        d, k = list(DAYS).index(f'{r.onset:%m-%d}'), r.onset.year - cm.BASE_YEARS[0]
        window = slice(d - 7, d + 8)
        clim = (x[:, window][:, :, j, i].astype('f8') - YEAR[:, None, None] * b[window][:, j, i].astype('f8')
                ).reshape(-1, len(j))
        q90, shift = np.percentile(clim, 90, axis=0), b[d][j, i].astype('f8') * YEAR[k]
        obs, R = x[k, d][j, i].astype('f8'), crps_fair(clim, q90)
        w = np.cos(np.deg2rad(cm.LAT[j]))
        clim_score.append(1 - (w * crps_fair(clim + shift, obs)).sum() / (w * R).sum())
        with xr.open_dataset(os.path.join(cm.ERA5, f't2m_{r.onset.year}.nc')) as ds:
            hourly = ds.tmax_hourly.sel(time=r.onset).values[j, i]
        for v, a in zip(out, (cm.LAT[j], cm.LON[i], obs, q90 + shift, R, hourly)):
            out[v].append(a)
    ev = ev.assign(n_points=[m.sum() for m in masks], score_climatology=clim_score)
    ds = xr.Dataset({v: ('point', np.concatenate(a).astype('f4')) for v, a in out.items()})
    ds['event_id'] = ('event', ev.event_id.values.astype(str))
    ds['row_size'] = ('event', ev.n_points.values.astype('i4'))
    return ev, ds


def main():
    with xr.open_dataset(os.path.join(cm.ERA5, 'land_sea_mask.nc')) as ds:
        land = ds.land_sea_mask.values > .5
    ev, ds = reference(*detect(land))
    os.makedirs(cm.REBUILT, exist_ok=True)
    ev[['event_id', 'region', 'onset', 'last_day', 'duration_days', 'n_points', 'score_climatology']].to_csv(
        os.path.join(cm.REBUILT, 'events.csv'), index=False, float_format='%.6f', date_format='%Y-%m-%d')
    ds.to_netcdf(os.path.join(cm.REBUILT, 'footprints.nc'))
    print(f'{len(ev)} events:', ev.region.value_counts(sort=False).to_dict())


if __name__ == '__main__':
    main()
