#!/usr/bin/env python
"""Onset-day T_x of every member on the event footprints: raw/<system>/ -> rebuilt/ensemble_<system>.nc.

    python 6_extract_footprints.py fcn3 ifs_ens gencast
    python 6_extract_footprints.py --mean-error

--mean-error writes rebuilt/mean_error.nc (SI S5, verification offset). It needs era5/ (script 1) and raw
FCN3 and IFS-ENS forecasts for all (lead, day) pairs flagged in mean_error.nc of the data, not only for the onsets.
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

import common as cm


class Footprints:
    def __init__(self):
        self.events = pd.read_csv(os.path.join(cm.DATA, 'events.csv'), parse_dates=['onset'])
        with xr.open_dataset(os.path.join(cm.DATA, 'footprints.nc')) as f:
            self.j = np.rint((68 - f.latitude.values) / .25).astype(int)
            self.i = np.rint((f.longitude.values + 15) / .25).astype(int)
            self.end = np.cumsum(f.row_size.values)
        self.number = {e: k for k, e in enumerate(self.events.event_id)}

    def slice(self, k):
        return slice(self.end[k - 1] if k else 0, self.end[k])


def ensembles(system, fp):
    plan = cm.forecasts(system)
    leads = list(range(plan.lead.min(), plan.lead.max() + 1))
    out = None
    for r in plan.sort_values('init').itertuples():
        x, p = cm.load_tx(system, r.init, r.onset), fp.slice(fp.number[r.event_id])
        if out is None:
            out = np.full((len(leads), len(x), fp.end[-1]), np.nan, 'f8')
        out[leads.index(r.lead), :, p] = x[:, fp.j[p], fp.i[p]]
    enc = dict(dtype='i2', scale_factor=.01, add_offset=273.15, _FillValue=-32768, zlib=True)
    xr.Dataset(dict(tx=(('lead', 'member', 'point'), out)), coords=dict(lead=leads, member=np.arange(out.shape[1]))
               ).to_netcdf(os.path.join(cm.REBUILT, f'ensemble_{system}.nc'), encoding=dict(tx=enc))


def mean_error(fp):
    """Mean of (ensemble mean - ERA5) over days of the same year more than 10 days from the onset."""
    with xr.open_dataset(os.path.join(cm.DATA, 'mean_error.nc')) as ds:
        matched = ds.matched_day.values.astype(bool)                           # (year, lead, day)
        lead0_day = ds.lead0_day.values.astype(bool)                           # (year, day)
    total = {s: np.zeros((14, fp.end[-1])) for s in ('fcn3', 'ifs_ens')}
    count = np.zeros((14, len(fp.events)), int)
    offset = np.zeros(fp.end[-1])
    for y, year in enumerate(cm.EVENT_YEARS):
        days, events = cm.season(year), np.flatnonzero(fp.events.onset.dt.year == year)
        with xr.open_dataset(os.path.join(cm.ERA5, f't2m_{year}.nc')) as ds:
            obs = ds.tx.values.astype('f8')
        lead0 = np.mean([cm.load_tx('ifs_ens', d, d).mean(0) - obs[k] for k, d in enumerate(days)
                         if lead0_day[y, k]], axis=0)
        for k in events:
            offset[fp.slice(k)] = lead0[fp.j[fp.slice(k)], fp.i[fp.slice(k)]]
        pairs = [(days[d] - pd.Timedelta(days=int(T) + 1), T, d) for T, d in zip(*np.nonzero(matched[y]))]
        for init, T, d in sorted(pairs):
            err = {s: cm.load_tx(s, init, days[d]).mean(0) - obs[d] for s in total}
            for k in events[np.abs((fp.events.onset[events] - days[d]).dt.days) > 10]:
                p = fp.slice(k)
                count[T, k] += 1
                for s in total:
                    total[s][T, p] += err[s][fp.j[p], fp.i[p]]
    n = np.repeat(count, np.diff(np.r_[0, fp.end]), axis=1)
    xr.Dataset(dict(fcn3=(('lead', 'point'), total['fcn3'] / n), ifs_ens=(('lead', 'point'), total['ifs_ens'] / n),
                    n_days=(('lead', 'event'), count), ifs_ens_onset_day=('point', offset)),
               coords=dict(lead=np.arange(1, 15))).to_netcdf(os.path.join(cm.REBUILT, 'mean_error.nc'))


if __name__ == '__main__':
    os.makedirs(cm.REBUILT, exist_ok=True)
    footprints = Footprints()
    for arg in sys.argv[1:]:
        if arg == '--mean-error':
            mean_error(footprints)
        else:
            ensembles(arg, footprints)
