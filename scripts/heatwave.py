"""The European heatwaves of 2019-2025: regions, forecasting systems, footprints and ensembles.

The observable is T_x, the maximum of the 00 and 12 UTC 2-m temperatures on the onset day of a heatwave. The
points of an event are the 0.25-degree grid points of its footprint. data/DATA_README.md describes the files.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr

import event_score as es

MAX_LEAD = 14                    # days
MIN_EVENTS = 3                   # events needed for a grid-point median
SYSTEMS = ('fcn3', 'ifs_ens', 'gencast')
NAMES = {'fcn3': 'FCN3', 'ifs_ens': 'IFS-ENS', 'gencast': 'GenCast'}
REGIONS = {                      # south, north, west, east
    'British Isles': (49, 59, -10, 2), 'Central Europe': (45, 55, 4, 16),
    'Iberian Peninsula': (36, 44, -10, 3), 'Mediterranean': (36, 44, 10, 25),
    'Scandinavia': (57, 65, 5, 20)}
ABBR = {'British Isles': 'BI', 'Central Europe': 'CE', 'Iberian Peninsula': 'IP',
        'Mediterranean': 'MED', 'Scandinavia': 'SCA'}
LAT = np.round(68 - .25 * np.arange(137), 2)             # grid of the European window
LON = np.round(-15 + .25 * np.arange(181), 2)


class Footprints:
    """
    The events and their footprint points (events.csv and footprints.nc in filepath/filename).
    """

    def __init__(self, filepath, filename):
        folder = os.path.join(filepath, filename)
        self.events = pd.read_csv(os.path.join(folder, 'events.csv'), parse_dates=['onset', 'last_day'])
        with xr.open_dataset(os.path.join(folder, 'footprints.nc'), decode_timedelta=False) as ds:
            self.points = ds.load()
        assert list(self.points.event_id.values) == list(self.events.event_id)
        self.size = self.points.row_size.values
        self.start = np.r_[0, np.cumsum(self.size)[:-1]]
        self.obs = self.points.tx_era5.values.astype(float)
        self.q90 = self.points.tx_q90.values.astype(float)
        self.ref = self.points.crps_ref.values.astype(float)
        self.w = np.cos(np.deg2rad(self.points.latitude.values.astype(float)))    # area weights
        self.row = np.rint((LAT[0] - self.points.latitude.values) / .25).astype(int)
        self.col = np.rint((self.points.longitude.values - LON[0]) / .25).astype(int)
        self.R = self.mean(self.ref)                     # reference score of each event (K)
        self.delta = self.mean(self.obs - self.q90)      # exceedance of the threshold (K)

    def __len__(self):
        return len(self.size)

    def slice(self, k):
        """Points of event k."""
        return slice(self.start[k], self.start[k] + self.size[k])

    def mean(self, x):
        """Area-weighted means over the footprints: (..., point) -> (..., event)."""
        return es.event_mean(x, self.size, self.w)

    def score(self, crps):
        """Event-wise predictability score: CRPS (lead, point) -> (event, lead)."""
        return es.compute_score(crps, self.ref, self.size, self.w)

    def grid(self, k, values):
        """Point values of event k on the grid of the European window; NaN elsewhere."""
        p = self.slice(k)
        field = np.full((len(LAT), len(LON)), np.nan)
        field[self.row[p], self.col[p]] = values[p]
        return field


def load_ensemble(filepath, filename, system, first=None, last=None):
    """
    Leads (days) and T_x in K, of shape (lead, member, point), from the lead 'first' to the lead 'last'.
    T_x is NaN where a lead was not computed.
    """
    with xr.open_dataset(os.path.join(filepath, filename, f'ensemble_{system}.nc'), decode_timedelta=False) as ds:
        leads, ens = ds.lead.values.astype(int), ds.tx.values.astype(float)
    keep = (leads >= (leads[0] if first is None else first)) & (leads <= (leads[-1] if last is None else last))
    return leads[keep], ens[keep]


def load_mean_error(filepath, filename):
    """
    Mean error of FCN3 and IFS-ENS (lead, point), offset of the IFS-ENS initial state (point), matched days.
    """
    with xr.open_dataset(os.path.join(filepath, filename, 'mean_error.nc'), decode_timedelta=False) as ds:
        err = {s: ds[s].values.astype(float) for s in ('fcn3', 'ifs_ens')}
        return err, ds.ifs_ens_onset_day.values.astype(float), ds.n_days.values


def gridpoint_limits(crps, fp):
    """
    Median over the events of the limits of single grid points, from the CRPS (lead, point).
    Returns maps of the median, of a flag where the median is only a lower bound, and of the number of events.
    """
    T, cens = es.compute_limit(es.compute_score(crps, fp.ref), MAX_LEAD)
    med = np.full((len(LAT), len(LON)), np.nan)
    count = np.zeros(med.shape, int)
    censored = np.zeros(med.shape, bool)
    for (j, i), g in pd.DataFrame(dict(T=T, c=cens)).groupby([fp.row, fp.col]):
        count[j, i] = len(g)
        if len(g) >= MIN_EVENTS:
            v, n = np.sort(g['T'].values), len(g)
            med[j, i] = np.median(v)
            # the median is a lower bound if one of its central values may be a censored limit
            censored[j, i] = g.c.any() and v[n // 2] >= g['T'][g.c].min()
    return med, censored, count


def results_folder(filepath, filename):
    """
    Folder of the results, filepath/results_filename. It is created if it does not exist.
    """
    folder = os.path.join(filepath, f'results_{filename}')
    os.makedirs(folder, exist_ok=True)
    return folder


def load_limits(filepath, filename):
    """
    Limits of every event (limits.csv of driver_heatwave.py).
    """
    return pd.read_csv(os.path.join(results_folder(filepath, filename), 'limits.csv'))


def load_scores(filepath, filename):
    """
    CRPS and score of every event, system and lead (scores.csv of driver_heatwave.py).
    """
    return pd.read_csv(os.path.join(results_folder(filepath, filename), 'scores.csv'))
