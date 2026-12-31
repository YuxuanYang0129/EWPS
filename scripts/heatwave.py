"""The European heatwaves of 2019-2025: regions, forecasting systems, footprints and ensembles.

The observable is T_x, the maximum of the 00 and 12 UTC 2-m temperatures on the onset day of a heatwave. The
points of an event are the 0.25-degree grid points of its footprint. data/DATA_README.md describes the files.
"""
import functools
import os

import numpy as np
import pandas as pd
import xarray as xr

import event_score as es
from event_data import EventData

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


class Events(EventData):
    """
    The 74 events and their ensemble forecasts (files in filepath/filename). A run is named by the forecasting system.

    The attributes size, start, obs, q90, ref, w, row and col describe the footprint points. Those of all events
    follow one another; slice(k) selects the points of event k. R is the reference score of each event (K).
    """
    RUN = ('system',)
    MAIN = ('fcn3',)
    UNIT = 'd'
    MAX_LEAD = MAX_LEAD

    def __init__(self, filepath, filename='heatwave'):
        super().__init__(filepath, filename)
        self.catalog = pd.read_csv(os.path.join(self.folder, 'events.csv'), parse_dates=['onset', 'last_day'],
                                   index_col='event_id')
        with xr.open_dataset(os.path.join(self.folder, 'footprints.nc'), decode_timedelta=False) as ds:
            self.points = ds.load()
        assert list(self.points.event_id.values) == list(self.catalog.index)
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

    @functools.cached_property
    def crps(self):
        """Leads and CRPS (lead, point) of every forecasting system; NaN where a lead was not computed."""
        ensembles = ((s, *self.ensemble(s)) for s in SYSTEMS)
        return {s: (leads, es.compute_crps(ens, self.obs)) for s, leads, ens in ensembles}

    @functools.cached_property
    def table(self):
        """CRPS (K) and score of every system, event and lead; lead 0 of IFS-ENS starts on the onset day."""
        tables = []
        for s, (leads, crps) in self.crps.items():
            t = pd.DataFrame(self.mean(crps), pd.Index(leads, name='lead'), pd.Index(self.catalog.index, name='event'))
            tables.append(t.stack().dropna().rename('crps').reset_index().assign(system=s))
        table = pd.concat(tables, ignore_index=True)
        table['score'] = 1 - table.crps / self.R[self.catalog.index.get_indexer(table.event)]
        return table[['system', 'event', 'lead', 'crps', 'score']]

    def limit_table(self):
        """The limits, and those of FCN3 from the leads up to 21 days in the column limit_21d."""
        table = super().limit_table()
        table.loc[table.system == 'fcn3', 'limit_21d'] = self.limits('fcn3', max_lead=21)
        return table

    def save_results(self):
        """Write scores.csv, limits.csv and the map gridpoint_limits.nc to the results folder, and return it."""
        path = super().save_results()
        median, censored, count = self.gridpoint_limits()
        dims = ('latitude', 'longitude')
        xr.Dataset(dict(median_limit=(dims, median, dict(units='days')), median_censored=(dims, censored.astype('i1')),
                        n_events=(dims, count)), coords=dict(latitude=LAT, longitude=LON)).to_netcdf(
            os.path.join(path, 'gridpoint_limits.nc'), engine='netcdf4',
            encoding=dict(median_limit=dict(zlib=True), n_events=dict(zlib=True)))
        return path

    ## ---- footprint points

    def slice(self, k):
        """Points of event k."""
        return slice(self.start[k], self.start[k] + self.size[k])

    def mean(self, x):
        """Area-weighted means over the footprints: (..., point) -> (..., event)."""
        return es.event_mean(x, self.size, self.w)

    def score_points(self, crps):
        """Event-wise predictability score of any CRPS at the footprint points: (lead, point) -> (event, lead)."""
        return es.compute_score(crps, self.ref, self.size, self.w)

    def grid(self, k, values):
        """Point values of event k on the grid of the European window; NaN elsewhere."""
        p = self.slice(k)
        field = np.full((len(LAT), len(LON)), np.nan)
        field[self.row[p], self.col[p]] = values[p]
        return field

    def gridpoint_limits(self, system='fcn3'):
        """
        Median over the events of the limits of single grid points.
        Returns maps of the median, of a flag where the median is only a lower bound, and of the number of events.
        """
        T, cens = es.compute_limit(es.compute_score(self.crps[system][1], self.ref), MAX_LEAD)
        med = np.full((len(LAT), len(LON)), np.nan)
        count = np.zeros(med.shape, int)
        censored = np.zeros(med.shape, bool)
        for (j, i), g in pd.DataFrame(dict(T=T, c=cens)).groupby([self.row, self.col]):
            count[j, i] = len(g)
            if len(g) >= MIN_EVENTS:
                v, n = np.sort(g['T'].values), len(g)
                med[j, i] = np.median(v)
                # the median is a lower bound if one of its central values may be a censored limit
                censored[j, i] = g.c.any() and v[n // 2] >= g['T'][g.c].min()
        return med, censored, count

    ## ---- forecasts

    def ensemble(self, system, first=None, last=None):
        """
        Leads (days) and T_x in K, of shape (lead, member, point), from the lead 'first' to the lead 'last'.
        T_x is NaN where a lead was not computed.
        """
        with xr.open_dataset(os.path.join(self.folder, f'ensemble_{system}.nc'), decode_timedelta=False) as ds:
            leads, ens = ds.lead.values.astype(int), ds.tx.values.astype(float)
        keep = (leads >= (leads[0] if first is None else first)) & (leads <= (leads[-1] if last is None else last))
        return leads[keep], ens[keep]

    def mean_error(self):
        """
        Mean error of FCN3 and IFS-ENS (lead, point), offset of the IFS-ENS initial state (point), matched days.
        """
        with xr.open_dataset(os.path.join(self.folder, 'mean_error.nc'), decode_timedelta=False) as ds:
            err = {s: ds[s].values.astype(float) for s in ('fcn3', 'ifs_ens')}
            return err, ds.ifs_ens_onset_day.values.astype(float), ds.n_days.values
