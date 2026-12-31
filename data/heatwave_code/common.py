"""European window, file format and forecast list shared by the scripts in this folder.

Raw fields are kept as one file per initialization, raw/<system>/<YYYYMMDDHH>.npz, with
    times  valid times (UTC)
    t2m    int16 (member, time, latitude, longitude); K = 273.15 + 0.01 * t2m
on the 0.25-degree window 68-34 N (descending), 15 W-30 E.
"""
import functools
import os

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'datasets', 'heatwave')       # data of the repository (read only here)
REBUILT = os.path.join(HERE, 'rebuilt')                                  # output of scripts 2 and 6, for comparison
ERA5 = os.path.join(HERE, 'era5')                                        # output of script 1
RAW = os.path.join(HERE, 'raw')                                          # output of scripts 3-5

LAT = np.round(68 - .25 * np.arange(137), 2)
LON = np.round(-15 + .25 * np.arange(181), 2)
REGIONS = {'British Isles': (49, 59, -10, 2), 'Central Europe': (45, 55, 4, 16),
           'Iberian Peninsula': (36, 44, -10, 3), 'Mediterranean': (36, 44, 10, 25),
           'Scandinavia': (57, 65, 5, 20)}                # south, north, west, east
BASE_YEARS = np.arange(1996, 2026)                        # climatology and trend
EVENT_YEARS = np.arange(2019, 2026)


def season(year):
    return pd.date_range(f'{year}-05-15', f'{year}-10-15')


def crop(field):
    """Global (..., 721, 1440) field, 90 N to 90 S and 0 to 359.75 E -> European window."""
    band = field[..., 88:225, :]
    return np.concatenate([band[..., 1380:], band[..., :121]], axis=-1)


def save_raw(system, init, times, t2m):
    """Atomic write of t2m (member, time, latitude, longitude) in K."""
    q = np.rint((np.asarray(t2m, 'f8') - 273.15) / .01)
    assert np.isfinite(q).all() and np.abs(q).max() < 32767
    path = raw_path(system, init)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + '.tmp.npz', times=pd.DatetimeIndex(times).values.astype('datetime64[h]'), t2m=q.astype('i2'))
    os.replace(path + '.tmp.npz', path)


def raw_path(system, init):
    return os.path.join(RAW, system, f'{pd.Timestamp(init):%Y%m%d%H}.npz')


@functools.lru_cache(maxsize=2)
def _open(path):
    with np.load(path) as z:
        return pd.DatetimeIndex(z['times']), z['t2m']


def load_tx(system, init, day):
    """T_x of one target day, (member, latitude, longitude) in K."""
    times, t2m = _open(raw_path(system, init))
    k = times.get_indexer([day, day + pd.Timedelta(hours=12)])
    if (k < 0).any():
        raise KeyError(f'{system} {init:%Y-%m-%d} does not cover {day:%Y-%m-%d}')
    return 273.15 + .01 * t2m[:, k].max(1).astype('f8')


def forecasts(system):
    """The forecasts used in the paper: event, onset, lead T (days), init (00 UTC on onset - T)."""
    ev = pd.read_csv(os.path.join(DATA, 'events.csv'), parse_dates=['onset'])
    with xr.open_dataset(os.path.join(DATA, 'footprints.nc')) as f, \
            xr.open_dataset(os.path.join(DATA, f'ensemble_{system}.nc'), decode_timedelta=False) as e:
        first = np.r_[0, np.cumsum(f.row_size.values)[:-1]]
        have = np.isfinite(e.tx.isel(member=0, point=first).values)
        leads = e.lead.values.astype(int)
    rows = [(ev.event_id[k], ev.onset[k], T, ev.onset[k] - pd.Timedelta(days=int(T)))
            for i, T in enumerate(leads) for k in np.where(have[i])[0]]
    return pd.DataFrame(rows, columns=['event_id', 'onset', 'lead', 'init'])


def rollouts(system):
    """One rollout per initialization, long enough for every onset day that it serves (12 UTC)."""
    end = forecasts(system).groupby('init').onset.max() + pd.Timedelta(hours=12)
    return [(i, e) for i, e in end.items() if not os.path.exists(raw_path(system, i))]
