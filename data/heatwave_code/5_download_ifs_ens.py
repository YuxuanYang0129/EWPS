#!/usr/bin/env python
"""Archived IFS-ENS forecasts (50 perturbed members) of 2-m temperature at 00 and 12 UTC of the onset
days: WeatherBench2 for 2019-2022, ECMWF open data for 2023-2025. Both archives are public.

    python 5_download_ifs_ens.py [--init 2019-07-20]      # needs eccodes for 2023-2025

The open data of 2023 have a resolution of 0.4 degree and are interpolated bilinearly to 0.25 degree.
Writes raw/ifs_ens/<init>.npz.
Note: missing chunks of WeatherBench2 stores read as NaN. The 2018-2022 store used here is complete.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import pandas as pd
import requests

import common as cm

WB2 = 'https://storage.googleapis.com/weatherbench2/datasets/ifs_ens/2018-2022-1440x721.zarr/2m_temperature'
OPEN = 'https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com'
session = requests.Session()
session.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=16))


def get(url, start=None, length=None):
    headers = {} if start is None else {'Range': f'bytes={start}-{start + length - 1}'}
    for attempt in range(10):
        try:
            r = session.get(url, headers=headers, timeout=(10, 600))
            if r.status_code == 404:
                raise FileNotFoundError(url)
            r.raise_for_status()
            if length is None or len(r.content) == length:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(min(60, 2 ** attempt / 2))
    raise RuntimeError(f'{url}: download failed')


def weatherbench(init, hours):
    """One chunk holds all members of one global field; latitude runs from -90 to 90."""
    index = (init - pd.Timestamp('2018-01-01')) // pd.Timedelta('12h')
    raw = numcodecs.Blosc().decode(get(f'{WB2}/{index}.0.{hours // 6}.0.0'))
    return cm.crop(np.frombuffer(raw, '<f4').reshape(50, 721, 1440)[:, ::-1])


def open_data(init, hours):
    """The 50 perturbed 2t messages of one GRIB file, located through its index."""
    import eccodes
    folder = '0p4-beta/enfo' if init.year == 2023 else 'ifs/0p25/enfo'         # valid for May-October
    url = f'{OPEN}/{init:%Y%m%d}/00z/{folder}/{init:%Y%m%d}000000-{hours}h-enfo-ef'
    index = [json.loads(line) for line in get(url + '.index').decode().splitlines() if line.strip()]
    index = [m for m in index if m['param'] == '2t' and m['type'] == 'pf']
    assert sorted(int(m['number']) for m in index) == list(range(1, 51))

    def field(m):
        h = eccodes.codes_new_from_message(get(url + '.grib2', m['_offset'], m['_length']))
        try:
            key = lambda k: eccodes.codes_get(h, k)                            # noqa: E731
            assert (key('shortName'), key('dataDate'), key('step')) == ('2t', int(f'{init:%Y%m%d}'), hours)
            lat = key('latitudeOfFirstGridPointInDegrees') - key('jDirectionIncrementInDegrees') * np.arange(key('Nj'))
            lon = key('longitudeOfFirstGridPointInDegrees') + key('iDirectionIncrementInDegrees') * np.arange(key('Ni'))
            assert not key('jScansPositively')
            return key('number'), to_window(eccodes.codes_get_values(h).reshape(len(lat), len(lon)), lat, lon)
        finally:
            eccodes.codes_release(h)

    with ThreadPoolExecutor(8) as pool:
        return np.stack([x for _, x in sorted(pool.map(field, index), key=lambda v: v[0])])


def to_window(x, lat, lon):
    """Bilinear interpolation to the 0.25-degree window; exact where the grids coincide."""
    lon = np.round((lon + 180) % 360 - 180, 4)
    order = np.argsort(lon)
    x, lon = x[::-1, order], lon[order]
    return weights(np.round(lat[::-1], 4), cm.LAT) @ x @ weights(lon, cm.LON).T


def weights(source, target):
    A = np.zeros((len(target), len(source)))
    j = np.clip(np.searchsorted(source, target) - 1, 0, len(source) - 2)
    f = (target - source[j]) / (source[j + 1] - source[j])
    A[np.arange(len(target)), j], A[np.arange(len(target)), j + 1] = 1 - f, f
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', help='only this date (default: all forecasts used in the paper)')
    a = ap.parse_args()
    todo = {i for i, _ in cm.rollouts('ifs_ens')}
    for init, g in cm.forecasts('ifs_ens').groupby('init'):
        if init not in todo or (a.init and init != pd.Timestamp(a.init)):
            continue
        hours = [24 * T + h for T in sorted(g.lead.unique()) for h in (0, 12)]
        read = weatherbench if init < pd.Timestamp('2023-01-01') else open_data
        t2m = np.stack([read(init, int(h)) for h in hours], axis=1)
        cm.save_raw('ifs_ens', init, [init + pd.Timedelta(hours=int(h)) for h in hours], t2m)
        print(f'{init:%Y-%m-%d}: {len(hours)} fields', flush=True)


if __name__ == '__main__':
    main()
