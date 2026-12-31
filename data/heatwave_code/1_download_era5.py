#!/usr/bin/env python
"""ERA5 2-m temperature over Europe, 15 May-15 October, from the public ARCO-ERA5 archive.

    python 1_download_era5.py 1996 2025        # about 4 GB of transfer per year

Writes era5/t2m_<year>.nc:  tmax_hourly   maximum of the hourly values 09-18 UTC (event definition)
                            tx            maximum of 00 and 12 UTC (verification)
       era5/land_sea_mask.nc
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import pandas as pd
import requests
import xarray as xr

import common as cm

ARCO = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
HOURS = np.array([0, 12] + list(range(9, 12)) + list(range(13, 19)))          # 12 UTC serves both
WORKERS = 32
session = requests.Session()
session.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=WORKERS))


def field(variable, when):
    """One global hourly field, cropped to the window. The archive has one chunk per hour since 1900."""
    index = (pd.Timestamp(when) - pd.Timestamp('1900-01-01')) // pd.Timedelta('1h')
    for attempt in range(8):
        try:
            r = session.get(f'{ARCO}/{variable}/{index}.0.0', timeout=(10, 300))
            r.raise_for_status()
            return cm.crop(np.frombuffer(numcodecs.Blosc().decode(r.content), '<f4').reshape(721, 1440))
        except requests.RequestException:
            time.sleep(2 ** attempt / 2)
    raise RuntimeError(f'{variable} {when}: download failed')


def main():
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs(cm.ERA5, exist_ok=True)
    mask = os.path.join(cm.ERA5, 'land_sea_mask.nc')
    if not os.path.exists(mask):
        xr.Dataset(dict(land_sea_mask=(('latitude', 'longitude'), field('land_sea_mask', '2000-01-01'))),
                   coords=dict(latitude=cm.LAT, longitude=cm.LON)).to_netcdf(mask)
    for year in range(y0, y1 + 1):
        path = os.path.join(cm.ERA5, f't2m_{year}.nc')
        if os.path.exists(path):
            continue
        days = cm.season(year)
        when = [d + pd.Timedelta(hours=int(h)) for d in days for h in HOURS]
        with ThreadPoolExecutor(WORKERS) as pool:
            x = np.stack(list(pool.map(lambda t: field('2m_temperature', t), when)))
        x = x.reshape(len(days), len(HOURS), *x.shape[1:])
        day = (HOURS >= 9) & (HOURS <= 18)
        dims = ('time', 'latitude', 'longitude')
        xr.Dataset(dict(tmax_hourly=(dims, x[:, day].max(1)), tx=(dims, x[:, (HOURS == 0) | (HOURS == 12)].max(1))),
                   coords=dict(time=days, latitude=cm.LAT, longitude=cm.LON)
                   ).to_netcdf(path + '.tmp', encoding=dict(tmax_hourly=dict(zlib=True), tx=dict(zlib=True)))
        os.replace(path + '.tmp', path)
        print(year, flush=True)


if __name__ == '__main__':
    main()
