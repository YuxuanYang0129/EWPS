#!/usr/bin/env python
"""FourCastNet 3 ensembles: 50 members from the ERA5 state at 00 UTC, 6-h steps. Needs one GPU.

    python 3_run_fcn3.py --model <FCN3 package> --era5 <zarr> [--init 2019-07-20]

--model  directory of the released FourCastNet 3 checkpoint package (config.json, training_checkpoints/, ...)
--era5   ERA5 zarr store with WeatherBench2 / ARCO-ERA5 variable names, 0.25 degree, latitude 90 to -90
Writes raw/fcn3/<init>.npz. Initializations that already exist are skipped, so the job can be resumed.
"""
import argparse
import datetime
import json
import os
import re

import numpy as np
import pandas as pd
import torch
import xarray as xr
from makani.models.model_package import LocalPackage, load_model_package

import common as cm

MEMBERS, SEED = 50, 333                                   # member m uses seed 333 + 1000 m
SURFACE = {'u10m': '10m_u_component_of_wind', 'v10m': '10m_v_component_of_wind',
           'u100m': '100m_u_component_of_wind', 'v100m': '100m_v_component_of_wind',
           't2m': '2m_temperature', 'msl': 'mean_sea_level_pressure', 'tcwv': 'total_column_water_vapour'}
LEVEL = {'u': 'u_component_of_wind', 'v': 'v_component_of_wind', 'z': 'geopotential', 't': 'temperature',
         'q': 'specific_humidity'}


def initial_state(era5, channels, init):
    """(1, channel, 721, 1440), channels in the order of the checkpoint."""
    state = era5.sel(time=init)
    x = np.empty((1, len(channels), 721, 1440), 'f4')
    for c, name in enumerate(channels):
        if name in SURFACE:
            x[0, c] = state[SURFACE[name]].values
        else:
            letter, level = re.fullmatch(r'([uvztq])(\d+)', name).groups()
            x[0, c] = state[LEVEL[letter]].sel(level=int(level)).values
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--era5', required=True)
    ap.add_argument('--init', help='only this date (default: all forecasts used in the paper)')
    a = ap.parse_args()
    era5 = xr.open_zarr(a.era5, chunks=None)
    assert float(era5.latitude[0]) == 90
    with open(os.path.join(a.model, 'config.json')) as f:
        channels = json.load(f)['channel_names']
    model = load_model_package(LocalPackage(a.model)).to('cuda').eval()
    t2m = slice(channels.index('t2m'), channels.index('t2m') + 1)
    for init, end in cm.rollouts('fcn3'):
        if a.init and init != pd.Timestamp(a.init):
            continue
        times = pd.date_range(init, end, freq='6h')
        x0 = (torch.from_numpy(initial_state(era5, channels, init)).cuda() - model.in_bias) / model.in_scale
        keep = np.isin(times[1:].hour, (0, 12))
        out = np.empty((MEMBERS, keep.sum(), len(cm.LAT), len(cm.LON)), 'f4')
        for m in range(MEMBERS):
            model.set_rng(reset=True, seed=SEED + 1000 * m)
            model.update_state(replace_state=True, batch_size=1)
            x, fields = x0, []
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for t in times[:-1]:
                    x = model(x, t.to_pydatetime().replace(tzinfo=datetime.timezone.utc), normalized_data=True)
                    y = x[:, t2m].float() * model.out_scale[:, t2m] + model.out_bias[:, t2m]
                    fields.append(cm.crop(y[0, 0].cpu().numpy()))
            out[m] = np.stack(fields)[keep]
        cm.save_raw('fcn3', init, times[1:][keep], out)
        print(f'{init:%Y-%m-%d} to {end:%Y-%m-%d %H} UTC', flush=True)


if __name__ == '__main__':
    main()
