#!/usr/bin/env python
"""GenCast 0.25-degree ensembles: 20 members from the ERA5 states at 12 and 00 UTC, 12-h steps.
Needs one GPU with about 100 GB of memory (two members per batch, bfloat16).

    python 4_run_gencast.py --model <GenCast directory> --era5 <zarr> [--init 2019-07-20]

--model  directory with "params/GenCast 0p25deg <2019.npz" and stats/*.nc of the public GenCast release
--era5   ERA5 zarr store with WeatherBench2 / ARCO-ERA5 variable names, 0.25 degree
Writes raw/gencast/<init>.npz. Initializations that already exist are skipped.
"""
import argparse
import dataclasses
import os

import haiku as hk
import jax
import numpy as np
import pandas as pd
import xarray as xr
from weathernext.utils import casting, checkpoint, data_utils, nan_cleaning, normalization, rollout
from weathernext.weathernext1_gen import gencast

import common as cm

MEMBERS, SEED = 20, 333
STEP = pd.Timedelta('12h')
INPUTS = ('2m_temperature', 'mean_sea_level_pressure', '10m_u_component_of_wind', '10m_v_component_of_wind',
          'sea_surface_temperature', 'temperature', 'geopotential', 'u_component_of_wind', 'v_component_of_wind',
          'vertical_velocity', 'specific_humidity')
STATIC = ('geopotential_at_surface', 'land_sea_mask')


def window(era5, init, n):
    """The two input states and n empty target steps in the layout expected by GenCast."""
    times = [init + (i - 1) * STEP for i in range(n + 2)]
    ds = era5[list(INPUTS)].sel(time=times[:2]).load()
    ds['total_precipitation_12hr'] = ds['2m_temperature'] * np.nan              # target only
    ds = ds.reindex(time=times)
    for v in STATIC:
        ds[v] = era5[v].isel(time=0, drop=True) if 'time' in era5[v].dims else era5[v]
    ds = ds.rename(latitude='lat', longitude='lon').sortby('lat')
    ds = ds.assign_coords(time=np.array([np.timedelta64(t - times[0]) for t in times])).expand_dims(batch=1)
    return ds.assign_coords(datetime=(('batch', 'time'), np.array(times, 'datetime64[ns]')[None]))


def predictor(model_dir):
    with open(os.path.join(model_dir, 'params', 'GenCast 0p25deg <2019.npz'), 'rb') as f:
        ckpt = checkpoint.load(f, gencast.CheckPoint)
    stats = {n: xr.load_dataset(os.path.join(model_dir, 'stats', f'{n}.nc'))
             for n in ('diffs_stddev_by_level', 'mean_by_level', 'stddev_by_level', 'min_by_level')}
    arch = ckpt.denoiser_architecture_config
    arch = dataclasses.replace(arch, sparse_transformer_config=dataclasses.replace(       # GPU attention
        arch.sparse_transformer_config, attention_type='triblockdiag_mha', mask_type='full'))

    @hk.transform_with_state
    def forward(inputs, targets_template, forcings):
        p = gencast.GenCast(task_config=ckpt.task_config, denoiser_architecture_config=arch,
                            sampler_config=ckpt.sampler_config, noise_config=ckpt.noise_config,
                            noise_encoder_config=ckpt.noise_encoder_config)
        p = normalization.InputsAndResiduals(
            casting.Bfloat16Cast(p), diffs_stddev_by_level=stats['diffs_stddev_by_level'],
            mean_by_level=stats['mean_by_level'], stddev_by_level=stats['stddev_by_level'])
        p = nan_cleaning.NaNCleaner(predictor=p, reintroduce_nans=True, fill_value=stats['min_by_level'],
                                    var_to_clean='sea_surface_temperature')
        return p(inputs, targets_template=targets_template, forcings=forcings)

    run = jax.jit(lambda rng, inputs, targets_template, forcings: forward.apply(
        ckpt.params, {}, rng, inputs, targets_template, forcings)[0])
    return run, ckpt.task_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--era5', required=True)
    ap.add_argument('--init', help='only this date (default: all forecasts used in the paper)')
    a = ap.parse_args()
    era5 = xr.open_zarr(a.era5)
    run, task = predictor(a.model)
    for init, end in cm.rollouts('gencast'):
        if a.init and init != pd.Timestamp(a.init):
            continue
        n = int((end - init) / STEP)
        inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
            window(era5, init, n), target_lead_times=slice(STEP, n * STEP), **dataclasses.asdict(task))
        pair = lambda d: xr.concat([d] * 2, 'batch').assign_coords(batch=np.arange(2))             # noqa: E731
        inputs, forcings, template = pair(inputs.compute()), pair(forcings.compute()), pair(targets)
        # every pair of members has its own key, independent of the order of execution
        key = jax.random.fold_in(jax.random.PRNGKey(SEED), int((init - pd.Timestamp('1970-01-01')) / pd.Timedelta('1h')))
        out = np.empty((MEMBERS, n, len(cm.LAT), len(cm.LON)), 'f4')
        for p in range(MEMBERS // 2):
            steps = rollout.chunked_prediction_generator(
                predictor_fn=run, rng=jax.random.fold_in(key, p), inputs=inputs, targets_template=template,
                forcings=forcings, num_steps_per_chunk=1)
            for k, step in enumerate(steps):
                t = step['2m_temperature'].transpose('batch', 'time', 'lat', 'lon')
                out[2 * p:2 * p + 2, k] = cm.crop(np.asarray(jax.device_get(t.values))[:, 0, ::-1])
        cm.save_raw('gencast', init, [init + (k + 1) * STEP for k in range(n)], out)
        print(f'{init:%Y-%m-%d} to {end:%Y-%m-%d %H} UTC', flush=True)


if __name__ == '__main__':
    main()
