"""Event-wise predictability scores and limits of the heatwaves in three forecasting systems.

Writes to filepath/results_filename:
    scores.csv            CRPS (K) averaged over the footprint and score S_e of every event, system and lead
    limits.csv            limit T_e* (days) of every event in each system; censored = True marks limits of at
                          least 14 days, which are set to 14; FCN3 limits from the leads up to 21 days for these
                          events; exceedance of the threshold and reference score (K)
    gridpoint_limits.nc   map of the median limit of single grid points in FCN3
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
import heatwave as hw


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute event-wise predictability scores and limits.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    filepath = args.filepath
    filename = args.filename
    results_path = hw.results_folder(filepath, filename)

    # load the events and their footprints
    fp = hw.Footprints(filepath, filename)
    print(f'Loaded {len(fp)} events with {len(fp.obs)} footprint points')

    rows, limits = [], fp.events[['event_id', 'region']].copy()
    for system in hw.SYSTEMS:
        # CRPS of the ensembles
        leads, ens = hw.load_ensemble(filepath, filename, system)
        print(f'{hw.NAMES[system]}: leads {leads[0]}-{leads[-1]} d, {ens.shape[1]} members')
        crps = es.compute_crps(ens, fp.obs)

        # event-wise predictability score
        S = fp.score(crps)
        for i, c in enumerate(fp.mean(crps)):
            for k in np.where(np.isfinite(c))[0]:
                rows.append((fp.events.event_id[k], system, leads[i], c[k], S[k, i]))

        # predictability limit
        S = S[:, leads >= 1]
        limits[f'limit_{system}'], limits[f'censored_{system}'] = es.compute_limit(S, hw.MAX_LEAD)

        if system == 'fcn3':
            # leads of 15-21 d exist only for the events still predictable at 14 d, up to their first failure
            c = limits.censored_fcn3
            limits.loc[c, 'limit_fcn3_21d'] = es.compute_limit(S[c])[0]

            # limits of single grid points
            med, cens, n = hw.gridpoint_limits(crps, fp)
            dims = ('latitude', 'longitude')
            ds = xr.Dataset(dict(median_limit=(dims, med, dict(units='days')),
                                 median_censored=(dims, cens.astype('i1')), n_events=(dims, n)),
                            coords=dict(latitude=hw.LAT, longitude=hw.LON))
            ds.to_netcdf(os.path.join(results_path, 'gridpoint_limits.nc'), engine='netcdf4',
                         encoding=dict(median_limit=dict(zlib=True), n_events=dict(zlib=True)))
    limits['delta_K'], limits['R_K'] = fp.delta, fp.R

    # save scores and limits
    scores = pd.DataFrame(rows, columns=['event_id', 'system', 'lead', 'crps_K', 'score'])
    scores.to_csv(os.path.join(results_path, 'scores.csv'), index=False, float_format='%.6f')
    limits.to_csv(os.path.join(results_path, 'limits.csv'), index=False, float_format='%.6g')
    for system in hw.SYSTEMS:
        print(f'{hw.NAMES[system]}: median limit {limits[f"limit_{system}"].median():g} d')
    print(f'Saved scores and limits to {results_path}')
