# Data of the European Heatwaves

The folder [datasets/heatwave](datasets/heatwave) holds the 74 heatwave onsets of 2019-2025 and their forecasts by FourCastNet 3 (FCN3), IFS-ENS and GenCast. All results are computed from these files, without a GPU and without further downloads.

## Files

The forecast quantity is $T_x$, the maximum of the 00 and 12 UTC 2-m temperatures on the onset day, in K. Values are stored only at the 0.25-degree grid points of the event footprints. The points of all events follow one another in the order of `events.csv`; `row_size` in `footprints.nc` is the number of points of each event.

| File in `datasets/heatwave` | Content |
|---|---|
| `events.csv` | event identifier, region, onset, last day, duration, footprint size, and the score of the climatology of the event year used as a forecast |
| `footprints.nc` | latitude, longitude, ERA5 $T_x$ (`tx_era5`), 90th percentile of $T_x$ in the climate of the event year (`tx_q90`), reference score (`crps_ref`), ERA5 maximum of hourly temperature (`tmax_hourly`) |
| `ensemble_fcn3.nc` | $T_x$ (lead, member, point): 50 members, leads 1-14 d, and 15-21 d for the seven events still predictable at 14 d |
| `ensemble_ifs_ens.nc` | $T_x$: 50 members, leads 0-14 d; lead 0 is the forecast that starts on the onset day |
| `ensemble_gencast.nc` | $T_x$: 20 members, leads 1-14 d |
| `mean_error.nc` | mean error of FCN3 and IFS-ENS at each lead and point, for the check of the verification offset (SI Appendix, Section S5) |
| `ifs_ens_0p4_roundtrip.csv` | IFS-ENS limits before and after interpolation to 0.4 degree and back (SI Appendix, Section S1) |
| `land_mask.nc` | ERA5 land mask for the coastlines |

A lead of T days means a start at 00 UTC, T days before the onset day. GenCast, and FCN3 beyond 14 d, were run only as far as needed to find the first failure; the other leads are missing values. Forecast temperatures are rounded to 0.01 K.

## Scripts that produced the files

The folder [heatwave_code](heatwave_code) holds condensed versions of the scripts that produced the data. They are not needed to reproduce the results, and they never write to `datasets`. Script 2 gives the events, footprints and reference scores bit for bit. Scripts 3 and 4 have not been run on a GPU in this condensed form; only their input fields were compared with those of the original scripts. The packages they need are listed in [requirements.txt](heatwave_code/requirements.txt).

| Script in `heatwave_code` | Purpose | Needs |
|---|---|---|
| `1_download_era5.py` | hourly ERA5 2-m temperature over Europe, 1996-2025, from the public ARCO-ERA5 archive | about 120 GB of transfer |
| `2_events_and_reference.py` | detection of the events, footprints, thresholds and reference scores | 8 GB of memory |
| `3_run_fcn3.py` | FCN3 ensembles | 1 GPU, FCN3 checkpoint, ERA5 fields |
| `4_run_gencast.py` | GenCast ensembles | 1 GPU with about 100 GB of memory, GenCast checkpoint, ERA5 fields |
| `5_download_ifs_ens.py` | IFS-ENS forecasts from WeatherBench2 (2019-2022) and ECMWF open data (2023-2025) | about 140 GB of transfer |
| `6_extract_footprints.py` | members at the footprint points, mean errors | output of scripts 1 and 3-5 |

The random seeds are fixed in scripts 3 and 4. Results on other hardware or with other library versions can differ slightly.

## Sources and Terms of Use

- ERA5: Copernicus Climate Change Service (Hersbach et al. 2020), Copernicus licence.
- IFS-ENS 2023-2025: ECMWF open data, CC BY 4.0.
- IFS-ENS 2019-2022: TIGGE archive of ECMWF through WeatherBench2 (Rasp et al. 2024), for research and education under the TIGGE terms of use. These terms also apply to the events of 2019-2022 in `ensemble_ifs_ens.nc`.
- FCN3: released FourCastNet 3 checkpoint (Bonev et al. 2025), Apache 2.0.
- GenCast: released checkpoint `GenCast 0p25deg <2019` (Price et al. 2025); see the licence of the [WeatherNext repository](https://github.com/google-deepmind/weathernext).
