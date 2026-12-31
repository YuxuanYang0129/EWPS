# Data

The folder [datasets](datasets) holds the data of the three systems of the paper: the [FHN network](#fhn-network), the [Kolmogorov flow](#kolmogorov-flow) and the [European heatwaves](#european-heatwaves). All results are computed from these files, without a GPU and without further downloads.

The folders [fhn_code](fhn_code), [kolmogorov_code](kolmogorov_code) and [heatwave_code](heatwave_code) hold the scripts that produced the data. They are not needed to reproduce the results, and they never write to `datasets`. The docstring of each script describes its options.

| | FHN network | Kolmogorov flow | European heatwaves |
|---|---|---|---|
| Folder in `datasets` | `fhn` | `kolmogorov` | `heatwave` |
| Events | `events.csv` | `events.csv` | `events.csv`, `footprints.nc` |
| Record of the observed quantity | `observable.npy` | `enstrophy.npy` | ERA5 values in `footprints.nc` |
| Forecasts | CRPS in `scores.csv.gz` | members in `forecast_members.npz` | members in `ensemble_*.nc` |
| Initial states of the forecasts | `event_windows.npy` | `initial_states.npy`, `dns_states.npy` | ERA5 archive |
| Forecast models | in `fhn_code` | `models/*.pt` | released checkpoints |
| Unit of time and leads | time unit (t.u.) | time unit (t.u.) | day |

The classes `Events` in `scripts/fhn.py`, `kolmogorov.py` and `heatwave.py` read these files and give the scores and limits in the same form for the three systems. `.npy` and `.npz` files can also be read with `numpy.load`, `.nc` files with `xarray`, and `.csv` and `.csv.gz` files with `pandas`.

## FHN Network

A network of 101 coupled FitzHugh-Nagumo units. The observed quantity q is the mean of the activators x, and an extreme event is an excursion of q above 0.6. Events are numbered from 0.

### Files

| File in `datasets/fhn` | Content |
|---|---|
| `observable.npy` | q(t), one value per t.u. over 10^6 t.u. |
| `events.csv` | event time (index into `observable.npy`), peak value, role in the excitation sequence, interval from the first peak |
| `scores.csv.gz` | CRPS and fraction of members with q >= 0.6 for every ensemble, amplitude `delta`, noise realization, event and lead; `reference` is the ensemble of the main text, `reference_later_leads` holds its leads after the first failure, up to 200 t.u. (Fig. 1B) |
| `event_windows.npy` | states (event, time, variable x or y, unit) from 350 t.u. before each event to the event |
| `example_units.npy` | x of every unit from 90 t.u. before to 10 t.u. after the event in Fig. 1A |
| `growth_rates.csv`, `growth_start_states.npy` | Lyapunov exponent and growth rates before events, and the state each of these runs starts from |

### Scripts that produced the files

The first script needs SciPy 1.15 or 1.16 ([requirements.txt](fhn_code/requirements.txt)). The others need no packages beyond `tests/requirements.txt`.

| Script in `fhn_code` | Purpose | Needs |
|---|---|---|
| `1_generate_record.py` | record, events and their roles | SciPy 1.15 or 1.16, 1 minute |
| `2_run_ensembles.py` | ensembles `reference`, `gaussian`, `bred` and `imperfect_model` | 0.5-3 minutes per event on one core |
| `3_growth_rates.py` | Lyapunov time and growth rates before events | seconds per event, about 10 minutes per Lyapunov run |

- With SciPy 1.15 and 1.16, `1_generate_record.py` gives the stored record exactly (tested on Linux). SciPy 1.17 has another ODE solver. The network is chaotic, so the record then changes, and only the first 29 events are those of the paper. The script compares its record with the stored one and prints a warning if they differ. The results of the paper are computed from the stored files and do not depend on this.
- The ensembles are reproduced up to rounding errors. At perturbation amplitudes of 1% or less some limits exceed 300 t.u., so these ensembles need longer windows before the events: `python 1_generate_record.py --window 1250`, then `python 2_run_ensembles.py --ensemble gaussian --delta 0.01 --record rebuilt`.

### Sources and terms of use

Generated for the paper; MIT license.

## Kolmogorov Flow

Two-dimensional Kolmogorov flow at a Reynolds number of 100. The observed quantity q is the domain-mean enstrophy, and an extreme event is a peak of q above its 99th percentile. Events are numbered from 0.

### Files

| File in `datasets/kolmogorov` | Content |
|---|---|
| `enstrophy.npy` | q(t), every 0.1 t.u. over 20,000 t.u. |
| `events.csv` | event time (index into `enstrophy.npy`), peak value, duration |
| `forecast_members.npz` | enstrophy of the 50 members at the event time, for every diffusion model, cutoff, treatment of the removed scales (filtered or refilled), event and lead |
| `initial_states.npy` | true states 1-15 t.u. before each event, as Fourier coefficients of the vorticity (event, lead - 1, k_x = -32...32, k_y = 0...32) in single precision |
| `example_vorticity.npy` | vorticity of the event in Fig. 1C |
| `refill_climatology.npz` | mean and anomaly amplitude of the velocity spectrum in the training simulation, used to refill the removed scales |
| `refill_initial_enstrophy.csv` | enstrophy of the initial states before and after filtering and refilling (Fig. S6A) |
| `dns_members.npz` | enstrophy at the event time in the simulation from the true state and in 100 perturbed simulations |
| `dns_runs.csv`, `dns_states.npy` | perturbed simulations, Lyapunov exponent and growth rates, and the state each of these runs starts from, as Fourier coefficients of the velocity in double precision |
| `models/Conv.pt`, `ConvAtt.pt`, `ResAtt.pt` | weights of the three diffusion models (PyTorch) |

### Scripts that produced the files

The packages they need are listed in [requirements.txt](kolmogorov_code/requirements.txt).

| Script in `kolmogorov_code` | Purpose | Needs |
|---|---|---|
| `1_dns.py simulate`, `events` | simulation of a new record, detection of its events | about 20 hours for 20,000 t.u. |
| `1_dns.py ensemble` | perturbed simulations of the events | 30 minutes per event |
| `1_dns.py growth` | Lyapunov time and growth rates before events | 3-6 minutes per event, about 1 hour per Lyapunov run |
| `2_train.py` | training of a diffusion model | 1 GPU |
| `3_run_forecasts.py` | forecasts of the diffusion models, also from filtered and refilled initial states | 1 GPU, 5-10 minutes per event |

- The velocity fields of the full simulation (49 GB) and of the training simulation are not included.
- The record of the paper started from a random field without a fixed seed, so a new simulation has other events. The forecasts and perturbed simulations of the paper can be repeated from the stored states.
- `3_run_forecasts.py` reproduces the stored members up to small differences on the same type of GPU (NVIDIA RTX 3090), because the initial states are stored in single precision. The random numbers of other hardware or library versions can differ, which changes individual members.
- `2_train.py` reproduces the training procedure, not the released weights.

### Sources and terms of use

Generated for the paper; MIT license. `diffusion.py` is adapted from [autoreg-pde-diffusion](https://github.com/tum-pbs/autoreg-pde-diffusion) (MIT license, [LICENSE-ACDM](kolmogorov_code/LICENSE-ACDM)). `1_dns.py` uses the solver [KolSol](https://github.com/MagriLab/KolSol).

## European Heatwaves

The 74 heatwave onsets of 2019-2025 in five European regions, and their forecasts by FourCastNet 3 (FCN3), IFS-ENS and GenCast. The observed quantity is $T_x$, the maximum of the 00 and 12 UTC 2-m temperatures on the onset day, in K, at the grid points where the day was hot (the footprint).

### Files

Values are stored only at the 0.25-degree grid points of the event footprints. The points of all events follow one another in the order of `events.csv`; `row_size` in `footprints.nc` is the number of points of each event.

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

### Scripts that produced the files

The packages they need are listed in [requirements.txt](heatwave_code/requirements.txt).

| Script in `heatwave_code` | Purpose | Needs |
|---|---|---|
| `1_download_era5.py` | hourly ERA5 2-m temperature over Europe, 1996-2025, from the public ARCO-ERA5 archive | about 120 GB of transfer |
| `2_events_and_reference.py` | detection of the events, footprints, thresholds and reference scores | 8 GB of memory |
| `3_run_fcn3.py` | FCN3 ensembles | 1 GPU, FCN3 checkpoint, ERA5 fields |
| `4_run_gencast.py` | GenCast ensembles | 1 GPU with about 100 GB of memory, GenCast checkpoint, ERA5 fields |
| `5_download_ifs_ens.py` | IFS-ENS forecasts from WeatherBench2 (2019-2022) and ECMWF open data (2023-2025) | about 140 GB of transfer |
| `6_extract_footprints.py` | members at the footprint points, mean errors | output of scripts 1 and 3-5 |

- The scripts are condensed versions of the original ones. Script 2 gives the events, footprints and reference scores bit for bit. Scripts 3 and 4 have not been run on a GPU in this condensed form; only their input fields were compared with those of the original scripts.
- The random seeds are fixed in scripts 3 and 4. Results on other hardware or with other library versions can differ slightly.

### Sources and terms of use

- ERA5: Copernicus Climate Change Service (Hersbach et al. 2020), Copernicus licence.
- IFS-ENS 2023-2025: ECMWF open data, CC BY 4.0.
- IFS-ENS 2019-2022: TIGGE archive of ECMWF through WeatherBench2 (Rasp et al. 2024), for research and education under the TIGGE terms of use. These terms also apply to the events of 2019-2022 in `ensemble_ifs_ens.nc`.
- FCN3: released FourCastNet 3 checkpoint (Bonev et al. 2025), Apache 2.0.
- GenCast: released checkpoint `GenCast 0p25deg <2019` (Price et al. 2025); see the licence of the [WeatherNext repository](https://github.com/google-deepmind/weathernext).
