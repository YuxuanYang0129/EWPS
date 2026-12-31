"""Event-wise predictability scores and limits of one system in every run.

    python3 driver_scores.py ../data/datasets fhn              # or kolmogorov, heatwave

A run is one set of forecasts of all events. Writes to filepath/results_filename:
    scores.csv   CRPS and score S_e of every run, event and lead
    limits.csv   limit T_e* of every run and event; censored = True marks events that are still predictable at the
                 longest lead, whose limit is set to this lead
The first columns name the run:
    fhn          ensemble, amplitude delta of the initial perturbations, realization of the noise
    kolmogorov   diffusion model, smallest scale kept in the initial state (cutoff), and whether the scales below it
                 are removed ('none') or replaced by climatological ones ('refilled')
    heatwave     forecasting system. limits.csv also has the FCN3 limits from the leads up to 21 days (limit_21d),
                 and gridpoint_limits.nc has the map of the median limit of single grid points in FCN3
Leads and limits are in time units for fhn and kolmogorov, and in days for heatwave.
"""
import os
import sys
import argparse

# custom libraries
CF  = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(os.path.join(CFD, "../scripts"))
import fhn
import heatwave
import kolmogorov

SYSTEMS = dict(fhn=fhn, kolmogorov=kolmogorov, heatwave=heatwave)


def main(filepath, filename):
    events = SYSTEMS[filename].Events(filepath)
    print(f'Loaded {len(events)} events')
    for run in events.runs():
        T, at_least = events.limit(*run)
        note = f', {at_least.sum()} events with at least {T.max():g} {events.UNIT}' if at_least.any() else ''
        print(f'{", ".join(map(str, run))}: limits {T.min():g} to {T.max():g} {events.UNIT}, mean {T.mean():.2f}{note}')
    print(f'Saved scores and limits to {events.save_results()}')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute event-wise predictability scores and limits.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the system", choices=SYSTEMS)
    args = parser.parse_args()

    main(args.filepath, args.filename)
