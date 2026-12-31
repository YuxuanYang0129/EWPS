#!/usr/bin/env python
"""FHN ensemble forecasts of the extreme events and their predictability limits.

    python 2_run_ensembles.py --ensemble bred --delta 0.05 --realization 1 --workers 32
    python 2_run_ensembles.py --ensemble bred --events 0 1 2          # quick check against the stored scores

Every ensemble has 100 members. Leads increase from 1 t.u. until two consecutive leads have S_e <= 0. Takes 0.5 to 3 min
per event and core, and writes a table in the format of scores.csv.gz to rebuilt/.

reference        main-text ensemble (Fig. 1): independent Gaussian perturbations with standard deviation delta x the
                 climatological std of each variable. All events share one random stream, so it runs in one process.
gaussian         reruns of the reference with new noise, at any delta (SI Fig. S2, Table S2).
bred             the true state plus and minus 50 bred vectors: 5 cycles of 10 t.u., rescaled to the expected norm of
                 the Gaussian perturbations.
imperfect_model  Gaussian perturbations as in `gaussian`; every member has its own a, c, k and b_i, each multiplied by
                 1 + 0.1 xi, xi ~ N(0, 1).
"""
import argparse
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'scripts'))
import event_score as es
import fhn
from fhn_model import A, B, C, CHANNEL_STD, K, N, integrate

DATASETS = os.path.join(HERE, '..', 'datasets')
REBUILT = os.path.join(HERE, 'rebuilt')                 # output of the scripts in this folder

MEMBERS, CYCLES, CYCLE_LENGTH, PARAMETER_STD = 100, 5, 10, 0.1
STREAM = {'gaussian': b'fhn_perturbation_amplitude_sweep', 'imperfect_model': b'fhn_perturbation_amplitude_sweep',
          'bred': b'fhn_cross_system_bred', 'parameters': b'fhn_cross_system_param',
          'reference_later_leads': b'fhn_fig1_full_leads'}


def generator(stream, realization, event, lead):
    """Independent random generator for every stream, realization, event and lead."""
    return np.random.default_rng(np.random.SeedSequence([realization, zlib.crc32(STREAM[stream]), event, lead]))


def flat(frames):
    """(..., 2, 101) -> (..., 202)"""
    return frames.reshape(*frames.shape[:-2], 2 * N)


def bred_members(window, lead, delta, rng):
    scale = np.repeat(CHANNEL_STD, N)
    vectors = flat(rng.standard_normal((MEMBERS // 2, 2, N))) * scale * delta
    for cycle in range(CYCLES, 0, -1):
        truth = flat(window[-1 - lead - cycle * CYCLE_LENGTH].astype(float))
        end = integrate(np.vstack((truth, truth + vectors)), CYCLE_LENGTH)
        growth = end[1:] - end[0]
        norm = np.sqrt(((growth / scale) ** 2).sum(1, keepdims=True))
        vectors = growth * (delta * np.sqrt(2 * N) / norm)
    return flat(window[-1 - lead].astype(float)) + np.vstack((vectors, -vectors))


def forecast(window, event, lead, ensemble, delta, realization, shared_rng=None):
    """Members of q(t_e) from initial states `lead` t.u. before the event. window[-1] is the state at t_e."""
    parameters = {}
    if ensemble == 'bred':
        members = bred_members(window, lead, delta, generator('bred', realization, event, lead))
    else:
        scale = (delta * CHANNEL_STD)[:, None] * np.ones((2, N))
        if ensemble == 'reference':
            noise = shared_rng.normal(0.0, scale[None], (MEMBERS, 2, N))
        else:
            noise = generator(ensemble, realization, event, lead).standard_normal((MEMBERS, 2, N)) * scale
        members = flat(window[-1 - lead].astype(float) + noise)
    if ensemble == 'imperfect_model':
        f = 1 + PARAMETER_STD * generator('parameters', realization, event, lead).standard_normal((MEMBERS, 3 + N))
        parameters = dict(a=A * f[:, :1], c=C * f[:, 1:2], k=K * f[:, 2:3], b=B * f[:, 3:])
    return integrate(members, lead, **parameters)[:, :N].astype(np.float32).mean(1)


def run_event(event, record, reference, ensemble, delta, realization, shared_rng=None):
    table = pd.read_csv(os.path.join(record, 'events.csv'), index_col='event')
    window = np.load(os.path.join(record, 'event_windows.npy'), mmap_mode='r')[table.index.get_loc(event)]
    truth = table.q_peak[event]
    max_lead = len(window) - 1 - (CYCLES * CYCLE_LENGTH if ensemble == 'bred' else 0)
    leads = range(1, 201) if ensemble == 'reference_later_leads' else range(1, max_lead + 1)
    rows, failures = [], 0
    for lead in leads:
        q = forecast(window, event, lead, ensemble, delta, realization, shared_rng)
        crps = float(es.crps_fair(q.astype(float), truth))
        rows.append((ensemble, delta, realization, event, lead, crps, np.mean(q >= fhn.THRESHOLD)))
        failures = failures + 1 if crps >= reference else 0
        if failures == 2 and ensemble != 'reference_later_leads':
            break
    return rows


def events_of_the_paper(catalog, stored):
    """Events of a record that are in the stored catalog with the same number and time."""
    return catalog.index[catalog.peak_index == stored.peak_index.reindex(catalog.index)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ensemble', required=True,
                   choices=['reference', 'reference_later_leads', 'gaussian', 'bred', 'imperfect_model'])
    p.add_argument('--delta', type=float, default=0.05)
    p.add_argument('--realization', type=int, default=1)
    p.add_argument('--events', type=int, nargs='*', help='default: all events')
    p.add_argument('--record', default=os.path.join(DATASETS, 'fhn'),
                   help='folder with events.csv and event_windows.npy')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    F = fhn.Events(DATASETS)
    catalog = pd.read_csv(os.path.join(args.record, 'events.csv'), index_col='event')
    all_events = catalog.index.tolist()
    events = args.events or all_events
    same = events_of_the_paper(catalog, F.catalog)
    others = [e for e in events if e not in same]
    if others:
        print(f'WARNING: {len(others)} of the {len(events)} events are not the events of the paper with these numbers, '
              'and are not compared with the stored scores. See 1_generate_record.py.', flush=True)
    if args.ensemble == 'reference':
        if events != all_events[:len(events)]:
            p.error('reference: events share one random stream, so --events must be the first events of the catalog')
        args.realization, rng = 0, np.random.default_rng(0)
        results = [run_event(e, args.record, F.R, 'reference', args.delta, 0, rng) for e in events]
    else:
        job = partial(run_event, record=args.record, reference=F.R, ensemble=args.ensemble, delta=args.delta,
                      realization=args.realization)
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(job, events))
    table = pd.DataFrame([r for rows in results for r in rows],
                         columns=[*fhn.Events.RUN, 'event', 'lead', 'crps', 'fraction_above_threshold'])
    os.makedirs(REBUILT, exist_ok=True)
    out = os.path.join(REBUILT, f'{args.ensemble}_delta{args.delta:g}_realization{args.realization}.csv')
    table.to_csv(out, index=False)

    s = F.table
    stored = s[(s.ensemble == args.ensemble) & np.isclose(s.delta, args.delta) & (s.realization == args.realization)]
    both = table[table.event.isin(same)].merge(stored, on=['event', 'lead'], suffixes=('', '_stored'))
    if len(both):
        difference = (both.crps - both.crps_stored).abs().max()
        print(f'largest CRPS difference to the stored scores ({len(both)} leads): {difference:.1e}')
    if args.ensemble != 'reference_later_leads':
        for e, g in table.groupby('event'):
            limit, censored = es.compute_limit(1 - g.sort_values('lead').crps.values / F.R)
            note = '  (still predictable at the last lead: longer windows needed)' if censored else ''
            print(f'event {e}: T_e* = {limit:.0f} t.u.{note}')
    print('saved', out)


if __name__ == '__main__':
    main()
