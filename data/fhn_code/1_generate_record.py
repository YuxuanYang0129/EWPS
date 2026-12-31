#!/usr/bin/env python
"""Generate the FHN test record (10^6 t.u. after a 2,000 t.u. transient), detect the extreme events and classify them.

    python 1_generate_record.py [--length 1000000] [--window 350]

Writes observable.npy, events.csv and event_windows.npy (states during the `window` t.u. before each event) to rebuilt/,
in the format of data/datasets/fhn. Takes about one minute. Ensembles with leads beyond 300 t.u. (delta <= 1%) need
--window 1250; pass the folder rebuilt to 2_run_ensembles.py with --record.

Needs SciPy 1.15 or 1.16 (requirements.txt): the network is chaotic, and the solver of later versions gives another
record with other events. The script compares its record with the stored one and warns if they differ.
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy
from scipy.integrate import odeint
from scipy.signal import find_peaks

from fhn_model import A, B, C, K, N

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(HERE, '..', 'datasets', 'fhn')    # record of the paper
REBUILT = os.path.join(HERE, 'rebuilt')

TRANSIENT, CHUNK, SEED, THRESHOLD = 2_000, 10_000, 42, 0.6
MIN_HISTORY = 300                               # events with less history are not evaluated


def rhs(state, t):
    x, y = state[:N], state[N:]
    coupling = K * (np.sum(x) - N * x)
    return np.concatenate((x * (A - x) * (x - 1.0) - y + coupling, B * x - C * y))


def simulate(length):
    """States (length, 2, 101), float32, one per t.u."""
    rng = np.random.default_rng(SEED)
    state = np.concatenate((0.1 * rng.standard_normal(N), 0.1 * rng.standard_normal(N)))
    times = np.arange(0.0, TRANSIENT + length)
    out = np.empty((len(times), 2, N), np.float32)
    for start in range(0, len(times), CHUNK):
        t = times[max(start - 1, 0):start + CHUNK]
        path = odeint(rhs, state, t, rtol=1e-8, atol=1e-10, mxstep=5000)
        state = path[-1]
        path = path[1:] if start else path
        out[start:start + len(path)] = path.reshape(len(path), 2, N)
        if start % (10 * CHUNK) == 0:
            print(f'  t = {start + len(path)} / {len(times)}', flush=True)
    return out[TRANSIENT:]


def detect_events(q):
    """One event per contiguous excursion q >= 0.6; t_e is the time of its maximum."""
    above = np.diff(np.r_[False, q >= THRESHOLD, False].astype(int))
    return np.array([s + np.argmax(q[s:e]) for s, e in zip(np.flatnonzero(above == 1), np.flatnonzero(above == -1))])


def classify(q, peaks):
    """Role of each event and interval from the preceding peak of the same excitation sequence.

    Two events separated by less than 335 t.u. form a pair (first, second). Events preceded by 100-170 t.u. by a
    local maximum below the threshold (height >= 0.4, prominence >= 0.02) are second peaks with a sub-threshold
    first peak. All other events are isolated.
    """
    role, interval = np.full(len(peaks), 'isolated', object), np.full(len(peaks), np.nan)
    for i in np.flatnonzero(np.diff(peaks) < 335):
        role[i], role[i + 1], interval[i + 1] = 'first', 'second', peaks[i + 1] - peaks[i]
    local = find_peaks(q.astype(float), height=0.4, prominence=0.02, distance=20)[0]
    local = local[q[local] < THRESHOLD]
    for i in np.flatnonzero(role == 'isolated'):
        before = local[(local >= peaks[i] - 170) & (local <= peaks[i] - 100)]
        if len(before):
            role[i], interval[i] = 'second_subthreshold_first', peaks[i] - before[np.argmax(q[before])]
    return role, interval


def first_difference(q, stored, tolerance=1e-3):
    """First time at which two records differ, or None if they agree over their common length."""
    n = min(len(q), len(stored))
    different = np.flatnonzero(np.abs(q[:n] - stored[:n]) > tolerance)
    return int(different[0]) if len(different) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--length', type=int, default=1_000_000)
    p.add_argument('--window', type=int, default=350)
    args = p.parse_args()
    os.makedirs(REBUILT, exist_ok=True)
    states = simulate(args.length)
    q = np.array([x.mean() for x in states[:, 0]], np.float32)
    peaks = detect_events(q)
    role, interval = classify(q, peaks)
    table = pd.DataFrame(dict(peak_index=peaks, q_peak=q[peaks], role=role, interval_from_first_peak=interval))
    table = table[(peaks >= max(MIN_HISTORY, args.window))]
    table.to_csv(os.path.join(REBUILT, 'events.csv'), index_label='event', float_format='%.9g')
    np.save(os.path.join(REBUILT, 'observable.npy'), q)
    windows = np.stack([states[p - args.window:p + 1] for p in table.peak_index])
    np.save(os.path.join(REBUILT, 'event_windows.npy'), windows)
    print(f'{len(table)} events written to {REBUILT}')
    t = first_difference(q, np.load(os.path.join(STORED, 'observable.npy')))
    if t is None:
        print('the record agrees with the record of the paper')
    else:
        print(f'WARNING: this is not the record of the paper. They differ from t = {t} t.u.; only the first '
              f'{(table.peak_index < t).sum()} events are the same.\nSciPy 1.15 or 1.16 is needed (requirements.txt), '
              f'this is SciPy {scipy.__version__}.')


if __name__ == '__main__':
    main()
