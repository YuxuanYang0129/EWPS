#!/usr/bin/env python
"""Direct numerical simulation of the Kolmogorov flow with KolSol: records, perturbed ensembles and Lyapunov time.

    python 1_dns.py simulate --output DIR --duration 20000    # new velocity record (random initial field)
    python 1_dns.py events --record DIR                       # threshold and event catalog of a record
    python 1_dns.py ensemble --events 0 1                     # 100 perturbed members per event, 6.5 t.u.
    python 1_dns.py growth --kind lyapunov --runs 2           # kind: lyapunov, event or random

Re = 100, forcing sin(4y), 65 x 65 Fourier modes, RK4 with step 0.01; frames are stored every 0.1 t.u. on a 128 x 128
grid. `ensemble` and `growth` start from the states in data/datasets/kolmogorov/dns_states.npy.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from kolsol.numpy.solver import KolSol

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'scripts'))
import kolmogorov as kol

DATASETS = os.path.join(HERE, '..', 'datasets')

STEP = 0.01
MEMBERS, NOISE_VARIANCE, ENSEMBLE_LEAD, ENSEMBLE_SEED = 100, 0.5, 6.5, 20260921
RENORMALIZE, RELATIVE_SIZE = 0.5, 1e-7
ALIGNMENT = {'lyapunov': 60.0, 'event': 20.0, 'random': 20.0}


def solver():
    return KolSol(nk=32, nf=4, re=100.0, ndim=2)


def advance(ks, state, duration):
    h = STEP
    for _ in range(int(round(duration / h))):
        k1 = ks.dynamics(state)
        k2 = ks.dynamics(state + 0.5 * h * k1)
        k3 = ks.dynamics(state + 0.5 * h * k2)
        k4 = ks.dynamics(state + h * k3)
        state = state + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


def enstrophy(ks, state):
    vorticity = ks.nabla[..., 0] * state[..., 1] - ks.nabla[..., 1] * state[..., 0]
    return np.sum(np.abs(vorticity) ** 2, axis=(-2, -1)) / ks.nk_grid ** 4


def simulate(args):
    """Velocity record velocity.npy (frames, 2, 128, 128); the first 50 t.u. are discarded."""
    ks = solver()
    os.makedirs(args.output, exist_ok=True)
    np.random.seed(args.seed)
    state = advance(ks, ks.random_field(magnitude=10.0, sigma=2.0, k_offset=[0, 3]), args.spinup)
    frames = int(round(args.duration / kol.DT))
    out = np.lib.format.open_memmap(os.path.join(args.output, 'velocity.npy'), 'w+', np.float64,
                                    (frames, 2, kol.GRID, kol.GRID))
    q = np.empty(frames)
    for i in range(frames):
        out[i], q[i] = np.moveaxis(ks.fourier_to_phys(state, nref=kol.GRID), -1, 0), enstrophy(ks, state)
        state = advance(ks, state, kol.DT)
    np.save(os.path.join(args.output, 'enstrophy.npy'), q)
    print(f'{frames} frames written to {args.output}')


def detect_events(q):
    """One event per contiguous excursion above the 99th percentile, at its maximum; needs 40 t.u. of history."""
    above = np.diff(np.r_[False, q > np.quantile(q, 0.99), False].astype(int))
    starts, ends = np.flatnonzero(above == 1), np.flatnonzero(above == -1)
    peaks = np.array([s + np.argmax(q[s:e]) for s, e in zip(starts, ends)])
    keep = (peaks >= 400) & (peaks + 30 < len(q))
    return peaks[keep], ((ends - starts) * kol.DT)[keep]


def list_events(args):
    q = np.load(os.path.join(args.record, 'enstrophy.npy'))
    peaks, duration = detect_events(q)
    print(f'threshold {np.quantile(q, 0.99):.4f}, {len(peaks)} events; peak index, q(t_e), duration (t.u.):')
    for p, d in zip(peaks, duration):
        print(f'{p:8d} {q[p]:8.3f} {d:5.1f}')


def ensemble_event(event):
    """Enstrophy at t_e of the unperturbed and the 100 perturbed members started 6.5 t.u. before the event."""
    ks, K = solver(), kol.Events(DATASETS)
    field = np.moveaxis(K.dns_state(event), 0, -1)            # rows 0..133 of dns_runs.csv are the events
    rng = np.random.default_rng(ENSEMBLE_SEED + int(K.catalog.peak_index[event]))
    noise = ks.phys_to_fourier(rng.normal(0, np.sqrt(NOISE_VARIANCE), (MEMBERS, *field.shape)))
    k2 = np.where(ks.kk == 0, 1, ks.kk)
    noise -= np.sum(ks.kt * noise, axis=-1, keepdims=True) / k2[..., None] * ks.kt        # divergence-free
    noise[:, ks.nk, ks.nk, :] = 0                                                         # zero mean
    truth = ks.phys_to_fourier(field)
    q = enstrophy(ks, advance(ks, np.concatenate((truth[None], truth[None] + noise)), ENSEMBLE_LEAD))
    return q[0], q[1:]


def ensemble(args):
    K = kol.Events(DATASETS)
    events = K.catalog.index if args.events is None else args.events
    stored = K.dns_error()
    with ProcessPoolExecutor(args.workers) as pool:
        for e, (truth, members) in zip(events, pool.map(ensemble_event, events)):
            error = np.sqrt(np.mean((members - truth) ** 2))
            print(f'event {e}: DNS error {error:.5f} (stored {stored[e]:.5f})', flush=True)


def growth_rate(job):
    """Growth rate from the separation of two nearby trajectories, rescaled every 0.5 t.u."""
    row, seed, alignment, window = job
    ks = solver()
    state = ks.phys_to_fourier(np.moveaxis(kol.Events(DATASETS).dns_state(row), 0, -1))
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=state.shape) + 1j * rng.normal(size=state.shape)
    size = RELATIVE_SIZE * np.linalg.norm(state)
    twin, logs = state + size * direction / np.linalg.norm(direction), []
    for _ in range(int(round((alignment + window) / RENORMALIZE))):
        state, twin = advance(ks, state, RENORMALIZE), advance(ks, twin, RENORMALIZE)
        distance = np.linalg.norm(twin - state)
        logs.append(np.log(distance / size))
        twin = state + (twin - state) * (size / distance)
    return sum(logs[int(round(alignment / RENORMALIZE)):]) / window


def growth(args):
    runs = kol.Events(DATASETS).dns_runs()
    runs = runs[runs.kind.eq(args.kind)][:args.runs]
    offset = 0 if args.kind == 'lyapunov' else round(ALIGNMENT[args.kind] / kol.DT)       # seed = window start frame
    jobs = [(i, int(r.start_index) + offset, ALIGNMENT[args.kind], args.window or r.window)
            for i, r in zip(runs.index, runs.itertuples())]
    with ProcessPoolExecutor(args.workers) as pool:
        for r, rate in zip(runs.itertuples(), pool.map(growth_rate, jobs)):
            print(f'start {r.start_index}: rate {rate:.5f} per t.u. (stored {r.rate:.5f})', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    s = sub.add_parser('simulate')
    s.set_defaults(run=simulate)
    s.add_argument('--output', required=True)
    s.add_argument('--duration', type=float, default=20_000.0)
    s.add_argument('--spinup', type=float, default=50.0, help='50 for the test record, 100 for the training record')
    s.add_argument('--seed', type=int, default=0)
    s = sub.add_parser('events')
    s.set_defaults(run=list_events)
    s.add_argument('--record', default=os.path.join(DATASETS, 'kolmogorov'))
    s = sub.add_parser('ensemble')
    s.set_defaults(run=ensemble)
    s.add_argument('--events', type=int, nargs='*', help='default: all 134 events')
    s.add_argument('--workers', type=int, default=1)
    s = sub.add_parser('growth')
    s.set_defaults(run=growth)
    s.add_argument('--kind', required=True, choices=list(ALIGNMENT))
    s.add_argument('--runs', type=int, help='only the first runs of this kind')
    s.add_argument('--window', type=float, help='shorter averaging time (t.u.) for a quick check')
    s.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
