#!/usr/bin/env python
"""Lyapunov time of the FHN network and growth of infinitesimal perturbations before events (SI Section S3).

    python 3_growth_rates.py --kind event --workers 32          # kind: lyapunov, event or random

One run per row of growth_rates.csv. Tangent vectors are integrated with the variational equations (RK4,
step 0.05) and re-orthonormalized every 10 t.u.; the growth rate is averaged over `window` after an alignment period.
`lyapunov`: 6 vectors, 5,000 t.u. alignment, 2 x 10^5 t.u. average (about 10 min per run).
`event`, `random`: 1 vector, 1,000 t.u. alignment, average over [t_e - T_e*, t_e] or a random window of 72 or 166 t.u.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'scripts'))
import fhn
from fhn_model import A, B, C, K, N

DATASETS = os.path.join(HERE, '..', 'datasets')

STEP, RENORMALIZE = 0.05, 10.0


def rhs(state, tangent):
    x, y = state[:N], state[N:]
    dx, dy = tangent[:N], tangent[N:]
    f = np.concatenate((x * (A - x) * (x - 1) - y + K * (x.sum() - N * x), B * x - C * y))
    slope = -3 * x * x + 2 * (A + 1) * x - A - K * N
    df = np.concatenate((slope[:, None] * dx + K * dx.sum(0) - dy, B[:, None] * dx - C * dy))
    return f, df


def advance(state, tangent, duration):
    h = STEP
    for _ in range(int(round(duration / h))):
        s1, t1 = rhs(state, tangent)
        s2, t2 = rhs(state + 0.5 * h * s1, tangent + 0.5 * h * t1)
        s3, t3 = rhs(state + 0.5 * h * s2, tangent + 0.5 * h * t2)
        s4, t4 = rhs(state + h * s3, tangent + h * t3)
        state = state + h / 6 * (s1 + 2 * s2 + 2 * s3 + s4)
        tangent = tangent + h / 6 * (t1 + 2 * t2 + 2 * t3 + t4)
    return state, tangent


def growth_rate(job):
    """Growth rate of the leading tangent vector over `window` t.u."""
    state, window, seed, vectors, alignment = job
    state = state.astype(float).ravel()
    tangent = np.linalg.qr(np.random.default_rng(seed).standard_normal((2 * N, vectors)))[0]
    for _ in range(int(alignment / RENORMALIZE)):
        state, tangent = advance(state, tangent, RENORMALIZE)
        tangent = np.linalg.qr(tangent)[0]
    total, elapsed = 0.0, 0.0
    while elapsed < window:
        duration = min(RENORMALIZE, window - elapsed)
        state, tangent = advance(state, tangent, duration)
        tangent, r = np.linalg.qr(tangent)
        total, elapsed = total + np.log(abs(r[0, 0])), elapsed + duration
    return total / window


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--kind', required=True, choices=['lyapunov', 'event', 'random'])
    p.add_argument('--runs', type=int, help='only the first runs of this kind')
    p.add_argument('--window', type=float, help='shorter averaging time (t.u.) for a quick check')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    F = fhn.Events(DATASETS)
    table = F.growth_rates()
    states = np.load(os.path.join(F.folder, 'growth_start_states.npy'))
    table = table[table.kind.eq(args.kind)][:args.runs]
    vectors, alignment = (6, 5000) if args.kind == 'lyapunov' else (1, 1000)
    jobs = [(states[i], args.window or r.window, r.seed, vectors, alignment)
            for i, r in zip(table.index, table.itertuples())]
    with ProcessPoolExecutor(args.workers) as pool:
        rates = np.array(list(pool.map(growth_rate, jobs)))
    print(f'{args.kind}: mean rate {rates.mean():.6f}, median {np.median(rates):.6f} per t.u. ({len(rates)} runs); '
          f'stored values for the same runs: {table.rate.mean():.6f}, {table.rate.median():.6f}')


if __name__ == '__main__':
    main()
