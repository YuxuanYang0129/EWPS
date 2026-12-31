#!/usr/bin/env python
"""Diffusion-model forecasts of the Kolmogorov enstrophy events and their predictability limits (GPU).

    python 3_run_forecasts.py --model Conv --events 0 1 2
    python 3_run_forecasts.py --model Conv --cutoff 0.30 --band refilled

Forecasts start from the true velocity `lead` = 1, 2, ... t.u. before the event (up to 15 t.u.), optionally after
removing all scales smaller than the cutoff lambda_c / L; --band refilled replaces them by climatological fields.
50 members, random seed = 1000 x peak index + lead in frames. Leads increase until S_e <= 0, from the third lead on.
Takes 5 to 10 min per event on one GPU, and writes the scores and members to rebuilt/.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'scripts'))
import event_score as es
import kolmogorov as kol
from diffusion import MEAN, STD, load_model

DATASETS = os.path.join(HERE, '..', 'datasets')
REBUILT = os.path.join(HERE, 'rebuilt')                 # output of the scripts in this folder
MEMBERS = 50
MAX_LEAD = 15                       # initial states are stored for 1..15 t.u.


def forecast(K, model, event, lead, cutoff='full', band='none', device='cuda'):
    """Enstrophy of every member at t_e."""
    peak = int(K.catalog.peak_index[event])
    mean, std = (np.array(v, np.float32)[:, None, None] for v in (MEAN, STD))
    velocity = kol.velocity_from_spectrum(K.initial_state(event, lead))
    if band == 'refilled':
        climatology = np.load(os.path.join(K.folder, 'refill_climatology.npz'))
        velocity = kol.refill(velocity, cutoff, dict(climatology), peak, MEMBERS)
    else:
        velocity = np.repeat(kol.lowpass(velocity, cutoff)[None], MEMBERS, axis=0)
    steps = round(lead / kol.DT)
    torch.manual_seed(peak * 1000 + steps)
    state = torch.from_numpy(((velocity - mean) / std).astype(np.float32)).to(device)
    for _ in range(steps):
        state = model.sample(state)
    return kol.enstrophy(state.cpu().numpy() * std + mean)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='Conv', choices=kol.MODELS)
    p.add_argument('--cutoff', default='full', choices=['full', *kol.CUTOFFS])
    p.add_argument('--band', default='none', choices=['none', 'refilled'])
    p.add_argument('--events', type=int, nargs='*', help='default: all 134 events')
    p.add_argument('--leads', type=int, nargs='*', help='evaluate exactly these leads (t.u.) instead of searching T_e*')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.band == 'refilled' and args.cutoff == 'full':
        p.error('--band refilled needs a cutoff')
    K = kol.Events(DATASETS)
    model = load_model(args.model, args.device)
    same_run = (K.table.model == args.model) & (K.table.cutoff == args.cutoff) & (K.table.band == args.band)
    rows = []
    for event in K.catalog.index if args.events is None else args.events:
        score = []
        for lead in args.leads or range(1, MAX_LEAD + 1):
            q = forecast(K, model, event, lead, args.cutoff, args.band, args.device)
            score.append(float(1 - es.crps_fair(q, K.catalog.q_peak[event]) / K.R))
            rows.append((event, lead, score[-1], *q))
            match = np.flatnonzero(same_run & (K.table.event == event) & (K.table.lead == lead))
            note = ''
            if len(match):
                note = f', largest member difference to the stored run {np.abs(q - K.members[match[0]]).max():.1e}'
            print(f'event {event}, lead {lead} t.u.: S_e = {score[-1]:.3f}{note}', flush=True)
            if not args.leads and lead >= 3 and score[-1] <= 0:
                break
        if not args.leads:
            limit = es.compute_limit([score]) if args.cutoff == 'full' else kol.limit_after_spinup([score])
            print(f'event {event}: T_e* = {limit[0][0]:.0f} t.u.')
    os.makedirs(REBUILT, exist_ok=True)
    out = os.path.join(REBUILT, f'{args.model}_{args.cutoff}_{args.band}.csv')
    columns = ['event', 'lead', 'score', *(f'member_{m}' for m in range(MEMBERS))]
    pd.DataFrame(rows, columns=columns).to_csv(out, index=False)
    print('saved', out)


if __name__ == '__main__':
    main()
