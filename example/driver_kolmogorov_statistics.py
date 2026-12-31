"""Kolmogorov numbers of the main text and SI Appendix, with Table S5.

Writes table_S5.csv and paper_numbers.txt to filepath/results_filename.
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

# custom libraries
CF  = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(os.path.join(CFD, "../scripts"))
import event_statistics as st
import kolmogorov as kol
from event_data import Report, interval

SEED = 20261111                  # bootstrap resamples


def main(filepath, filename):
    K, say = kol.Events(filepath, filename), Report(filepath, filename)
    model = {m: K.limits(m) for m in kol.MODELS}
    full = model['Conv']

    rows = []
    for c in ('full', *kol.CUTOFFS):
        t = K.limits('Conv', c)
        refilled = K.limits('Conv', c, 'refilled') if ('Conv', c, 'refilled') in K.runs() else None
        rho, low, high = st.spearman_ci(full, t, seed=kol.SEED_CUTOFF)
        rows.append(dict(cutoff=c, rho=rho, ci_low=low, ci_high=high, mean_limit=t.mean(),
                         unresolved=(t == 0).sum(),
                         rho_refilled=np.nan if refilled is None else st.spearman(full, refilled)))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(os.path.dirname(say.path), 'table_S5.csv'), index=False, float_format='%.4f')
    print('\nTable S5. Limits after spectral filtering of the initial state')
    print(table.round(3).to_string(index=False) + '\n')

    lam = 1 / K.lyapunov_time()
    say('== Main text, Fig. 1 C,D')
    say(f'{len(K)} events; threshold {K.threshold:.2f}; Lyapunov time {1 / lam:.2f} t.u.')
    say(f'limits {full.min():g} to {full.max():g} t.u., '
        f'{full.min() * lam:.2f} to {full.max() * lam:.2f} Lyapunov times')

    say('\n== Main text, Fig. 3 C,D')
    for a, b in (('Conv', 'ConvAtt'), ('Conv', 'ResAtt'), ('ConvAtt', 'ResAtt')):
        say(f'{a} and {b}: rho {interval(st.spearman_ci(model[a], model[b], seed=SEED))}')

    say('\n== Main text and SI S5, Fig. S3. Events with the lowest and highest 20% of the limits')
    group = {m: (st.group_weights(t, 'low'), st.group_weights(t, 'high')) for m, t in model.items()}
    for i, a in enumerate(kol.MODELS):
        for j, b in enumerate(kol.MODELS):
            if a != b:
                d, p, _ = st.group_permutation(model[b], *group[a][::-1], two_sided=True,
                                                seed=kol.SEED_GROUPS + 10 * i + j)
                say(f'groups from {a}, limits from {b}: high minus low {d:.2f} t.u., p = {p:.4f}')
    error = K.dns_error()
    for k, m in enumerate(kol.MODELS):
        d, p, _ = st.group_permutation(error, *group[m], two_sided=False, seed=kol.SEED_GROUPS + 100 + k)
        say(f'DNS error, groups from {m}: low minus high {d:.2f}, p = {p:.4f}; '
            f'DNS error and limits of all events: rho {interval(st.spearman_ci(model[m], error, seed=SEED))}')

    say('\n== Main text and SI S3. Growth of small perturbations, in units of the Lyapunov exponent')
    r = K.dns_runs()
    event = r[r.kind == 'event'].set_index('event').rate.sort_index().values
    say(f'median before events {np.median(event) / lam:.1f}, '
        f'random windows {r[r.kind == "random"].rate.median() / lam:.2f}; '
        f'growth and limits: rho {st.spearman(event, full):.2f}')

    say.save()


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute the Kolmogorov numbers of the paper.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    main(args.filepath, args.filename)
