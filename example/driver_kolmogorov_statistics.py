"""Table S5 of the SI Appendix and the other Kolmogorov numbers of the paper. Run driver_kolmogorov.py first.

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
from postprocessing_idealized import SEED3 as SEED, SEED_CUTOFF, SEED_S3

OUT = []


def say(text=''):
    print(text)
    OUT.append(text)


def main(filepath, filename):
    results_path = kol.results_folder(filepath, filename)
    K = kol.Events(filepath, filename)
    L = kol.load_limits(filepath, filename)
    T = {k: g.sort_values('event').limit.values for k, g in L.groupby(['model', 'cutoff', 'band'])}
    model = {m: T[m, 'full', 'none'] for m in kol.MODELS}
    full = model['Conv']

    rows = []
    for c in ('full', *kol.CUTOFFS):
        t, refilled = T['Conv', c, 'none'], T.get(('Conv', c, 'refilled'))
        rho, low, high = st.spearman_ci(full, t, seed=SEED_CUTOFF)
        rows.append(dict(cutoff=c, rho=rho, ci_low=low, ci_high=high, mean_limit=t.mean(), unresolved=(t == 0).sum(),
                         rho_refilled=np.nan if refilled is None else st.spearman(full, refilled)))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(results_path, 'table_S5.csv'), index=False, float_format='%.4f')
    print(f'\nTable S5. Limits after spectral filtering of the initial state\n{table.round(3).to_string(index=False)}\n')

    lam = 1 / K.lyapunov_time()
    say('== Main text, Fig. 1 C,D')
    say(f'{len(K)} events; threshold {K.threshold:.2f}; Lyapunov time {1 / lam:.2f} t.u.')
    say(f'limits {full.min():g} to {full.max():g} t.u., {full.min() * lam:.2f} to {full.max() * lam:.2f} Lyapunov times')

    say('\n== Main text, Fig. 3 C,D')
    for a, b in (('Conv', 'ConvAtt'), ('Conv', 'ResAtt'), ('ConvAtt', 'ResAtt')):
        rho, low, high = st.spearman_ci(model[a], model[b], seed=SEED)
        say(f'{a} and {b}: rho {rho:.2f} [{low:.2f}, {high:.2f}]')

    say('\n== Main text and SI S5, Fig. S3. Events with the lowest and highest 20% of the limits')
    group = {m: (st.group_weights(t, 'low'), st.group_weights(t, 'high')) for m, t in model.items()}
    for i, a in enumerate(kol.MODELS):
        for j, b in enumerate(kol.MODELS):
            if a != b:
                d, p, _ = st.group_permutation(model[b], *group[a][::-1], two_sided=True, seed=SEED_S3 + 10 * i + j)
                say(f'groups from {a}, limits from {b}: high minus low {d:.2f} t.u., p = {p:.4f}')
    error = K.dns_error()
    for k, m in enumerate(kol.MODELS):
        d, p, _ = st.group_permutation(error, *group[m], two_sided=False, seed=SEED_S3 + 100 + k)
        rho, low, high = st.spearman_ci(model[m], error, seed=SEED)
        say(f'DNS error, groups from {m}: low minus high {d:.2f}, p = {p:.4f}; '
            f'DNS error and limits of all events: rho {rho:.2f} [{low:.2f}, {high:.2f}]')

    say('\n== Main text and SI S3. Growth of small perturbations, in units of the Lyapunov exponent')
    r = K.dns_runs()
    event = r[r.kind == 'event'].set_index('event').rate.sort_index().values
    say(f'median before events {np.median(event) / lam:.1f}, random windows {r[r.kind == "random"].rate.median() / lam:.2f}; '
        f'growth and limits: rho {st.spearman(event, full):.2f}')

    with open(os.path.join(results_path, 'paper_numbers.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    print(f'Saved table and numbers to {results_path}')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute the Kolmogorov numbers of the paper.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()
    main(args.filepath, args.filename)
