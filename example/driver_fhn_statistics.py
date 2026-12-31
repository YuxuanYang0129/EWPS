"""FHN numbers of the main text and SI Appendix, with Tables S2 and S4.

Writes table_S2.csv, table_S4.csv and paper_numbers.txt to filepath/results_filename.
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
import fhn
from event_data import Report, interval

SEED = 20261111                  # bootstrap resamples


def main(filepath, filename):
    F, say = fhn.Events(filepath, filename), Report(filepath, filename)
    ref = F.limits()
    upper = ref >= fhn.UPPER_TIER
    first_peak = F.catalog.interval_from_first_peak.values               # time since the first peak of a pair

    s2, s4 = [], []
    for ensemble, delta in fhn.RUNS:
        T1, T2 = (F.limits(ensemble, delta, r) for r in (1, 2))
        rho, low, high = st.spearman_ci(ref, T1, seed=SEED)
        s2.append(dict(ensemble=ensemble, delta=delta, median_lower=np.median(T1[~upper]),
                       median_upper=np.median(T1[upper]), rho_1=rho, ci_low=low, ci_high=high,
                       rho_2=st.spearman(ref, T2), r_12=st.spearman(T1, T2)))
        s4.append(dict(ensemble=ensemble, delta=delta, rho_1=st.spearman(T1[upper], first_peak[upper]),
                       rho_2=st.spearman(T2[upper], first_peak[upper]), r_12=st.spearman(T1[upper], T2[upper])))
    for name, rows, title in (
            ('S2', s2, 'Limits for alternative ensembles and perturbation amplitudes'),
            ('S4', s4, 'Second peaks: correlation of the limits with the interval from the first peak')):
        table = pd.DataFrame(rows)
        table.to_csv(os.path.join(os.path.dirname(say.path), f'table_{name}.csv'), index=False, float_format='%.4f')
        print(f'\nTable {name}. {title}\n{table.round(3).to_string(index=False)}')
    print()

    say('== Main text, Fig. 1 A,B')
    say(f'{len(F)} events; Lyapunov time {F.lyapunov_time():.1f} t.u.')
    for name, tier in (('lower', ~upper), ('upper', upper)):
        t = ref[tier]
        say(f'{name} tier: {len(t)} events, limits {t.min():g} to {t.max():g} t.u., median {np.median(t):g} t.u.')
    lam = 1 / F.lyapunov_time()
    say(f'range of all limits: {ref.min() * lam:.2f} to {ref.max() * lam:.2f} Lyapunov times')

    say('\n== Main text, Fig. 3 A,B')
    for ensemble in ('bred', 'imperfect_model'):
        say(f'{ensemble} and reference: rho {interval(st.spearman_ci(ref, F.limits(ensemble, 0.05, 1), seed=SEED))}')

    say('\n== Main text, Fig. 4A; SI S6')
    say('roles: ' + ', '.join(f'{k} {v}' for k, v in F.catalog.role.value_counts().items()))
    assert (upper == F.catalog.role.str.startswith('second')).all()
    d = ref[upper] - first_peak[upper]
    say(f'second peaks, limit and interval from the first peak: rho {st.spearman(ref[upper], first_peak[upper]):.2f}; '
        f'limit minus interval {d.min():g} to {d.max():g} t.u.')

    say('\n== Main text and SI S3. Growth of infinitesimal perturbations, in units of the Lyapunov exponent')
    g = F.growth_rates()
    event = g[g.kind == 'event'].set_index('event').rate.sort_index().values
    say(f'median before events: lower tier {np.median(event[~upper]) / lam:.1f}, '
        f'upper tier {np.median(event[upper]) / lam:.1f}; '
        f'random windows {g[g.kind == "random"].rate.median() / lam:.1f}')

    say.save()


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute the FHN numbers of the paper.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    main(args.filepath, args.filename)
