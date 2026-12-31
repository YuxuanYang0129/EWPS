"""Predictability limits of the FHN events in every ensemble.

Writes filepath/results_filename/limits.csv: limit T_e* (time units) of every event for each ensemble, perturbation
amplitude and noise realization; censored = True marks limits beyond the last lead, which are set to that lead.
"""
import os
import sys
import argparse
import pandas as pd

# custom libraries
CF  = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(os.path.join(CFD, "../scripts"))
import fhn


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute the predictability limits of the FHN events.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    results_path = fhn.results_folder(args.filepath, args.filename)
    F = fhn.Events(args.filepath, args.filename)
    print(f'Loaded {len(F)} events; reference score {F.R:.3f}')

    tables = []
    for ensemble, delta, realization in F.runs():
        T, censored = F.limit(ensemble, delta, realization)
        tables.append(pd.DataFrame(dict(ensemble=ensemble, delta=delta, realization=realization,
                                        event=F.catalog.index, limit=T, censored=censored)))
        print(f'{ensemble}, delta = {delta:g}, realization {realization}: median limit {pd.Series(T).median():g} t.u.')
    pd.concat(tables).to_csv(os.path.join(results_path, 'limits.csv'), index=False, float_format='%g')
    print(f'Saved limits to {results_path}')
