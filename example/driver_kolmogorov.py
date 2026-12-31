"""Predictability scores and limits of the Kolmogorov events in every diffusion model and for every initial state.

Writes to filepath/results_filename:
    scores.csv   score S_e of every event and lead
    limits.csv   limit T_e* (time units) of every event; 0 marks events without a predictable lead
The columns model, cutoff and band give the diffusion model, the smallest scale kept in the initial state, and
whether the scales below it are removed ('none') or replaced by climatological ones ('refilled').
"""
import os
import sys
import argparse
import pandas as pd

# custom libraries
CF  = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(os.path.join(CFD, "../scripts"))
import kolmogorov as kol


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute the scores and limits of the Kolmogorov events.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    results_path = kol.results_folder(args.filepath, args.filename)
    K = kol.Events(args.filepath, args.filename)
    print(f'Loaded {len(K)} events and {len(K.members)} ensembles of {K.members.shape[1]} members; '
          f'threshold {K.threshold:.2f}, reference score {K.R:.3f}')

    tables = []
    for model, cutoff, band in K.runs():
        T, censored = K.limit(model, cutoff, band)
        tables.append(pd.DataFrame(dict(model=model, cutoff=cutoff, band=band, event=K.catalog.index, limit=T,
                                        censored=censored)))
        print(f'{model}, cutoff {cutoff}, removed scales: {band}: mean limit {T.mean():.2f} t.u.')
    pd.concat(tables).to_csv(os.path.join(results_path, 'limits.csv'), index=False, float_format='%g')
    K.table.to_csv(os.path.join(results_path, 'scores.csv'), index=False, float_format='%.6f')
    print(f'Saved scores and limits to {results_path}')
