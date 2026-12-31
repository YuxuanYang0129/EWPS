"""The extreme events of the FitzHugh-Nagumo (FHN) network: observable, event catalog, scores and limits.

The observable is q(t), the mean of the activators x_i of the 101 units. Each excursion q >= 0.6 is one event, at
the time t_e of its maximum. Times and leads are in time units (t.u.). data/DATA_README.md describes the files.
"""
import os

import numpy as np
import pandas as pd

import event_score as es
from heatwave import results_folder

THRESHOLD = 0.6                  # extreme event: q >= 0.6
UPPER_TIER = 120                 # tiers of the reference limits: lower < 120 t.u. <= upper
AMPLITUDES = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)     # perturbation / climatological standard deviation
RUNS = tuple(('gaussian', d) for d in AMPLITUDES) + (('bred', 0.05), ('bred', 0.005), ('imperfect_model', 0.05))


class Events:
    """
    The 112 events and the scores of their ensemble forecasts (files in filepath/filename).
    """

    def __init__(self, filepath, filename='fhn'):
        self.folder = os.path.join(filepath, filename)
        self.catalog = pd.read_csv(os.path.join(self.folder, 'events.csv'), index_col='event')
        self.q = np.load(os.path.join(self.folder, 'observable.npy'), mmap_mode='r')     # one value per t.u.
        self.R = float(es.crps_fair(np.asarray(self.q, float), THRESHOLD))               # reference score
        self.table = pd.read_csv(os.path.join(self.folder, 'scores.csv.gz'))             # CRPS of every run and lead
        self.table['score'] = 1 - self.table.crps / self.R

    def __len__(self):
        return len(self.catalog)

    def runs(self):
        """Ensemble, amplitude and noise realization of every run, without the later leads of the reference."""
        r = self.table[['ensemble', 'delta', 'realization']].drop_duplicates()
        return list(r[r.ensemble != 'reference_later_leads'].itertuples(index=False, name=None))

    def score(self, ensemble='reference', delta=0.05, realization=None, column='score'):
        """
        Scores of one run, (event, lead) for the leads 1, 2, ...; NaN where a lead was not computed.
        'column' selects another column of scores.csv.gz.
        """
        t = self.table
        keep = (t.ensemble == ensemble) & np.isclose(t.delta, delta)
        if realization is not None:
            keep &= t.realization == realization
        t = t[keep]
        S = np.full((len(self), t.lead.max()), np.nan)
        S[t.event, t.lead - 1] = t[column]
        return S

    def limit(self, ensemble='reference', delta=0.05, realization=None):
        """Limits of one run and a flag for limits beyond the last lead."""
        return es.compute_limit(self.score(ensemble, delta, realization))

    def limits(self, ensemble='reference', delta=0.05, realization=None):
        """Limits of one run."""
        return self.limit(ensemble, delta, realization)[0]

    def growth_rates(self):
        """Growth of infinitesimal perturbations: long runs ('lyapunov'), before events and in random windows."""
        return pd.read_csv(os.path.join(self.folder, 'growth_rates.csv'))

    def lyapunov_time(self):
        g = self.growth_rates()
        return 1 / g[g.kind == 'lyapunov'].rate.mean()


def load_limits(filepath, filename='fhn'):
    """
    Limits of every event in every run (limits.csv of driver_fhn.py).
    """
    return pd.read_csv(os.path.join(results_folder(filepath, filename), 'limits.csv'))
