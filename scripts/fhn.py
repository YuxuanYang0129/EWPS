"""The extreme events of the FitzHugh-Nagumo (FHN) network: observable, event catalog, scores and limits.

The observable is q(t), the mean of the activators x_i of the 101 units. Each excursion q >= 0.6 is one event, at
the time t_e of its maximum. Times and leads are in time units (t.u.). data/DATA_README.md describes the files.
"""
import os

import numpy as np
import pandas as pd

import event_score as es
from event_data import EventData

THRESHOLD = 0.6                  # extreme event: q >= 0.6
UPPER_TIER = 120                 # tiers of the reference limits: lower < 120 t.u. <= upper
AMPLITUDES = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)     # perturbation / climatological standard deviation
RUNS = tuple(('gaussian', d) for d in AMPLITUDES) + (('bred', 0.05), ('bred', 0.005), ('imperfect_model', 0.05))


class Events(EventData):
    """
    The 112 events and the scores of their ensemble forecasts (files in filepath/filename). The members are not
    stored; scores.csv.gz has their CRPS and the fraction of members with q >= 0.6.
    """
    RUN = ('ensemble', 'delta', 'realization')
    MAIN = ('reference', 0.05, 0)

    def __init__(self, filepath, filename='fhn'):
        super().__init__(filepath, filename)
        self.catalog = pd.read_csv(os.path.join(self.folder, 'events.csv'), index_col='event')
        self.q = np.load(os.path.join(self.folder, 'observable.npy'), mmap_mode='r')     # one value per t.u.
        self.threshold = THRESHOLD
        self.R = float(es.crps_fair(np.asarray(self.q, float), self.threshold))
        self.table = pd.read_csv(os.path.join(self.folder, 'scores.csv.gz'))
        self.table['score'] = 1 - self.table.crps / self.R

    def runs(self):
        """Names of all runs that have limits; the later leads of the reference only complete Fig. 1B."""
        return [run for run in super().runs() if run[0] != 'reference_later_leads']

    def growth_rates(self):
        """Growth of infinitesimal perturbations: long runs ('lyapunov'), before events and in random windows."""
        return pd.read_csv(os.path.join(self.folder, 'growth_rates.csv'))

    def lyapunov_time(self):
        """Inverse of the largest Lyapunov exponent."""
        g = self.growth_rates()
        return 1 / g[g.kind == 'lyapunov'].rate.mean()

