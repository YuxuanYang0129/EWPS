"""What the three systems have in common: a catalog of events, runs, scores, limits and the format of the results.

fhn.py, kolmogorov.py and heatwave.py each define a class Events with this interface. A run is one set of forecasts
of all events, for example those of one forecast model. It is named by the columns RUN of the system, and values that
are not given are those of the main run of the paper:

    import kolmogorov
    events = kolmogorov.Events('data/datasets')
    events.score('Conv')                    # score S_e (event, lead)
    events.limits('Conv')                   # limit T_e* of every event
    events.limits('Conv', cutoff='0.30')    # the same from filtered initial states
"""
import os

import numpy as np
import pandas as pd

import event_score as es


class EventData:
    """
    Events of one system and their forecasts. The derived classes set the attributes below.

    catalog   one row per event, in the order of all results; the index is the name of the event
    R         reference score, the CRPS of climatology for an event that only just reaches the threshold
    table     CRPS and score of every run, event and lead, with the columns RUN, event, lead, crps, score
    """
    RUN = ()                     # columns that name a run
    MAIN = ()                    # their values for the main run of the paper
    UNIT = 't.u.'                # unit of the leads
    MAX_LEAD = None              # longest lead of the limits (default: all leads)

    def __init__(self, filepath, filename):
        self.filepath, self.filename = filepath, filename
        self.folder = os.path.join(filepath, filename)

    def __len__(self):
        return len(self.catalog)

    def run(self, *values, **named):
        """Full name of a run: the given values, and those of the main run for the others."""
        if len(values) > len(self.RUN) or not set(named) <= set(self.RUN):
            raise TypeError(f'a run is named by {self.RUN}')
        return tuple({**dict(zip(self.RUN, self.MAIN)), **dict(zip(self.RUN, values)), **named}.values())

    def runs(self):
        """Names of all runs that have limits."""
        return list(self.table[list(self.RUN)].drop_duplicates().itertuples(index=False, name=None))

    def score(self, *run, column='score', **named):
        """
        Scores of one run, (event, lead) for the leads 1, 2, ...; NaN where a lead was not computed.
        'column' selects another column of the table.
        """
        run = self.run(*run, **named)
        t = self.table
        keep = t.lead >= 1
        for name, value in zip(self.RUN, run):
            keep &= t[name] == value
        t = t[keep]
        if not len(t):
            raise KeyError(f'no run {run}; the runs are {self.runs()}')
        S = np.full((len(self), t.lead.max()), np.nan)
        S[self.catalog.index.get_indexer(t.event), t.lead - 1] = t[column]
        return S

    def limit(self, *run, max_lead=None, **named):
        """Limits T_e* of one run, and a flag for limits that are only known to be at least the longest lead."""
        return es.compute_limit(self.score(*run, **named), max_lead or self.MAX_LEAD)

    def limits(self, *run, **named):
        """Limits T_e* of one run."""
        return self.limit(*run, **named)[0]

    def limit_table(self):
        """Limits of every run and event, with the columns RUN, event, limit, censored."""
        tables = []
        for run in self.runs():
            T, censored = self.limit(*run)
            name = dict(zip(self.RUN, run))
            tables.append(pd.DataFrame(dict(**name, event=self.catalog.index, limit=T, censored=censored)))
        return pd.concat(tables, ignore_index=True)

    def save_results(self):
        """Write scores.csv and limits.csv to the results folder, and return it."""
        path = results_folder(self.filepath, self.filename)
        self.table.to_csv(os.path.join(path, 'scores.csv'), index=False, float_format='%.6g')
        self.limit_table().to_csv(os.path.join(path, 'limits.csv'), index=False, float_format='%g')
        return path


class Report:
    """
    Numbers of the paper: report('...') prints a line, report.save() writes all lines to a file in the results folder.
    """

    def __init__(self, filepath, filename, name='paper_numbers.txt'):
        self.path, self.lines = os.path.join(results_folder(filepath, filename), name), []

    def __call__(self, text=''):
        print(text, flush=True)
        self.lines.append(text)

    def save(self):
        with open(self.path, 'w') as f:
            f.write('\n'.join(self.lines) + '\n')
        print(f'Saved the numbers to {self.path}')


def results_folder(filepath, filename):
    """
    Folder of the results, filepath/results_filename. It is created if it does not exist.
    """
    folder = os.path.join(filepath, f'results_{filename}')
    os.makedirs(folder, exist_ok=True)
    return folder


def interval(r):
    """
    Text of a value and its interval, as returned by spearman_ci in event_statistics.py: '0.52 [0.30, 0.69]'.
    """
    return f'{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]'
