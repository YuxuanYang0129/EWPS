"""Split-half reproducibility of the heatwave limits (SI Appendix, Section S5).

For each event, lead and system the members are split at random into two halves (25/25 for FCN3 and IFS-ENS,
10/10 for GenCast), and a limit is computed from each half. The rank correlations across the 74 events are
computed for each of 200 partitions and summarized over them.

Writes filepath/results_filename/split_half.txt.
"""
import os
import sys
import argparse
import numpy as np

# custom libraries
CF  = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(os.path.join(CFD, "../scripts"))
import event_statistics as st
import heatwave as hw

N_PART, SEED, SEED_GENCAST = 200, 20261217, 20261227
OUT = []


def say(text):
    print(text, flush=True)
    OUT.append(text)


def summary(r):
    return f'{np.median(r):.2f} ({np.percentile(r, 2.5):.2f}-{np.percentile(r, 97.5):.2f})'


def draw(rng, n_event, m):
    """Two disjoint halves for every event and lead."""
    p = np.array([[rng.permutation(m) for _ in range(hw.MAX_LEAD)] for _ in range(n_event)])
    return st.member_flags(p[..., :m // 2], m), st.member_flags(p[..., m // 2:], m)


def skip_draws(rng, n_event):
    """Advance the generator past an additional test that is not reported in the paper (IFS-ENS
    split by adjacent member pairs), so that the published partitions are reproduced."""
    for _ in range(n_event * hw.MAX_LEAD):
        rng.permutation(25)
        rng.random()


def main(filepath, filename):
    fp = hw.Footprints(filepath, filename)
    n = len(fp)
    X = {s: hw.load_ensemble(filepath, filename, s, 1, hw.MAX_LEAD)[1] for s in hw.SYSTEMS}
    err = hw.load_mean_error(filepath, filename)[0]
    raw = {s: st.subset_tables(X[s], fp.obs, fp.size, fp.w) for s in hw.SYSTEMS}
    corrected = {s: st.subset_tables(X[s] - err[s][:, None], fp.obs, fp.size, fp.w) for s in err}

    rng, rng_g = np.random.default_rng(SEED), np.random.default_rng(SEED_GENCAST)
    T = {}                                                          # (variant, system) -> partitions x 2 x events
    for part in range(N_PART):
        halves = {s: draw(rng, n, 50) for s in ('fcn3', 'ifs_ens')}
        skip_draws(rng, n)
        halves['gencast'] = draw(rng_g, n, 20)
        for name, table in (('raw', raw), ('corrected', corrected)):
            for s in table:
                T.setdefault((name, s), []).append([st.subset_limits(*table[s], h, fp.R) for h in halves[s]])
    T = {k: np.array(v) for k, v in T.items()}

    g = T['raw', 'gencast']
    say(f'{n} events, {N_PART} partitions; median (2.5th-97.5th percentile) of Spearman rho over partitions')
    say(f'GenCast half-limits not determined by the computed leads: {100 * np.isnan(g).mean():.1f}% (excluded)')
    pairs = {'raw': (('fcn3', 'ifs_ens'), ('fcn3', 'gencast'), ('ifs_ens', 'gencast')),
             'corrected': (('fcn3', 'ifs_ens'),)}

    def rho(x, y):
        out = []
        for u, v in zip(x, y):
            ok = np.isfinite(u) & np.isfinite(v)
            out.append(st.spearman(u[ok], v[ok]))
        return np.array(out)

    for name in ('raw', 'corrected'):
        say(f'\n{"uncorrected scores" if name == "raw" else "after the mean-error correction"}')
        within = {s: rho(t[:, 0], t[:, 1]) for (v, s), t in T.items() if v == name}
        for s, r in within.items():
            say(f'  {hw.NAMES[s]}, half A and half B: {summary(r)}')
        for a, b in pairs[name]:
            r = rho(T[name, a][:, 0], T[name, b][:, 0])
            say(f'  {hw.NAMES[a]} half and {hw.NAMES[b]} half: {summary(r)}; divided by the geometric mean of the '
                f'within-system values: {np.median(r / np.sqrt(within[a] * within[b])):.2f}')
    for label, fill in (('last computed lead', None), ('14 d', 14.)):
        t = g.copy()
        if fill is None:
            gap = np.isnan(X['gencast'][:, 0, fp.start])
            last = np.where(gap.any(0), gap.argmax(0), hw.MAX_LEAD).astype(float)
            t = np.where(np.isnan(t), last, t)
        else:
            t = np.where(np.isnan(t), fill, t)
        w = rho(t[:, 0], t[:, 1])
        c = [np.median(rho(T['raw', s][:, 0], t[:, 0]) / np.sqrt(w * rho(T['raw', s][:, 0], T['raw', s][:, 1])))
             for s in ('fcn3', 'ifs_ens')]
        say(f'undetermined GenCast half-limits set to {label}: corrected values {c[0]:.2f} (FCN3), {c[1]:.2f} (IFS-ENS)')

    # save
    fname = os.path.join(hw.results_folder(filepath, filename), 'split_half.txt')
    with open(fname, 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    print(f'Saved the correlations to {fname}')



if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Compute the split-half reproducibility of the limits.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    main(args.filepath, args.filename)
