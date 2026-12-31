"""Statistics of predictability limits: ensemble size, Kaplan-Meier curves, tests and rank correlations."""
import numpy as np
from scipy import stats


## ------------------------
## Limits from a part of the members
## ------------------------

def subset_tables(ens, obs, row_size, weights):
    """
    Tables from which the scores of any part of the members follow without going back to the points.

    The mean fair CRPS of M members s over the points of an event is
        mean_{m in s} a_m - sum_{m,n in s} P_mn / (2 M (M - 1)),
        a_m = sum_i w_i |x_mi - y_i|,   P_mn = sum_i w_i |x_mi - x_ni|.
    'ens' has the shape (lead, member, point). Returns a (event, lead, member) and P (event, lead, member,
    member), with NaN where a lead is missing.
    """
    n_lead, m, _ = ens.shape
    end = np.cumsum(row_size)
    a = np.empty((len(end), n_lead, m))
    P = np.empty((len(end), n_lead, m, m))
    for k in range(len(end)):
        p = slice(end[k] - row_size[k], end[k])
        x, w = ens[:, :, p], weights[p] / weights[p].sum()
        a[k] = np.abs(x - obs[p]) @ w
        for i in range(m):
            P[k, :, i] = np.abs(x - x[:, i:i + 1]) @ w
    return a, P


def subset_limits(a, P, member, R):
    """
    Limits from the members flagged in 'member' (event, lead, member); 'R' is the reference score of each
    event. A limit that the available leads do not determine is NaN.
    """
    h = member.astype(float)
    M = h.sum(-1)
    crps = (a * h).sum(-1) / M - np.einsum('etm,etmn,etn->et', h, P, h, optimize=True) / (2 * M * (M - 1))
    S = 1 - crps / R[:, None]
    n_lead = S.shape[1]
    stop = ~(S > 0)
    T = np.where(stop.any(1), stop.argmax(1), n_lead).astype(float)
    at = S[np.arange(len(S)), np.minimum(T, n_lead - 1).astype(int)]
    return np.where(np.isnan(at), np.nan, T)


def member_flags(members, m):
    """
    Member numbers (event, lead, subset size) -> flags (event, lead, member) for an ensemble of m members.
    """
    f = np.zeros(members.shape[:2] + (m,), bool)
    np.put_along_axis(f, members, True, -1)
    return f


## ------------------------
## Censored limits
## ------------------------

def km_curve(t, censored):
    """
    Kaplan-Meier curve as rows (time, fraction), starting at (0, 1).
    """
    t, event = np.asarray(t, float), ~np.asarray(censored, bool)
    S, rows = 1.0, [(0.0, 1.0)]
    for ti in np.unique(t[event]):
        S *= 1 - ((t == ti) & event).sum() / (t >= ti).sum()
        rows.append((ti, S))
    return np.array(rows)


def km_median(t, censored):
    """
    Kaplan-Meier median; NaN if the curve stays above one half.
    """
    c = km_curve(t, censored)
    below = c[c[:, 1] <= .5]
    return below[0, 0] if len(below) else np.nan


def logrank(t, censored, group):
    """
    Log-rank test of any number of groups: (chi2, p).
    """
    t, event, group = np.asarray(t, float), ~np.asarray(censored, bool), np.asarray(group)
    names = np.unique(group)
    k = len(names)
    O, E, V = np.zeros(k), np.zeros(k), np.zeros((k, k))
    for ti in np.unique(t[event]):
        risk = t >= ti
        n, d = risk.sum(), ((t == ti) & event).sum()
        if n < 2:
            continue
        nj = np.array([(risk & (group == g)).sum() for g in names])
        O += [((t == ti) & event & (group == g)).sum() for g in names]
        E += d * nj / n
        V += d * (n - d) / (n * n * (n - 1)) * (np.diag(nj) * n - np.outer(nj, nj))
    z = (O - E)[:-1]
    chi2 = float(z @ np.linalg.solve(V[:-1, :-1], z))
    return chi2, float(stats.chi2.sf(chi2, k - 1))


## ------------------------
## Comparison of two sets of limits
## ------------------------

def spearman(x, y):
    """
    Spearman rank correlation.
    """
    return stats.spearmanr(x, y)[0]


def spearman_ci(x, y, n_boot=10_000, seed=0):
    """
    Spearman rank correlation with a 95% percentile interval from bootstrap resamples of events.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    a, b = (stats.rankdata(v[idx], axis=1) for v in (x, y))
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return (spearman(x, y), *np.nanpercentile(r, [2.5, 97.5]))


def partial_spearman(x, y, z):
    """
    Rank correlation of x and y after removing the linear dependence of both ranks on the rank of z.
    """
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    residual = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return stats.pearsonr(residual(rx), residual(ry))[0]


def wilcoxon_p(d):
    """
    Two-sided Wilcoxon signed-rank test of paired differences; zero differences are discarded.
    """
    d = np.asarray(d, float)
    return stats.wilcoxon(d[d != 0]).pvalue


## ------------------------
## Groups of events with low and high limits
## ------------------------

def group_weights(limits, side, fraction=0.20):
    """
    Weights of the events in the group with the lowest (side='low') or highest (side='high') limits. The group
    holds the given fraction of the events; events tied at its boundary share the remaining places equally.
    """
    values = np.asarray(limits, float) * (1 if side == 'low' else -1)
    target, weights = fraction * len(values), np.zeros(len(values))
    for v in np.unique(values):
        rest = target - weights.sum()
        if rest <= 1e-9:
            break
        tied = values == v
        weights[tied] = min(tied.sum(), rest) / tied.sum()
    return weights


def group_difference(x, wa, wb):
    """
    Difference of the weighted means of x in two groups, a minus b.
    """
    return float((wa * x).sum() / wa.sum()) - float((wb * x).sum() / wb.sum())


def group_permutation(x, wa, wb, two_sided, seed, n_perm=10_000):
    """
    Permutation test of the group difference: (difference, p, null distribution).
    """
    member = np.flatnonzero((wa > 0) | (wb > 0))
    x, wa, wb = np.asarray(x, float)[member], wa[member], wb[member]
    observed = group_difference(x, wa, wb)
    rng = np.random.default_rng(seed)
    null = np.array([group_difference(x[rng.permutation(len(x))], wa, wb) for _ in range(n_perm)])
    hit = np.abs(null) >= abs(observed) - 1e-12 if two_sided else null >= observed - 1e-12
    return observed, (hit.sum() + 1) / (n_perm + 1), null


def group_difference_ci(x, wa, wb, seed, n_boot=10_000):
    """
    95% bootstrap interval of the group difference; the events of each group are resampled separately.
    """
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    ia, ib = np.flatnonzero(wa > 0), np.flatnonzero(wb > 0)
    d = np.empty(n_boot)
    for k in range(n_boot):
        ra, rb = rng.choice(ia, len(ia)), rng.choice(ib, len(ib))
        d[k] = (wa[ra] * x[ra]).sum() / wa[ra].sum() - (wb[rb] * x[rb]).sum() / wb[rb].sum()
    return np.percentile(d, [2.5, 97.5])
