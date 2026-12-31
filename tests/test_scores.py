"""Tests of scripts/event_score.py and scripts/event_statistics.py against the definitions.

The definitions are written out here one event, lead and member at a time, without using the library.
"""
import os
import sys

import numpy as np
import pytest
from scipy import stats

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", "scripts"))
import event_score as es
import event_statistics as st

RNG = np.random.default_rng(624)
N_LEAD, N_MEMBER = 6, 8
SIZE = np.array([5, 1, 9])                                       # points of three events
OBS = RNG.normal(size=SIZE.sum())
SPREAD = np.linspace(.2, 2, N_LEAD)[:, None, None]               # the forecasts get worse with the lead
ENS = OBS + SPREAD * (RNG.normal(size=(N_LEAD, N_MEMBER, SIZE.sum())) + RNG.normal(size=(N_LEAD, 1, SIZE.sum())))
REF = RNG.uniform(.5, 1, SIZE.sum())
WEIGHTS = RNG.uniform(.5, 1, SIZE.sum())


def crps(x, y):
    """Fair CRPS of the members x for the outcome y."""
    m = len(x)
    pairs = sum(abs(a - b) for a in x for b in x)
    return sum(abs(a - y) for a in x) / m - pairs / (2 * m * (m - 1))


def score(ens, members=None):
    """Score of every event and lead from the given members (event, lead, subset size), by default all."""
    S = np.empty((len(SIZE), N_LEAD))
    for e in range(len(SIZE)):
        points = range(SIZE[:e].sum(), SIZE[:e + 1].sum())
        for t in range(N_LEAD):
            s = range(N_MEMBER) if members is None else members[e, t]
            forecast = sum(WEIGHTS[i] * crps([ens[t, m, i] for m in s], OBS[i]) for i in points)
            S[e, t] = 1 - forecast / sum(WEIGHTS[i] * REF[i] for i in points)
    return S


def limit(S):
    """Last lead before the first failure."""
    T = 0
    for s in S:
        if not s > 0:
            return T
        T += 1
    return T


def test_crps_and_score():
    C = es.compute_crps(ENS, OBS)
    np.testing.assert_allclose(C, [[crps(ENS[t, :, i], OBS[i]) for i in range(len(OBS))] for t in range(N_LEAD)],
                               atol=1e-12)
    np.testing.assert_allclose(es.compute_score(C, REF, SIZE, WEIGHTS), score(ENS), atol=1e-12)


def test_events_with_one_point():
    """Without row_size every point is an event of its own."""
    C = es.compute_crps(ENS, OBS)
    np.testing.assert_allclose(es.compute_score(C, REF), (1 - C / REF).T, atol=1e-12)


def test_limit():
    nan = np.nan
    S = [[.9, .5, .1, -.1, .2], [-.1, .5, .5, .5, .5], [.9, .8, .7, .6, .5], [.9, 0., .7, .6, .5], [.9, -.1, nan, nan, nan]]
    T, censored = es.compute_limit(S)
    assert T.tolist() == [3, 0, 5, 1, 1] == [limit(s) for s in S]
    assert censored.tolist() == [False, False, True, False, False]
    T, censored = es.compute_limit(S, max_lead=3)
    assert T.tolist() == [3, 0, 3, 1, 1]
    assert censored.tolist() == [True, False, True, False, False]


def test_missing_lead():
    """A lead that is missing before the first failure must not be taken for a failure."""
    with pytest.raises(ValueError):
        es.compute_limit([[.9, np.nan, -.1]])


def test_limits_from_a_part_of_the_members():
    members = np.array([[RNG.permutation(N_MEMBER)[:5] for _ in range(N_LEAD)] for _ in SIZE])
    a, P = st.subset_tables(ENS, OBS, SIZE, WEIGHTS)
    R = es.event_mean(REF, SIZE, WEIGHTS)
    T = st.subset_limits(a, P, st.member_flags(members, N_MEMBER), R)
    assert T.tolist() == [limit(S) for S in score(ENS, members)]
    everyone = np.ones((len(SIZE), N_LEAD, N_MEMBER), bool)
    assert st.subset_limits(a, P, everyone, R).tolist() == [limit(S) for S in score(ENS)]


def test_limit_not_determined_by_a_part_of_the_members():
    ens = ENS.copy()
    ens[:2] = OBS + 1e-3 * RNG.normal(size=ens[:2].shape)        # certain success at the first two leads
    ens[2:] = np.nan                                             # later leads were not computed
    T = st.subset_limits(*st.subset_tables(ens, OBS, SIZE, WEIGHTS), np.ones((len(SIZE), N_LEAD, N_MEMBER), bool),
                         es.event_mean(REF, SIZE, WEIGHTS))
    assert np.isnan(T).all()


def test_kaplan_meier():
    t, censored = [2, 3, 3, 5, 8, 8], [False, False, True, False, True, True]
    curve = st.km_curve(t, censored)
    np.testing.assert_allclose(curve, [[0, 1], [2, 5 / 6], [3, 5 / 6 * 4 / 5], [5, 5 / 6 * 4 / 5 * 2 / 3]])
    assert st.km_median(t, censored) == 5
    assert np.isnan(st.km_median([1, 2, 2], [False, True, True]))
    x = RNG.integers(1, 9, 40)
    ecdf = stats.ecdf(stats.CensoredData.right_censored(x, x == 8)).sf
    curve = st.km_curve(x, x == 8)
    np.testing.assert_allclose(curve[1:, 1], ecdf.evaluate(curve[1:, 0]))


def test_logrank():
    """Two groups, against scipy."""
    x, y = RNG.integers(1, 9, 25), RNG.integers(3, 12, 30)
    cx, cy = x >= 8, y >= 8
    result = stats.logrank(stats.CensoredData.right_censored(x, cx), stats.CensoredData.right_censored(y, cy))
    chi2, p = st.logrank(np.r_[x, y], np.r_[cx, cy], np.r_[np.zeros(25), np.ones(30)])
    assert chi2 == pytest.approx(result.statistic ** 2)
    assert p == pytest.approx(result.pvalue)


def test_rank_correlations():
    x = RNG.integers(1, 15, 60)
    y = x + RNG.integers(-4, 5, 60)
    z = RNG.normal(size=60)
    r, low, high = st.spearman_ci(x, y, n_boot=500)
    assert r == pytest.approx(stats.spearmanr(x, y)[0])
    assert low < r < high
    a, b, c = st.spearman(x, y), st.spearman(x, z), st.spearman(y, z)
    assert st.partial_spearman(x, y, z) == pytest.approx((a - b * c) / np.sqrt((1 - b ** 2) * (1 - c ** 2)))


def test_wilcoxon_discards_zeros():
    d = np.array([0, 0, 1, -2, 3, 4, 5, -1, 2, 6])
    assert st.wilcoxon_p(d) == pytest.approx(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def test_group_weights_share_ties():
    limits = np.array([1, 1, 1, 2, 2, 3, 4, 5, 6, 6])              # 20% of 10 events = 2 events
    np.testing.assert_allclose(st.group_weights(limits, "low"), [2 / 3] * 3 + [0] * 7)
    np.testing.assert_allclose(st.group_weights(limits, "high"), [0] * 8 + [1, 1])


def test_group_tests():
    rng = np.random.default_rng(3)
    limits, x = np.arange(50.), rng.normal(size=50)
    x[:10] += 3                                                    # the group with the lowest limits
    low, high = st.group_weights(limits, "low"), st.group_weights(limits, "high")
    d, p, null = st.group_permutation(x, low, high, two_sided=True, seed=0, n_perm=500)
    assert d == pytest.approx(x[:10].mean() - x[-10:].mean()) == pytest.approx(st.group_difference(x, low, high))
    assert p == (np.sum(np.abs(null) >= abs(d)) + 1) / 501 < 0.02 and abs(null.mean()) < 0.2
    lower, upper = st.group_difference_ci(x, low, high, seed=0, n_boot=500)
    assert lower < d < upper
