"""The event-wise predictability score S_e and the predictability limit T_e*.

An event is forecast by ensembles that start T = T_1 < T_2 < ... before it. The score compares the fair CRPS
of these ensembles with a reference score R, the CRPS of the climatological distribution for an event that
only just reaches the threshold of an extreme:

    S_e(T) = 1 - sum_i w_i CRPS_i(T) / sum_i w_i R_i

The sums run over the points i of the event, for example the grid points hit by a heatwave. An event that is
described by one number has one point. S_e = 1 is a perfect forecast. At S_e <= 0 the forecast is no better
than the reference, and the event is not predictable any more.

The limit T_e* is the last lead before the first S_e(T) <= 0.
"""
import numpy as np


def crps_fair(ens, obs):
    """
    Fair CRPS of an ensemble; the members are on the first axis.
    """
    x = np.sort(ens, axis=0)
    m = len(x)
    k = np.arange(m).reshape((-1,) + (1,) * (x.ndim - 1))
    return np.abs(x - obs).mean(0) - ((2 * k - m + 1) * x).sum(0) / (m * (m - 1))


def compute_crps(ens, obs):
    """
    Fair CRPS at every lead and point: (lead, member, point) -> (lead, point).
    """
    return np.stack([crps_fair(x, obs) for x in ens])


def event_mean(x, row_size=None, weights=None):
    """
    Weighted means over the points of each event: (..., point) -> (..., event).
    The points of all events follow one another; 'row_size' is the number of points of each event
    (default: one) and 'weights' are the weights of the points (default: equal).
    """
    n_points = np.shape(x)[-1]
    row_size = np.ones(n_points, int) if row_size is None else np.asarray(row_size)
    weights = np.ones(n_points) if weights is None else np.asarray(weights)
    start = np.r_[0, np.cumsum(row_size)[:-1]]
    w = weights / np.repeat(np.add.reduceat(weights, start), row_size)
    return np.add.reduceat(w * x, start, axis=-1)


def compute_score(crps, ref, row_size=None, weights=None):
    """
    Event-wise predictability score S_e of shape (event, lead).
    'crps' has the shape (lead, point) and 'ref' is the reference score R of every point.
    """
    return (1 - event_mean(crps, row_size, weights) / event_mean(ref, row_size, weights)).T


def compute_limit(score, max_lead=None):
    """
    Predictability limits T_e* of the scores (..., lead) at the leads 1, 2, ..., max_lead.

    Returns the limits and a flag. The limit is 0 if the first lead already fails. If the score is positive
    at all leads, the limit is only known to be at least max_lead: it is set to max_lead and flagged.
    Raises an error if a lead is missing (NaN) before the first failure.
    """
    S = np.asarray(score)[..., :max_lead]
    stop = ~(S > 0)                                      # first failure or first missing lead
    censored = ~stop.any(-1)
    T = np.where(censored, S.shape[-1], stop.argmax(-1))
    at = np.take_along_axis(S, np.minimum(T, S.shape[-1] - 1)[..., None], -1)[..., 0]
    if np.isnan(at).any():
        raise ValueError('a lead is missing before the first crossing')
    return T.astype(float), censored
