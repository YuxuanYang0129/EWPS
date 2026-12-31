"""Tests of scripts/event_data.py and of the three systems in scripts/fhn.py, kolmogorov.py and heatwave.py."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", "scripts"))
import event_score as es
import fhn
import heatwave as hw
import kolmogorov as kol

DATASETS = os.path.join(HERE, "..", "data", "datasets")


@pytest.fixture(scope="module")
def F():
    return fhn.Events(DATASETS)


@pytest.fixture(scope="module")
def K():
    return kol.Events(DATASETS)


@pytest.fixture(scope="module")
def H():
    return hw.Events(DATASETS)


## ------------------------
## Interface shared by the systems
## ------------------------

@pytest.mark.parametrize("name, n_events", [("F", 112), ("K", 134), ("H", 74)])
def test_interface(request, name, n_events):
    """Every system has a catalog, a reference score, a table of scores, and limits of every run."""
    E = request.getfixturevalue(name)
    assert len(E) == len(E.catalog) == n_events
    assert list(E.table.columns[:len(E.RUN)]) == list(E.RUN)
    row = E.catalog.index.get_indexer(E.table.event)
    np.testing.assert_allclose(E.table.score, 1 - E.table.crps / np.broadcast_to(E.R, n_events)[row], atol=1e-12)
    assert E.MAIN in E.runs()
    for run in E.runs():
        S, (T, at_least) = E.score(*run), E.limit(*run)
        assert S.shape[0] == len(T) == n_events
        k = np.flatnonzero(~at_least & (T >= kol.SPINUP))
        assert (S[k, T[k].astype(int) - 1] > 0).all() and (S[k, T[k].astype(int)] <= 0).all()


def test_names_of_runs(F, K, H):
    """Missing values are those of the main run; unknown runs and names are errors."""
    assert K.run(cutoff="0.30") == ("Conv", "0.30", "none")
    np.testing.assert_array_equal(H.limits(), H.limits("fcn3"))
    np.testing.assert_array_equal(F.limits(), F.limits("reference", 0.05, 0))
    with pytest.raises(KeyError):
        F.limits("bred", 0.03, 1)
    with pytest.raises(TypeError):
        K.limits(filter="0.30")


def test_score_from_one_event(K, H):
    """Scores of single events, computed from the members without the table."""
    S = K.score("ResAtt")
    t = K.table
    row = t.index[(t.model == "ResAtt") & (t.cutoff == "full") & (t.event == 7) & (t.lead == 2)][0]
    assert S[7, 1] == pytest.approx(1 - es.crps_fair(K.members[row], K.catalog.q_peak[7]) / K.R)
    p = H.slice(5)
    leads, ens = H.ensemble("ifs_ens", 3, 3)
    crps = es.crps_fair(ens[0][:, p], H.obs[p])
    expected = 1 - np.average(crps, weights=H.w[p]) / np.average(H.ref[p], weights=H.w[p])
    assert H.score("ifs_ens")[5, 2] == pytest.approx(expected)


## ------------------------
## Heatwaves
## ------------------------

def test_footprints(H):
    """Every point lies in the region of its event, and the grid positions belong to the coordinates."""
    assert len(H) == 74
    assert H.size.sum() == len(H.obs) and H.size.tolist() == H.catalog.n_points.tolist()
    np.testing.assert_allclose(hw.LAT[H.row], H.points.latitude.values)
    np.testing.assert_allclose(hw.LON[H.col], H.points.longitude.values)
    for k, region in enumerate(H.catalog.region):
        south, north, west, east = hw.REGIONS[region]
        lat, lon = (H.points[v].values[H.slice(k)] for v in ("latitude", "longitude"))
        assert lat.min() >= south and lat.max() <= north and lon.min() >= west and lon.max() <= east


def test_grid(H):
    """A field on the grid holds the values of one event and nothing else."""
    k = 5
    field = H.grid(k, H.obs)
    assert np.isfinite(field).sum() == H.size[k]
    np.testing.assert_array_equal(field[H.row[H.slice(k)], H.col[H.slice(k)]], H.obs[H.slice(k)])


def test_ensembles(H):
    """The leads can be restricted, and every system covers the first failure or the last lead."""
    for system, members in (("fcn3", 50), ("ifs_ens", 50), ("gencast", 20)):
        leads, ens = H.ensemble(system, 1, 3)
        assert leads.tolist() == [1, 2, 3]
        assert ens.shape[:2] == (3, members)
        assert 250 < np.nanmin(ens) and np.nanmax(ens) < 330            # temperatures in K


## ------------------------
## Kolmogorov flow
## ------------------------

def test_limit_after_spinup():
    """Failures at the first two leads do not end the search."""
    nan = np.nan
    S = [[-.1, -.2, .4, .2, -.1], [-.1, .2, -.4, .2, .2], [-.1, -.2, -.4, .2, .2], [.3, -.2, -.1, nan, nan],
         [.9, .8, .7, .6, -.5], [.9, .8, .7, .6, .5]]
    T, censored = kol.limit_after_spinup(S)
    assert T.tolist() == [4, 2, 0, 1, 4, 5]
    assert censored.tolist() == [False] * 5 + [True]


def test_kolmogorov_initial_states(K):
    """The stored states have the enstrophy of the record, as vorticity and as velocity."""
    for event in (0, 30, 133):
        for lead in (1, 7, 15):
            state = K.initial_state(event, lead)
            stored = K.q[K.catalog.peak_index[event] - round(lead / kol.DT)]
            assert (kol.vorticity_from_spectrum(state) ** 2).mean() == pytest.approx(stored, rel=1e-4)
            assert kol.enstrophy(kol.velocity_from_spectrum(state)) == pytest.approx(stored, rel=1e-4)


def test_kolmogorov_filter_and_refill(K):
    """The filter keeps the forcing scale at 0.25 and removes it at 0.30; refilling leaves the large scales alone."""
    velocity = kol.velocity_from_spectrum(K.initial_state(30, 3))
    assert kol.kept_modes("0.25")[0, 4] and not kol.kept_modes("0.30")[0, 4]
    low = kol.lowpass(velocity, "0.30")
    with np.load(os.path.join(K.folder, "refill_climatology.npz")) as z:
        filled = kol.refill(velocity, "0.30", dict(z), 1, 2)
    np.testing.assert_allclose(kol.lowpass(filled, "0.30"), np.stack([low, low]), atol=1e-10)
    k = np.fft.fftfreq(kol.GRID, 1 / kol.GRID)
    u, v = np.moveaxis(np.fft.fft2(filled - low), 1, 0)
    divergence = np.fft.ifft2(1j * k[:, None] * u + 1j * k * v).real
    assert np.abs(divergence).max() < 1e-2 * np.sqrt(kol.enstrophy(velocity))
    assert (kol.enstrophy(filled) > kol.enstrophy(low)).all()
