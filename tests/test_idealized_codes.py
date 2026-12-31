"""Tests of scripts/fhn.py and scripts/kolmogorov.py, and of the simulation and forecast codes in data/fhn_code and
data/kolmogorov_code: short runs on a CPU must reproduce the stored data.

Tests that need KolSol or PyTorch are skipped where these are not installed.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", "scripts"))
import event_score as es
import event_statistics as st
import fhn
import kolmogorov as kol

DATA = os.path.join(HERE, "..", "data")
DATASETS = os.path.join(DATA, "datasets")


def load(folder, script):
    """Import a script of a code folder; its name may start with a digit."""
    path = os.path.join(DATA, folder)
    if path not in sys.path:
        sys.path.append(path)
    spec = importlib.util.spec_from_file_location(f"{folder}_{script[:-3]}", os.path.join(path, script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def F():
    return fhn.Events(DATASETS)


@pytest.fixture(scope="module")
def K():
    return kol.Events(DATASETS)


## ------------------------
## Statistics
## ------------------------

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


def test_limit_after_spinup():
    """Failures at the first two leads do not end the search."""
    nan = np.nan
    S = [[-.1, -.2, .4, .2, -.1], [-.1, .2, -.4, .2, .2], [-.1, -.2, -.4, .2, .2], [.3, -.2, -.1, nan, nan],
         [.9, .8, .7, .6, -.5], [.9, .8, .7, .6, .5]]
    T, censored = kol.limit_after_spinup(S)
    assert T.tolist() == [4, 2, 0, 1, 4, 5]
    assert censored.tolist() == [False] * 5 + [True]


## ------------------------
## FHN network
## ------------------------

def test_fhn_event_detection(F):
    code, q = load("fhn_code", "1_generate_record.py"), np.asarray(F.q)
    peaks = code.detect_events(q)
    role, interval = code.classify(q, peaks)
    keep = peaks >= 350
    np.testing.assert_array_equal(peaks[keep], F.catalog.peak_index)
    np.testing.assert_array_equal(role[keep], F.catalog.role)
    np.testing.assert_array_equal(interval[keep].astype(float), F.catalog.interval_from_first_peak)


@pytest.fixture(scope="module")
def windows():
    return np.load(os.path.join(DATASETS, "fhn", "event_windows.npy"), mmap_mode="r")


def test_fhn_integration_reaches_the_event(F, windows):
    model = load("fhn_code", "fhn_model.py")
    q = model.integrate(windows[:20, -1 - 20].reshape(20, -1).astype(float), 20)[:, :model.N].mean(1)
    np.testing.assert_allclose(q, F.catalog.q_peak[:20], atol=1e-3)


@pytest.mark.parametrize("ensemble, event, realization, leads", [
    ("gaussian", 18, 1, (1, 20, 60)), ("gaussian", 2, 2, (1, 40)), ("bred", 18, 1, (1, 20, 50)),
    ("imperfect_model", 18, 1, (1, 20, 50)), ("reference_later_leads", 18, 1, (80, 120))])
def test_fhn_forecasts(F, windows, ensemble, event, realization, leads):
    code = load("fhn_code", "2_run_ensembles.py")
    stored = F.score(ensemble, 0.05, realization, column="crps")[event]
    for lead in leads:
        q = code.forecast(windows[event], event, lead, ensemble, 0.05, realization).astype(float)
        assert es.crps_fair(q, F.catalog.q_peak[event]) == pytest.approx(stored[lead - 1], abs=1e-6)


def test_fhn_growth_rate(F):
    code, table = load("fhn_code", "3_growth_rates.py"), F.growth_rates()
    row = table.index[table.kind == "event"][0]
    state = np.load(os.path.join(F.folder, "growth_start_states.npy"))[row]
    assert code.growth_rate((state, table.window[row], table.seed[row], 1, 1000)) == pytest.approx(table.rate[row], rel=1e-3)


## ------------------------
## Kolmogorov flow
## ------------------------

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


def test_kolmogorov_event_detection(K):
    pytest.importorskip("kolsol")
    peaks, duration = load("kolmogorov_code", "1_dns.py").detect_events(np.asarray(K.q))
    np.testing.assert_array_equal(peaks, K.catalog.peak_index)


def test_kolmogorov_dns_reaches_the_event(K):
    pytest.importorskip("kolsol")
    code = load("kolmogorov_code", "1_dns.py")
    ks = code.solver()
    state = code.advance(ks, ks.phys_to_fourier(np.moveaxis(K.dns_state(30), 0, -1)), code.ENSEMBLE_LEAD)
    assert code.enstrophy(ks, state) == pytest.approx(K.catalog.q_peak[30], rel=1e-3)


@pytest.mark.parametrize("name", kol.MODELS)
def test_kolmogorov_diffusion_model_step(K, name):
    """One forecast step (0.1 t.u.) with the released weights stays close to the simulation."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("einops")
    code = load("kolmogorov_code", "diffusion.py")
    mean, std = (np.array(v, np.float32)[:, None, None] for v in (code.MEAN, code.STD))
    velocity = kol.velocity_from_spectrum(K.initial_state(kol.EXAMPLE_EVENT, 3))
    state = torch.from_numpy(((np.stack([velocity] * 2) - mean) / std).astype(np.float32))
    torch.manual_seed(0)
    q = kol.enstrophy(code.load_model(name, "cpu").sample(state).numpy() * std + mean)
    np.testing.assert_allclose(q, K.q[K.catalog.peak_index[kol.EXAMPLE_EVENT] - 29], rtol=0.05)
