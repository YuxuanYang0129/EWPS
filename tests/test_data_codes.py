"""Tests of the simulation and forecast codes in data/fhn_code and data/kolmogorov_code: short runs on a CPU must
reproduce the stored data. The codes in data/heatwave_code need large downloads and are not tested.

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


def test_fhn_record(F):
    """The start of the record is reproduced (all of it only with SciPy < 1.17); another record is recognized."""
    code = load("fhn_code", "1_generate_record.py")
    q = code.simulate(1000)[:, 0].mean(1)
    assert code.first_difference(q, F.q) is None
    q[700:] += 0.01
    assert code.first_difference(q, F.q) == 700


def test_fhn_events_of_another_record(F):
    """Only events with the number and time of the stored catalog may be compared with the stored scores."""
    code = load("fhn_code", "2_run_ensembles.py")
    assert code.events_of_the_paper(F.catalog, F.catalog).equals(F.catalog.index)
    other = F.catalog.copy()
    other.loc[29:, "peak_index"] -= 2105
    other.loc[len(other)] = other.iloc[-1]                         # more events than in the paper
    assert code.events_of_the_paper(other, F.catalog).tolist() == list(range(29))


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
