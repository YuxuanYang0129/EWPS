"""Regression test of the two idealized systems: the drivers in example/ must give the numbers of the paper.

The drivers run on the real data in a temporary folder. Their output is compared with the limits of every event
(fixtures/fhn_limits.csv and kolmogorov_limits.csv) and with the numbers printed in the main text and the SI Appendix
(fixtures/idealized_paper_values.json).
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", "scripts"))
import event_statistics as st
import fhn
import kolmogorov as kol

EXAMPLE = os.path.join(HERE, "..", "example")
DATASETS = os.path.join(HERE, "..", "data", "datasets")
FIXTURES = os.path.join(HERE, "fixtures")
with open(os.path.join(FIXTURES, "idealized_paper_values.json"), "r", encoding="utf-8") as f:
    PAPER = json.load(f)


def printed(value, digits=2):
    """Equal after rounding to the printed digits."""
    return pytest.approx(value, abs=0.5 * 10 ** -digits + 1e-9)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Temporary folder with links to the data, so that the results are not written to data/datasets."""
    path = tmp_path_factory.mktemp("datasets")
    for system in ("fhn", "kolmogorov"):
        os.symlink(os.path.realpath(os.path.join(DATASETS, system)), path / system)
    return str(path)


def run(driver, folder, filename):
    subprocess.run([sys.executable, os.path.join(EXAMPLE, driver), folder, filename], check=True)
    return os.path.join(folder, f"results_{filename}")


@pytest.fixture(scope="module")
def results(folder):
    """Results of the drivers of both systems."""
    return {s: [run(f"driver_{s}{kind}.py", folder, s) for kind in ("", "_statistics")][0] for s in ("fhn", "kolmogorov")}


@pytest.fixture(scope="module")
def F():
    return fhn.Events(DATASETS)


@pytest.fixture(scope="module")
def K():
    return kol.Events(DATASETS)


@pytest.mark.parametrize("system", ["fhn", "kolmogorov"])
def test_limits(results, system):
    """Limit of every event in every run."""
    L = pd.read_csv(os.path.join(results[system], "limits.csv"), dtype={"cutoff": str})
    saved = pd.read_csv(os.path.join(FIXTURES, f"{system}_limits.csv"), dtype={"cutoff": str})
    keys = list(saved.columns.drop("limit"))
    pd.testing.assert_frame_equal(L.drop(columns="censored").sort_values(keys, ignore_index=True),
                                  saved.sort_values(keys, ignore_index=True), check_dtype=False)
    censored = L[L.censored]
    assert len(censored) == (16 if system == "fhn" else 0)       # 8 events in each realization at delta = 0.2%
    assert (censored.limit == 1200).all()


@pytest.mark.parametrize("system, name", [("fhn", "S2"), ("fhn", "S4"), ("kolmogorov", "S5")])
def test_table(results, system, name):
    """Tables of the SI Appendix."""
    paper = pd.DataFrame(PAPER[f"table_{name}"]["rows"], columns=PAPER[f"table_{name}"]["_columns"])
    table = pd.read_csv(os.path.join(results[system], f"table_{name}.csv"), dtype={"cutoff": str})
    keys = [c for c in ("ensemble", "delta", "cutoff") if c in paper]
    assert table[keys].values.tolist() == paper[keys].values.tolist()
    for column in paper.columns.drop(keys):
        # bootstrap bounds depend on the resamples: the last printed digit may differ by one
        tolerance = 0.0151 if column.startswith("ci") else 0.00501
        known = paper[column].notna()
        np.testing.assert_allclose(table[column][known].astype(float), paper[column][known].astype(float), rtol=0,
                                   atol=tolerance, err_msg=f"Table {name}, {column}")


def test_fhn_hierarchy(F):
    paper, limit = PAPER["fhn"], F.limits()
    upper = limit >= fhn.UPPER_TIER
    assert len(F) == paper["events"]
    assert F.catalog.role.value_counts().to_dict() == paper["roles"]
    for tier, keep in (("lower_tier", ~upper), ("upper_tier", upper)):
        T = limit[keep]
        assert (len(T), [T.min(), T.max()], np.median(T)) == tuple(paper[tier][k] for k in ("events", "range", "median"))
    assert (upper == F.catalog.role.str.startswith("second")).all()
    interval = F.catalog.interval_from_first_peak.values[upper]
    assert st.spearman(limit[upper], interval) == printed(paper["limit_vs_interval"])
    excess = limit[upper] - interval
    assert [excess.min(), excess.max()] == paper["excess_over_interval"]
    assert limit[paper["example_event"]["event"]] == paper["example_event"]["limit"]


def test_fhn_growth(F):
    paper, g, upper = PAPER["fhn"], F.growth_rates(), F.limits() >= fhn.UPPER_TIER
    assert F.lyapunov_time() == printed(paper["lyapunov_time"], 1)
    event = g[g.kind == "event"].set_index("event").rate.sort_index().values * F.lyapunov_time()
    assert np.median(event[~upper]) == printed(paper["growth_over_lambda1"]["lower"], 1)
    assert np.median(event[upper]) == printed(paper["growth_over_lambda1"]["upper"], 1)
    assert g[g.kind == "random"].rate.median() * F.lyapunov_time() == printed(paper["growth_over_lambda1"]["random"], 1)


def test_kolmogorov_hierarchy(K):
    paper = PAPER["kolmogorov"]
    limit = {m: K.limits(m) for m in kol.MODELS}
    assert len(K) == paper["events"]
    assert K.threshold == printed(paper["threshold"])
    assert [limit["Conv"].min(), limit["Conv"].max()] == paper["range"]
    assert kol.EXAMPLE_EVENT == paper["example_event"]["event"]
    assert limit["Conv"][kol.EXAMPLE_EVENT] == paper["example_event"]["limit"]
    for pair, rho in paper["model_correlation"].items():
        a, b = pair.split("-")
        assert st.spearman(limit[a], limit[b]) == printed(rho)


def test_kolmogorov_groups_and_dns_error(K):
    paper, error, differences = PAPER["kolmogorov"], K.dns_error(), []
    limit = {m: K.limits(m) for m in kol.MODELS}
    for a in kol.MODELS:
        low, high = st.group_weights(limit[a], "low"), st.group_weights(limit[a], "high")
        assert st.group_difference(error, low, high) == printed(paper["dns_error_gap"][a])
        assert st.spearman(limit[a], error) == printed(paper["dns_error_vs_limit"][a])
        differences += [st.group_difference(limit[b], high, low) for b in kol.MODELS if b != a]
    assert [min(differences), max(differences)] == [printed(v) for v in paper["group_difference_range"]]


def test_kolmogorov_growth(K):
    paper, r = PAPER["kolmogorov"], K.dns_runs()
    assert K.lyapunov_time() == printed(paper["lyapunov_time"])
    event = r[r.kind == "event"].set_index("event").rate.sort_index().values
    assert np.median(event) * K.lyapunov_time() == printed(paper["growth_over_lambda1"]["events"], 1)
    assert r[r.kind == "random"].rate.median() * K.lyapunov_time() == printed(paper["growth_over_lambda1"]["random"])
    assert st.spearman(event, K.limits()) == printed(paper["growth_vs_limit"])


@pytest.mark.parametrize("system, names", [("fhn_kolmogorov", ("fig1", "fig3abcd", "fig4")), ("fhn", ("figS2",)),
                                           ("kolmogorov", ("figS3", "figS5", "figS6"))])
def test_figures(folder, system, names):
    """All figures are drawn."""
    path = run(f"driver_{system}_plotting.py", folder, system)
    for name in names:
        for ext in ("png", "pdf"):
            assert os.path.getsize(os.path.join(path, "figures", f"{name}.{ext}")) > 5000
