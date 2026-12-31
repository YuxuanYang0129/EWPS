"""Regression test of the heatwave example: the drivers in example/ must give the numbers of the paper.

The drivers run on the real data in a temporary folder. Their output is compared with the results saved in
fixtures/, which are those of the paper.
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
EXAMPLE = os.path.join(HERE, "..", "example")
DATA = os.path.join(HERE, "..", "data", "datasets", "heatwave")
FIXTURES = os.path.join(HERE, "fixtures")


def run(driver, folder):
    """Run one driver on the heatwave data; return the folder with its results."""
    subprocess.run([sys.executable, os.path.join(EXAMPLE, driver), folder, "heatwave"], check=True)
    return os.path.join(folder, "results_heatwave")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Temporary folder with a link to the data, so that the results are not written to data/datasets."""
    path = tmp_path_factory.mktemp("datasets")
    os.symlink(os.path.realpath(DATA), path / "heatwave")
    return str(path)


@pytest.fixture(scope="module")
def results(folder):
    """Results of driver_heatwave.py, which all other drivers read."""
    return run("driver_heatwave.py", folder)


@pytest.fixture(scope="module")
def checks():
    with open(os.path.join(FIXTURES, "heatwave_checks.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def compare_text(result, saved):
    """The same text, with every number equal up to one unit in its last digit."""
    number = re.compile(r"\d+\.?\d*(?:e-?\d+)?")
    with open(result) as f, open(os.path.join(FIXTURES, saved)) as g:
        lines, expected = f.read().splitlines(), g.read().splitlines()
    assert len(lines) == len(expected)
    for a, b in zip(lines, expected):
        assert number.sub("#", a) == number.sub("#", b)
        for x, y in zip(number.findall(a), number.findall(b)):
            digits = len(y.split("e")[0].partition(".")[2])
            unit = 10. ** (int(y.split("e")[1]) if "e" in y else 0) * 10. ** -digits if "." in y or "e" in y else 0
            assert abs(float(x) - float(y)) <= 1.001 * unit, f"{a}\nexpected: {b}"


def test_scores(results, checks):
    """Mean CRPS and mean score at every lead."""
    D = pd.read_csv(os.path.join(results, "scores.csv"))
    for system in ("fcn3", "ifs_ens", "gencast"):
        saved = checks["scores"][system]
        g = D[D.system == system].groupby("lead")
        assert [str(lead) for lead in g.groups] == list(saved)
        np.testing.assert_allclose(np.c_[g.crps_K.mean(), g.score.mean(), g.size()], list(saved.values()), atol=2e-6)


def test_limits(results):
    """Limit of every event in every system."""
    L = pd.read_csv(os.path.join(results, "limits.csv"))
    pd.testing.assert_frame_equal(L, pd.read_csv(os.path.join(FIXTURES, "heatwave_limits.csv")), rtol=1e-5)


def test_gridpoint_limits(results, checks):
    """Map of the median grid-point limits."""
    saved = checks["gridpoint_limits"]
    with xr.open_dataset(os.path.join(results, "gridpoint_limits.nc"), decode_timedelta=False) as ds:
        assert np.isfinite(ds.median_limit.values).sum() == saved["points"]
        assert np.nanmean(ds.median_limit.values) == pytest.approx(saved["mean_median"], abs=1e-5)
        assert ds.median_censored.values.sum() == saved["lower_bounds"]
        assert ds.n_events.values.sum() == saved["events"]


def test_paper_numbers(folder, results):
    """Numbers quoted in the paper."""
    run("driver_heatwave_statistics.py", folder)
    compare_text(os.path.join(results, "paper_numbers.txt"), "heatwave_paper_numbers.txt")


def test_split_half(folder, results):
    """Split-half reproducibility of the limits."""
    run("driver_heatwave_split_half.py", folder)
    compare_text(os.path.join(results, "split_half.txt"), "heatwave_split_half.txt")


def test_figures(folder, results):
    """All figures are drawn."""
    run("driver_heatwave_plotting.py", folder)
    for name in ("fig2", "fig3ef", "figS1", "figS4"):
        for ext in ("png", "pdf"):
            assert os.path.getsize(os.path.join(results, "figures", f"{name}.{ext}")) > 5000
