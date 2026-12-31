"""Regression test: the drivers in example/ must give the results of the paper, for all three systems.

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
DATASETS = os.path.join(HERE, "..", "data", "datasets")
FIXTURES = os.path.join(HERE, "fixtures")
SYSTEMS = ("fhn", "kolmogorov", "heatwave")
TABLES = {"fhn": ("S2", "S4"), "kolmogorov": ("S5",)}
FIGURES = {"fhn": ("fig3ab", "figS2"), "kolmogorov": ("fig3cd", "figS3", "figS5", "figS6"),
           "heatwave": ("fig2", "fig3ef", "figS1", "figS4"), "combined": ("fig1", "fig3", "fig4")}


def run(driver, *arguments):
    subprocess.run([sys.executable, os.path.join(EXAMPLE, driver), *arguments], check=True)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Temporary folder with links to the data, so that the results are not written to data/datasets."""
    path = tmp_path_factory.mktemp("datasets")
    for system in SYSTEMS:
        os.symlink(os.path.realpath(os.path.join(DATASETS, system)), path / system)
    return str(path)


@pytest.fixture(scope="module", params=SYSTEMS)
def system(request, folder):
    """Name of a system, whose scores, limits and paper numbers have been computed."""
    run("driver_scores.py", folder, request.param)
    run(f"driver_{request.param}_statistics.py", folder, request.param)
    return request.param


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


def test_limits(folder, system):
    """Limit of every event in every run."""
    L, saved = (pd.read_csv(f, dtype={"cutoff": str}) for f in (
        os.path.join(folder, f"results_{system}", "limits.csv"), os.path.join(FIXTURES, f"{system}_limits.csv")))
    pd.testing.assert_frame_equal(L, saved)


def test_scores(folder, system, checks):
    """The scores have the same columns in all systems, and those of the heatwaves the means of the paper."""
    D = pd.read_csv(os.path.join(folder, f"results_{system}", "scores.csv"))
    assert {"event", "lead", "crps", "score"} <= set(D.columns)
    assert (D.score <= 1).all()
    for s in ("fcn3", "ifs_ens", "gencast") if system == "heatwave" else ():
        saved = checks["scores"][s]
        g = D[D.system == s].groupby("lead")
        assert [str(lead) for lead in g.groups] == list(saved)
        np.testing.assert_allclose(np.c_[g.crps.mean(), g.score.mean(), g.size()], list(saved.values()), atol=5e-6)


def test_paper_numbers(folder, system):
    """Numbers quoted in the paper."""
    compare_text(os.path.join(folder, f"results_{system}", "paper_numbers.txt"), f"{system}_paper_numbers.txt")


def test_tables(folder, system):
    """Tables of the SI Appendix, as printed."""
    for name in TABLES.get(system, ()):
        table, paper = (pd.read_csv(f, dtype={"cutoff": str}) for f in (
            os.path.join(folder, f"results_{system}", f"table_{name}.csv"), os.path.join(FIXTURES, f"table_{name}.csv")))
        keys = [c for c in ("ensemble", "delta", "cutoff") if c in paper]
        assert table[keys].values.tolist() == paper[keys].values.tolist()
        for column in paper.columns.drop(keys):
            # the bounds of bootstrap intervals depend on the resamples: the last printed digit may differ by one
            tolerance = 0.0151 if column.startswith("ci") else 0.00501
            known = paper[column].notna()
            np.testing.assert_allclose(table[column][known], paper[column][known], rtol=0, atol=tolerance,
                                       err_msg=f"Table {name}, {column}")


def test_gridpoint_limits(folder, system, checks):
    """Map of the median grid-point limits of the heatwaves."""
    if system == "heatwave":
        saved = checks["gridpoint_limits"]
        file = os.path.join(folder, "results_heatwave", "gridpoint_limits.nc")
        with xr.open_dataset(file, decode_timedelta=False) as ds:
            assert np.isfinite(ds.median_limit.values).sum() == saved["points"]
            assert np.nanmean(ds.median_limit.values) == pytest.approx(saved["mean_median"], abs=1e-5)
            assert ds.median_censored.values.sum() == saved["lower_bounds"]
            assert ds.n_events.values.sum() == saved["events"]


def test_split_half(folder):
    """Split-half reproducibility of the heatwave limits."""
    run("driver_heatwave_split_half.py", folder, "heatwave")
    compare_text(os.path.join(folder, "results_heatwave", "split_half.txt"), "heatwave_split_half.txt")


@pytest.mark.parametrize("name", FIGURES)
def test_figures(folder, name):
    """All figures are drawn."""
    run(f"driver_{name}_plotting.py", folder)
    for figure in FIGURES[name]:
        for ext in ("png", "pdf"):
            assert os.path.getsize(os.path.join(folder, "results_figures", f"{figure}.{ext}")) > 5000
