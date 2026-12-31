"""Tests of the helper functions in scripts/heatwave.py and scripts/postprocessing.py."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", "scripts"))
import heatwave as hw
import postprocessing as post

DATASETS = os.path.join(HERE, "..", "data", "datasets")


@pytest.fixture(scope="module")
def fp():
    return hw.Footprints(DATASETS, "heatwave")


def test_footprints(fp):
    """Every point lies in the region of its event, and the grid positions belong to the coordinates."""
    assert len(fp) == 74
    assert fp.size.sum() == len(fp.obs) and fp.size.tolist() == fp.events.n_points.tolist()
    np.testing.assert_allclose(hw.LAT[fp.row], fp.points.latitude.values)
    np.testing.assert_allclose(hw.LON[fp.col], fp.points.longitude.values)
    for k, region in enumerate(fp.events.region):
        south, north, west, east = hw.REGIONS[region]
        lat, lon = (fp.points[v].values[fp.slice(k)] for v in ("latitude", "longitude"))
        assert lat.min() >= south and lat.max() <= north and lon.min() >= west and lon.max() <= east


def test_grid(fp):
    """A field on the grid holds the values of one event and nothing else."""
    k = 5
    field = fp.grid(k, fp.obs)
    assert np.isfinite(field).sum() == fp.size[k]
    np.testing.assert_array_equal(field[fp.row[fp.slice(k)], fp.col[fp.slice(k)]], fp.obs[fp.slice(k)])


def test_load_ensemble():
    """The leads can be restricted, and every system covers the first failure or the last lead."""
    for system, members in (("fcn3", 50), ("ifs_ens", 50), ("gencast", 20)):
        leads, ens = hw.load_ensemble(DATASETS, "heatwave", system, 1, 3)
        assert leads.tolist() == [1, 2, 3]
        assert ens.shape[:2] == (3, members)
        assert 250 < np.nanmin(ens) and np.nanmax(ens) < 330            # temperatures in K


def test_labels():
    assert post._date("20190724") == "24 Jul 2019"
    assert post._minus([-14, 0]) == ["−14", "0"]


def test_plots_leave_the_settings_alone(tmp_path):
    """The figures use their own fonts and line widths; those of the user must not change."""
    before = dict(matplotlib.rcParams)

    @matplotlib.rc_context()
    def plot():
        post._use_style()
        fig = plt.figure()
        post._save(fig, str(tmp_path), "example", "empty", 50)

    plot()
    assert dict(matplotlib.rcParams) == before
    assert (tmp_path / "results_example" / "figures" / "empty.pdf").exists()
