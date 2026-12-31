"""Tests of the helper functions in scripts/postprocessing.py."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", "scripts"))
import figures_heatwave
import postprocessing as post


def test_labels():
    assert figures_heatwave._date("20190724") == "24 Jul 2019"
    assert [post.minus(v) for v in (-14, 0, 0.5)] == ["−14", "0", "0.5"]


def test_plots_leave_the_settings_alone(tmp_path):
    """The figures use their own fonts and line widths; those of the user must not change."""
    before = dict(matplotlib.rcParams)

    @matplotlib.rc_context()
    def plot():
        post.use_style()
        fig = plt.figure()
        post.save(fig, str(tmp_path), "empty", 50)

    plot()
    assert dict(matplotlib.rcParams) == before
    assert (tmp_path / "results_figures" / "empty.pdf").exists()
