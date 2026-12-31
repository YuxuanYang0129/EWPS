"""Figures of the heatwave results: Fig. 2, Fig. 3 E, F and Figs. S1 and S4 of the paper.

Saves each figure as png and pdf in filepath/results_figures.
"""
import os
import sys
import argparse
import matplotlib
matplotlib.use('Agg')

# custom libraries
CF  = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(os.path.join(CFD, "../scripts"))
import figures_heatwave as figures


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Plot figures of the paper.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    args = parser.parse_args()

    figures.plot_fig2(args.filepath)
    figures.plot_fig3ef(args.filepath)
    figures.plot_figS1(args.filepath)
    figures.plot_figS4(args.filepath)
