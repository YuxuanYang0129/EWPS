"""Figures of the Kolmogorov results: Fig. 3 C, D and Figs. S3, S5 and S6 of the paper.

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
import figures_kolmogorov as figures


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Plot figures of the paper.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    args = parser.parse_args()

    figures.plot_fig3cd(args.filepath)
    figures.plot_figS3(args.filepath)
    figures.plot_figS5(args.filepath)
    figures.plot_figS6(args.filepath)
