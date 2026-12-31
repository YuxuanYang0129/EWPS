"""Figures that show both idealized systems: Fig. 1, Fig. 3 A-D and Fig. 4 of the paper.

Saves them in filepath/results_fhn_kolmogorov/figures.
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
import postprocessing_idealized as post


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Plot the results of the idealized systems.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="fhn_kolmogorov: the folders fhn and kolmogorov")
    args = parser.parse_args()

    post.plot_event_scores(args.filepath)
    post.plot_limit_comparison(args.filepath)
    post.plot_sources(args.filepath)
