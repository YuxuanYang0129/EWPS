"""Figures of the heatwave results. Run driver_heatwave.py first.

Saves Fig. 2, Fig. 3 E and F, Fig. S1 and Fig. S4 of the paper in filepath/results_filename/figures. The other
panels of Fig. 3 show the two other systems of the paper; driver_fhn_kolmogorov_plotting.py draws them.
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
import postprocessing as post


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Plot the heatwave results.")
    parser.add_argument("filepath", type=str, help="folder of the datasets")
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    filepath = args.filepath
    filename = args.filename

    post.plot_scores_and_limits(filepath, filename)
    post.plot_system_comparison(filepath, filename)
    post.plot_scores_21d(filepath, filename)
    post.plot_crps_by_lead(filepath, filename)
