"""Figures of the Kolmogorov results: Figs. S3, S5 and S6 of the paper, saved in filepath/results_filename/figures.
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
    parser.add_argument("filename", type=str, help="name of the dataset")
    args = parser.parse_args()

    post.plot_groups(args.filepath, args.filename)
    post.plot_cutoffs(args.filepath, args.filename)
    post.plot_refill(args.filepath, args.filename)
