#! /bin/bash

set -e
cd "$(dirname "$0")"

for figures in fhn kolmogorov heatwave combined; do
    echo " "
    echo python3 driver_${figures}_plotting.py ../data/datasets
    python3 driver_${figures}_plotting.py ../data/datasets
done
