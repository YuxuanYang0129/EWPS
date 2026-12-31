#! /bin/bash

set -e
cd "$(dirname "$0")"
systems="fhn kolmogorov heatwave"

for system in $systems; do
    for driver in driver_${system}.py driver_${system}_statistics.py driver_${system}_split_half.py; do
        [ -e $driver ] || continue
        echo " "
        echo python3 $driver ../data/datasets $system
        python3 $driver ../data/datasets $system
    done
done
