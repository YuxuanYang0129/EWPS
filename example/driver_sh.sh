#! /bin/bash

set -e
cd "$(dirname "$0")"
systems="fhn kolmogorov heatwave"

for system in $systems; do
    echo " "
    echo python3 driver_scores.py ../data/datasets $system
    python3 driver_scores.py ../data/datasets $system
    echo " "
    echo python3 driver_${system}_statistics.py ../data/datasets $system
    python3 driver_${system}_statistics.py ../data/datasets $system
done

echo " "
echo python3 driver_heatwave_split_half.py ../data/datasets heatwave
python3 driver_heatwave_split_half.py ../data/datasets heatwave
