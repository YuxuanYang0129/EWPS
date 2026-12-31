#! /bin/bash

set -e
cd "$(dirname "$0")"
systems="heatwave"

for system in $systems; do
    echo " "
    echo python3 driver_${system}_plotting.py ../data/datasets $system
    python3 driver_${system}_plotting.py ../data/datasets $system
done
