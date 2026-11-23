#!/bin/sh

datadir="./data/exact_small_custom"
mkdir -p "$datadir"
python3 ./examples/snn_tuned_2_group_advanced_sim_delayed.py --datadir "$datadir" --skip_break --runtime 1000 --inputdir ./data/mappings/small_custom/exact
