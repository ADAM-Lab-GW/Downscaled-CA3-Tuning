#!/bin/sh

source venv/bin/activate

python3 ./scripts/optuna_scaled_nets.py --control_background_currents --control_stimulation_current --reduce_space --sampler NSGAIISampler --NSGAII_population 100 --control_conductance 0.5 2.0 -s debug_01 --trials 5000 --scale 0.0001 --limit_groups 0 2 6 --control_group_size 2 6

sudo shutdown now

