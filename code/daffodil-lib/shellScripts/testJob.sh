#!/bin/sh

#SBATCH -o LOG_%j.out
#SBATCH -e LOG_%j.err
#SBATCH --partition=nano
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH -D /scratch/adamgrp/repos/daffodil-lib
#SBATCH -J testJob
#SBATCH --export=NONE
#SBATCH -t 00:30:00

module load python3/3.10.11
source venv/bin/activate
python3 ./examples/repeated_pulses.py --num_pulses 10
echo "STARTING MAIN SCRIPT"
date
datadir="./data/debug_06"
mkdir -p "$datadir"
python3 -u ./examples/snn_tuned_3_group_advanced_sim.py --datadir "$datadir" --skip_break --runtime 3000
echo "ENDING MAIN SCRIPT"
date
